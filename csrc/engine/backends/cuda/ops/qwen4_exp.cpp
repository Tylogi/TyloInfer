#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/backends/cuda/ops/norm/launch.h"

#include "engine/backends/cuda/kernels/attention/selected.h"
#include "engine/generation/prefill/budget.h"

#include <stdexcept>
#include <cmath>
#include <limits>
#include <type_traits>
#include "qwen4_raw.h"

namespace mfq_qwen4_exp {
namespace raw = ::tyloi::cuda::qwen4_raw;
static ::tyloi::cuda::NumericType raw_type(const tyloi::tensor::DenseTensor& x) {
    return x.scalar_type() == tyloi::tensor::kFloat16 ? ::tyloi::cuda::NumericType::f16
                                                      : ::tyloi::cuda::NumericType::f32;
}

std::vector<tyloi::tensor::DenseTensor> live_index_pool(const tyloi::tensor::DenseTensor& index,
                                                        const tyloi::tensor::DenseTensor& positions,
                                                        const tyloi::tensor::DenseTensor& cache_positions, int64_t pool,
                                                        int64_t maximum) {
    if (!(index.is_cuda() && index.dim() == 3 && index.size(0) == 1 &&
          (index.scalar_type() == tyloi::tensor::kFloat16 || index.scalar_type() == tyloi::tensor::kFloat32) &&
          positions.device() == index.device() && cache_positions.device() == index.device() && positions.dim() >= 1 &&
          positions.dim() <= 3 &&
          (positions.scalar_type() == tyloi::tensor::kInt32 || positions.scalar_type() == tyloi::tensor::kInt64) &&
          cache_positions.dim() == 1 && cache_positions.numel() > 0 && cache_positions.is_contiguous() &&
          cache_positions.scalar_type() == tyloi::tensor::kInt64 && positions.size(-1) == cache_positions.numel() &&
          pool > 0 && pool <= INT_MAX && maximum > 0 && maximum <= index.size(1) && index.size(2) > 0 &&
          index.size(2) <= INT_MAX && cache_positions.numel() <= INT_MAX))
        throw std::runtime_error("live QSA pool has incompatible index/position geometry");
    const MfqCudaGuard guard(index.device());
    auto pos = positions.contiguous();
    auto pooled = ::tyloi::cuda::empty({1, cache_positions.numel(), index.size(2)}, index.options());
    auto blocks = ::tyloi::cuda::empty_like(cache_positions), block_positions = ::tyloi::cuda::empty_like(pos);
    raw::live_pool(index.data_ptr(), pos.data_ptr(), cache_positions.data_ptr<int64_t>(), pooled.data_ptr(),
                   blocks.data_ptr<int64_t>(), block_positions.data_ptr(), int(cache_positions.numel()),
                   int(index.size(2)), int(pool), maximum, pos.numel(), index.stride(1), index.stride(2),
                   raw_type(index), pos.scalar_type() == tyloi::tensor::kInt64, mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return {pooled, blocks, block_positions};
}

void fill_decode_positions(const tyloi::tensor::DenseTensor& cache, const tyloi::tensor::DenseTensor& positions,
                           int64_t start, int64_t delta) {
    if (!(cache.is_cuda() && positions.is_cuda() && cache.is_contiguous() && positions.is_contiguous() &&
          cache.scalar_type() == tyloi::tensor::kInt64 && cache.numel() > 0 && positions.numel() % cache.numel() == 0 &&
          positions.numel() >= cache.numel()))
        throw std::runtime_error("decode position buffers have incompatible geometry");
    if (!(positions.scalar_type() == tyloi::tensor::kInt32 || positions.scalar_type() == tyloi::tensor::kInt64))
        throw std::runtime_error("decode positions must use int32 or int64");
    raw::fill_positions(cache.data_ptr<int64_t>(), positions.data_ptr(), cache.numel(), positions.numel(), start, delta,
                        positions.scalar_type() == tyloi::tensor::kInt64, mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool Injection>
tyloi::tensor::DenseTensor gated_residual_activation(const tyloi::tensor::DenseTensor& input, int64_t streams) {
    mfq_selected_attention::values({&input});
    if (!(streams > 0))
        throw std::runtime_error("gated-residual stream count must be positive");
    if (input.is_contiguous() &&
        (input.scalar_type() == tyloi::tensor::kFloat16 || input.scalar_type() == tyloi::tensor::kFloat32)) {
        MfqCudaGuard guard(input.device());
        auto output = ::tyloi::cuda::empty_like(input);
        const auto count = input.numel();
        if (!count)
            return output;
        raw::activation(input.data_ptr(), output.data_ptr(), count, float(streams), raw_type(input), Injection,
                        mfq_current_cuda_stream());
        TYLOINFER_CUDA_CHECK(cudaGetLastError());
        return output;
    }
    auto low = input / streams;
    if constexpr (Injection)
        return 2.0 * ::tyloi::cuda::sigmoid(low);
    else
        return low * ::tyloi::cuda::sigmoid(low);
}

tyloi::tensor::DenseTensor gated_residual_bottleneck(const tyloi::tensor::DenseTensor& input, int64_t streams) {
    return gated_residual_activation<false>(input, streams);
}
tyloi::tensor::DenseTensor gated_residual_injection(const tyloi::tensor::DenseTensor& input, int64_t streams) {
    return gated_residual_activation<true>(input, streams);
}

tyloi::tensor::DenseTensor gated_residual_mix(const tyloi::tensor::DenseTensor& projection,
                                              const tyloi::tensor::DenseTensor& normalized, int64_t streams) {
    mfq_selected_attention::values({&projection, &normalized});
    if (!(projection.sizes() == normalized.sizes() && streams > 0 && normalized.dim() > 0 && normalized.size(-1) > 0 &&
          normalized.size(-1) % streams == 0))
        throw std::runtime_error("gated-residual mix shape disagrees");
    auto shape = normalized.sizes().vec();
    const int hidden = int(shape.back() / streams);
    shape.back() = hidden;
    const auto half_or_float = [](const tyloi::tensor::DenseTensor& x) {
        return x.scalar_type() == tyloi::tensor::kFloat16 || x.scalar_type() == tyloi::tensor::kFloat32;
    };
    if (projection.is_contiguous() && normalized.is_contiguous() && half_or_float(projection) &&
        half_or_float(normalized)) {
        MfqCudaGuard guard(normalized.device());
        const auto dtype =
            projection.scalar_type() == tyloi::tensor::kFloat32 || normalized.scalar_type() == tyloi::tensor::kFloat32
                ? tyloi::tensor::kFloat32
                : tyloi::tensor::kFloat16;
        auto output = ::tyloi::cuda::empty(shape, normalized.options().dtype(dtype));
        const auto count = output.numel();
        if (count == 0)
            return output;
        raw::mix(projection.data_ptr(), normalized.data_ptr(), output.data_ptr(), count, hidden, int(streams),
                 raw_type(projection), raw_type(normalized), mfq_current_cuda_stream());
        return output;
    }
    auto grouped = shape;
    grouped.back() = streams;
    grouped.push_back(hidden);
    return (::tyloi::cuda::sigmoid(projection).reshape(grouped) * normalized.reshape(grouped)).mean(-2);
}
using tyloi::tensor::DenseTensor;

tyloi::tensor::DenseTensor grouped_rms_norm(const tyloi::tensor::DenseTensor& value,
                                            const tyloi::tensor::DenseTensor& weight, int64_t group, double eps) {
    mfq_selected_attention::values({&value, &weight});
    if (!(value.dim() >= 1 && group > 0 && value.size(-1) > 0 && value.size(-1) % group == 0 && weight.dim() == 1 &&
          weight.size(0) == value.size(-1)))
        throw std::runtime_error("Qwen4 grouped RMSNorm dimensions disagree");
    MfqCudaGuard guard(value.device());
    if (value.is_contiguous() &&
        (value.scalar_type() == tyloi::tensor::kFloat16 || value.scalar_type() == tyloi::tensor::kFloat32))
        return grouped_rms_norm_cuda(value, weight.to(tyloi::tensor::kFloat32).contiguous(), group, eps, 1.0);
    auto shape = value.sizes().vec();
    shape.back() /= group;
    shape.push_back(group);
    auto source = value.to(tyloi::tensor::kFloat32).reshape(shape);
    auto normalized = source * ::tyloi::cuda::rsqrt((source * source).mean(-1, true) + eps);
    return (normalized.reshape(value.sizes()) * (1.0 + weight.to(tyloi::tensor::kFloat32))).to(value.scalar_type());
}

std::vector<tyloi::tensor::DenseTensor> gated_residual_pre(const tyloi::tensor::DenseTensor& input,
                                                           const tyloi::tensor::DenseTensor& norm,
                                                           const tyloi::tensor::DenseTensor& down,
                                                           const tyloi::tensor::DenseTensor& up,
                                                           const std::optional<tyloi::tensor::DenseTensor>& inject,
                                                           int64_t hidden, int64_t streams, double eps) {
    mfq_selected_attention::values({&input, &norm, &down, &up});
    if (!(input.dim() >= 1 && hidden > 0 && streams > 0 && input.size(-1) / streams == hidden &&
          input.size(-1) % streams == 0 && down.dim() == 2 && up.dim() == 2 && down.size(1) == input.size(-1) &&
          up.size(0) == input.size(-1) && up.size(1) == down.size(0)))
        throw std::runtime_error("Qwen4 gated-residual projection dimensions disagree");
    if (inject) {
        mfq_selected_attention::values({&input, &*inject});
        if (!(inject->dim() == 2 && inject->size(0) == streams && inject->size(1) == input.size(-1)))
            throw std::runtime_error("Qwen4 injection projection dimensions disagree");
    }
    MfqCudaGuard guard(input.device());
    auto normalized = grouped_rms_norm(input, norm, hidden, eps);
    auto low =
        gated_residual_bottleneck(mfq_selected_attention::promoted_matmul(normalized, down.transpose(-1, -2)), streams);
    auto mixing = mfq_selected_attention::promoted_matmul(low, up.transpose(-1, -2));
    auto mixed = gated_residual_mix(mixing, normalized, streams);
    auto injection = inject
                         ? gated_residual_injection(
                               mfq_selected_attention::promoted_matmul(normalized, inject->transpose(-1, -2)), streams)
                         : tyloi::tensor::DenseTensor{};
    return {mixed, input, injection};
}

bool try_gated_residual_post_out(const tyloi::tensor::DenseTensor& branch, const tyloi::tensor::DenseTensor& residual,
                                 const tyloi::tensor::DenseTensor& injection, const tyloi::tensor::DenseTensor& output,
                                 int64_t streams) {
    const auto supported = [](const tyloi::tensor::DenseTensor& t) {
        return t.defined() && t.is_cuda() && t.is_contiguous() &&
               (t.scalar_type() == tyloi::tensor::kFloat16 || t.scalar_type() == tyloi::tensor::kFloat32);
    };
    if (streams < 1 || streams > INT_MAX || !supported(branch) || !supported(residual) || !supported(injection) ||
        !supported(output) || branch.device() != residual.device() || injection.device() != residual.device() ||
        output.device() != residual.device() || branch.dim() < 1 || branch.size(-1) < 1 || branch.size(-1) > INT_MAX ||
        branch.dim() != residual.dim() || branch.dim() != injection.dim() || output.sizes() != residual.sizes())
        return false;
    auto shape = branch.sizes().vec();
    shape.back() *= streams;
    if (shape != residual.sizes().vec())
        return false;
    shape.back() = streams;
    if (shape != injection.sizes().vec())
        return false;
    const int mode = (branch.scalar_type() == tyloi::tensor::kFloat32 ? 4 : 0) |
                     (residual.scalar_type() == tyloi::tensor::kFloat32 ? 2 : 0) |
                     (injection.scalar_type() == tyloi::tensor::kFloat32 ? 1 : 0);
    if (output.scalar_type() != (mode ? tyloi::tensor::kFloat32 : tyloi::tensor::kFloat16))
        return false;
    if (!output.numel())
        return true;
    const auto overlap = [](const tyloi::tensor::DenseTensor& a, const tyloi::tensor::DenseTensor& b) {
        const auto x = reinterpret_cast<std::uintptr_t>(a.data_ptr()),
                   y = reinterpret_cast<std::uintptr_t>(b.data_ptr());
        return x <= y ? y - x < a.nbytes() : x - y < b.nbytes();
    };
    if (overlap(output, branch) || overlap(output, injection) ||
        (overlap(output, residual) && output.data_ptr() != residual.data_ptr()))
        return false;
    const MfqCudaGuard guard(residual.device());
    const auto count = output.numel();
    const int hidden = int(branch.size(-1));
    const auto stream = mfq_get_current_cuda_stream(residual.get_device());
    raw::post(branch.data_ptr(), residual.data_ptr(), injection.data_ptr(), output.data_ptr(), count, hidden,
              int(streams), raw_type(branch), raw_type(residual), raw_type(injection), stream);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    for (const auto& t : {branch, residual, injection, output})
        mfq_cuda_record_stream(t, stream);
    return true;
}

tyloi::tensor::DenseTensor gated_residual_post(const tyloi::tensor::DenseTensor& branch,
                                               const tyloi::tensor::DenseTensor& residual,
                                               const tyloi::tensor::DenseTensor& injection, int64_t streams) {
    mfq_selected_attention::values({&branch, &residual, &injection});
    if (!(branch.dim() >= 1 && streams > 0 && branch.dim() == residual.dim() && branch.dim() == injection.dim()))
        throw std::runtime_error("Qwen4 residual ranks disagree");
    auto shape = branch.sizes().vec();
    shape.back() *= streams;
    if (!(residual.sizes().vec() == shape))
        throw std::runtime_error("Qwen4 residual width disagrees");
    shape.back() = streams;
    if (!(injection.sizes().vec() == shape))
        throw std::runtime_error("Qwen4 injection shape disagrees");
    MfqCudaGuard guard(branch.device());
    const auto value = [](const tyloi::tensor::DenseTensor& t) {
        return t.scalar_type() == tyloi::tensor::kFloat16 || t.scalar_type() == tyloi::tensor::kFloat32;
    };
    if (branch.is_contiguous() && residual.is_contiguous() && injection.is_contiguous() && value(branch) &&
        value(residual) && value(injection)) {
        const auto dtype = branch.scalar_type() == tyloi::tensor::kFloat32 ||
                                   residual.scalar_type() == tyloi::tensor::kFloat32 ||
                                   injection.scalar_type() == tyloi::tensor::kFloat32
                               ? tyloi::tensor::kFloat32
                               : tyloi::tensor::kFloat16;
        auto output = ::tyloi::cuda::empty(residual.sizes(), residual.options().dtype(dtype));
        if (try_gated_residual_post_out(branch, residual, injection, output, streams))
            return output;
    }
    return residual + (branch.unsqueeze(-2) * injection.unsqueeze(-1)).reshape(residual.sizes());
}

std::vector<tyloi::tensor::DenseTensor> gated_residual_post_norm(const tyloi::tensor::DenseTensor& branch,
                                                                 const tyloi::tensor::DenseTensor& residual,
                                                                 const tyloi::tensor::DenseTensor& injection,
                                                                 const tyloi::tensor::DenseTensor& norm,
                                                                 int64_t streams, double eps) {
    mfq_selected_attention::values({&branch, &residual, &injection, &norm});
    if (!(branch.dim() >= 1 && streams > 0 && branch.size(-1) > 0 && branch.dim() == residual.dim() &&
          branch.dim() == injection.dim()))
        throw std::runtime_error("Qwen4 residual/norm ranks disagree");
    auto shape = branch.sizes().vec();
    shape.back() *= streams;
    if (!(residual.sizes().vec() == shape && norm.dim() == 1 && norm.size(0) == shape.back()))
        throw std::runtime_error("Qwen4 residual/norm width disagrees");
    shape.back() = streams;
    if (!(injection.sizes().vec() == shape))
        throw std::runtime_error("Qwen4 residual/norm injection shape disagrees");
    const auto supported = [](const tyloi::tensor::DenseTensor& x) {
        return x.is_contiguous() &&
               (x.scalar_type() == tyloi::tensor::kFloat16 || x.scalar_type() == tyloi::tensor::kFloat32);
    };
    if (!supported(branch) || !supported(residual) || !supported(injection)) {
        auto updated = gated_residual_post(branch, residual, injection, streams);
        return {updated, grouped_rms_norm(updated, norm, branch.size(-1), eps)};
    }
    MfqCudaGuard guard(branch.device());
    const auto dtype = branch.scalar_type() == tyloi::tensor::kFloat32 ||
                               residual.scalar_type() == tyloi::tensor::kFloat32 ||
                               injection.scalar_type() == tyloi::tensor::kFloat32
                           ? tyloi::tensor::kFloat32
                           : tyloi::tensor::kFloat16;
    auto updated = ::tyloi::cuda::empty(residual.sizes(), residual.options().dtype(dtype));
    auto normalized = ::tyloi::cuda::empty_like(updated);
    if (updated.numel()) {
        auto weight = norm.to(tyloi::tensor::kFloat32).contiguous();
        raw::post_norm(branch.data_ptr(), residual.data_ptr(), injection.data_ptr(), weight.data_ptr<float>(),
                       updated.data_ptr(), normalized.data_ptr(), updated.numel(), int(branch.size(-1)), int(streams),
                       float(eps), raw_type(branch), raw_type(residual), raw_type(injection),
                       mfq_current_cuda_stream());
        TYLOINFER_CUDA_CHECK(cudaGetLastError());
    }
    return {updated, normalized};
}

tyloi::tensor::DenseTensor block_scores(const tyloi::tensor::DenseTensor& query,
                                        const tyloi::tensor::DenseTensor& pooled) {
    mfq_selected_attention::values({&query, &pooled});
    MfqCudaGuard guard(query.device());
    return mfq_selected_attention::dots(query, pooled).sum(-2) / std::sqrt(double(query.size(-1)));
}

tyloi::tensor::DenseTensor live_block_scores(const tyloi::tensor::DenseTensor& query,
                                             const tyloi::tensor::DenseTensor& pooled,
                                             const tyloi::tensor::DenseTensor& positions, int64_t pool) {
    mfq_selected_attention::values({&query, &pooled});
    if (!(query.dim() == 4 && query.size(0) == 1 && pooled.dim() == 3 && pooled.size(0) == 1 &&
          query.size(3) == pooled.size(2) && query.size(2) > 0 && query.size(3) > 0 && pool > 0 &&
          positions.is_cuda() && positions.is_contiguous() && positions.scalar_type() == tyloi::tensor::kInt64 &&
          positions.numel() == query.size(1)))
        throw std::runtime_error("invalid live QSA score geometry");
    const bool supported =
        (query.scalar_type() == tyloi::tensor::kFloat16 || query.scalar_type() == tyloi::tensor::kFloat32) &&
        (pooled.scalar_type() == tyloi::tensor::kFloat16 || pooled.scalar_type() == tyloi::tensor::kFloat32);
    if (!supported) {
        auto scores = block_scores(query, pooled);
        auto ends = (::tyloi::cuda::arange(pooled.size(1), positions.options()) * pool + pool - 1).reshape({1, 1, -1});
        return ::tyloi::cuda::where(ends <= positions.reshape({1, -1, 1}), scores,
                                    ::tyloi::cuda::full_like(scores, -1e30));
    }
    MfqCudaGuard guard(query.device());
    auto out = ::tyloi::cuda::empty({1, query.size(1), pooled.size(1)}, query.options().dtype(tyloi::tensor::kFloat32));
    if (!out.numel())
        return out;
    raw::live_scores(query.data_ptr(), pooled.data_ptr(), positions.data_ptr<int64_t>(), out.data_ptr<float>(),
                     int(query.size(1)), int(pooled.size(1)), int(query.size(2)), int(query.size(3)), int(pool),
                     query.stride(1), query.stride(2), query.stride(3), pooled.stride(1), pooled.stride(2),
                     raw_type(query), raw_type(pooled), mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

static constexpr auto live_topk_tile_columns = 4096;

static int64_t live_topk_tiles(int64_t columns) { return 1 + (columns - 1) / live_topk_tile_columns; }

static bool use_live_topk(int64_t count) { return count <= 1024; }

std::size_t LiveTopkWorkspace::bytes() const {
    std::size_t total = 0;
    for (const auto size : allocations)
        total = tyloi::engine::prefill_budget_add(total, size);
    return total;
}

LiveTopkWorkspace live_topk_selected_blocks_workspace(int64_t queries, int64_t pools, int64_t count) {
    if (queries <= 0 || pools <= 0 || count <= 0 || count > pools || queries > INT_MAX || pools > INT_MAX)
        throw std::invalid_argument("invalid QSA top-k workspace geometry");
    LiveTopkWorkspace workspace;
    workspace.known = use_live_topk(count);
    if (!workspace.known)
        return workspace;
    // Candidate columns decrease on successive rounds. The first two
    // allocating rounds therefore give the largest simultaneous live pair.
    auto columns = pools;
    for (std::size_t round = 0; round < workspace.allocations.size() && live_topk_tiles(columns) > 1; round += 2) {
        columns = live_topk_tiles(columns) * count;
        const auto elements = tyloi::engine::prefill_budget_mul(std::size_t(queries), std::size_t(columns));
        workspace.allocations[round] = tyloi::engine::prefill_budget_mul(elements, sizeof(float));
        workspace.allocations[round + 1] = tyloi::engine::prefill_budget_mul(elements, sizeof(std::int64_t));
    }
    return workspace;
}

static tyloi::tensor::DenseTensor live_topk_impl(const tyloi::tensor::DenseTensor& scores,
                                                 const tyloi::tensor::DenseTensor& positions, int64_t pool,
                                                 int64_t count, int64_t budget, bool emit_blocks = false,
                                                 tyloi::tensor::DenseTensor selected = {}) {
    if (!(!budget || (pool > 0 && pool <= INT_MAX && budget > 0 && budget <= INT_MAX - pool && count <= budget / pool)))
        throw std::runtime_error("invalid live QSA token selection geometry");
    if (!use_live_topk(count)) {
        auto ids = std::get<1>(::tyloi::cuda::topk(scores, count, -1, true, false));
        if (emit_blocks) {
            if (!selected.defined())
                selected = ::tyloi::cuda::empty({1, scores.size(1), (budget + 2 * pool - 2) / pool, 2},
                                                scores.options().dtype(tyloi::tensor::kInt32));
            raw::selected_blocks(ids.data_ptr<int64_t>(), positions.data_ptr<int64_t>(), selected.data_ptr<int32_t>(),
                                 int(scores.size(1)), int(pool), int(count), int(budget), mfq_current_cuda_stream());
            TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
            return selected;
        }
        return budget ? mfq_selected_attention::block_indices_to_tokens(ids, positions, pool, budget) : ids;
    }
    if (!(scores.is_cuda() && scores.is_contiguous() && scores.dim() == 3 && scores.size(0) == 1 &&
          scores.scalar_type() == tyloi::tensor::kFloat32 && positions.is_cuda() && positions.is_contiguous() &&
          positions.scalar_type() == tyloi::tensor::kInt64 && positions.numel() == scores.size(1) && pool > 0 &&
          count > 0 && count <= scores.size(2) && scores.size(1) <= INT_MAX && scores.size(2) <= INT_MAX))
        throw std::runtime_error("invalid live QSA top-k geometry");
    MfqCudaGuard guard(scores.device());
    const int rows = int(scores.size(1)), pools = int(scores.size(2));
    int columns = pools, stage = 0;
    auto keys = scores;
    tyloi::tensor::DenseTensor ids;
    if (budget && !selected.defined())
        selected = emit_blocks ? ::tyloi::cuda::empty({1, rows, (budget + 2 * pool - 2) / pool, 2},
                                                      scores.options().dtype(tyloi::tensor::kInt32))
                               : ::tyloi::cuda::empty({1, rows, budget + pool - 1},
                                                      scores.options().dtype(tyloi::tensor::kInt32));
    TYLOINFER_CUDA_CHECK(raw::prepare_live_topk());
    do {
        const int tiles = int(live_topk_tiles(columns));
        const bool write_candidates = tiles > 1 || !selected.defined();
        tyloi::tensor::DenseTensor next, next_ids;
        if (write_candidates) {
            next = ::tyloi::cuda::empty({1, rows, tiles * count}, scores.options());
            next_ids = ::tyloi::cuda::empty(next.sizes(), scores.options().dtype(tyloi::tensor::kInt64));
        }
        raw::live_topk(keys.data_ptr<float>(), ids.defined() ? ids.data_ptr<int64_t>() : nullptr,
                       write_candidates ? next.data_ptr<float>() : nullptr,
                       write_candidates ? next_ids.data_ptr<int64_t>() : nullptr, positions.data_ptr<int64_t>(), rows,
                       columns, pools, int(pool), int(count), stage,
                       selected.defined() ? selected.data_ptr<int32_t>() : nullptr, int(budget), emit_blocks,
                       mfq_current_cuda_stream());
        ++stage;
        TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
        keys = std::move(next);
        ids = std::move(next_ids);
        columns = tiles * int(count);
    } while (columns > count);
    return budget ? selected : ids;
}

tyloi::tensor::DenseTensor live_topk_blocks(const tyloi::tensor::DenseTensor& scores,
                                            const tyloi::tensor::DenseTensor& positions, int64_t pool, int64_t count) {
    return live_topk_impl(scores, positions, pool, count, 0);
}

tyloi::tensor::DenseTensor live_topk_selected_tokens(const tyloi::tensor::DenseTensor& scores,
                                                     const tyloi::tensor::DenseTensor& positions, int64_t pool,
                                                     int64_t count, int64_t budget) {
    return live_topk_impl(scores, positions, pool, count, budget);
}

tyloi::tensor::DenseTensor live_topk_selected_blocks(const tyloi::tensor::DenseTensor& scores,
                                                     const tyloi::tensor::DenseTensor& positions, int64_t pool,
                                                     int64_t count, int64_t budget,
                                                     const tyloi::tensor::DenseTensor& output) {
    if (!(scores.is_cuda() && scores.is_contiguous() && scores.dim() == 3 && scores.size(0) == 1 &&
          scores.scalar_type() == tyloi::tensor::kFloat32 && positions.is_cuda() && positions.is_contiguous() &&
          positions.scalar_type() == tyloi::tensor::kInt64 && positions.numel() == scores.size(1) &&
          count <= scores.size(2) && scores.size(1) <= INT_MAX && scores.size(2) <= INT_MAX && pool > 0 && pool <= 32 &&
          budget > 0 && budget % pool == 0 && budget <= INT_MAX - 2 * pool && count > 0 && count <= budget / pool))
        throw std::runtime_error("invalid live QSA block-mask geometry");
    tyloi::tensor::DenseTensor selected;
    if (output.defined()) {
        const auto view = tyloi::tensor::make_contiguous_view(
            nullptr, std::array<int64_t, 4>{1, scores.size(1), (budget + 2 * pool - 2) / pool, 2},
            tyloi::tensor::kInt32, scores.device());
        if (!output.is_contiguous() || output.device() != scores.device() || output.nbytes() < view.nbytes() ||
            output.byte_offset() % alignof(std::int32_t))
            throw std::invalid_argument("invalid QSA top-k selected output buffer");
        selected = output.alias(view, output.byte_offset());
    }
    return live_topk_impl(scores, positions, pool, count, budget, true, std::move(selected));
}

std::vector<tyloi::tensor::DenseTensor> ple_dilated_conv_silu(const tyloi::tensor::DenseTensor& input,
                                                              const tyloi::tensor::DenseTensor& weight,
                                                              const std::optional<tyloi::tensor::DenseTensor>& state,
                                                              int64_t dilation) {
    mfq_selected_attention::values({&input, &weight});
    if (!(input.dim() == 3))
        throw std::runtime_error("Qwen4 PLE input must have [B,T,C] shape");
    auto w = weight;
    if (w.dim() == 3) {
        if (!(w.size(0) == input.size(2) && w.size(1) == 1))
            throw std::runtime_error("Qwen4 PLE packed weight dimensions disagree");
        w = w.select(1, 0);
    }
    if (!(w.dim() == 2 && w.size(0) == input.size(2) && w.size(1) > 0 && dilation > 0 &&
          w.size(1) - 1 <= std::numeric_limits<int64_t>::max() / dilation))
        throw std::runtime_error("Qwen4 PLE kernel/dilation dimensions disagree");
    const auto length = (w.size(1) - 1) * dilation;
    const std::vector<int64_t> state_shape{input.size(0), length, input.size(2)};
    if (state) {
        mfq_selected_attention::values({&input, &*state});
        if (!(state->sizes().vec() == state_shape))
            throw std::runtime_error("Qwen4 PLE state shape disagrees");
    }
    MfqCudaGuard guard(input.device());
    auto previous = state ? state->to(input.scalar_type()) : ::tyloi::cuda::zeros(state_shape, input.options());
    auto combined = ::tyloi::cuda::cat({previous, input}, 1);
    auto output = ::tyloi::cuda::zeros(input.sizes(), input.options().dtype(tyloi::tensor::kFloat32));
    for (int64_t tap = 0; tap < w.size(1); ++tap) {
        output = output + combined.narrow(1, tap * dilation, input.size(1)).to(tyloi::tensor::kFloat32) *
                              w.select(1, tap).to(tyloi::tensor::kFloat32).unsqueeze(0).unsqueeze(0);
    }
    output = output * ::tyloi::cuda::sigmoid(output);
    auto next = combined.narrow(1, length ? combined.size(1) - length : 0, length).contiguous();
    return {output.to(input.scalar_type()), next};
}

tyloi::tensor::DenseTensor dense_gqa_attention(const tyloi::tensor::DenseTensor& q, const tyloi::tensor::DenseTensor& k,
                                               const tyloi::tensor::DenseTensor& v, int64_t offset,
                                               tyloi::cuda::HotKvView hot) {
    return mfq_selected_attention::dense(q, k, v, offset, 1.0 / std::sqrt(double(q.size(3))), hot);
}

tyloi::tensor::DenseTensor sparse_gqa_attention(const tyloi::tensor::DenseTensor& q,
                                                const tyloi::tensor::DenseTensor& k,
                                                const tyloi::tensor::DenseTensor& v,
                                                const tyloi::tensor::DenseTensor& indices, tyloi::cuda::HotKvView hot) {
    return mfq_selected_attention::sparse(q, k, v, indices, 1.0 / std::sqrt(double(q.size(3))), false, hot);
}

tyloi::tensor::DenseTensor attention_gate(const tyloi::tensor::DenseTensor& attended,
                                          const tyloi::tensor::DenseTensor& gate, bool half_output) {
    return mfq_selected_attention::gated(attended, gate, half_output);
}

tyloi::tensor::DenseTensor
sparse_gqa_attention_gate(const tyloi::tensor::DenseTensor& q, const tyloi::tensor::DenseTensor& k,
                          const tyloi::tensor::DenseTensor& v, const tyloi::tensor::DenseTensor& indices,
                          const tyloi::tensor::DenseTensor& gate, bool half_output, tyloi::cuda::HotKvView hot) {
    return mfq_selected_attention::sparse_gated(q, k, v, indices, gate, 1.0 / std::sqrt(double(q.size(3))), half_output,
                                                hot);
}

tyloi::tensor::DenseTensor qsa_selected_tokens(const tyloi::tensor::DenseTensor& blocks,
                                               const tyloi::tensor::DenseTensor& positions, int64_t pool,
                                               int64_t budget) {
    return mfq_selected_attention::block_indices_to_tokens(blocks, positions, pool, budget);
}

tyloi::tensor::DenseTensor causal_gqa_attention_gate(const tyloi::tensor::DenseTensor& q,
                                                     const tyloi::tensor::DenseTensor& k,
                                                     const tyloi::tensor::DenseTensor& v,
                                                     const tyloi::tensor::DenseTensor& positions,
                                                     const tyloi::tensor::DenseTensor& gate, int64_t columns,
                                                     bool half_output, tyloi::cuda::HotKvView hot) {
    return mfq_selected_attention::causal_gated(q, k, v, positions, gate, columns, 1.0 / std::sqrt(double(q.size(3))),
                                                half_output, true, true, hot);
}

} // namespace mfq_qwen4_exp
