#include "engine/ops/latent.h"
#include "engine/error.h"
#include "engine/ops/host_attention.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/backends/cuda/kernels/hy4_flash/attention.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/memory/policy.h"
#include "engine/backends/cuda/ops/attention/launch.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/generation/prefill/budget.h"
#include <algorithm>
#include <cmath>
namespace tyloi::ops {
namespace gpu = tyloi::cuda;
namespace kernels = tyloi::cuda::hy4_flash;
std::pair<tensor::Tensor, tensor::Tensor> prepare_latent_weights(const tensor::Tensor& key,
                                                                 const tensor::Tensor& value) {
    return {key, value};
}
void prepare_latent_projection(const tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&,
                               const tensor::Tensor&, const RopeTable&, std::int64_t, double) {}
tensor::Tensor latent_query_projection(const tensor::Tensor& query, const tensor::Tensor& weights,
                                       const tensor::Tensor& positions, const RopeTable& rope,
                                       std::optional<tensor::ScalarType> dtype) {
    const auto plain = query.size(3) - rope.rotary_dim;
    auto base = cast(transpose(slice(query, 3, 0, plain), 1, 2), weights.scalar_type());
    auto rotated =
        pool_rotary(transpose(cast(slice(query, 3, plain, query.size(3)), tensor::kFloat32), 1, 2), positions, rope);
    const auto output_type = dtype.value_or(tensor::kFloat16);
    return contiguous(
        cat(std::array{cast(matmul(base, transpose(weights, 1, 2)), output_type), cast(rotated, output_type)}, -1));
}
tensor::Tensor prepare_latent_gate(const tensor::Tensor& gate) { return latent_sigmoid(gate); }
tensor::Tensor latent_value_projection(const tensor::Tensor& attended, const tensor::Tensor& weights,
                                       const tensor::Tensor& gate, tensor::ScalarType dtype,
                                       const tensor::Tensor& prepared_gate) {
    auto result = matmul(cast(transpose(attended, 1, 2), weights.scalar_type()), transpose(weights, 1, 2));
    return cast(multiply(reshape(transpose(result, 1, 2), {attended.size(0), attended.size(1), -1}),
                         prepared_gate ? prepared_gate : latent_sigmoid(gate)),
                dtype);
}
tensor::Tensor latent_attention_batch(std::span<const LatentAttentionRow> rows, const tensor::Tensor& sinks,
                                      std::int64_t group, bool ring, bool keep_tail, std::int64_t value_width,
                                      double scale) {
    std::vector<tensor::Tensor> outputs;
    for (const auto& row : rows)
        outputs.push_back(latent_attention(row.query, row.cache, row.groups, row.positions, sinks, group, row.window,
                                           ring, keep_tail, value_width, scale, row.selections));
    return cat(outputs, 0);
}
namespace {
tensor::DenseTensor select_groups_on_host(const tensor::DenseTensor& records, const tensor::DenseTensor& query,
                                          const tensor::DenseTensor& learned, const tensor::DenseTensor& positions,
                                          PoolIndexConfig config, std::int64_t choices) {
    const auto stream = mfq_current_cuda_stream();
    const auto host = tensor::TensorOptions{}.device(tensor::kCPU).pinned_memory(true);
    const auto query_rows = query.contiguous(), weights = learned.contiguous(), offsets = positions.contiguous();
    auto q = gpu::empty(query_rows.sizes(), host.dtype(tensor::kFloat32));
    auto w = gpu::empty(weights.sizes(), host.dtype(tensor::kFloat32));
    auto p = gpu::empty(offsets.sizes(), host.dtype(tensor::kInt64));
    for (const auto& [dst, src] : {std::pair{&q, &query_rows}, std::pair{&w, &weights}, std::pair{&p, &offsets}})
        TYLOINFER_CUDA_CHECK(
            cudaMemcpyAsync(dst->data_ptr(), src->data_ptr(), dst->nbytes(), cudaMemcpyDeviceToHost, stream));
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto batch = q.size(0), tokens = q.size(1), heads = q.size(2), width = q.size(3), pools = records.size(1);
    auto selected = gpu::empty({batch, tokens, choices}, host.dtype(tensor::kInt32));
    for (int64_t i = 0; i < batch; ++i) {
        const auto* keys = records.data_ptr<std::int16_t>() + i * pools * (width + 2);
        const auto* at = p.data_ptr<std::int64_t>() + (p.dim() == 2 ? i * tokens : 0);
        for (int64_t first = 0; first < tokens; first += 16) {
            const auto row = i * tokens + first;
            cpu::weighted_indexer_topk(q.data_ptr<float>() + row * heads * width, w.data_ptr<float>() + row * heads,
                                       at + first, int(std::min<int64_t>(tokens - first, 16)), int(heads), int(width),
                                       keys, int(pools), int(config.group), config.keep_tail, int(choices),
                                       mfq_get_num_threads(), selected.data_ptr<std::int32_t>() + row * choices);
        }
    }
    return selected.to(query.device());
}

} // namespace
std::optional<std::pair<tensor::Tensor, tensor::Tensor>>
normalize_latent_projection(const tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&,
                            const tensor::Tensor&, const RopeTable&, std::int64_t, double) {
    return std::nullopt;
}
tensor::ScalarType pool_record_type() { return tensor::kInt16; }
std::int64_t pool_record_width(std::int64_t width) { return width + 2; }
tensor::Tensor pool_rotary(const tensor::Tensor& input, const tensor::Tensor& positions, const RopeTable& rope) {
    return dsv4_tail_rope_cuda(input.dense(), positions.dense(), rope.cos.dense(), rope.sin.dense(), rope.rotary_dim);
}
tensor::Tensor latent_sigmoid(const tensor::Tensor& input) { return gpu::sigmoid(input.dense()); }
PoolAppend pool_append(const tensor::Tensor& values, const tensor::Tensor& logits, const tensor::Tensor& positions,
                       tensor::Tensor& pending_values, tensor::Tensor& pending_logits, const tensor::Tensor& bias,
                       const tensor::Tensor& norm, const RopeTable& rope, std::int64_t capacity, double epsilon,
                       std::int64_t) {
    auto result = kernels::index_pool_append(values.dense(), logits.dense(), positions.dense(), pending_values.dense(),
                                             pending_logits.dense(), bias.dense(), norm.dense(), rope.cos.dense(),
                                             rope.sin.dense(), capacity, epsilon);
    return {result.keys, result.record_positions};
}
void pool_pack(tensor::Tensor& output, const PoolAppend& complete) {
    auto& records = output.dense();
    const int width = records.size(2) - 2;
    void* pointer = records.data_ptr();
    if (records.is_cpu())
        TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&pointer, records.data_ptr(), 0));
    TYLOINFER_CUDA_CHECK(static_cast<cudaError_t>(tyloinfer::qsa::indexer_affine16_pack_at(
        complete.keys.dense().data_ptr(), false, width, static_cast<std::int16_t*>(pointer),
        complete.positions.dense().data_ptr(), true, int(complete.positions.numel()), width,
        int(records.size(0) * records.size(1)), mfq_current_cuda_stream())));
}
tensor::Tensor pool_select(const tensor::Tensor& records_tensor, const tensor::Tensor& query_tensor,
                           const tensor::Tensor& learned_tensor, const tensor::Tensor& positions_tensor,
                           PoolIndexConfig config, std::int64_t start) {
    const auto& records = records_tensor.dense();
    const auto& query = query_tensor.dense();
    const auto& learned = learned_tensor.dense();
    const auto& cache_positions = positions_tensor.dense();
    const auto batch = query.size(0), tokens = query.size(1), heads = config.heads, width = config.width,
               group = config.group;
    const auto capacity = records.size(1);
    const auto options = query.options();
    const auto stream = mfq_current_cuda_stream();
    const auto choices = std::min(capacity, config.budget / group - int(config.keep_tail));
    auto score_records = records;
    auto score_workspace = ::tyloi::memory::managed_kv_bytes / 2;
    if (records.is_cpu()) {
        auto context = gpu::default_context(query.device().index);
        const auto active = std::min(capacity, (start + tokens) / group);
        const auto bytes = std::size_t(active * (width + 2)) * sizeof(std::int16_t);
        const auto minimum_scores = std::size_t(active) * sizeof(float) +
                                    tyloinfer::qsa::indexer_affine16_score_scratch(1, int(heads), int(width));
        const auto available = context->available_memory();
        tensor::DenseTensor staged;
        if (tokens > 8 && active >= choices &&
            context->workspace_allocations_fit({bytes * std::size_t(batch), minimum_scores * std::size_t(batch)},
                                               available, stream)) {
            try {
                staged = gpu::empty({batch, active, width + 2}, options.dtype(tensor::kInt16));
            } catch (const engine::ResourceExhausted&) {
                (void)cudaGetLastError();
            }
        }
        if (!staged.defined())
            return select_groups_on_host(records, query, learned, cache_positions, config, choices);
        const auto pitch = std::size_t(capacity * (width + 2)) * sizeof(std::int16_t);
        TYLOINFER_CUDA_CHECK(cudaMemcpy2DAsync(staged.data_ptr(), bytes, records.data_ptr(), pitch, bytes, batch,
                                               cudaMemcpyHostToDevice, stream));
        score_records = std::move(staged);
        score_workspace = std::min(
            score_workspace, engine::prefill_budget_add(context->available_memory(), context->workspace_available()));
    }
    const auto score_capacity = score_records.size(1);
    const auto expanded_positions = cache_positions.reshape({1, tokens}).expand({batch, tokens});
    // Keep the score tensor bounded as the prompt or cached history grows.
    const auto row_bytes = std::size_t(score_capacity) * sizeof(float) +
                           tyloinfer::qsa::indexer_affine16_score_scratch(1, int(heads), int(width));
    const auto tile = std::clamp<std::int64_t>(score_workspace / row_bytes / batch, 1, tokens);
    const auto bytes = tyloinfer::qsa::indexer_affine16_score_scratch(int(batch * tile), int(heads), int(width));
    auto scratch = gpu::empty({int64_t(bytes)}, options.dtype(tensor::kUInt8));
    auto score_buffer = gpu::empty({1, batch * tile, score_capacity}, options);
    tensor::DenseTensor groups;
    if (tile < tokens)
        groups = gpu::empty({batch, tokens, choices}, options.dtype(tensor::kInt32));
    for (std::int64_t first = 0; first < tokens; first += tile) {
        const auto count = std::min(tokens - first, tile);
        const auto at = expanded_positions.narrow(1, first, count).contiguous();
        const auto queries = query.narrow(1, first, count).contiguous();
        const auto scores = learned.narrow(1, first, count).contiguous();
        auto output = score_buffer.narrow(1, 0, batch * count);
        TYLOINFER_CUDA_CHECK(static_cast<cudaError_t>(tyloinfer::qsa::index_pool_affine16_scores(
            queries.data_ptr<float>(), score_records.data_ptr<int16_t>(), scores.data_ptr<float>(),
            at.data_ptr<int64_t>(), output.data_ptr<float>(), int(count), int(heads), int(width), int(score_capacity),
            int(group), config.keep_tail, stream, scratch.data_ptr(), bytes, int(batch))));
        auto selected = mfq_qwen4_exp::live_topk_blocks(output, at.reshape({batch * count}), group, choices)
                            .to(tensor::kInt32)
                            .reshape({batch, count, choices});
        if (!groups.defined())
            return selected;
        groups.narrow(1, first, count).copy_(selected);
    }
    return groups;
}
tensor::Tensor latent_indices(const tensor::Tensor& query, const tensor::Tensor& groups,
                              const tensor::Tensor& positions, std::int64_t group, std::int64_t window,
                              std::int64_t ring, bool tail) {
    return kernels::latent_indices(query.dense(), groups ? groups.dense() : tensor::DenseTensor{}, positions.dense(),
                                   group, window, ring, tail);
}
tensor::Tensor latent_attention(const tensor::Tensor& query, const tensor::Tensor& cache, const tensor::Tensor& groups,
                                const tensor::Tensor& positions, const tensor::Tensor& sinks, std::int64_t group,
                                std::int64_t window, bool ring, bool tail, std::int64_t width, double scale,
                                tensor::Tensor* selections) {
    tensor::DenseTensor ids;
    auto result = kernels::latent_attention(
        query.dense(), cache.dense(), groups ? groups.dense() : tensor::DenseTensor{}, positions.dense(), sinks.dense(),
        group, window, ring, tail, width, scale, selections ? &ids : nullptr);
    if (selections)
        *selections = ids;
    return result;
}
tensor::Tensor selected_latent_attention(const tensor::Tensor& query, const tensor::Tensor& cache,
                                         const tensor::Tensor& selected, const tensor::Tensor& sinks,
                                         std::int64_t width, double scale) {
    return kernels::selected_attention(query.dense(), cache.dense(), selected.dense(), sinks.dense(), width, scale);
}
tensor::Tensor latent_history_indices(const tensor::Tensor& selection, std::int64_t position, std::int64_t recent) {
    const auto ids = selection.dense().reshape({-1}).to(tensor::kInt64);
    const auto first = std::max<std::int64_t>(0, position - recent);
    const auto valid = (ids >= 0.0) & (ids < double(first));
    return gpu::cat({gpu::where(valid, ids, -1).to(tensor::kInt32),
                     gpu::arange(first, position, ids.options()).to(tensor::kInt32)},
                    0)
        .unsqueeze(0);
}
std::pair<tensor::Tensor, tensor::Tensor> latent_history(const tensor::Tensor& cache, const tensor::Tensor& selection,
                                                         std::int64_t position, std::int64_t recent) {
    if (!cache || cache.size(1) < position)
        throw std::invalid_argument("latent attention history is unavailable");
    const auto first = std::max<std::int64_t>(0, position - recent);
    const auto slots = selection.dense().reshape({-1}).to(tensor::kInt64);
    const auto valid = (slots >= 0.0) & (slots < double(first));
    auto values = cache.dense().index_select(1, gpu::where(valid, slots, 0.0));
    const auto count = slots.size(0);
    auto indices = gpu::where(valid, gpu::arange(count, slots.options()), -1).to(tensor::kInt32).unsqueeze(0);
    if (const auto length = position - first; length > 0) {
        values = gpu::cat({values, cache.dense().narrow(1, first, length)}, 1);
        indices = gpu::cat({indices, gpu::arange(count, count + length, indices.options()).unsqueeze(0)}, 1);
    }
    return {std::move(values), std::move(indices)};
}
tensor::Tensor draft_latent_selection(const tensor::Tensor& tensor, std::int64_t tokens, std::int64_t history) {
    const auto& ids = tensor.dense();
    const auto local = gpu::arange(tokens, ids.options());
    auto suffix = gpu::where(local.unsqueeze(1) >= local.unsqueeze(0), local + history, -1)
                      .unsqueeze(0)
                      .expand({1, tokens, tokens});
    return gpu::cat({ids.unsqueeze(1).expand({1, tokens, ids.size(1)}), suffix}, 2).contiguous();
}
tensor::Tensor engram_lookup(const tensor::Tensor& values, const tensor::Tensor& weight) {
    const auto& x = values.dense();
    return x * gpu::rsqrt(gpu::sum(x * x, -1, true) / x.size(-1) + 1e-6) * weight.dense();
}
tensor::Tensor engram_residual(const tensor::Tensor& streams, const tensor::Tensor& projected,
                               const tensor::Tensor& valid, const tensor::Tensor& norm, const tensor::Tensor& gate,
                               const tensor::Tensor& scale, const tensor::Tensor& unit_tensor) {
    const auto& x = streams.dense();
    const auto& p = projected.dense();
    const auto channels = x.size(2), width = x.size(3);
    const auto& unit = unit_tensor.dense();
    const auto keys = p.narrow(2, 0, channels).contiguous();
    const auto signal = rms_norm_cuda(p.narrow(2, channels, 1).contiguous(), norm.dense(), 1e-6);
    const auto dot = gpu::sum(rms_norm_cuda(x, unit, 1e-6) * rms_norm_cuda(keys, unit, 1e-6) * gate.dense(), -1, true) /
                     std::sqrt(double(width));
    const auto magnitude = gpu::sqrt(gpu::clamp_min(dot.abs(), 1e-6));
    const auto sign = (dot >= 0.0).to(tensor::kFloat32) * 2.0 - 1.0;
    const auto factors = gpu::sigmoid(magnitude * sign) + scale.dense();
    return x + (signal * factors * valid.dense()).to(x.scalar_type());
}
} // namespace tyloi::ops
