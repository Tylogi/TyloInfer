#include "engine/backends/cuda/ops/ffn/tq/routed.h"
#include "engine/backends/cuda/executor/residency/tq/routed.h"
#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "backend.h"

#include "engine/backends/cuda/ops/projection/tq/layout.h"
#include "engine/backends/cuda/native/blas.h"
#include "engine/backends/cuda/kernels/moe/routed_snapshot.h"
#include "engine/backends/cuda/ops/activation.h"
#include "engine/generation/prefill/budget.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <unordered_map>

namespace tq_ops {

namespace {

template <class Weight, class GateUp, class Down, class WideDown, class WideGateUp>
void emit_indexed_jobs(std::span<const Weight> gate, std::span<const Weight> up, std::span<const Weight> down,
                       const std::vector<std::vector<std::int64_t>>& slots, std::size_t begin, std::int64_t routes,
                       std::int64_t input, std::int64_t hidden, std::int64_t output, bool wide, std::size_t max_rows,
                       std::span<const std::int64_t> hidden_offsets, GateUp gate_up, Down down_tile, WideDown wide_tile,
                       WideGateUp wide_gate_up) {
    const bool prepare_gate_up = !gate.empty();
    const bool prepare_down = !down.empty();
    const auto short_rows = std::min<std::size_t>(4, max_rows);
    const auto wide_rows = std::min<std::size_t>(8, max_rows);
    const bool wide_down = wide && wide_rows > short_rows;
    const auto count = std::max(gate.size(), down.size());
    if (!short_rows || !routes || up.size() != gate.size() ||
        (prepare_gate_up && prepare_down && gate.size() != down.size()) || begin > slots.size() ||
        count > slots.size() - begin || (!hidden_offsets.empty() && count > hidden_offsets.size()))
        throw std::invalid_argument("invalid TQ indexed job geometry");
    const auto view = [](const Weight& weight) {
        if constexpr (std::is_same_v<Weight, TrellisProjectionView>)
            return weight;
        else
            return tyloi::cuda::tq::view(weight);
    };
    for (std::size_t i = 0; i < count; ++i) {
        const auto& rows = slots[begin + i];
        if (rows.empty())
            continue;
        const auto gate_view = prepare_gate_up ? view(gate[i]) : TrellisProjectionView{};
        const auto up_view = prepare_gate_up ? view(up[i]) : TrellisProjectionView{};
        const auto down_view = prepare_down ? view(down[i]) : TrellisProjectionView{};
        const auto complete = wide && wide_rows == 8 ? rows.size() / 8 * 8 : 0;
        for (std::size_t start = 0; prepare_gate_up && start < complete; start += 8) {
            TrellisIndexedWidePairJob job{};
            job.weight = gate_view;
            job.second = up_view;
            job.count = 8;
            for (int t = 0; t < 8; ++t) {
                const auto slot = rows[start + t];
                job.input_offsets[t] = (slot / routes) * input;
                job.output_offsets[t] = (hidden_offsets.empty() ? slot : hidden_offsets[i] + start + t) * hidden;
            }
            wide_gate_up(job);
        }
        // Keep incomplete MMA groups in the short SIMT kernel.
        auto chunks = (rows.size() - complete + short_rows - 1) / short_rows;
        for (std::size_t start = complete; (prepare_gate_up || !wide_down) && start < rows.size(); --chunks) {
            const auto tile = (rows.size() - start + chunks - 1) / chunks;
            TrellisIndexedProjectionJob gu{}, dn{};
            if (prepare_gate_up) {
                gu.weight = gate_view;
                gu.second = up_view;
            }
            if (prepare_down && !wide_down)
                dn.weight = down_view;
            gu.count = dn.count = int(tile);
            for (int t = 0; t < gu.count; ++t) {
                const auto slot = rows[start + t];
                gu.input_offsets[t] = (slot / routes) * input;
                gu.output_offsets[t] = (hidden_offsets.empty() ? slot : hidden_offsets[i] + start + t) * hidden;
                dn.input_offsets[t] = gu.output_offsets[t];
                dn.output_offsets[t] = slot * output;
            }
            if (prepare_gate_up)
                gate_up(tile - 1, gu);
            if (prepare_down && !wide_down)
                down_tile(tile - 1, dn);
            start += tile;
        }
        if (prepare_down && wide_down) {
            auto down_chunks = (rows.size() + wide_rows - 1) / wide_rows;
            for (std::size_t start = 0; start < rows.size(); --down_chunks) {
                const auto tile = (rows.size() - start + down_chunks - 1) / down_chunks;
                TrellisIndexedWideProjectionJob job{};
                job.weight = down_view;
                job.count = int(tile);
                for (int t = 0; t < job.count; ++t) {
                    const auto slot = rows[start + t];
                    job.input_offsets[t] = (hidden_offsets.empty() ? slot : hidden_offsets[i] + start + t) * hidden;
                    job.output_offsets[t] = slot * output;
                }
                if (tile > 4)
                    wide_tile(tile - 5, job);
                else {
                    TrellisIndexedProjectionJob short_job{};
                    short_job.weight = job.weight;
                    short_job.count = job.count;
                    std::copy_n(job.input_offsets, job.count, short_job.input_offsets);
                    std::copy_n(job.output_offsets, job.count, short_job.output_offsets);
                    down_tile(tile - 1, short_job);
                }
                start += tile;
            }
        }
    }
}

template <class Job> void append_job(IndexedJobBuffer& buffer, const Job& job) {
    if (buffer.count >= buffer.bytes.size() / sizeof(Job))
        throw std::overflow_error("TQ graph job count exceeds prepared plan");
    std::memcpy(buffer.bytes.data() + std::size_t(buffer.count) * sizeof(Job), &job, sizeof(Job));
    ++buffer.count;
}

template <class Job> void clear_unused_jobs(IndexedJobBuffer& buffer) {
    const auto unused = buffer.bytes.subspan(std::size_t(buffer.count) * sizeof(Job));
    if (!unused.empty())
        std::memset(unused.data(), 0, unused.size());
}

} // namespace

IndexedJobs make_indexed_jobs(std::span<const ::tyloi::encoding::TqTensor> gate,
                              std::span<const ::tyloi::encoding::TqTensor> up,
                              std::span<const ::tyloi::encoding::TqTensor> down,
                              const std::vector<std::vector<std::int64_t>>& slots, std::size_t begin,
                              std::int64_t routes, std::int64_t input, std::int64_t hidden, std::int64_t output,
                              bool wide, std::size_t max_rows, std::span<const std::int64_t> hidden_offsets) {
    IndexedJobs jobs;
    emit_indexed_jobs(
        gate, up, down, slots, begin, routes, input, hidden, output, wide, max_rows, hidden_offsets,
        [&](auto tile, const auto& job) { jobs.gate_up[tile].push_back(job); },
        [&](auto tile, const auto& job) { jobs.down[tile].push_back(job); },
        [&](auto tile, const auto& job) { jobs.wide[tile].push_back(job); },
        [&](const auto& job) { jobs.wide_gate_up.push_back(job); });
    return jobs;
}

void write_indexed_jobs(IndexedJobBuffers& buffers, std::span<const TrellisProjectionView> gate,
                        std::span<const TrellisProjectionView> up, std::span<const TrellisProjectionView> down,
                        const std::vector<std::vector<std::int64_t>>& slots, std::size_t begin, std::int64_t routes,
                        std::int64_t input, std::int64_t hidden, std::int64_t output, bool wide, std::size_t max_rows,
                        std::span<const std::int64_t> hidden_offsets) {
    for (auto* planes : {&buffers.gate_up, &buffers.down, &buffers.wide})
        for (auto& plane : *planes)
            plane.count = 0;
    buffers.wide_gate_up.count = 0;
    emit_indexed_jobs(
        gate, up, down, slots, begin, routes, input, hidden, output, wide, max_rows, hidden_offsets,
        [&](auto tile, const auto& job) { append_job(buffers.gate_up[tile], job); },
        [&](auto tile, const auto& job) { append_job(buffers.down[tile], job); },
        [&](auto tile, const auto& job) { append_job(buffers.wide[tile], job); },
        [&](const auto& job) { append_job(buffers.wide_gate_up, job); });
    for (std::size_t tile = 0; tile < buffers.gate_up.size(); ++tile) {
        clear_unused_jobs<TrellisIndexedProjectionJob>(buffers.gate_up[tile]);
        clear_unused_jobs<TrellisIndexedProjectionJob>(buffers.down[tile]);
        clear_unused_jobs<TrellisIndexedWideProjectionJob>(buffers.wide[tile]);
    }
    clear_unused_jobs<TrellisIndexedWidePairJob>(buffers.wide_gate_up);
}

void routed_projection(const std::vector<::tyloi::encoding::TqTensor>& weights, tyloi::tensor::DenseTensor source,
                       tyloi::tensor::DenseTensor output) {
    source.require_dense();
    output.require_dense();
    if (source.dim() != 2 && source.dim() != 3)
        throw std::invalid_argument("invalid prepared TQ routed activation geometry");
    if (output.dim() != 3)
        throw std::invalid_argument("invalid prepared TQ routed output geometry");
    const auto tokens = source.size(0), routes = output.size(1);
    if (tokens < 1 || routes < 1 || output.size(0) != tokens ||
        weights.size() != static_cast<std::size_t>(tokens * routes))
        throw std::invalid_argument("invalid prepared TQ routed projection");
    if (source.dim() == 3 && source.size(1) != routes)
        throw std::invalid_argument("TQ routed source and output route counts differ");
    source = source.contiguous();
    const auto out = weights.front().size(0);
    if (output.size(2) != out || !output.is_cuda() || output.device() != source.device())
        throw std::invalid_argument("invalid prepared TQ routed output tensor");
    std::vector<TrellisProjectionView> views;
    views.reserve(weights.size());
    for (const auto& weight : weights)
        views.push_back(tyloi::cuda::tq::view(weight));
    const auto bytes = static_cast<std::int64_t>(views.size() * sizeof(views[0]));
    const auto metadata =
        ::tyloi::cuda::from_blob(views.data(), {bytes}, tyloi::tensor::TensorOptions().dtype(tyloi::tensor::kUInt8))
            .clone()
            .to(source.device(), false, false)
            .contiguous();
    const auto* data = reinterpret_cast<const TrellisProjectionView*>(metadata.data_ptr());
    const auto element = source.element_size();
    for (std::int64_t token = 0; token < tokens; ++token) {
        const auto input_offset = token * (source.dim() == 3 ? routes : 1) * weights.front().size(1) * element;
        const auto output_offset = token * routes * out * element;
        tq_detail::status(mfq_tq_gemv_batch(
            data + token * routes, static_cast<const std::uint8_t*>(source.data_ptr()) + input_offset,
            static_cast<std::uint8_t*>(output.data_ptr()) + output_offset, static_cast<int>(routes),
            static_cast<int>(out), source.dim() == 3 ? static_cast<int>(weights.front().size(1)) : 0,
            static_cast<int>(out), tq_detail::dtype(source.scalar_type()), 0, 0, mfq_current_cuda_stream()));
    }
}

std::optional<std::size_t> routed_projection_scratch(std::int64_t request_rows, std::size_t expert_rows) {
    if (request_rows < 1 || request_rows > 32)
        return std::nullopt;
    return tyloi::engine::prefill_budget_mul(expert_rows / 4 + (expert_rows % 4 != 0),
                                             sizeof(TrellisIndexedProjectionJob));
}

bool routed_projection(const ::tyloi::TqBank& bank, std::span<const tyloi::tensor::DenseTensor> images,
                       std::span<const std::int64_t> experts, const ::tyloi::weights::ExpertRows& rows,
                       std::size_t first, const tyloi::tensor::DenseTensor& input, tyloi::tensor::DenseTensor output) {
    using namespace tyloi;
    if (!routed_projection_scratch(rows.tokens, 0))
        return false;
    if (images.size() != experts.size() || first > rows.groups.size() || images.size() > rows.groups.size() - first ||
        !rows.host_ids.defined() || !rows.host_ids.device().is_cpu() ||
        rows.host_ids.numel() != rows.tokens * rows.routes ||
        (rows.host_ids.scalar_type() != tyloi::tensor::kInt32 &&
         rows.host_ids.scalar_type() != tyloi::tensor::kInt64) ||
        (input.dim() != 2 && input.dim() != 3) || input.size(0) != rows.tokens ||
        (input.dim() == 3 && input.size(1) != rows.routes) || input.size(-1) != bank.input || !input.is_contiguous() ||
        !output.is_contiguous() || input.device() != output.device() ||
        output.numel() != rows.tokens * rows.routes * bank.out || output.scalar_type() != input.scalar_type())
        throw std::invalid_argument("invalid prepared TQ indexed projection");
    std::unordered_map<std::int64_t, std::size_t> selected;
    std::vector<std::vector<std::int64_t>> slots(experts.size());
    for (std::size_t i = 0; i < experts.size(); ++i) {
        if (rows.groups[first + i].expert != experts[i] || !selected.emplace(experts[i], i).second)
            throw std::invalid_argument("TQ indexed images do not match the shared row plan");
    }
    // Reuse the grouping pass's CPU IDs. No operator-owned readback, image
    // preparation, or precision grouping is needed to build byte offsets.
    for (std::int64_t slot = 0; slot < rows.host_ids.numel(); ++slot) {
        const auto expert = rows.host_ids.scalar_type() == tyloi::tensor::kInt32
                                ? std::int64_t(rows.host_ids.data_ptr<std::int32_t>()[slot])
                                : rows.host_ids.data_ptr<std::int64_t>()[slot];
        if (const auto found = selected.find(expert); found != selected.end())
            slots[found->second].push_back(slot);
    }
    IndexedTiles tiles;
    for (std::size_t i = 0; i < images.size(); ++i) {
        const auto weight = bank.cache->view_image(bank.source_id, experts[i], images[i]);
        const auto view = cuda::tq::view(weight);
        const auto& selected_slots = slots[i];
        auto chunks = (selected_slots.size() + 3) / 4;
        for (std::size_t begin = 0; begin < selected_slots.size(); --chunks) {
            const auto count = (selected_slots.size() - begin + chunks - 1) / chunks;
            TrellisIndexedProjectionJob job{};
            job.weight = view;
            job.count = static_cast<int>(count);
            for (int row = 0; row < job.count; ++row) {
                const auto slot = selected_slots[begin + row];
                job.input_offsets[row] = (input.dim() == 3 ? slot : slot / rows.routes) * bank.input;
                job.output_offsets[row] = slot * bank.out;
            }
            tiles[count - 1].push_back(job);
            begin += count;
        }
    }
    std::vector<TrellisIndexedProjectionJob> jobs;
    for (const auto& tile : tiles)
        jobs.insert(jobs.end(), tile.begin(), tile.end());
    if (jobs.empty())
        return true;
    if (jobs.size() > INT_MAX)
        throw std::overflow_error("too many TQ routed projection jobs");
    const auto metadata = cuda::from_blob(jobs.data(), {static_cast<std::int64_t>(jobs.size() * sizeof(jobs[0]))},
                                          tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kUInt8))
                              .clone()
                              .to(input.device(), false, false)
                              .contiguous();
    const auto* plan = reinterpret_cast<const TrellisIndexedProjectionJob*>(metadata.data_ptr());
    std::size_t offset = 0;
    for (int tile = 0; tile < 4; ++tile) {
        if (tiles[tile].empty())
            continue;
        tq_detail::status(mfq_tq_indexed(plan + offset, input.data_ptr(), output.data_ptr(),
                                         static_cast<int>(tiles[tile].size()), static_cast<int>(bank.out),
                                         tq_detail::dtype(input.scalar_type()), tile + 1, mfq_current_cuda_stream()));
        offset += tiles[tile].size();
    }
    return true;
}

tyloi::tensor::DenseTensor project_indexed_images(const ::tyloi::TqBank& bank,
                                                  const tyloi::tensor::DenseTensor& addresses,
                                                  const ::tyloi::weights::ExpertRows& rows,
                                                  const tyloi::tensor::DenseTensor& input) {
    using namespace tyloi;
    if (!addresses.defined() || addresses.numel() != bank.experts ||
        addresses.element_size() != sizeof(std::uint64_t) || addresses.device() != input.device() ||
        !addresses.is_contiguous() || rows.experts != bank.experts || rows.tokens <= 0 || rows.routes <= 0 ||
        rows.tokens > INT_MAX / rows.routes || !rows.device_ids.defined() ||
        rows.device_ids.scalar_type() != tyloi::tensor::kInt64 ||
        rows.device_ids.numel() != rows.tokens * rows.routes || rows.device_ids.device() != input.device() ||
        (input.dim() != 2 && input.dim() != 3) || input.size(0) != rows.tokens || input.size(-1) != bank.input ||
        (input.dim() == 3 && input.size(1) != rows.routes) || !input.is_contiguous())
        throw std::invalid_argument("invalid TQ indexed image projection");
    const cuda::DeviceGuard guard(input.get_device());
    const auto slots = rows.tokens * rows.routes;
    const auto jobs = cuda::empty({slots * static_cast<std::int64_t>(sizeof(TrellisIndexedProjectionJob))},
                                  input.options().dtype(tyloi::tensor::kUInt8));
    auto output = cuda::zeros({rows.tokens, rows.routes, bank.out}, input.options());
    const auto* groups = rows.device_groups.defined() ? rows.device_groups.data_ptr<cuda::RouteGroup>() : nullptr;
    const auto stream = mfq_current_cuda_stream();
    auto* plan = jobs.data_ptr<TrellisIndexedProjectionJob>();
    tq_detail::status(mfq_tq_prepare_image_indexed(
        addresses.data_ptr<std::uint64_t>(), rows.device_ids.data_ptr<std::int64_t>(), groups, plan, int(slots),
        int(rows.routes), int(bank.experts), int(bank.input), int(bank.out), input.dim() == 3, stream));
    tq_detail::status(mfq_tq_indexed(plan, input.data_ptr(), output.data_ptr(), int(slots), int(bank.out),
                                     tq_detail::dtype(input.scalar_type()), groups ? 4 : 1, stream));
    return output;
}

LongExpertActivation long_gate_up(const ::tyloi::encoding::TqTensor& gate, const ::tyloi::encoding::TqTensor& up,
                                  const std::vector<std::int64_t>& slots, std::int64_t routes,
                                  const tyloi::tensor::DenseTensor& source, tyloi::cuda::BlasResources* blas,
                                  float limit) {
    source.require_dense();
    std::vector<std::int64_t> token_ids;
    token_ids.reserve(slots.size());
    for (const auto slot : slots)
        token_ids.push_back(slot / routes);
    const auto token_index = ::tyloi::cuda::from_blob(token_ids.data(), {static_cast<std::int64_t>(token_ids.size())},
                                                      tyloi::tensor::TensorOptions().dtype(tyloi::tensor::kInt64))
                                 .clone()
                                 .to(source.device(), false, false);
    const auto slot_index =
        ::tyloi::cuda::from_blob(const_cast<std::int64_t*>(slots.data()), {static_cast<std::int64_t>(slots.size())},
                                 tyloi::tensor::TensorOptions().dtype(tyloi::tensor::kInt64))
            .clone()
            .to(source.device(), false, false);
    const auto gathered = source.index_select(0, token_index);
    tyloi::tensor::DenseTensor activated;
    if (limit > 0) {
        const auto gv = tyloi::cuda::tq::project(gate, blas, gathered);
        const auto uv = tyloi::cuda::tq::project(up, blas, gathered);
        if (tq_detail::dtype(source.scalar_type()) == 0)
            activated = clipped_silu_mul_cuda(gv, uv, limit);
        else
            activated = (::tyloi::cuda::silu(::tyloi::cuda::clamp_max(gv.to(tyloi::tensor::kFloat32), limit)) *
                         ::tyloi::cuda::clamp(uv.to(tyloi::tensor::kFloat32), -limit, limit))
                            .to(source.scalar_type())
                            .contiguous();
    } else {
        activated = TqProjectionGroup({gate, up}).swiglu(blas, gathered);
    }
    return {std::move(activated), slot_index};
}

void long_down(const ::tyloi::encoding::TqTensor& down, const LongExpertActivation& activation,
               tyloi::tensor::DenseTensor output, tyloi::cuda::BlasResources* blas) {
    output.require_dense();
    output.index_copy_(0, activation.slots, tyloi::cuda::tq::project(down, blas, activation.hidden));
}

void run_long_expert(const ::tyloi::encoding::TqTensor& gate, const ::tyloi::encoding::TqTensor& up,
                     const ::tyloi::encoding::TqTensor& down, const std::vector<std::int64_t>& slots,
                     std::int64_t routes, const tyloi::tensor::DenseTensor& source, tyloi::tensor::DenseTensor output,
                     tyloi::cuda::BlasResources* blas, float limit) {
    long_down(down, long_gate_up(gate, up, slots, routes, source, blas, limit), output, blas);
}

void run_indexed(std::span<const ::tyloi::encoding::TqTensor> gate, std::span<const ::tyloi::encoding::TqTensor> up,
                 std::span<const ::tyloi::encoding::TqTensor> down, const std::vector<std::vector<std::int64_t>>& slots,
                 std::size_t begin, std::int64_t routes, const tyloi::tensor::DenseTensor& source,
                 tyloi::tensor::DenseTensor activated, tyloi::tensor::DenseTensor pairs, float limit, bool wide,
                 std::span<const std::int64_t> hidden_offsets, ::tyloi::ops::ExpertIndexedDown indexed_down,
                 ::tyloi::ops::ExpertIndexedShort indexed_short, TqGemmResources* staging) {
    source.require_dense();
    activated.require_dense();
    pairs.require_dense();
    const auto input = source.size(-1);
    const auto hidden = activated.size(-1);
    const auto output = pairs.size(-1);
    const auto type = tq_detail::dtype(source.scalar_type());
    const auto jobs =
        make_indexed_jobs(gate, up, down, slots, begin, routes, input, hidden, output, wide, 8, hidden_offsets);
    std::vector<TrellisIndexedProjectionJob> gate_up_jobs, down_jobs;
    std::vector<TrellisIndexedWideProjectionJob> wide_jobs;
    for (int tile = 0; tile < 4; ++tile) {
        gate_up_jobs.insert(gate_up_jobs.end(), jobs.gate_up[tile].begin(), jobs.gate_up[tile].end());
        down_jobs.insert(down_jobs.end(), jobs.down[tile].begin(), jobs.down[tile].end());
        wide_jobs.insert(wide_jobs.end(), jobs.wide[tile].begin(), jobs.wide[tile].end());
    }
    // Optional execution-owned staging joins these immutable descriptor planes
    // in one pinned upload. The lease fences both host and device storage until
    // all consumers finish; expert residency, arithmetic and wave budgets stay
    // owned by the ordinary prefill scheduler.
    const auto plan_bytes = [](const auto& values) {
        if (values.size() > INT_MAX)
            throw std::overflow_error("too many TQ indexed jobs");
        return (values.size() * sizeof(values[0]) + 15) & ~std::size_t{15};
    };
    const auto capacity =
        plan_bytes(gate_up_jobs) + plan_bytes(down_jobs) + plan_bytes(wide_jobs) + plan_bytes(jobs.wide_gate_up);
    TqPrefillPlanLease staged;
    if (staging && capacity) {
        staged.plan = staging->prefill_plan(static_cast<std::int64_t>(capacity));
        staged.stream = mfq_current_cuda_stream();
    }
    std::size_t plan_offset = 0;
    const auto upload_plan = [&](const auto& values) {
        if (values.empty())
            return tyloi::tensor::DenseTensor{};
        const auto bytes = static_cast<std::int64_t>(values.size() * sizeof(values[0]));
        if (staged.plan) {
            std::memcpy(staged.plan->host.data_ptr<std::uint8_t>() + plan_offset, values.data(), bytes);
            auto result = staged.plan->device.narrow(0, static_cast<std::int64_t>(plan_offset), bytes);
            plan_offset += plan_bytes(values);
            return result;
        }
        return ::tyloi::cuda::from_blob(const_cast<void*>(static_cast<const void*>(values.data())), {bytes},
                                        tyloi::tensor::TensorOptions().dtype(tyloi::tensor::kUInt8))
            .clone()
            .to(source.device(), false, false)
            .contiguous();
    };
    if (gate_up_jobs.size() > INT_MAX)
        throw std::overflow_error("too many TQ indexed jobs");
    const auto gate_plan = upload_plan(gate_up_jobs);
    const auto down_plan = upload_plan(down_jobs);
    const auto wide_plan = upload_plan(wide_jobs);
    const auto wide_gate_up_plan = upload_plan(jobs.wide_gate_up);
    if (staged.plan)
        TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(staged.plan->device.data_ptr(), staged.plan->host.data_ptr(), capacity,
                                             cudaMemcpyHostToDevice, staged.stream));
    const auto* gate_ptr =
        gate_plan.defined() ? reinterpret_cast<const TrellisIndexedProjectionJob*>(gate_plan.data_ptr()) : nullptr;
    const auto* down_ptr =
        down_plan.defined() ? reinterpret_cast<const TrellisIndexedProjectionJob*>(down_plan.data_ptr()) : nullptr;
    const auto* wide_ptr =
        wide_plan.defined() ? reinterpret_cast<const TrellisIndexedWideProjectionJob*>(wide_plan.data_ptr()) : nullptr;
    std::size_t first = 0;
    for (int tile = 0; tile < 4; ++tile) {
        const auto count = static_cast<int>(jobs.gate_up[tile].size());
        if (!count)
            continue;
        const bool used = indexed_short &&
                          indexed_short(gate_up_jobs.data() + first, gate_ptr + first,
                                        sizeof(TrellisIndexedProjectionJob), source, activated, count, hidden, tile + 1,
                                        true, limit, reinterpret_cast<std::uintptr_t>(mfq_current_cuda_stream()));
        if (!used)
            tq_detail::status(mfq_tq_indexed_swiglu(gate_ptr + first, source.data_ptr(), activated.data_ptr(), count,
                                                    static_cast<int>(hidden), type, tile + 1, limit,
                                                    mfq_current_cuda_stream()));
        first += jobs.gate_up[tile].size();
    }
    if (!jobs.wide_gate_up.empty())
        tq_detail::status(mfq_tq_indexed_wide_swiglu(
            reinterpret_cast<const TrellisIndexedWidePairJob*>(wide_gate_up_plan.data_ptr()), source.data_ptr(),
            activated.data_ptr(), static_cast<int>(jobs.wide_gate_up.size()), static_cast<int>(hidden), type, 8, limit,
            mfq_current_cuda_stream()));
    first = 0;
    for (int tile = 0; tile < 4; ++tile) {
        const auto count = static_cast<int>(jobs.down[tile].size());
        if (!count)
            continue;
        const bool used = indexed_short &&
                          indexed_short(down_jobs.data() + first, down_ptr + first, sizeof(TrellisIndexedProjectionJob),
                                        activated, pairs, count, output, tile + 1, false, 0.f,
                                        reinterpret_cast<std::uintptr_t>(mfq_current_cuda_stream()));
        if (!used)
            tq_detail::status(mfq_tq_indexed(down_ptr + first, activated.data_ptr(), pairs.data_ptr(), count,
                                             static_cast<int>(output), type, tile + 1, mfq_current_cuda_stream()));
        first += jobs.down[tile].size();
    }
    // The optional model callback can batch the equivalent 5..8-row jobs.
    // It receives the same immutable metadata and cannot change route planning.
    if (indexed_down && !wide_jobs.empty() &&
        indexed_down(wide_jobs.data(), wide_ptr, sizeof(TrellisIndexedWideProjectionJob), activated, pairs,
                     wide_jobs.size(), output, reinterpret_cast<std::uintptr_t>(mfq_current_cuda_stream())))
        return;
    first = 0;
    for (int tile = 0; tile < 4; ++tile) {
        const auto count = static_cast<int>(jobs.wide[tile].size());
        if (!count)
            continue;
        tq_detail::status(mfq_tq_indexed_wide(wide_ptr + first, activated.data_ptr(), pairs.data_ptr(), count,
                                              static_cast<int>(output), type, tile + 5, mfq_current_cuda_stream()));
        first += jobs.wide[tile].size();
    }
}

} // namespace tq_ops
