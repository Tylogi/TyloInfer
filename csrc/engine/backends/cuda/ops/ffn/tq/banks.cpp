#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/profile.h"
#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph/routed.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/executor/graph/routed_copy.h"
#include "engine/backends/cuda/executor/graph/routed_resident.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/backends/cuda/executor/residency/routed_groups.h"
#include "engine/backends/cuda/executor/residency/prepare/prefill_uploads.h"
#include "engine/backends/cuda/ops/projection/tq/layout.h"
#include "engine/backends/cuda/ops/ffn/tq/routed.h"
#include "engine/backends/cuda/ops/ffn/tq/prefill.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/error.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/backends/cuda/kernels/moe/raw.h"
#include "engine/backends/cuda/ops/projection/quant_linear.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <climits>
#include <cstring>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>

bool tq_graph_supports_tokens(std::int64_t tokens) noexcept { return tokens > 0; }

namespace {

tyloi::cuda::NumericType routed_pair_type(tyloi::tensor::ScalarType type) {
    using tyloi::cuda::NumericType;
    switch (type) {
    case tyloi::tensor::kFloat16:
        return NumericType::f16;
    case tyloi::tensor::kBFloat16:
        return NumericType::bf16;
    case tyloi::tensor::kFloat32:
        return NumericType::f32;
    default:
        throw std::invalid_argument("routed pair dtype must be FP16, BF16 or FP32");
    }
}

using Phase = tyloi::weights::RoutedPhase;
using ResidentCache = tyloi::weights::RoutedExpertCache;

bool supports_tq_resident_math(std::int64_t rows, std::int64_t routes, std::int64_t experts) {
    return rows <= TqMoeBanks::resident_view_rows && routes <= 32 && experts <= INT_MAX;
}

std::optional<tyloi::cuda::HostExpertActivation> tq_host_activation(std::int64_t rows, bool wide, float limit) {
    using namespace tyloi;
    // The wide MMA job rounds scaled column operands to F16 before its dot.
    // The factored host primitive implements the short, unrounded dot.
    if (wide && rows > 4)
        return std::nullopt;
    return cuda::HostExpertActivation{ops::MlpActivation::silu_gated, limit, cuda::SwiGluExpression::silu_product,
                                      cuda::HostExpertRounding::fused_f16,
                                      cuda::HostExpertProjectionMath::factored_f16};
}

void validate_tq_moe(const TqMoeBanks& banks, const tyloi::tensor::DenseTensor& input,
                     const tyloi::tensor::DenseTensor& ids, const tyloi::tensor::DenseTensor& weights, float limit,
                     std::int64_t row_offset, std::int64_t& row_total) {
    const auto& gate = banks.gate;
    const auto& up = banks.up;
    const auto& down = banks.down;
    if (!gate || !up || !down || !gate->cache || !up->cache || !down->cache || gate->cache != up->cache ||
        gate->cache != down->cache || gate->experts != up->experts || up->experts != down->experts ||
        gate->input != up->input || gate->out != up->out || down->input != up->out || ids.dim() != 2 ||
        ids.size(1) < 1 || ids.size(1) > INT_MAX || input.dim() != 2 || !input.is_cuda() ||
        weights.device() != input.device() || input.size(0) != ids.size(0) || input.size(1) != up->input ||
        weights.sizes() != ids.sizes() || !std::isfinite(limit) || limit < 0)
        throw std::invalid_argument("invalid TQ three-bank MoE geometry");
    const auto tokens = ids.size(0);
    if (!row_total)
        row_total = tokens;
    if (row_offset < 0 || row_total < 0 || row_total > INT_MAX || row_offset > row_total ||
        tokens > row_total - row_offset)
        throw std::invalid_argument("invalid TQ packed route row coordinates");
    if (tokens > INT_MAX || up->out > INT_MAX || down->out > INT_MAX || up->input > INT_MAX)
        throw std::overflow_error("TQ MoE activation dimensions exceed CUDA limits");
}

ResidentCache* common_cache(const std::array<const tyloi::weights::RoutedExpertBank*, 3>& banks) {
    const auto shared = banks[0] ? banks[0]->cache.get() : nullptr;
    return shared && std::ranges::all_of(banks, [&](const auto* bank) { return bank && bank->cache.get() == shared; })
               ? shared
               : nullptr;
}

std::size_t tq_resident_plan_bytes(std::size_t slots, std::int64_t rows) {
    return slots * (rows == 1 ? 3 * sizeof(TrellisProjectionView) : 2 * sizeof(TrellisIndexedProjectionJob));
}

struct TqGraphJobPlane {
    std::size_t offset = 0;
    unsigned capacity = 0, count = 0;
    int tile = 0, kind = 0;
};

std::pair<std::array<TqGraphJobPlane, 13>, std::size_t> tq_graph_plan(std::size_t slots, int tokens, bool wide) {
    std::array<TqGraphJobPlane, 13> planes{};
    std::size_t bytes = 0;
    const auto route_bytes = slots * sizeof(std::int64_t);
    for (int i = 0; i < int(planes.size()); ++i) {
        auto& plane = planes[i];
        // GU1..4, GU8, Down1..4, Down5..8, in execution order.
        plane.kind = i < 4 ? 0 : i == 4 ? 1 : i < 9 ? 2 : 3;
        plane.tile = i < 4 ? i + 1 : i == 4 ? 8 : i - 4;
        plane.offset = bytes;
        plane.capacity =
            plane.tile > tokens || ((plane.kind == 1 || plane.kind == 3) && !wide) ? 0 : unsigned(slots / plane.tile);
        const auto entry = plane.kind == 1   ? sizeof(TrellisIndexedWidePairJob)
                           : plane.kind == 3 ? sizeof(TrellisIndexedWideProjectionJob)
                                             : sizeof(TrellisIndexedProjectionJob);
        if (plane.capacity > (std::size_t(INT64_MAX) - route_bytes - bytes) / entry)
            throw std::overflow_error("TQ graph plan size exceeds tensor limits");
        bytes += plane.capacity * entry;
    }
    return {planes, bytes};
}

struct TqMoeGraphStage : tyloi::cuda::RoutedGraphStage {
    std::array<std::shared_ptr<const tyloi::TqBank>, 3> banks;
    MfqCudaStream stream;
    std::array<tyloi::tensor::DenseTensor, 3> views;
    tyloi::tensor::DenseTensor input, weights, hidden, pairs, result, plan, host_plan, route_snapshot;
    tyloi::tensor::DenseTensor resident_slots;
    tyloi::tensor::ScalarType route_dtype;
    const std::byte* mapped_plan = nullptr;
    int routes, type, tokens;
    std::size_t slots = 0, plan_bytes = 0;
    bool wide = false, resident = false;
    std::array<TqGraphJobPlane, 13> planes{};
    std::array<std::vector<TrellisProjectionView>, 3> prepared_views;

    TqMoeGraphStage(TqExec& exec, const TqMoeBanks& b, const tyloi::tensor::DenseTensor& source,
                    const tyloi::tensor::DenseTensor& route_ids, tyloi::cuda::DecodeWindow& window,
                    const std::array<const tyloi::weights::RoutedExpertBank*, 3>& storage,
                    std::shared_ptr<tyloi::cuda::RoutedImageWorkspace> workspace, int row_offset, int row_total)
        : banks{b.gate, b.up, b.down}, stream(mfq_get_current_cuda_stream(source.get_device())),
          route_dtype(route_ids.scalar_type()), routes(int(route_ids.size(1))),
          type(tq_detail::dtype(source.scalar_type())), tokens(int(source.size(0))) {
        this->row_offset = row_offset;
        this->row_total = row_total;
        slots = std::size_t(tokens) * routes;
        if (slots > INT_MAX)
            throw std::overflow_error("TQ graph route count exceeds plan limits");
        input = tyloi::cuda::empty_like(source);
        route_snapshot = tyloi::cuda::empty({tokens, routes}, source.options().dtype(route_dtype));
        weights = tyloi::cuda::empty({tokens, routes}, source.options().dtype(tyloi::tensor::kFloat32));
        hidden = tyloi::cuda::empty({int64_t(slots), b.up->out}, source.options());
        pairs = tyloi::cuda::empty({tokens, routes, b.down->out}, source.options());
        result = tyloi::cuda::empty({tokens, b.down->out}, source.options());
        if (supports_tq_resident_math(tokens, routes, banks[0]->experts)) {
            if (auto* cache = common_cache(storage))
                fixed_views = cache->pin_resident_views(storage, ResidentCache::ResidentViewContents::images);
            if (fixed_views.availability != ResidentCache::ResidentViewAvailability::none)
                try {
                    for (int role = 0; role < 3; ++role)
                        views[role] = banks[role]->cache->resident_views(banks[role]->source_id, source.get_device(),
                                                                         fixed_views.images[role]);
                    resident = std::ranges::all_of(views, [](const auto& view) { return view.defined(); });
                } catch (const tyloi::engine::ResourceExhausted&) {
                    if (fixed_views.availability == ResidentCache::ResidentViewAvailability::fixed)
                        throw;
                    (void)cudaGetLastError();
                }
            if (!resident) {
                views = {};
                fixed_views = {};
            }
        }
        if (resident) {
            plan = tyloi::cuda::empty({int64_t(2 * slots * sizeof(TrellisIndexedProjectionJob))},
                                      source.options().dtype(tyloi::tensor::kUInt8));
            return;
        }
        const auto& mode = tyloi::cuda::Executor::current_ffn();
        const auto view_bytes = banks[0]->experts <= INT_MAX && routes <= 65535 ? 3 * sizeof(TrellisProjectionView) : 0;
        retain_images = true;
        initialize(window, {tyloi::tensor::Tensor(b.gate), tyloi::tensor::Tensor(b.up), tyloi::tensor::Tensor(b.down)},
                   3, route_ids, row_offset, row_total, mode.tile, mode.tiles, 0, 1, std::move(workspace), false,
                   view_bytes, false, false);
        wide = type == 0 && exec.get(source.get_device())->indexed_mma();
        auto [layout, bytes] = tq_graph_plan(slots, tokens, wide);
        planes = layout;
        plan_bytes = bytes;
        plan = tyloi::cuda::empty({int64_t(plan_bytes)}, source.options().dtype(tyloi::tensor::kUInt8));
        host_plan = tyloi::cuda::empty({int64_t(plan_bytes)}, tyloi::tensor::TensorOptions{}
                                                                  .device(tyloi::tensor::kCPU)
                                                                  .dtype(tyloi::tensor::kUInt8)
                                                                  .pinned_memory(true));
        void* mapped = nullptr;
        TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&mapped, host_plan.data_ptr(), 0));
        mapped_plan = static_cast<const std::byte*>(mapped);
        if (resident_table)
            resident_slots = tyloi::cuda::empty({int64_t(tq_resident_plan_bytes(slots, tokens))},
                                                source.options().dtype(tyloi::tensor::kUInt8));
    }

    void publish_resident(std::size_t role, std::size_t expert, const tyloi::tensor::DenseTensor* image) override {
        const auto& bank = *banks[role];
        resident_table->views<TrellisProjectionView>()[role * bank.experts + expert] =
            image ? tyloi::cuda::tq::view(bank.cache->view_image(bank.source_id, expert, *image))
                  : TrellisProjectionView{};
    }

    void images_prepared(Phase phase, bool replaying) override {
        const int first = phase == Phase::gate_up ? 0 : 2;
        const int last = phase == Phase::gate_up ? 2 : 3;
        std::array<std::span<const TrellisProjectionView>, 3> projections;
        for (int role = first; role < last; ++role) {
            const auto& image = workspace->images[role].images;
            if (image.size() != selected.size())
                throw std::logic_error("routed graph image count changed");
            auto& views = prepared_views[role];
            views.resize(selected.size());
            for (std::size_t i = 0; i < selected.size(); ++i)
                views[i] = tyloi::cuda::tq::view(
                    banks[role]->cache->view_image(banks[role]->source_id, selected[i], image[i]));
            projections[role] = views;
        }
        tq_ops::IndexedJobBuffers buffers;
        const int begin = phase == Phase::gate_up ? 0 : 5;
        const int end = phase == Phase::gate_up ? 5 : int(planes.size());
        const auto buffer = [&](const TqGraphJobPlane& plane) -> tq_ops::IndexedJobBuffer& {
            if (plane.kind == 0)
                return buffers.gate_up[plane.tile - 1];
            if (plane.kind == 1)
                return buffers.wide_gate_up;
            if (plane.kind == 2)
                return buffers.down[plane.tile - 1];
            return buffers.wide[plane.tile - 5];
        };
        auto* const packet = host_plan.data_ptr<std::byte>();
        for (int i = begin; i < end; ++i) {
            const auto start = planes[i].offset;
            const auto next = i + 1 == int(planes.size()) ? plan_bytes : planes[i + 1].offset;
            buffer(planes[i]).bytes = {packet + start, next - start};
        }
        tq_ops::write_indexed_jobs(buffers, projections[0], projections[1], projections[2], route_slots, 0, routes,
                                   banks[0]->input, banks[1]->out, banks[2]->out, wide, tokens);
        for (int i = begin; i < end; ++i)
            planes[i].count = buffer(planes[i]).count;
        if (!replaying) {
            const auto offset = planes[begin].offset;
            const auto last_byte = end == int(planes.size()) ? plan_bytes : planes[end].offset;
            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(plan.data_ptr<std::byte>() + offset, packet + offset,
                                                 last_byte - offset, cudaMemcpyHostToDevice, stream.stream()));
        }
    }

    void compute_resident_slots(const void* input_values, const tyloi::tensor::DenseTensor& device_ids, float limit,
                                tyloi::cuda::DecodeWindow& window) {
        if (tokens > 1) {
            compute_resident_indexed(input_values, device_ids, limit, window);
            return;
        }
        const auto experts = banks[0]->experts;
        auto* selected = resident_slots.data_ptr<TrellisProjectionView>();
        const auto native = stream.stream();
        const auto* mapped_resident = resident_table->mapped_views<TrellisProjectionView>();
        tq_detail::status(mfq_tq_snapshot_resident_slots_native(
            mapped_resident, mapped_resident + experts, mapped_resident + 2 * experts, resident_table->mapped_ready(),
            device_ids.data_ptr(), int(device_ids.element_size()), selected, routes, int(experts), native,
            resident_table->mapped_upload_ready()));
        tq_detail::status(mfq_tq_resident_slot_swiglu(selected, selected + routes, input_values, hidden.data_ptr(),
                                                      routes, int(banks[1]->out), type, limit, native));
        window.mark_current("resident_gate_up_end");
        tq_detail::status(mfq_tq_resident_slot_down(selected + 2 * routes, hidden.data_ptr(), pairs.data_ptr(), routes,
                                                    int(banks[2]->out), int(banks[1]->out), type, native));
        window.mark_current("resident_down_end");
    }
    bool compute_fixed_resident(const void* input_values, const tyloi::tensor::DenseTensor& device_ids,
                                const float* route_weights, float limit, tyloi::cuda::DecodeWindow& window,
                                tyloi::ops::ExpertFixed fixed_experts = nullptr) {
        if (fixed_experts && routes == 8 && !cpu_experts &&
            fixed_experts(views[0], views[1], views[2], device_ids, input_values, route_weights, hidden, result,
                          int(banks[0]->input), int(banks[1]->out), int(banks[2]->out), int(banks[0]->experts), limit,
                          reinterpret_cast<std::uintptr_t>(stream.stream()))) {
            window.mark_current("fixed_experts_override_end");
            return true;
        }
        // Fixed views are pinned by fixed_views for this stage's lifetime.
        // Kernels resolve the current GPU route IDs at every graph replay.
        const auto* gate = views[0].data_ptr<TrellisProjectionView>();
        const auto* up = views[1].data_ptr<TrellisProjectionView>();
        const auto* down = views[2].data_ptr<TrellisProjectionView>();
        tq_detail::status(mfq_tq_fixed_resident_swiglu_f16(
            gate, up, down, device_ids.data_ptr(), int(device_ids.element_size()), input_values, hidden.data_ptr(),
            routes, int(banks[1]->out), int(banks[0]->experts), limit, stream.stream()));
        window.mark_current("gate_up_end");
        if (routes == 8 && !cpu_experts) {
            tq_detail::status(mfq_tq_fixed_resident_down_reduce_f16(
                gate, up, down, device_ids.data_ptr(), int(device_ids.element_size()), hidden.data_ptr(), route_weights,
                result.data_ptr(), int(banks[2]->out), int(banks[1]->out), int(banks[0]->experts), stream.stream()));
            return true;
        }
        tq_detail::status(mfq_tq_fixed_resident_down_f16(
            gate, up, down, device_ids.data_ptr(), int(device_ids.element_size()), hidden.data_ptr(), pairs.data_ptr(),
            routes, int(banks[2]->out), int(banks[1]->out), int(banks[0]->experts), stream.stream()));
        return false;
    }
    void compute_resident_indexed(const void* input_values, const tyloi::tensor::DenseTensor& device_ids, float limit,
                                  tyloi::cuda::DecodeWindow& window) {
        const auto* mapped = resident_table ? resident_table->mapped_views<TrellisProjectionView>() : nullptr;
        const auto expert_count = banks[0]->experts;
        const auto view = [&](int role) {
            return mapped ? mapped + role * expert_count : views[role].data_ptr<TrellisProjectionView>();
        };
        auto* gate_up = (mapped ? resident_slots : plan).data_ptr<TrellisIndexedProjectionJob>();
        auto* down = gate_up + slots;
        const int tile = std::min(tokens, 4);
        const auto native = stream.stream();
        if (!mapped)
            pairs.zero_();
        tq_detail::status(mfq_tq_prepare_resident_indexed_native(
            view(0), view(1), view(2), device_ids.data_ptr(), int(device_ids.element_size()), gate_up, down, int(slots),
            routes, int(expert_count), int(banks[0]->input), int(banks[1]->out), int(banks[2]->out), tile, native,
            mapped ? resident_table->mapped_ready() : nullptr,
            mapped ? resident_table->mapped_upload_ready() : nullptr));
        tq_detail::status(mfq_tq_indexed_swiglu(gate_up, input_values, hidden.data_ptr(), int(slots),
                                                int(banks[1]->out), type, tile, limit, native));
        window.mark_current(mapped ? "resident_gate_up_end" : "gate_up_end");
        tq_detail::status(mfq_tq_indexed(down, hidden.data_ptr(), pairs.data_ptr(), int(slots), int(banks[2]->out),
                                         type, tile, native));
        if (mapped)
            window.mark_current("resident_down_end");
    }
    tyloi::cuda::PublishedPayload plan_payload(Phase phase) const {
        const auto split = planes[5].offset;
        const auto offset = phase == Phase::gate_up ? 0 : split;
        const auto bytes = phase == Phase::gate_up ? split : plan_bytes - split;
        return {mapped_plan + offset, plan.data_ptr<std::byte>() + offset, bytes};
    }

    void join_indexed(Phase phase, const tyloi::tensor::DenseTensor& ids) {
        if (capturing)
            snapshot_plan(phase, plan_payload(phase));
        join_phase(phase, ids);
    }
    void indexed(Phase phase, float limit, tyloi::cuda::DecodeWindow& window, bool recording,
                 const void* input_values) {
        const int begin = phase == Phase::gate_up ? 0 : 5;
        const int end = phase == Phase::gate_up ? 5 : int(planes.size());
        for (int i = begin; i < end; ++i) {
            const auto& plane = planes[i];
            for (std::size_t first = 0; first < plane.capacity; first += 65535) {
                const auto capacity = unsigned(std::min<std::size_t>(65535, plane.capacity - first));
                const auto active =
                    first >= plane.count ? 0 : unsigned(std::min<std::size_t>(capacity, plane.count - first));
                const auto count = recording ? capacity : std::max(1u, active);
                const auto* address = plan.data_ptr<std::uint8_t>() + plane.offset;
                const auto* jobs = reinterpret_cast<const TrellisIndexedProjectionJob*>(address) + first;
                if (plane.kind == 0)
                    tq_detail::status(mfq_tq_indexed_swiglu(jobs, input_values, hidden.data_ptr(), int(count),
                                                            int(banks[1]->out), type, plane.tile, limit,
                                                            stream.stream()));
                else if (plane.kind == 1)
                    tq_detail::status(mfq_tq_indexed_wide_swiglu(
                        reinterpret_cast<const TrellisIndexedWidePairJob*>(address) + first, input_values,
                        hidden.data_ptr(), int(count), int(banks[1]->out), type, plane.tile, limit, stream.stream()));
                else if (plane.kind == 2)
                    tq_detail::status(mfq_tq_indexed(jobs, hidden.data_ptr(), pairs.data_ptr(), int(count),
                                                     int(banks[2]->out), type, plane.tile, stream.stream()));
                else
                    tq_detail::status(mfq_tq_indexed_wide(
                        reinterpret_cast<const TrellisIndexedWideProjectionJob*>(address) + first, hidden.data_ptr(),
                        pairs.data_ptr(), int(count), int(banks[2]->out), type, plane.tile, stream.stream()));
            }
        }
    }
};
TqMoeBanks::PreparedGraph prepare_tq_graph(TqExec& exec, const TqMoeBanks& banks,
                                           const tyloi::tensor::DenseTensor& source,
                                           const tyloi::tensor::DenseTensor& ids,
                                           const tyloi::tensor::DenseTensor& weights, float limit,
                                           tyloi::cuda::DecodeWindow& window, int row_offset, int row_total,
                                           bool prefill, bool observe, tyloi::ops::ExpertFixed fixed = nullptr) {
    window.mark_current("expert_begin");
    if (ids.scalar_type() != tyloi::tensor::kInt32 && ids.scalar_type() != tyloi::tensor::kInt64)
        throw std::invalid_argument("TQ routed graph requires integer expert IDs");
    const std::array keys{banks.gate->expert_images(source.device()), banks.up->expert_images(source.device()),
                          banks.down->expert_images(source.device())};
    const auto& mode = tyloi::cuda::Executor::current_ffn();
    auto stage =
        tyloi::cuda::RoutedGraphRegistry::of(window).acquire<TqMoeGraphStage>(keys, mode.tile, 0, [&](auto workspace) {
            auto stage = std::make_shared<TqMoeGraphStage>(exec, banks, source, ids, window, keys, std::move(workspace),
                                                           row_offset, row_total);
            if (const auto activation = tq_host_activation(stage->tokens, stage->wide, limit))
                tyloi::cuda::HostExpertMath::attach(*stage, window, source, *activation);
            return stage;
        });
    if (stage->banks[0] != banks.gate || stage->banks[1] != banks.up || stage->banks[2] != banks.down ||
        stage->routes != ids.size(1) || stage->input.sizes() != source.sizes() ||
        stage->input.scalar_type() != source.scalar_type() || stage->route_dtype != ids.scalar_type() ||
        stage->row_offset != row_offset || stage->row_total != row_total)
        throw std::invalid_argument("TQ graph stage geometry changed");
    // Independent request rows participate in the same route history and
    // acceptance mask as eager execution; their execution mode cannot drop heat.
    stage->observe_routes = observe;
    stage->route_prefill = prefill;
    if (stage->uses_staging())
        stage->begin(window, ids);
    if (!ids.is_contiguous())
        stage->route_snapshot.copy_(ids);
    const auto& routes = ids.is_contiguous() ? ids : stage->route_snapshot;
    if (stage->uses_staging()) {
        tyloi::cuda::HostExpertMath::publish_routes(*stage, routes, &source);
        if (stage->capturing)
            stage->record_copies(routes, stage->stream.stream(), stage->plan_payload(Phase::gate_up),
                                 stage->plan_payload(Phase::down));
        window.mark_current("cpu_wait_begin");
        tyloi::cuda::prepare_routed_stage(window, stage);
    }
    return [stage, source, routes, weights, limit, fixed, &window] {
        tyloi::cuda::warmup_routed_stage(*stage);
        const bool views =
            source.is_contiguous() && weights.is_contiguous() && weights.scalar_type() == tyloi::tensor::kFloat32;
        if (!views) {
            stage->input.copy_(source);
            stage->weights.copy_(weights);
        }
        const auto* input_values = views ? source.data_ptr() : stage->input.data_ptr();
        const auto reduce = [&] {
            window.mark_current("down_end");
            const auto stream = stage->stream.stream();
            const auto* host = tyloi::cuda::HostExpertMath::join(*stage, stream);
            tyloi::cuda::moe_raw::reduce_rounded_pairs(
                stage->pairs.data_ptr(), views ? weights.data_ptr<float>() : stage->weights.data_ptr<float>(),
                stage->result.data_ptr(), stage->tokens, stage->routes, int(stage->banks[2]->out),
                routed_pair_type(source.scalar_type()), stream, host ? host->mapped_values : nullptr,
                host ? host->joined_masks() : nullptr);
            TYLOINFER_CUDA_CHECK(cudaGetLastError());
            window.mark_current("hot_end");
            return stage->result;
        };
        if (stage->resident) {
            window.mark_current("hot_begin");
            if (stage->tokens == 1 && stage->type == 0 && !stage->resident_table) {
                if (stage->compute_fixed_resident(input_values, routes,
                                                  views ? weights.data_ptr<float>() : stage->weights.data_ptr<float>(),
                                                  limit, window, fixed)) {
                    window.mark_current("down_end");
                    window.mark_current("hot_end");
                    return stage->result;
                }
            } else
                stage->compute_resident_indexed(input_values, routes, limit, window);
            return reduce();
        }
        stage->pairs.zero_();
        window.mark_current("hot_begin");
        return tyloi::cuda::execute_routed_moe(
            [&] {
                if (stage->resident_table && stage->capturing)
                    stage->compute_resident_slots(input_values, routes, limit, window);
            },
            [&](Phase phase) {
                stage->join_indexed(phase, routes);
                window.mark_current(phase == Phase::gate_up ? "stream_gate_up_join" : "stream_down_join");
            },
            [&] {
                stage->indexed(Phase::gate_up, limit, window, stage->capturing, input_values);
                window.mark_current("gate_up_end");
            },
            [&] { stage->indexed(Phase::down, limit, window, stage->capturing, input_values); }, reduce);
    };
}

} // namespace

void TqMoeBanks::graph_requirements(tyloi::tensor::Device device, std::int64_t rows, std::int64_t routes,
                                    std::size_t tiles, tyloi::cuda::RoutedGraphRequirements& result) const {
    using namespace tyloi;
    constexpr auto element = sizeof(std::uint16_t);
    constexpr auto view_bytes = sizeof(TrellisProjectionView);
    const auto slots = static_cast<std::size_t>(rows * routes);
    const auto host = tyloi::tensor::Device(tyloi::tensor::kCPU);
    const auto add = [&](tyloi::tensor::Device target, std::size_t bytes) { result.add(target, bytes, tiles); };
    add(device, std::size_t(rows) * (gate->input + down->out) * element);
    add(device, slots * ((up->out + down->out) * element + sizeof(std::int64_t) + sizeof(float)));
    const std::array storage{gate->expert_images(device), up->expert_images(device), down->expert_images(device)};
    const auto* cache = supports_tq_resident_math(rows, routes, gate->experts) ? common_cache(storage) : nullptr;
    const auto fixed_plan = 2 * slots * sizeof(TrellisIndexedProjectionJob);
    if (cache && cache->resident_view_availability(storage) == ResidentCache::ResidentViewAvailability::fixed) {
        add(device, fixed_plan);
        return;
    }
    const bool resident_snapshot = gate->experts <= INT_MAX && routes <= 65535;
    cuda::routed_stage_requirements(device, storage, rows * routes, sizeof(std::int64_t), tiles, false,
                                    resident_snapshot ? 3 * view_bytes : 0, false, result, false);
    const bool wide = cuda::Executor::current().tq()->get(device.index)->indexed_mma();
    const auto plan_bytes = tq_graph_plan(slots, int(rows), wide).second;
    result.add_pinned(device, plan_bytes, tiles);
    const auto streamed_plan = plan_bytes + (resident_snapshot ? tq_resident_plan_bytes(slots, rows) : 0);
    // Budget admission may change LRU residency before the stage pins images.
    const auto descriptor_tables =
        cache ? std::ranges::count_if(storage, [](const auto* bank) { return !bank->resident_addresses.defined(); })
              : 0;
    const auto resident_plan = cache ? fixed_plan + descriptor_tables * std::size_t(gate->experts) * view_bytes : 0;
    add(device, std::max(streamed_plan, resident_plan));
    if (const auto activation = tq_host_activation(rows, wide, 0)) {
        const std::array projections{tyloi::tensor::Tensor(gate), tyloi::tensor::Tensor(up),
                                     tyloi::tensor::Tensor(down)};
        cuda::HostExpertMath::graph_requirements(projections, device, rows, routes, tiles, resident_snapshot,
                                                 *activation, result);
    }
}

TqMoeBanks::PreparedGraph TqMoeBanks::prepare_graph(TqExec& exec, const tyloi::tensor::DenseTensor& input,
                                                    const tyloi::tensor::DenseTensor& ids,
                                                    const tyloi::tensor::DenseTensor& weights, float limit,
                                                    tyloi::cuda::DecodeWindow& window, std::int64_t row_offset,
                                                    std::int64_t row_total, bool prefill,
                                                    tyloi::ops::ExpertFixed fixed) const {
    validate_tq_moe(*this, input, ids, weights, limit, row_offset, row_total);
    if (!slices.empty() || !tq_graph_supports_tokens(ids.size(0)) || ids.device() != input.device())
        return {};
    return prepare_tq_graph(exec, *this, input.contiguous(), ids, weights, limit, window, static_cast<int>(row_offset),
                            static_cast<int>(row_total), prefill, true, fixed);
}

tyloi::tensor::DenseTensor
TqMoeBanks::forward(TqExec& exec, tyloi::tensor::DenseTensor input_value, tyloi::tensor::DenseTensor ids,
                    tyloi::tensor::DenseTensor weights, float limit, CudaProfiler* profiler, std::int64_t expert_begin,
                    std::int64_t expert_end, std::int64_t row_offset, std::int64_t row_total, bool independent,
                    bool prefill, ::tyloi::cuda::RouteReadback* route_readback,
                    ::tyloi::ops::ExpertIndexedDown indexed_down, ::tyloi::ops::ExpertIndexedShort indexed_short,
                    bool stage_indexed_jobs) const {
    const auto phase = [&](const char* name, auto&& operation) {
        return profiler ? profiler->measure(name, operation) : operation();
    };
    validate_tq_moe(*this, input_value, ids, weights, limit, row_offset, row_total);
    if (expert_end == -1)
        expert_end = gate->experts;
    if (expert_begin < 0 || expert_end < expert_begin || expert_end > gate->experts)
        throw std::invalid_argument("invalid TQ expert ownership range");
    const bool partitioned = expert_begin != 0 || expert_end != gate->experts;
    const bool observe = !partitioned && slices.empty();
    const auto tokens = ids.size(0), routes = ids.size(1), width = down->out;
    const auto source = input_value.contiguous();
    const MfqCudaGuard guard(source.get_device());
    if (auto* window = tyloi::cuda::DecodeWindow::recording();
        !partitioned && window && tq_graph_supports_tokens(tokens) && ids.device() == source.device())
        return prepare_tq_graph(exec, *this, source, ids, weights, limit, *window, int(row_offset), int(row_total),
                                prefill, observe)();
    auto result = ::tyloi::cuda::empty({tokens, width}, source.options());
    if (!tokens)
        return result;
    const auto type = routed_pair_type(source.scalar_type());
    const auto coefficients = weights.to(tyloi::tensor::kFloat32).contiguous();
    // Exactly one route readback for all three banks, independent of the
    // number of selected tokens and their expert reuse pattern.
    // Router output is normally int32. Widen this tiny ID list on CPU after
    // the readback, avoiding a GPU allocation/conversion before every wait.
    const auto host = phase(route_readback ? "tq.moe.routes.deferred" : "tq.moe.routes", [&] {
        return tyloi::cuda::Executor::current().route_readbacks().read(ids, route_readback);
    });
    std::vector<std::int64_t> unique;
    std::vector<std::vector<std::int64_t>> slots;
    tyloi::weights::group_routed_experts(host, up->experts, unique, &slots, expert_begin, expert_end);
    if (observe)
        gate->cache->observe_routes({gate->source_id, up->source_id, down->source_id}, host, int(tokens),
                                    int(row_offset), int(row_total), source.get_device(), independent, prefill);
    if (unique.empty())
        return ::tyloi::cuda::zeros({tokens, width}, source.options());
    const auto pairs = tq_ops::prefill_pairs(exec, *this, source, ids, unique, slots, limit, partitioned, profiler,
                                             nullptr, indexed_down, indexed_short, stage_indexed_jobs);
    phase("tq.moe.reduce", [&] {
        tyloi::cuda::moe_raw::reduce_rounded_pairs(pairs.data_ptr(), coefficients.data_ptr<float>(), result.data_ptr(),
                                                   static_cast<int>(tokens), static_cast<int>(routes),
                                                   static_cast<int>(width), type, mfq_current_cuda_stream());
        TYLOINFER_CUDA_CHECK(cudaGetLastError());
        return 0;
    });
    return result;
}

TqMoeBanks tq_banks(tyloi::tensor::Tensor gate, tyloi::tensor::Tensor up, tyloi::tensor::Tensor down) {
    TqMoeBanks result;
    result.gate = std::dynamic_pointer_cast<const tyloi::TqBank>(gate.implementation());
    result.up = std::dynamic_pointer_cast<const tyloi::TqBank>(up.implementation());
    result.down = std::dynamic_pointer_cast<const tyloi::TqBank>(down.implementation());
    const auto* owner = result.up ? result.up.get() : result.gate ? result.gate.get() : result.down.get();
    if (!owner)
        return result;
    result.slices = owner->slices;
    for (const auto& bank : {result.gate, result.up, result.down}) {
        if (!bank)
            continue;
        if (bank->slices.size() != result.slices.size())
            throw std::invalid_argument("TQ expert parallel slices differ");
        for (std::size_t i = 0; i < result.slices.size(); ++i) {
            const auto& a = bank->slices[i];
            const auto& b = result.slices[i];
            if (a.device != b.device || a.begin != b.begin || a.end != b.end)
                throw std::invalid_argument("TQ expert parallel slices differ");
        }
    }
    return result;
}
