#include "engine/ops/ffn.h"

#include "engine/error.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/routed.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/executor/graph/routed_copy.h"
#include "engine/backends/cuda/executor/graph/routed_resident.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/dma_batch.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/ffn/options.h"
#include "engine/backends/cuda/ops/ffn/experts/host.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/ffn/experts/prefill.h"
#include "engine/backends/cuda/ops/ffn/experts/moe.h"
#include "engine/backends/cuda/ops/ffn/experts/shared_gate.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/kernels/projection/gguf/input.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/backends/cuda/ops/projection/input_scope.h"
#include "engine/backends/cuda/ops/tensor.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/backends/cuda/executor/residency/batch.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/image_provider.h"
#include "engine/weights/moe/cost.h"
#include "engine/backends/cuda/executor/residency/routed_groups.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <climits>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::cuda {

std::int64_t routed_graph_tile_rows(const Tensor&) { return options::continuous_ffn_tile(); }

bool routed_graph_requirements(std::span<const Tensor> gate_up, const Tensor& down,
                               std::optional<::tyloi::ops::MlpActivation> activation, Device device, std::int64_t rows,
                               std::int64_t routes, std::size_t tiles, RoutedGraphRequirements* result,
                               std::optional<HostExpertActivation> host_activation) {
    if (!down || !device.is_cuda() || gate_up.empty() || gate_up.size() > 2 || rows <= 0 || routes <= 0 ||
        rows > INT_MAX / routes || !tiles)
        return false;
    if (gate_up.size() == 2 && activation == ::tyloi::ops::MlpActivation::silu_gated) {
        const auto packed = ::tq_banks(gate_up[0], gate_up[1], down);
        if (packed.gate && packed.up && packed.down) {
            if (!packed.slices.empty() || !tq_graph_supports_tokens(rows))
                return false;
            if (result)
                packed.graph_requirements(device, rows, routes, tiles, *result);
            return true;
        }
    }
    if (!weights::expert_images(down, device)) {
        const auto resident = [device](const Tensor& value) {
            const auto* weight = value.representation<DenseTensor>();
            return weight && weight->defined() && weight->device() == device;
        };
        return resident(down) && std::ranges::all_of(gate_up, resident);
    }
    const auto count = gate_up.size() + 1;
    const std::array<const Tensor*, 3> projection_weights{&gate_up.front(),
                                                          gate_up.size() == 2 ? &gate_up.back() : &down, &down};
    std::array<const weights::RoutedExpertBank*, 3> banks{};
    for (std::size_t role = 0; role < count; ++role) {
        banks[role] = weights::expert_images(*projection_weights[role], device);
        if (!banks[role] || !supports_indexed_experts(*projection_weights[role], rows, routes))
            return false;
    }
    if (!result)
        return true;

    const auto selected = std::span{banks}.first(count);
    const bool overlap = options::routed_resident_overlap() &&
                         std::ranges::all_of(std::span{projection_weights}.first(count), [&](const auto* weight) {
                             return supports_indexed_expert_mask(*weight, rows, routes);
                         });
    // The graph entry accepts both ID widths. Its shape-only plan must cover
    // the larger mailbox before the actual route tensor is available.
    routed_stage_requirements(device, selected, rows * routes, sizeof(std::int64_t), tiles, true,
                              overlap ? 3 * sizeof(std::uint64_t) : 0, overlap, *result);
    if (overlap && rows == 1 &&
        std::ranges::any_of(selected, [](auto* bank) { return !bank->resident_addresses.defined(); }))
        result->add(device, 2 * (std::size_t(routes) + 1) * sizeof(RouteGroup) + 2 * sizeof(std::uint32_t), tiles);
    if (!host_activation && activation == ::tyloi::ops::MlpActivation::silu_gated)
        host_activation = HostExpertActivation{*activation, 0, SwiGluExpression::sigmoid_product};
    if (host_activation) {
        const std::array<Tensor, 3> weights{*projection_weights[0], *projection_weights[1], *projection_weights[2]};
        HostExpertMath::graph_requirements(std::span{weights}.first(count), device, rows, routes, tiles, overlap,
                                           *host_activation, *result);
    }
    return true;
}

} // namespace tyloi::cuda

namespace tyloi::ops {

std::shared_ptr<const FusedMoe> Ffn::prepare_moe(std::span<const Tensor>, const Tensor&, const Tensor&, std::int64_t,
                                                 const MoeRouting&, std::span<const Tensor>, const Tensor&,
                                                 const Tensor&, const ExpertSpec&) {
    return {};
}
namespace {

using DenseTensor = ::tyloi::DenseTensor;

struct IndexedExperts : cuda::RoutedGraphStage {
    std::array<const GgmlExpertBank*, 3> ggml{};
    bool split_activation = true;

    bool bind_eager_images(const weights::ExpertRows& rows) {
        if (rows.groups.empty())
            return false;
        const auto context = cuda::default_context(banks[0]->target.index);
        // Preserve at least half of the transient workspace for activations, as
        // in the bounded wave scheduler. Larger sets use its tiled execution.
        auto room = (context->available_memory() + context->reusable_workspace_bytes()) / 2;
        for (const auto& group : rows.groups) {
            for (const auto* bank : std::span{banks}.first(count)) {
                if (bank->resident_addresses.defined())
                    continue;
                if (!bank->cache || !bank->valid())
                    return false;
                const auto bytes = bank->bytes(group.expert);
                if (bytes > room)
                    return false;
                room -= bytes;
            }
            selected.push_back(group.expert);
        }
        workspace = std::make_shared<cuda::RoutedImageWorkspace>();
        for (std::size_t i = 0; i < count; ++i) {
            const auto& bank = *banks[i];
            if (bank.resident_addresses.defined()) {
                addresses[i] = bank.resident_addresses;
                continue;
            }
            auto& bound = workspace->images[i];
            bound = bank.cache->prepare(bank, selected, nullptr, false);
            bound.wait();
            bound.retire();
            auto table = cuda::zeros({bank.experts}, TensorOptions{}.device(kCPU).dtype(kInt64));
            for (std::size_t j = 0; j < selected.size(); ++j)
                table.data_ptr<std::int64_t>()[selected[j]] =
                    reinterpret_cast<std::intptr_t>(bound.images[j].data_ptr());
            addresses[i] = table.to(bank.target);
        }
        return true;
    }

    weights::ExpertRows index_routes(const DenseTensor& ids, bool publish = false) {
        std::optional<weights::ExpertAddressSnapshot> snapshot;
        if (capturing && resident_table) {
            snapshot.emplace(weights::ExpertAddressSnapshot{
                resident_table->mapped_views<std::uint64_t>(), resident_addresses[0].data_ptr<std::uint64_t>(),
                resident_table->mapped_upload_ready(), resident_table->mapped_generation(),
                resident_generations.data_ptr<std::uint64_t>(), publish ? mapped_ids : nullptr,
                publish ? gate_up_ready->route_flag() : nullptr, publish ? cpu_clock() : nullptr});
        }
        return weights::group_expert_rows(ids, banks[0]->experts, true, nullptr, snapshot ? &*snapshot : nullptr);
    }
};

std::shared_ptr<IndexedExperts>
stage_experts(cuda::DecodeWindow* recording, std::span<const Tensor> gate_up, const Tensor& down,
              const DenseTensor& ids, int row_offset, int row_total, std::int64_t visit = 0, std::int64_t visits = 1,
              bool overlap_resident = true, const DenseTensor* cpu_input = nullptr,
              std::optional<weights::ExpertRows>* indexed = nullptr,
              std::optional<cuda::HostExpertActivation> host_activation = std::nullopt) {
    const std::array<Tensor, 3> projections{gate_up[0], gate_up.size() == 2 ? gate_up[1] : down, down};
    std::array<const weights::RoutedExpertBank*, 3> banks{};
    std::array<const GgmlExpertBank*, 3> ggml{};
    for (std::size_t role = 0; role < banks.size(); ++role) {
        banks[role] = weights::expert_images(projections[role], ids.device());
        ggml[role] = projections[role].representation<GgmlExpertBank>();
        if (!banks[role])
            throw std::invalid_argument("routed graph requires expert image storage");
    }
    const auto selected_banks = std::span{banks}.first(gate_up.size() + 1);
    if (!recording) {
        for (std::size_t role = 0; role < selected_banks.size(); ++role)
            if (!cuda::supports_indexed_experts(projections[role], ids.size(0), ids.size(1)))
                return {};
        auto stage = std::make_shared<IndexedExperts>();
        stage->banks = banks;
        stage->count = selected_banks.size();
        stage->ggml = ggml;
        stage->projections = projections;
        stage->bind_resident_views();
        return stage;
    }
    auto& window = *recording;
    const auto& mode = cuda::Executor::current_ffn();
    auto& registry = cuda::RoutedGraphRegistry::of(window);
    auto stage = registry.acquire<IndexedExperts>(banks, mode.tile, visit, [&](auto workspace) {
        const cuda::ResidentAllocationScope fixed;
        auto stage = std::make_shared<IndexedExperts>();
        stage->ggml = ggml;
        stage->split_activation = overlap_resident;
        const bool overlap =
            overlap_resident && cuda::options::routed_resident_overlap() &&
            std::ranges::all_of(std::span{projections}.first(selected_banks.size()), [&](const auto& weight) {
                return cuda::supports_indexed_expert_mask(weight, ids.size(0), ids.size(1));
            });
        stage->initialize(window, projections, selected_banks.size(), ids, row_offset, row_total, mode.tile, mode.tiles,
                          visit, visits, std::move(workspace), true, overlap ? 3 * sizeof(std::uint64_t) : 0, overlap);
        if (!stage->uses_staging())
            return stage;
        if (cpu_input && host_activation)
            cuda::HostExpertMath::attach(*stage, window, *cpu_input, *host_activation);
        return stage;
    });
    if (stage->split_activation != overlap_resident)
        throw std::logic_error("routed graph activation partition capability changed");
    if (!stage->uses_staging())
        return stage;
    if (stage->host_ids.sizes() != ids.sizes() || stage->host_ids.scalar_type() != ids.scalar_type() ||
        stage->row_offset != row_offset || stage->row_total != row_total || stage->visits != visits)
        throw std::logic_error("streamed expert graph geometry changed");
    stage->begin(window, ids);
    if (stage->capturing && stage->resident_addresses[0].defined() &&
        cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
        static std::atomic_flag reported{};
        if (!reported.test_and_set(std::memory_order_relaxed))
            std::fprintf(stderr, "native_routed_resident_overlap actual_match=1 rows=%lld roles=%zu masked=1\n",
                         static_cast<long long>(ids.size(0)), stage->count);
    }
    const auto stream = cuda::current_stream(ids.get_device());
    auto& copy = *stage->workspace->copy;
    const auto publish_indexed = [&] { indexed->emplace(stage->index_routes(ids, true)); };
    cuda::HostExpertMath::publish_routes(*stage, ids, cpu_input,
                                         indexed ? std::function<void()>(publish_indexed) : std::function<void()>{});
    // Submit the route publication before forking the branch that waits for
    // the host to acknowledge those routes.
    if (stage->capturing && !copy.use_dma) {
        // Only reuse views whose preparation precedes the copy-stream fork.
        // Other publication paths prepare them later and retain the host map.
        const auto prepared = indexed && indexed->has_value() && stage->resident_addresses[0].defined()
                                  ? std::span{stage->resident_addresses}.first(stage->count)
                                  : std::span<DenseTensor>{};
        stage->record_copies(ids, stream.stream(), {}, {}, prepared);
    }
    return stage;
}

DenseTensor indexed_pairs(IndexedExperts& stage, const weights::ExpertRows& rows, const DenseTensor& input,
                          const std::function<DenseTensor(const DenseTensor&, const DenseTensor&)>& activate,
                          cuda::DecodeWindow* window, SiTUGating situ = {}) {
    const auto mark = [window](const char* name) {
        if (window)
            window->mark_current(name);
    };
    const cuda::ProjectionInputScope prepared_input(input);
    const auto down = stage.count - 1;
    const auto* down_image = stage.ggml[down] ? &stage.ggml[down]->image : nullptr;
    const auto project = [&](const auto& tables, std::size_t role, const DenseTensor& source) {
        return cuda::project_indexed_experts(stage.projections[role], tables[role], rows, source);
    };
    const auto gate_up = [&](const auto& tables) {
        const auto gate = project(tables, 0, input);
        const auto up = stage.count == 3 ? project(tables, 1, input) : DenseTensor{};
        const auto packed =
            down_image && stage.count == 2 && situ.beta > 0
                ? cuda::gguf::try_prepare_indexed_situ_input(*down_image, gate, situ.beta, situ.linear_beta)
                : DenseTensor{};
        return std::pair{packed.defined() ? DenseTensor{} : activate(gate, up), packed};
    };
    const auto project_down = [&](const auto& tables, const auto& activation) {
        if (!activation.second.defined())
            return project(tables, down, activation.first);
        auto pairs = cuda::empty({rows.tokens, rows.routes, down_image->out}, input.options().dtype(kFloat32));
        cuda::gguf::project_indexed_down(*down_image, tables[down], rows, activation.second, pairs, false);
        return pairs;
    };
    DenseTensor resident_pairs, streamed_pairs;
    std::pair<DenseTensor, DenseTensor> activation;
    return cuda::execute_routed_moe(
        [&] {
            if (!stage.resident_addresses[0].defined())
                return;
            mark("hot_begin");
            const auto hidden = gate_up(stage.resident_addresses);
            mark("resident_gate_up_end");
            resident_pairs = project_down(stage.resident_addresses, hidden);
            mark("resident_down_end");
        },
        [&](weights::RoutedPhase phase) {
            stage.join_phase(phase, rows.device_ids);
            if (phase == weights::RoutedPhase::gate_up) {
                if (stage.count == 3)
                    stage.snapshot_gate_up(rows.device_ids);
                else
                    stage.snapshot(0, rows.device_ids);
                mark("stream_gate_up_join");
            } else {
                stage.snapshot(down, rows.device_ids);
                mark("stream_down_join");
            }
        },
        [&] { activation = gate_up(stage.addresses); },
        [&] {
            streamed_pairs = project_down(stage.addresses, activation);
            mark("stream_down_end");
        },
        [&] {
            // Both projections return zero for absent addresses. Complete-expert
            // masks partition router slots, so each slot contributes exactly once.
            auto result = resident_pairs.defined() ? (resident_pairs + streamed_pairs).contiguous() : streamed_pairs;
            cuda::HostExpertMath::merge(stage, result);
            return result;
        });
}

DenseTensor project_rows(const DenseTensor& input, const Tensor& weight, std::int64_t rows) {
    if (rows <= 0 || input.size(0) <= rows)
        return ::tyloi::ops::project(input, weight).dense();
    std::vector<DenseTensor> parts;
    parts.reserve(static_cast<std::size_t>((input.size(0) + rows - 1) / rows));
    for (std::int64_t start = 0; start < input.size(0); start += rows) {
        const auto count = std::min(rows, input.size(0) - start);
        parts.push_back(::tyloi::ops::project(input.narrow(0, start, count), weight).dense());
    }
    return ::tyloi::cuda::cat(parts, 0);
}

template <class Work> DenseTensor tiled_rows(const DenseTensor& source, std::int64_t rows, Work work) {
    auto& executor = cuda::Executor::current();
    auto* window = cuda::DecodeWindow::recording();
    const int previous_profile_tile = window ? window->set_profile_tile(-1) : -1;
    auto& mode = executor.mode().ffn;
    struct TileScope {
        cuda::FfnMode& mode;
        int tile, tiles;
        cuda::DecodeWindow* window;
        int profile_tile;
        ~TileScope() {
            mode.tile = tile;
            mode.tiles = tiles;
            if (window)
                window->set_profile_tile(profile_tile);
        }
    } scope{mode, mode.tile, mode.tiles, window, previous_profile_tile};
    mode.tiles = static_cast<int>((source.size(0) + rows - 1) / rows);
    std::vector<DenseTensor> output;
    output.reserve(static_cast<std::size_t>(mode.tiles));
    for (std::int64_t start = 0; start < source.size(0); start += rows) {
        mode.tile = static_cast<int>(start / rows);
        if (window)
            window->set_profile_tile(mode.tile);
        auto tile_mode = cuda::Executor::current_ffn();
        tile_mode.tile = mode.tile;
        tile_mode.tiles = mode.tiles;
        auto tile_scope = executor.enter(tile_mode);
        const auto count = std::min(rows, source.size(0) - start);
        output.push_back(work(source.narrow(0, start, count).contiguous(), start));
    }
    return output.size() == 1 ? std::move(output.front()) : ::tyloi::cuda::cat(output, 0);
}

} // namespace

DenseTensor routed_graph_pairs(std::span<const Tensor> gate_up, const Tensor& down, const DenseTensor& ids,
                               const DenseTensor& input,
                               const std::function<DenseTensor(const DenseTensor&, const DenseTensor&)>& activate,
                               int row_offset, int row_total, std::int64_t visit, std::int64_t visits, SiTUGating situ,
                               bool split_activation, std::optional<cuda::HostExpertActivation> host_activation) {
    auto* window = cuda::DecodeWindow::recording();
    if (!window || gate_up.empty() || !weights::expert_images(gate_up[0], input.device()) ||
        !cuda::routed_graph_requirements(gate_up, down, std::nullopt, input.device(), ids.size(0), ids.size(1), 1,
                                         nullptr, host_activation))
        return {};
    const cuda::ProjectionInputScope prepared_input(input);
    const auto stage = stage_experts(window, gate_up, down, ids, row_offset, row_total, visit, visits, split_activation,
                                     host_activation ? &input : nullptr, nullptr, host_activation);
    cuda::prepare_routed_stage(*window, stage);
    cuda::warmup_routed_stage(*stage);
    const auto rows = stage->index_routes(ids);
    return indexed_pairs(*stage, rows, input, activate, window, situ);
}

DenseTensor routed_prefill_pairs(const Tensor& gate_up, const Tensor& down, const weights::ExpertRows& rows,
                                 const DenseTensor& input,
                                 const std::function<DenseTensor(const DenseTensor&)>& activate) {
    return cuda::project_prefill_experts(
        std::span{&gate_up, 1}, down, rows, input,
        [&](const DenseTensor& values, const DenseTensor&) { return activate(values); });
}

DenseTensor routed_activated_pairs(std::span<const Tensor> gate_up, const Tensor& down, const DenseTensor& ids,
                                   const DenseTensor& input,
                                   const std::function<DenseTensor(const DenseTensor&, const DenseTensor&)>& activate,
                                   int row_offset, int row_total, std::int64_t visit, std::int64_t visits,
                                   bool complete_intermediates) {
    if (gate_up.empty() || gate_up.size() > 2 || !down || !activate || input.dim() != 2 || ids.dim() != 2 ||
        input.size(0) != ids.size(0) || input.size(0) > INT_MAX || row_offset < 0 || row_total < 0 ||
        row_offset > row_total || input.size(0) > row_total - row_offset || visit < 0 || visits <= 0 || visit >= visits)
        throw std::invalid_argument("invalid activated routed projection geometry");
    if (!weights::expert_images(down, input.device()) ||
        std::ranges::any_of(gate_up, [&](const auto& bank) { return !weights::expert_images(bank, input.device()); }))
        return {};
    auto pairs = routed_graph_pairs(gate_up, down, ids, input, activate, row_offset, row_total, visit, visits, {},
                                    !complete_intermediates);
    if (pairs.defined())
        return pairs;

    const auto rows = weights::group_expert_rows(ids, down.size(0));
    if (!complete_intermediates)
        pairs = cuda::project_prefill_experts(gate_up, down, rows, input, activate);
    if (!pairs.defined()) {
        const auto project = cuda::Executor::current().projector(cuda::Executor::current_ffn());
        auto left = project.run(gate_up[0], input, rows);
        auto right = gate_up.size() == 2 ? project.run(gate_up[1], input, rows) : DenseTensor{};
        auto hidden = activate(left, right);
        left = {};
        right = {};
        pairs = project.run(down, std::move(hidden), rows);
    }
    weights::observe_expert_routes(gate_up, down, input.device(), rows.host_ids.to(kInt32), row_offset, row_total,
                                   false, visit, visits);
    return pairs;
}

ScalarType Ffn::input_type(const Tensor& bank, ScalarType input) {
    (void)input;
    if (!bank)
        throw std::invalid_argument("CUDA FFN input type requires an expert bank");
    // CUDA expert kernels consume their selected input in F16.  The model
    // performs this conversion before constructing ExpertBatch.
    return kFloat16;
}

Tensor Ffn::project(const Tensor& input_tensor, const Tensor& weight, std::int64_t projection_rows) {
    const auto& input = input_tensor.dense();
    if (!input.defined() || !weight || input.dim() < 2 || input.size(0) <= 0 || input.size(-1) <= 0)
        throw std::invalid_argument("CUDA FFN projection requires a nonempty input with a feature axis");
    std::optional<MfqCudaGuard> device_guard;
    device_guard.emplace(input.device());
    auto project = [&](const DenseTensor& rows, std::int64_t = 0) {
        return project_rows(rows, weight, projection_rows);
    };
    const auto& mode = cuda::Executor::current_ffn();
    DenseTensor result = mode.batch_serial && input.size(0) > 1
                             ? tiled_rows(input, cuda::options::continuous_ffn_tile(), project)
                             : project(input);
    return std::make_shared<DenseTensor>(std::move(result));
}

SelectedExperts hash_route(const Tensor& logits_tensor, const Tensor& table_tensor, const Tensor& token_ids_tensor,
                           double scale) {
    const auto& logits = logits_tensor.dense();
    const auto& table = table_tensor.dense();
    const auto& token_ids = token_ids_tensor.dense();
    if (!logits.defined() || !table.defined() || !token_ids.defined() || !logits.is_cuda() ||
        (token_ids.scalar_type() != kInt32 && token_ids.scalar_type() != kInt64) || token_ids.numel() <= 0 ||
        table.device() != logits.device() || token_ids.device() != logits.device())
        throw std::invalid_argument("hash routing requires CUDA logits and token ids");
    std::optional<MfqCudaGuard> device_guard;
    device_guard.emplace(logits.device());
    auto ids = table.index_select(0, token_ids.reshape({-1}).to(logits.device(), kInt64)).to(kInt32).contiguous();
    auto weights = moe_sqrtsoftplus_weights_cuda(logits.contiguous(), ids, 1e-20, scale);
    return {std::make_shared<DenseTensor>(std::move(ids)), std::make_shared<DenseTensor>(std::move(weights))};
}

Tensor Ffn::routed_shared(const Tensor& input_tensor, const Tensor& route_weights_tensor, weights::ExpertBatch& batch,
                          std::span<const Tensor> shared_gate_up, const Tensor& shared_down,
                          const Tensor& gate_input_tensor, const Tensor& gate_weight, const ExpertSpec& spec,
                          std::int64_t projection_rows) {
    if (!batch.impl_)
        throw std::invalid_argument("expert batch has been moved");
    if (spec.activation != MlpActivation::silu_gated || spec.swiglu_limit != 0)
        throw std::invalid_argument("CUDA routed shared fusion supports only SwiGLU");
    if (shared_gate_up.size() != 2 || !shared_gate_up[0] || !shared_gate_up[1] || !shared_down || !gate_weight)
        throw std::invalid_argument("incomplete routed shared projections");
    const auto& input = input_tensor.dense();
    const auto& route_weights = route_weights_tensor.dense();
    const auto& gate_input = gate_input_tensor.dense();
    auto& b = *batch.impl_;
    const auto& ids = b.ids.dense();
    if (!input.is_cuda() || input.dim() != 2 || input.scalar_type() != kFloat16 || !input.is_contiguous() ||
        !gate_input.is_cuda() || gate_input.dim() != 2 || gate_input.scalar_type() != kFloat16 ||
        !input_tensor.same_view(gate_input_tensor) || gate_input.size(0) != input.size(0) ||
        gate_input.size(1) != input.size(1) || route_weights.dim() != 2 || route_weights.scalar_type() != kFloat32 ||
        route_weights.sizes() != ids.sizes() || ids.dim() != 2 ||
        (ids.scalar_type() != kInt32 && ids.scalar_type() != kInt64) || ids.size(0) != input.size(0) ||
        shared_down.dim() != 2 || shared_gate_up[0].dim() != 2 || shared_gate_up[1].dim() != 2 ||
        gate_weight.dim() != 2 || gate_weight.size(0) != 1 || gate_weight.size(1) != gate_input.size(1))
        throw std::invalid_argument("routed shared geometry mismatch");
    // This fusion uses the same F16 source for shared projections and the scalar gate.
    if (b.gate_up_weights.empty() || b.gate_up_weights.size() > 2 || !b.down_weight)
        throw std::invalid_argument("routed shared fusion requires Gate/Up and Down banks");
    std::optional<MfqCudaGuard> device_guard;
    device_guard.emplace(input.device());

    auto& executor = cuda::Executor::current();
    auto run = [&](weights::ExpertBatch::Impl& selected, const DenseTensor& source, const DenseTensor& weights,
                   const DenseTensor& shared_source, const DenseTensor& selected_ids) {
        const cuda::ProjectionInputScope prepared_input(source);
        std::shared_ptr<IndexedExperts> streamed;
        std::optional<weights::ExpertRows> indexed_rows;
        auto* window = cuda::DecodeWindow::recording();
        TqMoeBanks::PreparedGraph prepared_graph;
        if (!selected.route.prefill) {
            if (selected.indexed_images) {
                streamed = stage_experts(
                    window, selected.gate_up_weights, selected.down_weight, selected_ids,
                    static_cast<int>(selected.route.row_offset), static_cast<int>(selected.route.row_total), 0, 1, true,
                    &source, &indexed_rows,
                    cuda::HostExpertActivation{MlpActivation::silu_gated, 0, cuda::SwiGluExpression::sigmoid_product});
                if (window)
                    cuda::prepare_routed_stage(*window, streamed);
                else if (streamed && !streamed->addresses[0].defined()) {
                    selected.ready();
                    if (!selected.indexed_rows || !streamed->bind_eager_images(*selected.indexed_rows))
                        streamed.reset();
                }
            } else if (window && selected.tq.gate && selected.tq.slices.empty()) {
                prepared_graph =
                    selected.tq.prepare_graph(*executor.tq(), source, selected_ids, weights, 0, *window,
                                              selected.route.row_offset, selected.route.row_total, false, spec.fixed);
            }
        }

        if (window)
            window->mark_current("routed_stage_end");
        auto shared_expert = cuda::MoeSharedExpert(shared_gate_up[0], shared_gate_up[1], shared_down, gate_weight);
        shared_expert.numeric_scale = spec.shared_scale;
        const auto shared_input =
            streamed ? shared_expert.prepare_indexed_input(selected.gate_up_weights, source, projection_rows)
                     : DenseTensor{};
        if (window)
            window->mark_current("shared_input_end");
        if (shared_input.defined() && streamed->capturing && cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
            static std::atomic<bool> reported[2]{};
            if (!reported[source.size(0) > 1].exchange(true))
                std::fprintf(stderr, "native_shared_indexed_input rows=%lld captured=1\n",
                             static_cast<long long>(source.size(0)));
        }
        const bool reduce_pairs = streamed && selected.ggml && !selected.tq.gate;
        const auto* scalar = gate_weight.representation<DenseTensor>();
        const auto gate_fused = cuda::options::shared_gate_fused();
        // The reduction consumes the original activation. An interleaved
        // projection can prepare its own input and still fuse the gate.
        bool defer_gate =
            reduce_pairs && !spec.shared_scale && shared_source.dim() == 2 && shared_source.scalar_type() == kFloat16 &&
            shared_source.sizes() == source.sizes() && shared_source.device() == source.device() &&
            shared_source.size(0) > 0 && shared_source.size(0) <= 32 &&
            (projection_rows <= 0 || shared_source.size(0) <= projection_rows) && (!gate_fused || *gate_fused) &&
            cuda::env_flag("TYLOINFER_MOE_FUSED_SHARED_REDUCE", true) && scalar && !scalar->is_encoded() &&
            scalar->scalar_type() == kFloat32 && scalar->is_contiguous() && scalar->dim() == 2 &&
            scalar->size(0) == 1 && scalar->size(1) == shared_source.size(1) && scalar->device() == source.device() &&
            shared_source.is_contiguous() && shared_source.size(1) == selected.down_weight.size(1);
        const auto project_shared = [&] {
            if (!defer_gate)
                return shared_expert.forward(shared_source, projection_rows, shared_input);
            auto projector = executor.projector(cuda::Executor::current_ffn());
            auto output = shared_expert.unscaled(projector, shared_source, shared_input);
            if (output.is_contiguous() && output.sizes() == shared_source.sizes() &&
                output.device() == source.device() &&
                (output.scalar_type() == kFloat16 || output.scalar_type() == kFloat32))
                return output;
            defer_gate = false;
            return shared_expert.scale_output(projector, shared_source, output);
        };
        DenseTensor shared;
        std::optional<cuda::SideBranch::Scope> shared_branch;
        if (window && !selected.route.prefill &&
            window->allows_managed_branches(executor.options().projection.parallel) &&
            shared_down.device() == source.device() && gate_weight.device() == source.device() &&
            std::all_of(shared_gate_up.begin(), shared_gate_up.end(),
                        [&](const Tensor& weight) { return weight.device() == source.device(); })) {
            auto& branch = executor.branches().side(source.get_device());
            auto pool = branch.pool();
            window->prepare_branch_stream(branch.stream(), pool);
            branch.retain_pool(pool);
            shared_branch.emplace(branch, cuda::current_stream(source.get_device()));
            shared = shared_branch->submit([&](const cuda::StreamHandle& stream) {
                const auto address = reinterpret_cast<std::uintptr_t>(stream.stream());
                const auto owner = stream.lifetime();
                shared_source.record_stream(address, owner);
                if (shared_input.defined())
                    shared_input.record_stream(address, owner);
                for (const auto& weight : shared_gate_up)
                    weight.record_stream(address, owner);
                shared_down.record_stream(address, owner);
                gate_weight.record_stream(address, owner);
                return project_shared();
            });
        } else {
            shared = project_shared();
        }
        const auto join_shared = [&] {
            if (!shared_branch)
                return;
            // These main-stream timestamps measure only the exposed join wait.
            window->mark_current("shared_join_begin");
            shared_branch->join(shared);
            window->mark_current("shared_join_end");
            shared_branch.reset();
            if (cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
                cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
                TYLOINFER_NATIVE_CUDA_CHECK(
                    cudaStreamIsCapturing(cuda::current_stream(source.get_device()).stream(), &capture));
                static std::atomic<bool> reported[2]{};
                if (capture != cudaStreamCaptureStatusNone && !reported[source.size(0) > 1].exchange(true))
                    std::fprintf(stderr, "native_shared_stream actual_match=1 rows=%lld fork_join=1 captured=1\n",
                                 static_cast<long long>(source.size(0)));
            }
        };
        if (streamed) {
            cuda::warmup_routed_stage(*streamed);
            if (!indexed_rows)
                indexed_rows.emplace(streamed->index_routes(selected_ids));
        } else {
            selected.ready();
        }
        auto project = executor.projector(cuda::Executor::current_ffn());
        DenseTensor routed;
        bool shared_added = false;
        if (selected.tq.gate) {
            routed = executor.profiler().measure("tq.moe", [&] {
                if (prepared_graph)
                    return prepared_graph();
                return project.run(selected.tq, source, selected_ids, weights, 0, selected.route.row_offset,
                                   selected.route.row_total, cuda::Executor::current_ffn().batch_serial,
                                   selected.route.prefill, selected.route_readback.get(), spec.indexed_down,
                                   spec.indexed_short, spec.stage_indexed_jobs);
            });
        } else {
            const auto expert = [&](const Tensor& bank, DenseTensor value, std::size_t index) {
                if (streamed) {
                    streamed->snapshot(index, indexed_rows->device_ids);
                    return cuda::project_indexed_experts(bank, streamed->addresses[index], *indexed_rows, value);
                }
                if (selected.indexed_rows)
                    return project.run(bank, std::move(value), *selected.indexed_rows);
                if (selected.down)
                    return project.run(bank, std::move(value), selected.route);
                return project.run(bank, std::move(value), selected_ids);
            };
            const auto width = selected.down_weight.size(2);
            if (reduce_pairs) {
                const auto mark = [window](const char* name) {
                    if (window)
                        window->mark_current(name);
                };
                const auto down = streamed->count - 1;
                const auto& down_bank = streamed->ggml[down]->image;
                const bool overlap = streamed->resident_addresses[0].defined();
                const auto shape = {indexed_rows->tokens, indexed_rows->routes, down_bank.out};
                const auto options = source.options().dtype(kFloat32);
                auto values = cuda::empty(shape, options);
                DenseTensor activation;
                const bool paired = selected.gate_up_weights.size() == 2;
                const auto& gate_bank = streamed->ggml[0]->image;
                const auto& up_bank = streamed->ggml[1]->image;
                const auto gate_input = paired ? cuda::gguf::prepare_indexed_input(gate_bank, source) : DenseTensor{};
                const auto up_input = paired ? cuda::gguf::prepare_indexed_input(up_bank, source) : DenseTensor{};
                mark("routed_input_end");
                const auto gate_up = [&](const auto& tables) {
                    if (paired) {
                        if (spec.gate_up) {
                            auto result = spec.gate_up(selected.gate_up_weights[0], selected.gate_up_weights[1],
                                                       selected.down_weight, tables[0], tables[1], *indexed_rows,
                                                       gate_input, up_input);
                            if (result.defined())
                                return result;
                        }
                        return cuda::gguf::project_indexed_gate_up(gate_bank, up_bank, down_bank, tables[0], tables[1],
                                                                   *indexed_rows, gate_input, up_input);
                    }
                    const auto gu =
                        cuda::project_indexed_experts(selected.gate_up_weights[0], tables[0], *indexed_rows, source);
                    return cuda::gguf::prepare_indexed_swiglu_input(down_bank, gu);
                };
                const auto project_down = [&](const DenseTensor& addresses, const DenseTensor& input, bool preserve) {
                    if (spec.down && spec.down(selected.down_weight, addresses, *indexed_rows, input, values, preserve))
                        return;
                    cuda::gguf::project_indexed_down(down_bank, addresses, *indexed_rows, input, values, preserve);
                };
                routed = cuda::execute_routed_moe(
                    [&] {
                        if (!overlap)
                            return;
                        mark("hot_begin");
                        const auto hidden = gate_up(streamed->resident_addresses);
                        mark("resident_gate_up_end");
                        project_down(streamed->resident_addresses[down], hidden, false);
                        mark("resident_down_end");
                    },
                    [&](weights::RoutedPhase phase) {
                        streamed->join_phase(phase, indexed_rows->device_ids);
                        if (phase == weights::RoutedPhase::gate_up) {
                            if (paired) {
                                streamed->snapshot_gate_up(indexed_rows->device_ids);
                                mark("stream_gate_up_join");
                            } else
                                streamed->snapshot(0, indexed_rows->device_ids);
                        } else {
                            streamed->snapshot(down, indexed_rows->device_ids);
                            mark("stream_down_join");
                        }
                    },
                    [&] { activation = gate_up(streamed->addresses); },
                    [&] {
                        project_down(streamed->addresses[down], activation, overlap);
                        mark("stream_down_end");
                    },
                    [&] {
                        const auto route_weights = weights.contiguous();
                        // The F32 shared branch used to materialize both the F16
                        // routed result and its F32 cast before adding. Keep both
                        // F16 rounding boundaries inside the ordered reducer.
                        const bool shared_f32 =
                            defer_gate ||
                            (indexed_rows->tokens == 1 && cuda::env_flag("TYLOINFER_MOE_FUSED_SHARED_REDUCE", true) &&
                             source.scalar_type() == kFloat16 && shared.scalar_type() == kFloat32 &&
                             shared.dim() == 2 && shared.size(0) == indexed_rows->tokens &&
                             shared.size(1) == down_bank.out && shared.is_contiguous() &&
                             shared.device() == source.device());
                        auto result = cuda::empty({indexed_rows->tokens, down_bank.out},
                                                  shared_f32 ? source.options().dtype(kFloat32) : source.options());
                        const auto stream = cuda::current_stream(result.get_device());
                        shared_added =
                            shared_f32 || (cuda::env_flag("TYLOINFER_MOE_FUSED_SHARED_REDUCE", false) &&
                                           source.scalar_type() == kFloat16 && shared.scalar_type() == kFloat16 &&
                                           shared.sizes() == result.sizes() && shared.is_contiguous() &&
                                           shared.device() == result.device());
                        if (shared_added) {
                            join_shared();
                            shared.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
                        }
                        const auto* host = cuda::HostExpertMath::join(*streamed, stream.stream());
                        if (defer_gate)
                            reduce_gated_experts_cuda(shared_source, *scalar, shared, values, route_weights, result,
                                                      host ? host->mapped_values : nullptr,
                                                      host ? host->joined_masks() : nullptr);
                        else if (shared_f32)
                            cuda::gguf::reduce_moe_output_shared_f32(
                                values.data_ptr<float>(), route_weights.data_ptr<float>(), indexed_rows->tokens,
                                indexed_rows->routes, down_bank.out, result.data_ptr<float>(), shared.data_ptr<float>(),
                                host ? host->mapped_values : nullptr, host ? host->joined_masks() : nullptr,
                                stream.stream());
                        else
                            cuda::gguf::reduce_moe_output(
                                values.data_ptr<float>(), route_weights.data_ptr<float>(), indexed_rows->tokens,
                                indexed_rows->routes, down_bank.out, true, result.data_ptr(),
                                host ? host->mapped_values : nullptr, host ? host->joined_masks() : nullptr, nullptr,
                                stream.stream(), nullptr, shared_added ? shared.data_ptr() : nullptr);
                        mark("routed_reduce_end");
                        return result;
                    });
            } else {
                DenseTensor pairs;
                const auto activate = [&](const DenseTensor& left, const DenseTensor& right) {
                    const auto gate = right.defined() ? left : left.narrow(-1, 0, width);
                    const auto up = right.defined() ? right : left.narrow(-1, width, width);
                    return cuda::expert_activation(MlpActivation::silu_gated, gate, up, 0,
                                                   cuda::SwiGluExpression::sigmoid_product);
                };
                if (streamed)
                    pairs = indexed_pairs(*streamed, *indexed_rows, source, activate, window);
                else if (selected.indexed_rows)
                    pairs = cuda::project_prefill_experts(selected.gate_up_weights, selected.down_weight,
                                                          *selected.indexed_rows, source, activate, 0.0);
                if (!pairs.defined()) {
                    auto gu = expert(selected.gate_up_weights[0], source, 0);
                    if (selected.gate_up_weights.size() == 2)
                        gu = cuda::cat({gu, expert(selected.gate_up_weights[1], source, 1)}, -1);
                    auto gate = gu.narrow(-1, 0, width), up = gu.narrow(-1, width, width);
                    auto activation = cuda::expert_activation(MlpActivation::silu_gated, gate, up, 0,
                                                              cuda::SwiGluExpression::sigmoid_product);
                    pairs = expert(selected.down_weight, std::move(activation), selected.gate_up_weights.size());
                }
                routed = moe_weighted_reduce_cuda(std::move(pairs), weights);
            }
        }
        join_shared();
        selected.retire();
        return shared_added ? routed : (routed + shared).contiguous();
    };

    const auto& mode = cuda::Executor::current_ffn();
    if (!mode.batch_serial || input.size(0) <= 1) {
        return std::make_shared<DenseTensor>(run(b, input, route_weights, gate_input, ids));
    }
    auto output = tiled_rows(
        input, cuda::routed_graph_tile_rows(b.down_weight), [&](const DenseTensor& source, std::int64_t start) {
            const auto count = source.size(0);
            auto tile_ids = ids.narrow(0, start, count).contiguous();
            std::optional<weights::ExpertBatch> tile;
            if (b.down || b.tq.gate || b.ggml || b.indexed_images)
                tile.emplace(b.gate_up_weights, b.down_weight, Tensor{tile_ids}, b.route.row_offset + start,
                             b.route.row_total, b.activation, b.route.prefill);
            return run(tile ? *tile->impl_ : b, source, route_weights.narrow(0, start, count).contiguous(),
                       gate_input.narrow(0, start, count).contiguous(), tile_ids);
        });
    return std::make_shared<DenseTensor>(std::move(output));
}

} // namespace tyloi::ops
