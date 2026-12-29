#include "prefill.h"
#include "routed.h"
#include "engine/backends/cuda/executor/routed_prefill.h"
#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/backends/cuda/native/profile.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/ops/projection/tq/layout.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"

#include <cstdio>
#include <climits>
#include <cstring>
#include <limits>

namespace tq_ops {
namespace {
enum class Math { indexed, single, long_expert, fused, gemm, compact };
struct Tile {
    Math kind;
    std::size_t first, count, capacity;
    tyloi::DenseTensor activations;
    LongExpertActivation long_activation;
};
std::int64_t allocation_size(std::size_t bytes) {
    if (bytes > std::size_t(std::numeric_limits<std::int64_t>::max()))
        throw std::overflow_error("TQ prefill workspace exceeds tensor size range");
    return static_cast<std::int64_t>(bytes);
}
} // namespace

tyloi::DenseTensor prefill_pairs(TqExec& exec, const TqMoeBanks& banks, const tyloi::DenseTensor& input,
                                 const tyloi::DenseTensor& ids, std::span<const std::int64_t> experts,
                                 const std::vector<std::vector<std::int64_t>>& slots, float limit, bool partitioned,
                                 CudaProfiler* profiler, tyloi::cuda::RoutedPrefillStats* execution_stats,
                                 tyloi::ops::ExpertIndexedDown indexed_down,
                                 tyloi::ops::ExpertIndexedShort indexed_short, bool stage_indexed_jobs) {
    using namespace tyloi;
    const auto phase = [&](const char* name, auto&& operation) {
        return profiler ? profiler->measure(name, operation) : operation();
    };
    const auto tokens = ids.size(0), routes = ids.size(1);
    const auto columns = banks.up->input, hidden = banks.up->out, output = banks.down->out;
    const auto type = tq_detail::dtype(input.scalar_type());
    const auto resources = exec.get(input.get_device());
    auto* blas = &resources->blas();
    const auto stream = cuda::current_stream(input.get_device());
    const std::array projections{banks.gate, banks.up, banks.down};
    const std::array storage{banks.gate->cache->expert_images(banks.gate->source_id, input.get_device()),
                             banks.up->cache->expert_images(banks.up->source_id, input.get_device()),
                             banks.down->cache->expert_images(banks.down->source_id, input.get_device())};
    weights::ExpertRows rows{tokens, routes, banks.gate->experts};
    for (std::size_t i = 0; i < experts.size(); ++i)
        rows.groups.push_back({experts[i], 0, static_cast<std::int64_t>(slots[i].size())});
    const auto order = cuda::routed_prefill_order(rows.groups);
    const auto pairs = partitioned ? cuda::zeros({tokens, routes, output}, input.options())
                                   : cuda::empty({tokens, routes, output}, input.options());
    const auto flat_pairs = pairs.reshape({tokens * routes, output});
    const bool single = tokens == 1 && experts.size() == std::size_t(routes) && routes <= 65535;
    const auto route_ids = single ? ids.to(input.device()).to(kInt64).contiguous() : DenseTensor{};
    const bool batch_geometry = type == 0 && output == columns && hidden <= INT_MAX / 2;
    const auto math = [&](std::size_t count) {
        if (single)
            return Math::single;
        if (count < std::size_t(tq_detail::gemm_min_tokens(input.scalar_type())))
            return Math::indexed;
        if (!batch_geometry || count > 256)
            return Math::long_expert;
        if (tokens <= 32 && count <= 128 && resources->prefill_mma())
            return Math::fused;
        return resources->prefill_mma() ? Math::compact : Math::gemm;
    };
    const auto add = engine::prefill_budget_add, mul = engine::prefill_budget_mul;
    const auto max_width = std::size_t(std::max(columns, hidden));
    const auto output_width = std::max(std::size_t(columns), mul(2, std::size_t(hidden)));
    const auto full_decode = mul(std::size_t(columns), mul(std::size_t(hidden), 4));
    const auto decoded_per_expert = std::max(mul(max_width, 2), std::min(std::size_t{128} << 20, full_decode));
    const auto activation_row_bytes = [&](Math kind) {
        return kind == Math::fused ? add(mul(4, max_width), mul(2, std::size_t(hidden)))
                                   : add(mul(2, max_width), mul(4, output_width));
    };
    const auto batch_scratch = [&](std::size_t count, Math kind) {
        const auto capacity = mul(add(count / 16, count % 16 != 0), 16);
        return add(add(mul(capacity, activation_row_bytes(kind)), 32), kind == Math::fused ? 0 : decoded_per_expert);
    };
    // Costs describe live arithmetic, including retained hidden and descriptor
    // planes. Only the common runtime turns these costs into a memory budget.
    const auto scratch = [&](std::size_t count) {
        const auto element = input.element_size();
        auto bytes = mul(count, add(mul(std::size_t(hidden), element),
                                    2 * sizeof(TrellisIndexedWidePairJob) + 4 * sizeof(std::int64_t)));
        if (count >= std::size_t(tq_detail::gemm_min_tokens(input.scalar_type()))) {
            if (batch_geometry) {
                const auto batch_rows = std::min(std::size_t{256}, count);
                bytes = std::max(bytes, batch_scratch(batch_rows, math(batch_rows)));
            }
            if (!batch_geometry || count > 256) {
                const auto decoded =
                    std::max(cuda::tq::projection_scratch_bytes(hidden * 2, columns, count, input.scalar_type()),
                             cuda::tq::projection_scratch_bytes(output, hidden, count, input.scalar_type()));
                const auto widths = add(add(std::size_t(columns), mul(6, std::size_t(hidden))), std::size_t(output));
                const auto live =
                    mul(count, add(mul(widths, std::max(std::size_t{4}, element)), 2 * sizeof(std::int64_t)));
                bytes = std::max(bytes, add(live, decoded));
            }
        }
        return add(bytes, 2 * sizeof(TrellisPrefillMoeJob) + 32);
    };
    std::vector<Tile> tiles;
    std::vector<std::vector<std::int64_t>> wave_slots;
    std::vector<std::int64_t> hidden_offsets, slot_bounds;
    DenseTensor indexed_hidden, decoded;
    std::unique_ptr<TqPrefillPlanLease> plan;
    std::size_t plane_bytes = 0, slots_offset = 0, bounds_offset = 0;
    std::int64_t* bounds = nullptr;
    const auto prepare = [&](const cuda::RoutedPrefillWave& wave) {
        wave_slots.clear();
        hidden_offsets.clear();
        slot_bounds.assign(1, 0);
        std::size_t selected = 0, indexed = 0;
        bool batch_jobs = false;
        for (auto index : wave.indices) {
            wave_slots.push_back(slots[index]);
            selected += slots[index].size();
            hidden_offsets.push_back(static_cast<std::int64_t>(indexed));
            slot_bounds.push_back(static_cast<std::int64_t>(selected));
            const auto kind = math(slots[index].size());
            batch_jobs |= kind == Math::fused || kind == Math::gemm || kind == Math::compact;
            if (kind == Math::indexed || kind == Math::single)
                indexed += slots[index].size();
        }
        bounds = slot_bounds.data();
        if (indexed)
            indexed_hidden = cuda::empty({static_cast<std::int64_t>(indexed), hidden}, input.options());
        if (batch_jobs) {
            plane_bytes = (wave.indices.size() * sizeof(TrellisPrefillMoeJob) + 15) & ~std::size_t{15};
            slots_offset = 2 * plane_bytes;
            bounds_offset = slots_offset + selected * sizeof(std::int64_t);
            const auto plan_bytes = bounds_offset + (wave.indices.size() + 1) * sizeof(std::int64_t);
            plan = std::make_unique<TqPrefillPlanLease>();
            plan->plan = resources->prefill_plan(plan_bytes);
            plan->stream = stream.stream();
            auto* host = plan->plan->host.data_ptr<std::uint8_t>();
            auto* flat_slots = reinterpret_cast<std::int64_t*>(host + slots_offset);
            for (std::size_t i = 0; i < wave_slots.size(); ++i) {
                std::memcpy(flat_slots + bounds[i], wave_slots[i].data(), wave_slots[i].size() * sizeof(std::int64_t));
            }
            std::memcpy(host + bounds_offset, bounds, slot_bounds.size() * sizeof(std::int64_t));
            auto* device = plan->plan->device.data_ptr<std::uint8_t>();
            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(device + slots_offset, flat_slots, plan_bytes - slots_offset,
                                                 cudaMemcpyHostToDevice, stream.stream()));
        }
        std::size_t decoded_bytes = 0;
        for (std::size_t first = 0; first < wave.indices.size();) {
            const auto count = wave_slots[first].size();
            const auto kind = math(count);
            const auto capacity = mul(add(count / 16, count % 16 != 0), 16);
            const bool batch = kind == Math::fused || kind == Math::gemm || kind == Math::compact;
            auto size = std::size_t{1};
            if (batch)
                size = cuda::routed_prefill_tile(rows.groups, wave.indices.subspan(first),
                                                 kind == Math::fused ? 65535 : 16)
                           .size();
            else if (kind != Math::long_expert)
                size = wave.indices.size() - first;
            for (std::size_t i = 1; i < size; ++i)
                if (math(wave_slots[first + i].size()) != kind) {
                    size = i;
                    break;
                }
            Tile tile{kind, first, size, capacity};
            if (batch) {
                const auto activation_rows =
                    kind == Math::compact ? std::size_t(bounds[first + size] - bounds[first]) : mul(capacity, size);
                const auto bytes = add(mul(activation_rows, activation_row_bytes(kind)), 32);
                tile.activations = cuda::empty({allocation_size(bytes)}, input.options().dtype(kUInt8));
                if (kind != Math::fused)
                    decoded_bytes =
                        std::max(decoded_bytes, std::max(mul(size, mul(max_width, 2)),
                                                         std::min(std::size_t{128} << 20, mul(size, full_decode))));
            }
            tiles.push_back(std::move(tile));
            first += size;
        }
        if (decoded_bytes)
            decoded = cuda::empty({allocation_size(decoded_bytes)}, input.options().dtype(kUInt8));
    };
    const auto execute = [&](const cuda::RoutedPrefillWave& wave, std::span<weights::RoutedImages> images, bool down) {
        std::array<std::vector<encoding::TqTensor>, 3> views;
        for (std::size_t role = down ? 2 : 0; role < (down ? 3 : 2); ++role) {
            views[role].reserve(wave.experts.size());
            for (std::size_t i = 0; i < wave.experts.size(); ++i)
                views[role].push_back(projections[role]->cache->view_image(
                    projections[role]->source_id, wave.experts[i], images[down ? 0 : role].images[i]));
        }
        const auto offset = down ? plane_bytes : 0;
        auto* device = plan ? plan->plan->device.data_ptr<std::uint8_t>() : nullptr;
        if (plan) {
            auto* host = plan->plan->host.data_ptr<std::uint8_t>();
            for (std::size_t i = 0; i < wave.experts.size(); ++i) {
                TrellisPrefillMoeJob job{};
                if (down)
                    job.down = cuda::tq::view(views[2][i]);
                else {
                    job.gate = cuda::tq::view(views[0][i]);
                    job.up = cuda::tq::view(views[1][i]);
                }
                job.first = bounds[i];
                job.count = static_cast<int>(wave_slots[i].size());
                std::memcpy(host + offset + i * sizeof(job), &job, sizeof(job));
            }
            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(device + offset, host + offset,
                                                 wave.experts.size() * sizeof(TrellisPrefillMoeJob),
                                                 cudaMemcpyHostToDevice, stream.stream()));
        }
        for (auto& tile : tiles) {
            const auto i = tile.first, count = tile.count;
            const auto* jobs = device ? reinterpret_cast<const TrellisPrefillMoeJob*>(device + offset) + i : nullptr;
            const auto* device_slots = device ? reinterpret_cast<const std::int64_t*>(device + slots_offset) : nullptr;
            if (tile.kind == Math::long_expert) {
                if (down)
                    long_down(views[2][i], tile.long_activation, flat_pairs, blas);
                else
                    tile.long_activation =
                        long_gate_up(views[0][i], views[1][i], wave_slots[i], routes, input, blas, limit);
            } else if (tile.kind == Math::single) {
                // Stable equal-count ordering preserves the router's one-slot
                // per expert layout for the existing tuned vector kernels.
                const auto table = [&](std::size_t role) {
                    return projections[role]->cache->views(projections[role]->source_id, wave.experts.data(),
                                                           views[role], input.get_device());
                };
                if (down) {
                    const auto d = table(2);
                    auto* output_ptr =
                        static_cast<std::uint8_t*>(pairs.data_ptr()) + wave.first * output * input.element_size();
                    tq_detail::status(mfq_tq_routed_down(reinterpret_cast<const TrellisProjectionView*>(d.data_ptr()),
                                                         route_ids.data_ptr<std::int64_t>() + wave.first,
                                                         indexed_hidden.data_ptr(), output_ptr, int(count), int(output),
                                                         int(hidden), type, stream.stream()));
                } else {
                    const auto g = table(0), u = table(1);
                    tq_detail::status(mfq_tq_routed_swiglu(reinterpret_cast<const TrellisProjectionView*>(g.data_ptr()),
                                                           reinterpret_cast<const TrellisProjectionView*>(u.data_ptr()),
                                                           route_ids.data_ptr<std::int64_t>() + wave.first,
                                                           input.data_ptr(), indexed_hidden.data_ptr(), int(count),
                                                           int(hidden), type, limit, stream.stream()));
                }
            } else if (tile.kind == Math::indexed) {
                const auto part = [&](std::size_t role) {
                    return std::span<const encoding::TqTensor>(views[role]).subspan(i, count);
                };
                const std::span<const encoding::TqTensor> empty;
                run_indexed(down ? empty : part(0), down ? empty : part(1), down ? part(2) : empty, wave_slots, i,
                            routes, input, indexed_hidden, pairs, limit, type == 0 && resources->indexed_mma(),
                            std::span<const std::int64_t>(hidden_offsets).subspan(i, count), indexed_down,
                            indexed_short,
                            stage_indexed_jobs && type == 0 && columns == 2048 && hidden == 512 && output == 2048
                                ? resources.get()
                                : nullptr);
            } else if (tile.kind == Math::compact) {
                tq_detail::status(mfq_tq_prefill_moe_compact_phase(
                    jobs, device_slots, reinterpret_cast<const std::int64_t*>(device + bounds_offset) + i,
                    input.data_ptr(), pairs.data_ptr(), int(count), int(tile.capacity), bounds[i],
                    bounds[i + count] - bounds[i], int(columns), int(hidden), int(routes), limit, decoded.data_ptr(),
                    decoded.nbytes(), tile.activations.data_ptr(), tile.activations.nbytes(), down, stream.stream()));
            } else if (tile.kind == Math::gemm) {
                tq_detail::status(mfq_tq_prefill_moe_gemm_phase(
                    jobs, device_slots, input.data_ptr(), pairs.data_ptr(), int(count), int(tile.capacity),
                    int(columns), int(hidden), int(routes), limit, decoded.data_ptr(), decoded.nbytes(),
                    tile.activations.data_ptr(), tile.activations.nbytes(), resources->get(), down, stream.stream()));
            } else {
                tq_detail::status(mfq_tq_prefill_moe_phase(jobs, device_slots, input.data_ptr(), pairs.data_ptr(),
                                                           int(count), int(tile.capacity), int(columns), int(hidden),
                                                           int(routes), limit, tile.activations.data_ptr(),
                                                           tile.activations.nbytes(), down, stream.stream()));
            }
        }
    };
    cuda::RoutedPrefillStats stats;
    const bool completed = cuda::run_routed_prefill(
        storage, rows, order, input.options(), {}, scratch, prepare,
        [&](const cuda::RoutedPrefillWave& wave, std::span<weights::RoutedImages> images) {
            phase("tq.moe.gu", [&] {
                execute(wave, images, false);
                return 0;
            });
        },
        [&](const cuda::RoutedPrefillWave& wave, weights::RoutedImages& images) {
            phase("tq.moe.down", [&] {
                execute(wave, {&images, 1}, true);
                return 0;
            });
            // Allocations remain stream-fenced after releasing their owners.
            // Free them before the scheduler computes the next wave's budget.
            tiles.clear();
            indexed_hidden = {};
            decoded = {};
            plan.reset();
        },
        stats);
    if (!completed)
        throw ResourceExhausted("insufficient routed prefill arithmetic workspace");
    if (execution_stats)
        *execution_stats = stats;
    if (cuda::env_lookup("TYLOINFER_TQ_PROFILE_CACHE"))
        std::fprintf(stderr, "tq_prefill_shared jobs=%zu waves=%zu buffers=%zu capacity=%zu\n", experts.size(),
                     stats.waves, stats.buffers, stats.capacity);
    return pairs;
}
} // namespace tq_ops
