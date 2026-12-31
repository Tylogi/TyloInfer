#include "engine/ops/ffn.h"
#include "engine/residency.h"
#include "routed_expert_cases.h"
#include "engine/weights/moe/profile.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/ops/ops.h"
#include "engine/weights/moe/spec.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/weights/moe/cost.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/weights/source/source.h"

#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "routed_resident_overlap_cases.h"
#include "engine/backends/cuda/executor/graph/routed_requirements.h"


namespace tyloi::cuda::test {
namespace routed_full_resident_detail {
using Availability = weights::RoutedExpertCache::ResidentViewAvailability;
using resident_overlap_detail::require;

std::size_t demand_for(const weights::RoutedExpertBank& bank) {
    std::size_t bytes = 0;
    for (std::int64_t expert = 0; expert < bank.experts; ++expert)
        bytes += weights::routed_upload_stride(bank.bytes(expert));
    return bytes;
}

void prepare(weights::RoutedExpertCache& cache, const weights::RoutedExpertBank& bank,
             std::span<const std::int64_t> ids) {
    const weights::PrefillExpertResidency preserve;
    auto images = cache.prepare(bank, ids);
    images.wait_for_uploads();
    images.retire();
}

void mixed_padded_sources(const std::shared_ptr<encoding::TqTable>& table, Executor& executor, tensor::Device device) {
    auto cache = std::make_shared<weights::RoutedExpertCache>(0, 1 << 20, 0);
    auto tq = std::make_shared<TqCache>(cache, executor.tq());
    using resident_overlap_detail::bank;
    constexpr int rows = 65;
    const auto gguf = bank(cache, tq, table, device, 0, rows, false, "gate");
    const auto trellis = bank(cache, tq, table, device, 1, rows, false, "up");
    const auto permanent = bank(cache, tq, table, device, 0, rows, true, "down");
    const auto* g = weights::expert_images(gguf, device);
    const auto* t = weights::expert_images(trellis, device);
    const auto* p = weights::expert_images(permanent, device);
    const auto host = std::make_shared<weights::RoutedExpertBank>();
    host->cache = cache;
    host->target = device;
    host->experts = g->experts;
    host->expert_bytes = 257;
    host->placement = weights::RoutedSourcePlacement::host_only;
    const auto read = [](std::uint64_t, std::byte* output, std::size_t bytes) { std::memset(output, 0x37, bytes); };
    host->source_id = cache->register_source(host, read, {}, true);
    const auto demand = demand_for(*g) + demand_for(*t);
    require(demand_for(*g) > g->total_bytes() && demand_for(*t) > t->total_bytes(),
            "GGUF and TQ fixtures must carry storage padding");
    require(p->resident.defined() && !host->resident.defined() && cache->cache_demand() == demand,
            "cache demand did not use padded images or charged fixed RAM/VRAM sources");
    bool rejected = false;
    try {
        cache->register_source(host, read, {});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && cache->cache_demand() == demand && weights::expert_images(trellis, device) == t,
            "repeated registration changed source demand or device bank identity");
    const std::array role_banks{g, t, p};
    const std::array<std::int64_t, resident_overlap_detail::experts> ids{0, 1, 2, 3};
    cache->resize(demand);
    prepare(*cache, *g, ids);
    prepare(*cache, *t, std::span(ids).first(ids.size() - 1));
    require(cache->resident_view_availability(role_banks) == Availability::none,
            "partial graphs were declared fully resident");
    prepare(*cache, *t, std::span(ids).last(1));
    executor.drain();
    require(cache->resident_bytes() == demand && cache->cache_demand() == demand &&
                cache->resident_view_availability(role_banks) == Availability::reclaimable,
            "padded GGUF and TQ images did not fill the shared fixed-view budget exactly");
    require(cache->resident_view_availability(
                std::array{g, static_cast<const weights::RoutedExpertBank*>(host.get())}) == Availability::none,
            "host-only role was eligible for a fixed Graph");
    {
        const auto fixed = cache->pin_resident_views(role_banks);
        require(fixed.residency && fixed.images[0].size() == ids.size() && fixed.images[1].size() == ids.size() &&
                    fixed.images[2].empty() && fixed.addresses[2].data_ptr() == p->resident_addresses.data_ptr(),
                "shared fixed image snapshot lost its role layout");
    }
    cache->resize(0);
    require(cache->resident_bytes() == 0 && cache->cache_demand() == demand &&
                cache->resident_view_availability(role_banks) == Availability::none,
            "evicting device images changed registered demand or left fixed eligibility");
    cache->resize(demand);
    prepare(*cache, *g, ids);
    prepare(*cache, *t, ids);
    executor.drain();
    require(cache->resident_bytes() == demand &&
                cache->resident_view_availability(role_banks) == Availability::reclaimable,
            "repopulating evicted images changed demand or Graph eligibility");
}

void tq_graph(const std::shared_ptr<encoding::TqTable>& table, Executor& executor, tensor::Device device, bool partial,
              bool permanent_gate) {
    auto cache = std::make_shared<weights::RoutedExpertCache>(0, 8 << 20, 0);
    auto tq = std::make_shared<TqCache>(cache, executor.tq());
    using resident_overlap_detail::bank;
    constexpr int width = resident_overlap_detail::width;
    const std::array gate_up{bank(cache, tq, table, device, 1, width, permanent_gate, "gate"),
                             bank(cache, tq, table, device, 1, width, false, "up")};
    const auto down = bank(cache, tq, table, device, 1, width, false, "down");
    const std::array role_banks{weights::expert_images(gate_up[0], device), weights::expert_images(gate_up[1], device),
                                weights::expert_images(down, device)};
    const auto demand = cache->cache_demand();
    cache->resize(partial ? demand_for(*role_banks[1]) : demand);
    cache->prime_sources(device, 0, {});
    executor.drain();
    require(cache->resident_view_availability(role_banks) == (partial ? Availability::none : Availability::reclaimable),
            "TQ fixed-view eligibility disagreed with auto cache population");
    for (const auto tokens : {1, 3}) {
        constexpr int routes = 2;
        const auto options = tensor::TensorOptions{}.device(device).dtype(tensor::kFloat16);
        const auto input = cuda::full({tokens, width}, 0.0125, options);
        const auto coefficients = cuda::full({tokens, routes}, 0.5, options.dtype(tensor::kFloat32));
        const auto routes_for = [&](int start) {
            std::vector<std::int64_t> values(tokens * routes);
            for (std::size_t i = 0; i < values.size(); ++i)
                values[i] = (start + i) % role_banks[0]->experts;
            return cuda::tensor(values, options.dtype(tensor::kInt32)).reshape({tokens, routes});
        };
        const auto ids = routes_for(0);
        auto output = cuda::empty_like(input);
        const auto run = [&] {
            weights::ExpertBatch batch(gate_up, down, tensor::Tensor(ids), 0, tokens);
            return ::tyloi::ops::Ffn::routed(tensor::Tensor(input), tensor::Tensor(coefficients), batch, {})
                .values.dense();
        };
        RoutedGraphRequirements requirements;
        require(routed_graph_requirements(gate_up, down, ::tyloi::ops::MlpActivation::silu_gated, device, tokens,
                                          routes, 1, &requirements),
                "TQ Graph arithmetic is unavailable");
        require(requirements.peak_images > 0, "reclaimable TQ must reserve streamed fallback capacity");
        {
            DecodeWindow window(mfq_current_cuda_stream());
            auto capture = window.begin_capture();
            while (capture->next()) {
                bool warm;
                try {
                    output.copy_(run());
                    warm = capture->finish();
                } catch (...) {
                    if (!capture->retry(std::current_exception()))
                        throw;
                    warm = true;
                }
                if (warm) {
                    capture->pause();
                    capture->resume();
                }
            }
            capture->complete();
            capture.reset();
            require(window.valid() && window.can_enqueue_device_only() == !partial,
                    "TQ Graph did not select fixed execution solely for complete device residency");
            if (!partial)
                require(cache->lendable_bytes(device) == 0, "fixed Graph did not retain the working set backing");
            for (const auto start : {0, 3, 1}) {
                auto selected = ids;
                selected.copy_(routes_for(start));
                const weights::PrefillExpertResidency preserve(partial);
                const auto expected = run();
                window.run();
                resident_overlap_detail::close(output, expected);
            }
        }
        if (!partial) {
            auto loan = cache->take_workspace(device, 1);
            require(!loan.empty() && cache->resident_view_availability(role_banks) == Availability::none,
                    "retired Graph left device images pinned or loan kept them eligible");
            cache->return_workspace(weights::WorkspaceRegions{});
            loan.clear();
            executor.drain();
            require(cache->resident_bytes() == demand &&
                        cache->resident_view_availability(role_banks) == Availability::reclaimable,
                    "returning Graph backing changed cache residency or demand");
        }
    }
}
} // namespace routed_full_resident_detail

void verify_routed_full_resident(const std::shared_ptr<encoding::TqTable>& table, Executor& executor) {
    const tensor::Device device(tensor::kCUDA, mfq_current_cuda_device());
    routed_full_resident_detail::mixed_padded_sources(table, executor, device);
    for (const auto partial : {false, true})
        for (const auto permanent_gate : {false, true})
            routed_full_resident_detail::tq_graph(table, executor, device, partial, permanent_gate);
    std::cout << "Padded GGUF/TQ demand, complete and mixed TQ Graph residency, and workspace return PASS\n";
}
} // namespace tyloi::cuda::test
