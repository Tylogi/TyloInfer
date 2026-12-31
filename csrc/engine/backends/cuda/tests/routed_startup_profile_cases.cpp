#include "routed_contract_cases.h"
#include "engine/backends/cuda/executor/residency/startup.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace tyloi::cuda::test {
void verify_routed_startup_profile() {
    using namespace tyloi;
    using namespace tyloi::weights;
    std::vector<RoutedStartupSource> sources{
        {1, "custom.gate_up.weight", {{1, 1, false, false}, {1, 1, false, false}, {1, 1, false, false}}, 7},
        {2, "custom.down.weight", {{1, 1, false, false}, {1, 1, false, false}, {1, 1, false, false}}, 7},
        {3, "model.block.3.mlp.experts.gate_up.weight", {{1, 1, false, false}, {1, 1, false, false}}},
        {4, "model.block.3.mlp.experts.down.weight", {{1, 1, false, false}, {1, 1, false, false}}},
    };
    weights::MoeCacheProfile profile;
    profile.layers[7].ranking = {0, 2};
    profile.layers[7].frequencies = {{2, 9.0}};
    profile.layers[3].ranking = {1};
    profile.layers[3].frequencies = {{1, 3.0}};
    const std::uint16_t checkpoint_order[]{0, 1, 2};
    ExpertStartupProfile input{3, checkpoint_order, &profile};
    RoutedStartup plan(sources, input);

    std::size_t room = 2;
    std::vector<std::pair<std::uint64_t, std::int64_t>> loaded;
    // Host-only planning invokes no CUDA allocation and limits admission to
    // one complete pair, despite a conflicting checkpoint rank.
    plan.warm(
        tensor::Device(tensor::kCPU), 0, [] { return std::size_t(0); }, [&] { return RoutedStartupHostSpace{room, 0}; },
        [] { return std::size_t(0); },
        [&](RoutedStartupTier tier, std::uint64_t source, std::span<const std::int64_t> experts,
            std::span<const tensor::DenseTensor> slots) {
            if (tier != RoutedStartupTier::host || !slots.empty())
                throw std::runtime_error("profile test unexpectedly allocated a device image");
            for (const auto expert : experts) {
                loaded.emplace_back(source, expert);
                sources[source - 1].images[expert].in_host = true;
                --room;
            }
        },
        0, [](std::size_t) { throw std::runtime_error("profile test reclaimed a mirror"); });
    if (loaded != std::vector<std::pair<std::uint64_t, std::int64_t>>{{1, 2}, {2, 2}})
        throw std::runtime_error("explicit profile did not prioritize the complete hottest expert");

    std::size_t registered = 0;
    plan.register_routes([&](std::span<const std::uint64_t> group, std::span<const float> heat) {
        ++registered;
        if (group.front() == 1) {
            if (heat.size() != 3 || !(heat[2] > heat[0]) || heat[1] != 0)
                throw std::runtime_error("explicit layer identity or profile heat differs");
        } else if (group.front() == 3) {
            if (heat.size() != 2 || !(heat[1] > heat[0]))
                throw std::runtime_error("canonical layer identity or profile heat differs");
        } else
            throw std::runtime_error("unexpected startup group");
    });
    if (registered != 2)
        throw std::runtime_error("startup profile lost a projection group");

    for (const bool unknown_layer : {false, true}) {
        auto invalid = profile;
        if (unknown_layer)
            invalid.layers[99].ranking = {0};
        else
            invalid.layers[7].ranking.push_back(3);
        input.explicit_profile = &invalid;
        bool rejected = false;
        try {
            RoutedStartup rejected_plan(sources, input);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("invalid explicit cache profile was accepted");
    }
}

void verify_routed_required_residency(tensor::Device device) {
    using namespace tyloi;
    using namespace tyloi::weights;
    constexpr std::int64_t count = 3, bytes = 256;
    auto cache = std::make_shared<RoutedExpertCache>(0, count * bytes, 0);
    auto bank = std::make_shared<RoutedExpertBank>();
    bank->cache = cache;
    bank->target = device;
    bank->name = "residency-test";
    bank->experts = count;
    bank->expert_bytes = bytes;
    std::vector<std::byte> original(count * bytes);
    for (std::size_t i = 0; i < original.size(); ++i)
        original[i] = std::byte((i * 17 + i / bytes) & 255);
    std::size_t reads = 0;
    bank->source_id =
        cache->register_source(bank,
                               [&](std::uint64_t offset, std::byte* destination, std::size_t length) {
                                   if (offset > original.size() || length > original.size() - offset)
                                       throw std::out_of_range("residency fixture source read exceeds image bank");
                                   ++reads;
                                   std::memcpy(destination, original.data() + offset, length);
                               },
                               {});
    bool rejected = false;
    try {
        cache->require_resident(device);
    } catch (const engine::ResourceExhausted&) {
        rejected = true;
    }
    if (!rejected || reads)
        throw std::runtime_error("incomplete residency was accepted or read from storage");

    cache->prime_sources(device, 0, {});
    if (cache->uncovered_bytes(device) || !reads)
        throw std::runtime_error("required-residency fixture was not primed in RAM");
    cache->require_resident(device);
    const auto primed_reads = reads;
    const std::array<std::int64_t, 4> ids{2, 0, 2, 1};
    {
        auto images = cache->prepare(*bank, ids);
        images.wait();
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto host = images.images[i].to(tensor::kCPU);
            if (std::memcmp(host.data_ptr(), original.data() + ids[i] * bytes, bytes))
                throw std::runtime_error("required residency changed RAM-to-device bytes");
        }
        images.wait_for_uploads();
        images.retire();
    }
    if (reads != primed_reads)
        throw std::runtime_error("required residency reread an available RAM image");
    if (cache->budget() || cache->resident_bytes())
        throw std::runtime_error("source-rejection fixture retained GPU capacity before RAM eviction");
    // The first pass can retire upload owners; the second can evict their
    // former RAM images after the completion references have been released.
    cache->reclaim(SIZE_MAX);
    cache->reclaim(SIZE_MAX);
    if (!cache->uncovered_bytes(device))
        throw std::runtime_error("residency fixture did not evict its RAM images");
    rejected = false;
    try {
        (void)cache->prepare(*bank, ids);
    } catch (const std::runtime_error& error) {
        rejected = std::string_view(error.what()).find("required routed residency") != std::string_view::npos;
    }
    if (!rejected || reads != primed_reads)
        throw std::runtime_error("required residency allowed a source read after RAM eviction");
}

} // namespace tyloi::cuda::test
