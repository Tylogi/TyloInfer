#pragma once

#include "engine/weights/cache/routed_cache.h"
#include "engine/weights/cache/routed_images.h"
#include "engine/weights/moe/residency/prefill_routes.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/tensor/backend.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <optional>
#include <source_location>
#include <stdexcept>

namespace tyloi::cuda::test {
namespace routed_coverage_fixture {
inline void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
inline double metric(const weights::RoutedExpertCache& cache, const char* name) {
    for (const auto& [key, value] : cache.metrics())
        if (key == name)
            return value;
    throw std::runtime_error("missing coverage metric");
}
struct Fixture {
    static constexpr std::size_t bytes = 256;
    Device device;
    std::shared_ptr<weights::RoutedExpertCache> cache;
    std::vector<std::shared_ptr<weights::RoutedExpertBank>> banks;
    std::vector<const weights::RoutedExpertBank*> roles;
    Fixture(Device target, int projections, std::size_t device_images, std::size_t host_images,
            std::int64_t experts = 2)
        : device(target),
          cache(std::make_shared<weights::RoutedExpertCache>(device_images * bytes, host_images * bytes, 0)) {
        for (int role = 0; role < projections; ++role) {
            auto bank = std::make_shared<weights::RoutedExpertBank>();
            bank->cache = cache;
            bank->target = target;
            bank->experts = experts;
            bank->expert_bytes = bytes;
            bank->name = "coverage." + std::to_string(role);
            bank->source_id = cache->register_source(
                bank,
                [role, experts](std::uint64_t offset, std::byte* output, std::size_t length) {
                    const auto total = std::size_t(experts) * bytes;
                    if (offset > total || length > total - offset)
                        throw std::out_of_range("coverage fixture range");
                    for (std::size_t i = 0; i < length; ++i)
                        output[i] = std::byte((offset + i + ((offset + i) / bytes) * 37 + role * 19) & 255);
                },
                {});
            roles.push_back(bank.get());
            banks.push_back(std::move(bank));
        }
    }
    void verify(std::int64_t expert, bool admit = false) {
        for (std::size_t role = 0; role < banks.size(); ++role) {
            auto result = cache->prepare(*banks[role], {&expert, 1}, nullptr, admit);
            result.wait();
            auto host = result.images.front().to(kCPU);
            for (std::size_t i = 0; i < bytes; ++i)
                check(host.data_ptr<std::byte>()[i] == std::byte((expert * 37 + i + role * 19) & 255),
                      "coverage preservation changed expert bytes");
            result.wait_for_uploads();
            result.retire();
        }
    }
    void observe(int expert) {
        auto sample = cuda::empty({16, 1}, TensorOptions{}.device(kCPU).dtype(kInt32));
        std::fill_n(sample.data_ptr<std::int32_t>(), 16, expert);
        auto group = roles;
        if (group.size() == 1)
            group.resize(3, group.front());
        cache->observe_routes(group, sample, 0, 16, false, 0, 1);
    }
    void covered(std::source_location location = std::source_location::current()) {
        const auto uncovered = cache->uncovered_bytes(device);
        const auto cold = metric(*cache, "ssd_expert_payload_bytes");
        if (uncovered || cold)
            std::cerr << "coverage line=" << location.line() << " roles=" << banks.size() << " uncovered=" << uncovered
                      << " cold=" << cold << " resident=" << cache->resident_bytes()
                      << " host=" << metric(*cache, "ram_expert_payload_bytes") << '\n';
        check(uncovered == 0 && cold == 0, "unique expert coverage was lost or ignored a retained backup");
    }
};
} // namespace routed_coverage_fixture

inline void verify_routed_unique_coverage(Device device) {
    using namespace routed_coverage_fixture;
    struct Pageable {
        std::optional<std::string> old = cuda::env_value("TYLOINFER_MOE_DIRECT_RAM");
        Pageable() { cuda::env_set("TYLOINFER_MOE_DIRECT_RAM", "0"); }
        ~Pageable() {
            if (old)
                cuda::env_set("TYLOINFER_MOE_DIRECT_RAM", old->c_str());
            else
                cuda::env_clear("TYLOINFER_MOE_DIRECT_RAM");
        }
    } pageable;
    for (const int projections : {1, 2, 3}) {
        Fixture f(device, projections, 2 * projections, projections);
        f.verify(0, true);
        f.verify(1, true);
        f.observe(1);
        f.covered();
        const auto reads = metric(*f.cache, "ssd_expert_read_count");
        // The oldest GPU expert is unique; the newer expert has a RAM copy.
        f.cache->resize(projections * Fixture::bytes, true);
        f.covered();
        const std::int64_t expert = 0;
        {
            auto held = f.cache->prepare(*f.banks.front(), {&expert, 1}, nullptr, false);
            held.wait_for_uploads();
            check(f.cache->take_workspace(device, projections * Fixture::bytes).empty(),
                  "a live image lease became writable loan backing");
        }
        f.verify(0);
        f.verify(1);
        check(metric(*f.cache, "ssd_expert_read_count") == reads,
              "logical cache shrink evicted the only copy before a backed expert group");
    }
    {
        Fixture f(device, 1, 2, 2);
        f.verify(0, true);
        f.verify(1, true);
        f.cache->reclaim(SIZE_MAX);
        check(metric(*f.cache, "ram_expert_payload_bytes") == 0, "demotion fixture retained a RAM mirror");
        const auto reads = metric(*f.cache, "ssd_expert_read_count");
        f.cache->resize(0);
        f.covered();
        f.verify(0);
        f.verify(1);
        check(metric(*f.cache, "ssd_expert_read_count") == reads,
              "unique GPU images were discarded despite available RAM budget");
    }
    {
        Fixture f(device, 1, 2, 2);
        f.verify(0, true);
        f.verify(1, true);
        f.cache->reclaim(SIZE_MAX);
        const auto reads = metric(*f.cache, "ssd_expert_read_count");
        auto borrowed = f.cache->take_workspace(device, Fixture::bytes);
        check(!borrowed.empty(), "coverage fixture did not borrow a device image");
        f.covered();
        for (const auto& owner : borrowed)
            TYLOINFER_NATIVE_CUDA_CHECK(cudaMemset(owner->base, 0xA5, owner->bytes));
        // Both former GPU images must survive when the loan outlives a shrink.
        f.cache->resize(0);
        f.cache->return_workspace(std::nullopt);
        borrowed.clear();
        f.covered();
        f.verify(0);
        f.verify(1);
        check(metric(*f.cache, "ssd_expert_read_count") == reads,
              "workspace return lost an owned source after its device budget shrank");
    }
    {
        // A full host tier can drop a loan's indexed source while the loan
        // still owns its last copy. Refinement must then restore that identity.
        // With an independent RAM copy, the same hint must replace the slot.
        for (const bool keep_original : {false, true}) {
            Fixture f(device, 1, 1, keep_original ? 3 : 2, 3);
            f.verify(0, true);
            const std::array<int, 1> rows{16};
            weights::PrefillRouteJournal hint(rows);
            f.cache->attach_prefill(hint);
            f.observe(1);
            f.cache->detach_prefill(hint);
            const auto heat = hint.refill_heat(0);
            check(heat.scores.size() == 3 && heat.scores[1] > heat.scores[0] + heat.margin,
                  "loan replacement fixture did not prefer its incoming expert");
            auto borrowed = f.cache->take_workspace(device, Fixture::bytes);
            check(borrowed.size() == 1, "loan replacement fixture did not borrow its only GPU image");
            std::vector<std::pair<void*, std::size_t>> writes;
            for (const auto& owner : borrowed) {
                writes.emplace_back(owner->base, owner->bytes);
                TYLOINFER_NATIVE_CUDA_CHECK(cudaMemset(owner->base, 0xA5, owner->bytes));
            }
            f.verify(1);
            f.verify(2);
            check(metric(*f.cache, "ram_expert_payload_bytes") == (keep_original ? 3 : 2) * Fixture::bytes,
                  "loan replacement fixture did not fill its RAM tier");
            f.covered();
            const auto reads = metric(*f.cache, "ssd_expert_read_count");
            f.cache->return_workspace(weights::WorkspaceRegions{writes}, &hint);
            borrowed.clear();
            f.covered();
            const auto hits = metric(*f.cache, "expert_cache_hits");
            f.verify(keep_original ? 1 : 0);
            check(metric(*f.cache, "expert_cache_hits") == hits + 1,
                  "loan refinement reused an unbacked identity or skipped a safely backed replacement");
            f.verify(0);
            f.verify(1);
            f.verify(2);
            check(metric(*f.cache, "ssd_expert_read_count") == reads,
                  "loan refinement discarded its last owned source under a full RAM budget");
        }
    }
    {
        Fixture f(device, 1, 1, 2);
        f.verify(0, true);
        f.cache->reclaim_duplicates(Fixture::bytes);
        f.verify(1);
        f.observe(1);
        const auto reads = metric(*f.cache, "ssd_expert_read_count");
        f.cache->admit_routes(device, 0);
        check(metric(*f.cache, "gguf_graph_expert_exchange_bytes") > 0,
              "coverage fixture did not execute a slot exchange");
        // The outgoing image is still in admission's backup owner, not host_.
        f.covered();
        f.verify(0);
        f.verify(1);
        check(metric(*f.cache, "ssd_expert_read_count") == reads, "pending slot backup reread its original source");
    }
    std::cout << "Shared unique coverage, group eviction, loan refinement and pending backup PASS\n";
}
} // namespace tyloi::cuda::test
