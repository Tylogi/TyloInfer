#include "routed_expert_cases.h"
#include "engine/weights/moe/profile.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/weights/moe/metrics.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>

#include "routed_unique_coverage_cases.h"

namespace tyloi::cuda::test {

void verify_accepted_prompt_exchange(Device device) {
    using namespace routed_coverage_fixture;
    struct TestInterval {
        const char* name = "TYLOINFER_MOE_RESIDENCY_INTERVAL";
        std::optional<std::string> previous = cuda::env_value(name);
        TestInterval() { cuda::env_set(name, "4"); }
        ~TestInterval() {
            if (previous)
                cuda::env_set(name, previous->c_str());
            else
                cuda::env_clear(name);
        }
    } test_interval;
    // A complete expert fits on the GPU. Both experts have retained sources.
    Fixture fixture(device, 2, 2, 4);
    auto& cache = *fixture.cache;
    fixture.verify(0, true);
    cache.prime_sources(device, 0, {});
    Executor::current().drain();
    fixture.covered();
    const auto slot = 2 * Fixture::bytes;
    const auto resident = [&](std::int64_t expert) {
        std::array<std::array<std::uint64_t, 2>, 2> addresses{};
        const std::array<std::span<std::uint64_t>, 2> tables{addresses[0], addresses[1]};
        std::array<weights::RoutedImages, 2> owners;
        const auto found = cache.prepare_resident_batch(fixture.roles, {&expert, 1}, tables, owners);
        for (auto& owner : owners)
            owner.retire();
        return found;
    };
    const auto observe = [&](std::int32_t expert) {
        const auto id = cuda::full({1, 1}, expert, TensorOptions{}.device(kCPU).dtype(kInt32));
        cache.observe_routes(fixture.roles, id, 0, 1, false, 0, 1);
        cache.admit_routes(device, 0);
    };
    const auto submit_prompt = [&](bool accepted) {
        const std::array rows{16};
        weights::PrefillRouteJournal journal(rows);
        const auto ids = cuda::full({rows[0], 1}, 1, TensorOptions{}.device(kCPU).dtype(kInt32));
        cache.attach_prefill(journal);
        try {
            cache.observe_routes(fixture.roles, ids, 0, rows[0], true, 0, 1);
        } catch (...) {
            cache.detach_prefill(journal);
            throw;
        }
        cache.detach_prefill(journal);
        const auto keep = static_cast<std::uint8_t>(accepted);
        cache.finish_prefill(journal, {&keep, 1});
    };
    const auto restore = [&] {
        cache.restore_decode(device, 0, true);
        Executor::current().drain();
    };
    const auto initial_reads = metric(cache, "ssd_expert_read_count");
    check(cache.resident_bytes() == slot && resident(0) && !resident(1),
          "prompt exchange fixture did not begin with a full device slot");
    const auto interval = options::residency_interval();
    for (int i = 0; i < interval; ++i)
        observe(0);
    const auto initial_transfer = cache.streamed_bytes();

    submit_prompt(false);
    restore();
    check(resident(0) && !resident(1) && cache.streamed_bytes() == initial_transfer,
          "a rejected prompt exchanged resident experts");

    submit_prompt(true);
    restore();
    check(resident(1) && !resident(0) && cache.resident_bytes() == slot &&
              cache.streamed_bytes() == initial_transfer + slot,
          "an accepted prompt could not replace a colder expert in a full cache");
    fixture.verify(1);
    fixture.covered();

    // Keep ordinary decode heat. Once it puts the original expert back, the
    // consumed prompt must not swap back to its formerly preferred expert.
    // An allowance smaller than any image refreshes retention without adding
    // storage. One new observation is insufficient by itself to admit expert 0.
    cache.resize(slot + 1);
    observe(0);
    Executor::current().drain();
    check(resident(0) && !resident(1), "an accepted prompt replaced long-term decode heat");
    const auto before = cache.streamed_bytes();
    restore();
    check(resident(0) && !resident(1) && cache.streamed_bytes() == before &&
              metric(cache, "ssd_expert_read_count") == initial_reads,
          "a consumed prompt changed residency again or reread an expert");
    fixture.verify(0);
    fixture.covered();
    std::cout << "Accepted prompt exchange on a full routed cache PASS\n";
}

} // namespace tyloi::cuda::test
