#include "routed_expert_cases.h"
#include "engine/weights/moe/profile.h"

#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/weights/source/source.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace tyloi::cuda::test::routed_host_lease_detail {

void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

struct Fixture {
    static constexpr std::size_t image_bytes = 4096, total_bytes = 2 * image_bytes;
    std::shared_ptr<weights::RoutedExpertCache> cache;
    std::shared_ptr<weights::RoutedExpertBank> bank;
    std::weak_ptr<std::vector<std::byte>> reader_owner;
    std::shared_ptr<std::atomic_int> reads = std::make_shared<std::atomic_int>(0);

    Fixture(Device device, bool host_only) {
        cache = std::make_shared<weights::RoutedExpertCache>(0, total_bytes, 0);
        bank = std::make_shared<weights::RoutedExpertBank>();
        bank->cache = cache;
        bank->target = device;
        bank->name = "model.layers.0.experts.gate.weight";
        bank->layer = 0;
        bank->experts = 2;
        bank->expert_bytes = image_bytes;
        if (host_only)
            bank->placement = weights::RoutedSourcePlacement::host_only;
        auto source = std::make_shared<std::vector<std::byte>>(total_bytes);
        reader_owner = source;
        for (std::size_t i = 0; i < source->size(); ++i)
            (*source)[i] = byte(i);
        bank->source_id = cache->register_source(
            bank,
            [source, count = reads, owner = cache.get()](std::uint64_t offset, std::byte* output, std::size_t bytes) {
                if (offset > source->size() || bytes > source->size() - offset)
                    throw std::out_of_range("routed host lease read range");
                if (owner->budget())
                    for (const auto& [key, value] : owner->metrics())
                        if (key == "ram_expert_physical_bytes")
                            check(value == 0, "GPU startup allocated RAM expert images before reading");
                std::memcpy(output, source->data() + offset, bytes);
                ++*count;
            },
            {});
        cache->prime_sources(device, 0, {});
        check(reads->load() == 2 && cache->resident_bytes() == 0,
              "routed host lease fixture did not read two RAM-only images");
        accounting(total_bytes, total_bytes);
    }

    static std::byte byte(std::size_t i) { return std::byte((i * 37 + i / image_bytes * 11 + 17) & 255); }

    void accounting(std::size_t payload, std::size_t physical) const {
        const auto metrics = cache->metrics();
        const auto equal = [&](std::string_view key, std::size_t expected) {
            for (const auto& [name, actual] : metrics)
                if (name == key) {
                    if (actual == double(expected))
                        return;
                    throw std::runtime_error(name + " expected " + std::to_string(expected) + ", got " +
                                             std::to_string(actual));
                }
            throw std::runtime_error("missing routed host lease metric: " + std::string(key));
        };
        equal("ram_expert_payload_bytes", payload);
        equal("ram_expert_unique_payload_bytes", payload);
        equal("ram_expert_physical_bytes", physical);
        equal("ram_expert_duplicate_payload_bytes", 0);
        equal("ram_expert_pinned_reserved_bytes", 0);
        equal("ram_expert_cache_budget_bytes", total_bytes);
    }

    std::shared_ptr<const std::byte> lease(int expert) const {
        std::size_t pageable = 0;
        const std::array banks{bank.get()};
        auto images = cache->retain_ram_expert(banks, expert, pageable);
        check(images[0] && !images[1] && !images[2] && pageable == image_bytes,
              "routed host lease did not retain one pageable image");
        return std::move(images[0]);
    }

    static void verify(const std::shared_ptr<const std::byte>& lease, int expert) {
        check(bool(lease), "routed host lease is empty");
        for (std::size_t i = 0; i < image_bytes; ++i)
            check(lease.get()[i] == byte(expert * image_bytes + i), "routed host lease lost immutable bytes");
    }
};

} // namespace tyloi::cuda::test::routed_host_lease_detail

namespace tyloi::cuda::test {

void verify_routed_host_leases(Device device) {
    using namespace routed_host_lease_detail;
    struct Settings {
        decltype(env_value("TYLOINFER_MOE_DIRECT_RAM")) direct = env_value("TYLOINFER_MOE_DIRECT_RAM");
        Settings() { env_set("TYLOINFER_MOE_DIRECT_RAM", "0"); }
        ~Settings() {
            if (direct)
                env_set("TYLOINFER_MOE_DIRECT_RAM", direct->c_str());
            else
                env_clear("TYLOINFER_MOE_DIRECT_RAM");
        }
    } settings;
    {
        Fixture fixture(device, false);
        auto held = fixture.lease(0);
        auto& cache = *fixture.cache;
        cache.resize(cache.cache_demand());
        cache.prime_sources(device, 0, {});
        check(cache.resident_bytes() == cache.cache_demand(), "GPU did not accept both expert images");
        fixture.accounting(0, Fixture::image_bytes);
        Fixture::verify(held, 0);
        held.reset();
        fixture.accounting(0, 0);
        cache.resize(0);
        fixture.accounting(Fixture::total_bytes, Fixture::total_bytes);
        Fixture::verify(fixture.lease(1), 1);
        check(fixture.reads->load() == 2, "demotion reread the checkpoint");
        cache.reclaim(SIZE_MAX);
        fixture.accounting(0, 0);
        cache.resize(cache.cache_demand());
        cache.prime_sources(device, 0, {});
        check(fixture.reads->load() == 4 && cache.resident_bytes() == Fixture::total_bytes,
              "cold GPU startup did not read both images into device slots");
        fixture.accounting(0, 0);
    }
    for (const bool host_only : {false, true}) {
        Fixture fixture(device, host_only);
        auto first = fixture.lease(0), second = fixture.lease(1), alias = first;
        std::weak_ptr<const std::byte> first_owner = first, second_owner = second;
        std::weak_ptr<weights::RoutedExpertCache> cache_owner = fixture.cache;
        std::weak_ptr<weights::RoutedExpertBank> bank_owner = fixture.bank;
        fixture.accounting(Fixture::total_bytes, Fixture::total_bytes);
        fixture.bank.reset();
        fixture.cache.reset();
        check(cache_owner.expired() && bank_owner.expired() && fixture.reader_owner.expired(),
              "a RAM image lease kept its cache, bank or source reader alive");
        Fixture::verify(first, 0);
        Fixture::verify(second, 1);
        first.reset();
        check(!first_owner.expired(), "one alias released another RAM image lease");
        Fixture::verify(alias, 0);
        second.reset();
        check(second_owner.expired(), "the last RAM image lease retained its allocation");
        Fixture::verify(alias, 0);
        alias.reset();
        check(first_owner.expired(), "the final alias did not release its RAM image");
        check(fixture.reads->load() == 2, "RAM lease access reread its source");
    }
    {
        Fixture fixture(device, false);
        auto held = fixture.lease(0), alias = held;
        check(fixture.cache->reclaim(Fixture::total_bytes) == Fixture::image_bytes,
              "RAM reclaim released a leased image or missed an idle image");
        // The cache can drop a key while a caller still owns its payload.
        fixture.accounting(0, Fixture::image_bytes);
        held.reset();
        check(fixture.cache->reclaim(Fixture::total_bytes) == 0, "RAM reclaim ignored a remaining image alias");
        fixture.accounting(0, Fixture::image_bytes);
        Fixture::verify(alias, 0);
        alias.reset();
        fixture.accounting(0, 0);
    }
    std::cout << "Shared RAM leases: cache teardown, alias lifetime and exact physical accounting PASS\n";
}

} // namespace tyloi::cuda::test
