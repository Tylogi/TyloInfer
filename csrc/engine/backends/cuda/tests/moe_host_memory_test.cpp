#include "engine/memory/host.h"
#include "engine/weights/moe/policy.h"

#include <iostream>
#include <stdexcept>

namespace {

void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

struct CacheProbe : tyloi::memory::HostCache {
    std::size_t reclaim(std::size_t) override {
        ++general_calls;
        return 0;
    }
    int general_calls = 0;
};

struct DuplicateProbe : CacheProbe {
    std::size_t reclaim_duplicates(std::size_t requested) override {
        ++duplicate_calls;
        return std::min(requested, released_bytes);
    }
    static constexpr std::size_t released_bytes = 4096;
    int duplicate_calls = 0;
};

} // namespace

int main() {
    try {
        using MemorySample = tyloi::memory::HostMemorySample;
        const MemorySample physical{1000, 8ull << 30};
        require(physical.available_host_bytes() == (8ull << 30),
                "platforms without commit accounting must keep physical headroom");
        const MemorySample commit_limited{1000, 8ull << 30, 3ull << 30};
        require(commit_limited.available_host_bytes() == (3ull << 30),
                "Windows commit headroom must cap host allocations");
        const MemorySample roomier_commit{1000, 8ull << 30, 12ull << 30};
        require(roomier_commit.available_host_bytes() == (8ull << 30),
                "commit headroom must not raise the physical limit");
        const MemorySample exhausted_commit{1000, 8ull << 30, 0};
        require(exhausted_commit.available_host_bytes() == 0,
                "zero commit headroom must prevent additional host allocations");
        require(tyloi::weights::moe_preload_fits_host(10ull << 30, 10ull << 30),
                "preload must fit the complete routed expert set in host RAM");
        require(!tyloi::weights::moe_preload_fits_host(10ull << 30, 9ull << 30),
                "preload must not assume only cold experts occupy host RAM");

        const auto ordinary = std::make_shared<CacheProbe>();
        const auto duplicate = std::make_shared<DuplicateProbe>();
        tyloi::memory::register_host_cache(ordinary);
        tyloi::memory::register_host_cache(duplicate);
        tyloi::memory::register_host_cache(duplicate);
        require(tyloi::memory::reclaim_host_duplicates(0) == 0 && duplicate->duplicate_calls == 0,
                "no host pressure must leave registered caches alone");
        const auto released = tyloi::memory::reclaim_host_duplicates(std::numeric_limits<std::size_t>::max());
        require(released == DuplicateProbe::released_bytes && duplicate->duplicate_calls == 1,
                "duplicate reclamation must count only released backing once");
        require(!ordinary->general_calls && !duplicate->general_calls,
                "duplicate-only reclamation must preserve unique cache data");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
