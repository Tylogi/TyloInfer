#include "routed_contract_cases.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/memory/policy.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/backends/cuda/native/tensor/backend.h"

#include <array>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>

namespace tyloi::cuda::test {
namespace routed_sources_fixture {
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
double metric(const weights::RoutedExpertCache& cache, const char* name) {
    for (const auto& [key, value] : cache.metrics())
        if (key == name)
            return value;
    throw std::runtime_error("missing routed source metric");
}
struct Fixture {
    static constexpr std::size_t image_bytes = 257;
    std::shared_ptr<weights::RoutedExpertCache> cache;
    std::shared_ptr<weights::RoutedExpertBank> bank;
    std::shared_ptr<std::array<std::byte, 4 * image_bytes>> source;
    std::shared_ptr<std::size_t> reads = std::make_shared<std::size_t>(0);
    cuda::StreamHandle stream;
    DenseTensor destination;

    Fixture(Device device, std::size_t host_images, bool resident = false, bool permanent = false)
        : cache(std::make_shared<weights::RoutedExpertCache>(resident ? weights::routed_upload_stride(image_bytes) : 0,
                                                             host_images * image_bytes, 0)),
          bank(std::make_shared<weights::RoutedExpertBank>()),
          source(std::make_shared<std::array<std::byte, 4 * image_bytes>>()),
          stream(cuda::stream_from_pool(false, device.index)),
          destination(cuda::empty({std::int64_t(3 * weights::routed_upload_stride(image_bytes))},
                                  TensorOptions{}.device(device).dtype(kUInt8))) {
        bank->cache = cache;
        bank->target = device;
        bank->name = "prefill.source.bytes";
        bank->experts = 4;
        bank->expert_bytes = image_bytes;
        for (std::size_t i = 0; i < source->size(); ++i)
            (*source)[i] = std::byte((i * 17 + i / image_bytes) & 255);
        bank->source_id = cache->register_source(
            bank,
            [original = source, count = reads](std::uint64_t offset, std::byte* target, std::size_t bytes) {
                if (offset > original->size() || bytes > original->size() - offset)
                    throw std::out_of_range("prefill source fixture range");
                std::memcpy(target, original->data() + offset, bytes);
                ++*count;
            },
            {}, permanent);
    }
    void verify(std::span<const std::int64_t> ids, bool prefill, bool admit = false) {
        auto prepared = prefill ? cache->prepare_on_stream(*bank, ids, destination, stream)
                                : cache->prepare(*bank, ids, nullptr, admit);
        prepared.wait();
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto host = prepared.images[i].to(kCPU);
            check(host.nbytes() == image_bytes &&
                      !std::memcmp(host.data_ptr(), source->data() + ids[i] * image_bytes, image_bytes),
                  "prefill source bytes changed");
        }
        prepared.wait_for_uploads();
        prepared.retire();
        check(metric(*cache, "ram_expert_payload_bytes") <= metric(*cache, "ram_expert_cache_budget_bytes"),
              "prefill source admission exceeded the host budget");
    }
};
} // namespace routed_sources_fixture

void verify_routed_prefill_sources(Device device) {
    using namespace routed_sources_fixture;
    struct Pageable {
        std::optional<std::string> previous = cuda::env_value("TYLOINFER_MOE_DIRECT_RAM");
        Pageable() { cuda::env_set("TYLOINFER_MOE_DIRECT_RAM", "0"); }
        ~Pageable() {
            if (previous)
                cuda::env_set("TYLOINFER_MOE_DIRECT_RAM", previous->c_str());
            else
                cuda::env_clear("TYLOINFER_MOE_DIRECT_RAM");
        }
    } pageable;
    constexpr std::array<std::int64_t, 3> repeated{0, 1, 0};
    constexpr std::array<std::int64_t, 1> first{0}, second{1}, third{2};
    {
        Fixture f(device, 0, false, true);
        const auto reads = *f.reads;
        check(reads == 4 && f.bank->resident.defined() && f.bank->resident_addresses.defined() &&
                  f.cache->cache_demand() == 0 &&
                  metric(*f.cache, "routed_permanent_expert_bytes") == 4 * Fixture::image_bytes,
              "permanent byte images were charged to the evictable expert cache");
        f.verify(repeated, true);
        f.verify(repeated, false);
        check(*f.reads == reads && metric(*f.cache, "ram_expert_payload_bytes") == 0,
              "permanent byte images performed runtime source reads");
        auto failed = std::make_shared<weights::RoutedExpertBank>(*f.bank);
        failed->source_id = 0;
        failed->resident = {};
        failed->resident_addresses = {};
        bool rejected = false;
        try {
            f.cache->register_source(
                failed,
                [&](std::uint64_t offset, std::byte* target, std::size_t bytes) {
                    std::memcpy(target, f.source->data() + offset, bytes);
                },
                {}, true, [] { throw std::runtime_error("injected representation view failure"); });
        } catch (const std::runtime_error& error) {
            rejected = std::string_view(error.what()) == "injected representation view failure";
        }
        check(rejected && f.cache->cache_demand() == 0 &&
                  metric(*f.cache, "routed_permanent_expert_bytes") == 4 * Fixture::image_bytes,
              "failed representation views published a resident source");
    }
    {
        Fixture f(device, 4);
        f.verify(repeated, true);
        const auto reads = metric(*f.cache, "ssd_expert_read_count");
        check(reads == 2 && metric(*f.cache, "ram_expert_payload_bytes") == 2 * Fixture::image_bytes &&
                  metric(*f.cache, "ram_expert_unique_payload_bytes") == 2 * Fixture::image_bytes &&
                  metric(*f.cache, "ram_expert_duplicate_payload_bytes") == 0 && f.cache->resident_bytes() == 0,
              "prefill misses did not enter available RAM independently of device admission");
        f.verify(repeated, true);
        check(metric(*f.cache, "ssd_expert_read_count") == reads,
              "second prefill reread images despite available host capacity");
    }
    {
        Fixture f(device, 1);
        f.verify(first, false);
        const auto reads = metric(*f.cache, "ssd_expert_read_count");
        f.verify(second, true);
        f.verify(second, true);
        check(metric(*f.cache, "ssd_expert_read_count") == reads + 2,
              "bounded prefill fixture did not exercise transient reads");
        f.verify(first, true);
        check(metric(*f.cache, "ssd_expert_read_count") == reads + 2 &&
                  metric(*f.cache, "ram_expert_payload_bytes") == Fixture::image_bytes,
              "transient prefill replaced the existing unique RAM source");
    }
    {
        Fixture f(device, 2, true);
        f.verify(first, false, true);
        f.verify(second, false);
        check(metric(*f.cache, "ram_expert_unique_payload_bytes") == Fixture::image_bytes &&
                  metric(*f.cache, "ram_expert_duplicate_payload_bytes") == Fixture::image_bytes,
              "routed source coverage did not distinguish resident mirrors");
        const auto reads = metric(*f.cache, "ssd_expert_read_count");
        f.verify(third, true);
        check(metric(*f.cache, "ssd_expert_read_count") == reads + 1,
              "prefill mirror fixture did not load its missing source");
        f.verify(third, true);
        f.verify(second, true);
        f.verify(first, true);
        check(metric(*f.cache, "ssd_expert_read_count") == reads + 1,
              "prefill failed to replace a RAM mirror while preserving every unique source");
    }
    {
        Fixture f(device, 4, true);
        f.verify(first, false, true);
        const std::array<std::int64_t, 3> streamed{1, 2, 3};
        f.verify(streamed, true);
        const auto reads = *f.reads;
        const auto& allocations =
            engine::memory_timing::counters[static_cast<std::size_t>(engine::memory_timing::Operation::host_allocate)]
                .calls;
        const auto before = allocations.load();
        check(f.cache->reclaim_duplicates(1) >= 1 && metric(*f.cache, "ram_expert_duplicate_payload_bytes") == 0,
              "duplicate reclamation discarded upload staging before a redundant weight image");
        f.verify(streamed, true);
        f.verify(first, true);
        check(allocations.load() == before && *f.reads == reads,
              "prefill repinned its upload packet or reread weights after duplicate reclamation");
    }
    std::cout << "Shared prefill RAM retention, transient pressure and duplicate reclamation PASS\n";
}
} // namespace tyloi::cuda::test
