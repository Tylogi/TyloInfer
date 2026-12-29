#include "routed_expert_cases.h"
#include "engine/weights/moe/profile.h"

#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/weights/moe/metrics.h"
#include "engine/backends/cuda/executor/residency/admission_support.h"
#include "engine/backends/cuda/executor/residency/admission_exchange.h"
#include "engine/backends/cuda/executor/residency/admission_plan.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/weights/source/source.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/backends/cuda/native/tensor/tensor.h"

#include <array>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>

namespace tyloi::cuda::test {
namespace routed_prefill_fixture {
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
struct Schema {
    std::array<int, 3> roles;
    std::size_t count;
    unsigned permanent;
};
struct Bank {
    std::shared_ptr<weights::RoutedExpertBank> image;
    std::shared_ptr<std::vector<std::byte>> original;
};
Bank add(const std::shared_ptr<weights::RoutedExpertCache>& cache, Device device, std::string name, int experts,
         std::size_t bytes, bool permanent) {
    Bank result{std::make_shared<weights::RoutedExpertBank>(),
                std::make_shared<std::vector<std::byte>>(experts * bytes)};
    auto& bank = *result.image;
    bank.cache = cache;
    bank.target = device;
    bank.name = std::move(name);
    bank.experts = experts;
    bank.expert_bytes = bytes;
    for (std::size_t i = 0; i < result.original->size(); ++i)
        (*result.original)[i] = std::byte((i * 11 + (i / bytes) * 17 + bank.name.size()) & 255);
    if (permanent) {
        auto host = cuda::empty({std::int64_t(result.original->size())}, TensorOptions{}.device(kCPU).dtype(kUInt8));
        std::memcpy(host.data_ptr(), result.original->data(), result.original->size());
        bank.resident = host.to(device);
    }
    bank.source_id =
        cache->register_source(result.image,
                               [source = result.original](std::uint64_t offset, std::byte* output, std::size_t length) {
                                   if (offset > source->size() || length > source->size() - offset)
                                       throw std::out_of_range("prefill fixture read exceeds byte source");
                                   std::memcpy(output, source->data() + offset, length);
                               },
                               {});
    return result;
}
void verify(weights::RoutedExpertCache& cache, const Bank& bank, std::span<const std::int64_t> ids) {
    auto images = cache.prepare(*bank.image, ids);
    images.wait();
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto host = images.images[i].to(kCPU);
        check(!std::memcmp(host.data_ptr(), bank.original->data() + ids[i] * bank.image->expert_bytes, host.nbytes()),
              "prefill admission changed an expert image");
    }
    images.wait_for_uploads();
    images.retire();
}
struct Fixture {
    std::shared_ptr<weights::RoutedExpertCache> cache;
    std::array<Bank, 3> physical;
    std::vector<const weights::RoutedExpertBank*> roles;
    std::size_t charge = 0, payload = 0;
    Fixture(Device device, Schema schema, bool aligned) {
        std::array<bool, 3> used{};
        for (std::size_t role = 0; role < schema.count; ++role)
            used[schema.roles[role]] = true;
        for (std::size_t i = 0; i < used.size(); ++i)
            if (used[i] && !(schema.permanent & (1u << i))) {
                const auto bytes = aligned ? 256 : 257 + i * 512;
                payload += bytes;
                charge += weights::routed_upload_stride(bytes);
            }
        cache = std::make_shared<weights::RoutedExpertCache>(2 * charge + (aligned ? 0 : payload), 1 << 20, 0);
        for (std::size_t i = 0; i < used.size(); ++i)
            if (used[i])
                physical[i] = add(cache, device, "projection." + std::to_string(i), 4, aligned ? 256 : 257 + i * 512,
                                  schema.permanent & (1u << i));
        for (std::size_t role = 0; role < schema.count; ++role)
            roles.push_back(physical[schema.roles[role]].image.get());
    }
    void verify_all(std::span<const std::int64_t> ids) {
        for (const auto& bank : physical)
            if (bank.image)
                verify(*cache, bank, ids);
    }
};
struct Prompt {
    weights::RoutedExpertCache& cache;
    std::array<int, 1> rows{2};
    weights::PrefillRouteJournal journal{rows};
    explicit Prompt(weights::RoutedExpertCache& value) : cache(value) { cache.attach_prefill(journal); }
    ~Prompt() { cache.detach_prefill(journal); }
};
} // namespace routed_prefill_fixture

void verify_cross_layer_slot_admission() {
    using Admission = weights::RoutedAdmission;
    const auto candidate = [](std::size_t bundle, bool resident, bool retained, float heat,
                              std::initializer_list<std::size_t> sizes) {
        Admission::Candidate value{bundle, 0, heat, retained, {}};
        std::size_t role = 0;
        for (const auto size : sizes) {
            Admission::Image image;
            image.key = std::uint64_t(bundle * 3 + ++role) << 32;
            image.bytes = image.capacity = size;
            image.resident = resident;
            image.ready = image.source = image.mapped = true;
            value.images.push_back(image);
        }
        return value;
    };
    const auto verify = [](Admission::Candidate incoming, Admission::Candidate outgoing, bool expected) {
        Admission policy;
        std::array candidates{std::move(incoming), std::move(outgoing)};
        const auto& jobs = policy.plan(candidates, 0, 0, 0, 0, 96, true, 0, [](auto&) {});
        routed_prefill_fixture::check(jobs.size() == std::size_t(expected),
                                      "cross-layer admission ignored retention, capacity or readiness");
        if (expected)
            routed_prefill_fixture::check(jobs[0].incoming == 0 && jobs[0].outgoing == 1,
                                          "cross-layer admission selected the wrong expert slots");
    };
    for (const bool two_roles : {false, true}) {
        const auto incoming = candidate(1, false, true, 8,
                                        two_roles ? std::initializer_list<std::size_t>{64, 96}
                                                  : std::initializer_list<std::size_t>{32, 64, 96});
        const auto outgoing = candidate(0, true, false, 0,
                                        two_roles ? std::initializer_list<std::size_t>{128, 64}
                                                  : std::initializer_list<std::size_t>{128, 32, 64});
        verify(incoming, outgoing, true);
        auto value = incoming;
        value.retained = false;
        verify(value, outgoing, false);
        value = incoming;
        value.images[0].source = false;
        verify(value, outgoing, false);
        value = outgoing;
        value.retained = true;
        verify(incoming, value, false);
        value = outgoing;
        value.heat = 7;
        verify(incoming, value, false);
        value = outgoing;
        for (auto& image : value.images)
            image.capacity = 16;
        verify(incoming, value, false);
        value = outgoing;
        value.images[0].resident = false;
        verify(incoming, value, false);
        value = outgoing;
        value.images[0].ready = false;
        verify(incoming, value, false);
        auto local = incoming;
        local.bundle = outgoing.bundle;
        local.retained = false;
        value = outgoing;
        value.retained = true;
        verify(local, value, true);
    }
    std::cout << "Shared cross-layer slot capacities, retention and readiness PASS\n";
}

void verify_routed_prefill_admission(Device device) {
    verify_cross_layer_slot_admission();
    using namespace routed_prefill_fixture;
    constexpr std::array<Schema, 8> cases{{Schema{{0, 1, 0}, 2, 0}, Schema{{0, 1, 2}, 3, 0}, Schema{{0, 0, 1}, 3, 0},
                                           Schema{{0, 1, 0}, 2, 1}, Schema{{0, 1, 2}, 3, 1}, Schema{{0, 1, 2}, 3, 2},
                                           Schema{{0, 1, 2}, 3, 4}, Schema{{0, 1, 2}, 3, 7}}};
    constexpr std::array<std::int64_t, 2> cold{0, 1}, hot{3, 2};
    constexpr std::array<std::size_t, 4> counts{0, 0, 1, 1};
    for (const auto schema : cases) {
        Fixture f(device, schema, false);
        f.verify_all(cold);
        check(f.cache->resident_bytes() == 2 * f.charge, "startup fixture charged aliases or permanent roles");
        if (f.charge)
            check(f.cache->refine_startup_prefill(f.roles, cold) == cold.size(),
                  "cached projections requested another upload without an active prompt");
        Prompt prompt(*f.cache);
        const auto prefix = f.cache->refine_startup_prefill(f.roles, hot, counts, 2);
        check(prefix == (f.charge ? 2 : 0), "startup admission ignored an eligible projection collection");
        check(f.cache->resident_bytes() == 0, "startup admission priced payload bytes instead of allocation charges");
        f.verify_all(hot);
        check(f.cache->resident_bytes() == 2 * f.charge, "startup admission exceeded its movable byte quota");
    }

    int mapping = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&mapping, cudaDevAttrCanMapHostMemory, device.index));
    if (!mapping) {
        std::cout << "Shared prefill startup roles PASS; mapped-source exchange unavailable on this device\n";
        return;
    }
    struct DirectRam {
        std::optional<std::string> previous = cuda::env_value("TYLOINFER_MOE_DIRECT_RAM");
        DirectRam() { cuda::env_set("TYLOINFER_MOE_DIRECT_RAM", "1"); }
        ~DirectRam() {
            if (previous)
                cuda::env_set("TYLOINFER_MOE_DIRECT_RAM", previous->c_str());
            else
                cuda::env_clear("TYLOINFER_MOE_DIRECT_RAM");
        }
    } direct;
    for (const auto schema : cases) {
        Fixture f(device, schema, true);
        if (!f.charge)
            continue;
        // Both directions exercise the mapped-source exchange capability.
        // Fill RAM first so initial GPU mirrors are mapped as well.
        f.cache->resize(0);
        f.cache->prime_sources(device, 0, {});
        f.cache->resize(2 * f.charge);
        f.cache->prime_sources(device, 0, {});
        check(f.cache->resident_bytes() == 2 * f.charge, "exchange fixture did not fill two complete experts");
        auto loan = add(f.cache, device, "workspace-source", 1, 4096, false);
        f.cache->resize(2 * f.charge + 4096);
        verify(*f.cache, loan, std::array<std::int64_t, 1>{0});
        Prompt prompt(*f.cache);
        // Hold the shared expert segment while choosing the unrelated loan;
        // retire the read lease before any cache image can be overwritten.
        const auto streamed =
            std::find_if(f.roles.begin(), f.roles.end(), [](const auto* bank) { return !bank->resident.defined(); });
        auto lease = f.cache->prepare(**streamed, std::array<std::int64_t, 1>{0});
        lease.wait_for_uploads();
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
        auto owners = f.cache->take_workspace(device, 4096);
        lease.clear();
        check(!owners.empty() && f.cache->resident_bytes() == 2 * f.charge,
              "workspace loan removed an unborrowed expert segment");
        try {
            const auto transferred = f.cache->streamed_bytes();
            check(f.cache->refine_startup_prefill(f.roles, hot, counts, 2) == 0,
                  "borrowed exchange advertised new device admission");
            check(f.cache->streamed_bytes() - transferred == 2 * f.payload,
                  "borrowed exchange skipped roles or copied aliases/permanent images");
            f.verify_all(hot);
            check(f.cache->resident_bytes() == 2 * f.charge, "borrowed exchange changed the cache budget");
            auto reversed = f.roles;
            std::reverse(reversed.begin(), reversed.end());
            const auto exchanged = f.cache->streamed_bytes();
            f.cache->refine_startup_prefill(reversed, cold, std::array<std::size_t, 4>{1, 1, 0, 0}, 2);
            check(f.cache->streamed_bytes() - exchanged == 2 * f.payload,
                  "prefill exchange treated a reordered bank set as a different layer");
            f.verify_all(cold);
            std::vector<std::pair<void*, std::size_t>> writes;
            for (const auto& owner : owners) {
                writes.emplace_back(owner->base, owner->bytes);
                TYLOINFER_NATIVE_CUDA_CHECK(
                    cudaMemsetAsync(owner->base, 0xa5, owner->bytes, cuda::current_stream(device.index).stream()));
            }
            TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
            f.cache->return_workspace(weights::WorkspaceRegions{writes});
            owners.clear();
            check(f.cache->budget() == 2 * f.charge + 4096, "workspace return lost the original byte budget");
            verify(*f.cache, loan, std::array<std::int64_t, 1>{0});
            f.verify_all(cold);
        } catch (...) {
            owners.clear();
            f.cache->return_workspace(std::nullopt);
            throw;
        }
    }
    std::cout << "Shared prefill two/three roles, alias, permanent mixtures and workspace exchange PASS\n";
}
} // namespace tyloi::cuda::test
