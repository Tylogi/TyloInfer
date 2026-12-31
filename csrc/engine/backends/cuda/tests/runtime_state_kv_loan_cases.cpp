#include "execution_fixture.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/executor/residency/kv_expert_loan.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "runtime_state_cases.h"

namespace tyloi::cuda::test::runtime_state {
using namespace tyloi;
using namespace tyloi::cuda;

void check_kv_expert_loan() {
    namespace tb = tyloi::cuda;
    const auto options = tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kUInt8);
    auto arena = tb::zeros({512 << 10}, options), destination = tb::empty({128 << 10}, options);
    auto source = tb::full({128 << 10}, 73, options.device(tensor::kCPU));
    Stream copy(0);
    KvExpertLoan loan;
    loan.add(arena, 128, 4096, true);
    bool hit = false;
    check(loan.copy({0, 1, 2}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit) && !hit &&
              loan.bytes() == source.nbytes(),
          "unused KV storage did not accept an expert field");
    check(loan.copy({0, 1, 2}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit) && hit,
          "extra expert cache missed a resident field");
    int uploads = 0;
    const auto stage = [&]() -> const void* {
        ++uploads;
        return source.data_ptr();
    };
    const auto* cached = loan.pin({0, 2, 2}, nullptr, source.nbytes(), copy.get(), hit, nullptr, stage);
    check(cached && !hit && uploads == 1, "pageable expert miss did not request its staged source");
    check(loan.pin({0, 2, 2}, nullptr, source.nbytes(), copy.get(), hit, nullptr, stage) == cached && hit &&
              uploads == 1,
          "pageable expert hit staged its CPU weights again");
    loan.ensure(128);
    arena.zero_();
    check(!loan.pin({0, 3, 2}, nullptr, source.nbytes(), copy.get(), hit, nullptr, stage) && uploads == 1,
          "unavailable expert cache unnecessarily staged CPU weights");
    check(loan.bytes() == 0 &&
              !loan.copy({0, 1, 2}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit),
          "KV growth did not reclaim expert pages");
    auto result = destination.cpu().contiguous();
    for (int64_t i = 0; i < result.numel(); ++i)
        check(result.data_ptr<uint8_t>()[i] == 73, "KV reclamation raced an expert transfer");
    KvExpertLoan retired;
    auto retirement_arena = tb::zeros({512 << 10}, options);
    retired.add(retirement_arena, 128, 4096, true);
    for (const auto key : {KvExpertLoan::Key{1, 2, 0}, {1, 2, 1}, {2, 2, 0}, {1, 3, 0}})
        check(retired.copy(key, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit) && !hit,
              "retirement fixture did not fill all expert pages");
    retired.retire_expert(1, 2, 2);
    retired.retire_expert(1, 2, 2);
    check(retired.bytes() == 4 * source.nbytes(), "promotion reclaimed an in-flight expert address");
    // Reuse before the next publication cancels retirement for that field.
    check(retired.pin({1, 2, 1}, source.data_ptr(), source.nbytes(), copy.get(), hit) && hit,
          "retired expert address vanished before its packet completed");
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
    retired.next_packet();
    check(retired.bytes() == 3 * source.nbytes() && retired.retired_bytes() == source.nbytes(),
          "promotion retirement reclaimed the wrong expert fields");
    for (const auto key : {KvExpertLoan::Key{1, 2, 1}, {2, 2, 0}, {1, 3, 0}})
        check(retired.pin(key, source.data_ptr(), source.nbytes(), copy.get(), hit) && hit,
              "retirement evicted an unrelated or reused field");
    check(retired.copy({3, 4, 0}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit) && !hit,
          "promotion did not return reusable expert pages");
    retired.retire_expert(3, 4, 1);
    retired.ensure(128);
    retirement_arena.zero_();
    check(retired.bytes() == 0, "KV growth did not revoke a retired expert field");
    result = destination.cpu().contiguous();
    for (int64_t i = 0; i < result.numel(); ++i)
        check(result.data_ptr<uint8_t>()[i] == 73, "retirement raced a pending expert copy");

    // Non-KV expert pages must be independently reclaimable for graph
    // widening, without dropping unrelated KV-backed entries or accounting
    // their bytes as occupied KV storage.
    KvExpertLoan flexible;
    flexible.add(tb::zeros({256 << 10}, options), 64, 4096, true);
    check(flexible.copy({10, 1, 0}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit),
          "flexible fixture did not cache its KV-backed expert");
    const auto region = flexible.add(tb::zeros({256 << 10}, options), 256 << 10, 1, true, 1, true, true);
    check(flexible.copy({10, 2, 0}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit),
          "flexible fixture did not fill the remaining KV pages");
    check(flexible.copy({11, 3, 0}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit),
          "flexible expert allocation was not usable");
    check(flexible.external_bytes() == source.nbytes(), "non-KV expert pages were not accounted separately");
    const auto other_region = flexible.add(tb::zeros({256 << 10}, options), 256 << 10, 1, true, 1, true, true);
    for (int expert : {4, 5})
        check(
            flexible.copy({11, expert, 0}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit),
            "second external expert allocation was not usable");
    check(flexible.region_bytes(region) == 2 * source.nbytes() &&
              flexible.region_bytes(other_region) == source.nbytes() &&
              flexible.external_bytes() == 3 * source.nbytes(),
          "independent graph and transfer regions were combined in per-region accounting");
    flexible.remove(other_region);
    flexible.remove(region);
    check(flexible.external_bytes() == 0 && flexible.bytes() == 2 * source.nbytes(),
          "reclaiming graph capacity erased unrelated KV experts");
    check(flexible.pin({10, 1, 0}, source.data_ptr(), source.nbytes(), copy.get(), hit) && hit,
          "reclaiming graph capacity invalidated an unrelated expert address");
    result = destination.cpu().contiguous();
    for (int64_t i = 0; i < result.numel(); ++i)
        check(result.data_ptr<uint8_t>()[i] == 73, "graph capacity reclamation raced a pending expert upload");
    const auto reused = flexible.add(tb::zeros({256 << 10}, options), 256 << 10, 1, true, 1, true, true);
    check(reused == region, "repeated depth changes leaked expert-region descriptors");
    check(flexible.copy({11, 4, 0}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit),
          "reclaimed graph capacity was not reusable by experts");
    check(flexible.external_bytes() == source.nbytes(), "reused graph capacity has incorrect accounting");
    flexible.remove(reused);
    {
        KvExpertLoan protected_cache;
        protected_cache.add(tb::zeros({256 << 10}, options), 256 << 10, 1, true, 1, true, true);
        for (int expert : {1, 2})
            check(protected_cache.pin({31, expert, 0}, source.data_ptr(), source.nbytes(), copy.get(), hit),
                  "exchange-read fixture did not fill its cache");
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
        const auto* borrowed = protected_cache.find_for_exchange({31, 1, 0}, source.nbytes());
        std::optional<KvExpertLoan::ExchangeReadGuard> guard(protected_cache.retain_exchange_reads());
        protected_cache.next_packet();
        protected_cache.retire_expert(31, 1, 1);
        protected_cache.next_packet();
        check(protected_cache.find_for_exchange({31, 1, 0}, source.nbytes()) == borrowed,
              "predictor packet reclaimed an exchange's retired source");
        check(!protected_cache.pin({31, 3, 0}, source.data_ptr(), source.nbytes(), copy.get(), hit),
              "predictor pressure evicted an exchange's source instead of using its wire fallback");
        guard.reset();
        protected_cache.next_packet();
        check(!protected_cache.find_for_exchange({31, 1, 0}, source.nbytes()) &&
                  protected_cache.pin({31, 3, 0}, source.data_ptr(), source.nbytes(), copy.get(), hit),
              "finished exchange kept blocking ordinary cache reclamation");
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
        std::optional<KvExpertLoan::ExchangeReadGuard> growth(protected_cache.retain_exchange_reads());
        std::atomic<bool> released = false;
        std::thread releaser([hold = std::move(growth), &released]() mutable {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            released = true;
            hold.reset();
        });
        protected_cache.protect(0, 256 << 10);
        const bool respected = released.load();
        releaser.join();
        check(respected && !protected_cache.bytes(), "KV growth reclaimed an exchange source before it finished");
    }
    {
        KvExpertLoan scoped;
        scoped.add(tb::zeros({256 << 10}, options), 256 << 10, 1, true, 1, true, true);
        for (int expert : {1, 2})
            check(scoped.pin({41, expert, 0}, source.data_ptr(), source.nbytes(), copy.get(), hit),
                  "scoped exchange fixture could not fill its cache");
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
        scoped.next_packet();
        std::optional<KvExpertLoan::ExchangeReadGuard> guard(scoped.retain_exchange_reads(false));
        const auto* borrowed = scoped.find_for_exchange({41, 1, 0}, source.nbytes(), &*guard);
        check(borrowed && scoped.pin({41, 3, 0}, source.data_ptr(), source.nbytes(), copy.get(), hit) &&
                  !scoped.find_for_exchange({41, 2, 0}, source.nbytes()) &&
                  scoped.find_for_exchange({41, 1, 0}, source.nbytes()) == borrowed,
              "scoped exchange pinned unrelated entries or lost its borrowed source");
        // Nonadjacent repeated pins must balance, including retired entries.
        check(scoped.find_for_exchange({41, 3, 0}, source.nbytes(), &*guard), "second scoped pin failed");
        check(scoped.find_for_exchange({41, 1, 0}, source.nbytes(), &*guard) == borrowed,
              "repeated scoped pin changed address");
        scoped.retire_expert(41, 1, 1);
        scoped.next_packet();
        check(scoped.find_for_exchange({41, 1, 0}, source.nbytes()) == borrowed,
              "scoped retirement freed a borrowed source");
        guard.reset();
        scoped.next_packet();
        check(!scoped.find_for_exchange({41, 1, 0}, source.nbytes()) &&
                  scoped.pin({41, 4, 0}, source.data_ptr(), source.nbytes(), copy.get(), hit),
              "released scoped pins kept their retired payloads alive");
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
    }
}

void check_kv_projection_loan() {
    namespace tb = tyloi::cuda;
    const auto options = tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kUInt8);
    auto arena = tb::zeros({512 << 10}, options), source = tb::full({128 << 10}, 73, options.device(tensor::kCPU));
    auto destination = tb::empty({128 << 10}, options);
    Stream copy(0);
    KvExpertLoan loan;
    loan.add(arena, 128, 4096, true);
    const std::vector<int64_t> sizes = {64 << 10, 17, 4097, 0};
    std::map<int64_t, const void*> visible;
    int publications = 0, invalidations = 0;
    loan.observe_projections(7, [&](int64_t expert, const void* pointer, const auto&) {
        if (pointer) {
            visible[expert] = pointer;
            ++publications;
        } else {
            visible.erase(expert);
            ++invalidations;
        }
    });
    int uploads = 0;
    bool hit = false;
    std::array<std::size_t, 8> existing_offsets{};
    std::size_t existing_bytes = 0;
    check(!loan.pin_existing_projection(7, 11, sizes, existing_offsets, existing_bytes) && !loan.bytes(),
          "lookup-only miss allocated a projection");
    const auto fill = [&](void* pointer, const std::array<std::size_t, 8>& offsets) {
        ++uploads;
        for (std::size_t f = 0; f < sizes.size(); ++f)
            if (sizes[f])
                TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(pointer) + offsets[f],
                                                            source.data_ptr(), std::size_t(sizes[f]),
                                                            cudaMemcpyHostToDevice, copy.get()));
    };
    const auto* first = loan.pin_projection(7, 11, sizes, copy.get(), hit, fill);
    check(first && !hit && uploads == 1, "projection miss did not populate exactly once");
    check(visible.empty(), "new projection became GPU-visible before its reader boundary");
    for (std::size_t f = 0; f < sizes.size(); ++f)
        if (sizes[f]) {
            const auto* field = loan.find_for_exchange({7, 11, int64_t(f)}, std::size_t(sizes[f]));
            check(field != nullptr, "exchange could not find a compact projection field");
            TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(destination.data_ptr(), field, std::size_t(sizes[f]),
                                                        cudaMemcpyDeviceToDevice, copy.get()));
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
            auto value = destination.narrow(0, 0, sizes[f]).cpu();
            for (int64_t i = 0; i < sizes[f]; ++i)
                check(value.data_ptr<uint8_t>()[i] == 73, "compact metadata bytes changed");
        }
    check(loan.pin_projection(7, 11, sizes, copy.get(), hit, fill) == first && hit && uploads == 1,
          "complete projection hit re-uploaded small metadata");
    check(loan.pin_existing_projection(7, 11, sizes, existing_offsets, existing_bytes) == first &&
              existing_bytes == (64 << 10) + 17 + 4097 && uploads == 1,
          "early projection hit changed bytes or staged RAM");
    for (std::size_t f = 0; f < sizes.size(); ++f)
        if (sizes[f])
            check(static_cast<const uint8_t*>(first) + existing_offsets[f] ==
                      loan.find_for_exchange({7, 11, int64_t(f)}, sizes[f]),
                  "early projection offsets differ from exchange lookup");
    bool rejected = false;
    auto invalid = sizes;
    invalid[1] = 18;
    try {
        loan.pin_projection(7, 11, invalid, copy.get(), hit, fill);
    } catch (const std::logic_error&) {
        rejected = true;
    }
    check(rejected && uploads == 1, "same-size projection layout mismatch was accepted");
    rejected = false;
    try {
        loan.pin_existing_projection(7, 11, invalid, existing_offsets, existing_bytes);
    } catch (const std::logic_error&) {
        rejected = true;
    }
    check(rejected, "early projection hit ignored changed field geometry");
    check(loan.pin_projection(7, 12, sizes, copy.get(), hit, fill) && !hit, "second projection did not fit");
    check(loan.pin_projection(7, 13, sizes, copy.get(), hit, fill) && !hit, "third projection did not fit");
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
    loan.next_packet();
    loan.protect_packet_fields({{7, 11, -1}});
    check(publications == 3 && visible.at(11) == first,
          "completed projections were not published at the route boundary");
    int late_observed = 0;
    loan.observe_projections(7, [&](int64_t, const void* pointer, const auto&) { late_observed += pointer ? 1 : -1; });
    check(late_observed == 3, "new observer missed already published projections");
    auto observer_owner = std::make_shared<int>(0);
    int scoped_observed = 0;
    loan.observe_projections(7, [&](int64_t, const void*, const auto&) { ++scoped_observed; }, observer_owner);
    check(scoped_observed == 3, "scoped observer missed published projections");
    observer_owner.reset();
    const std::vector<int64_t> large = {192 << 10};
    const auto large_fill = [&](void* pointer, const auto&) {
        ++uploads;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemsetAsync(pointer, 41, 192 << 10, copy.get()));
    };
    check(loan.pin_projection(8, 1, large, copy.get(), hit, large_fill) && !hit,
          "projection eviction did not recover contiguous pages");
    check(loan.pin_projection(7, 11, sizes, copy.get(), hit, fill) == first && hit && uploads == 4,
          "an earlier miss evicted a protected later projection");
    check(!loan.find_for_exchange({7, 12, 0}, sizes[0]) && !loan.find_for_exchange({7, 13, 0}, sizes[0]),
          "projection LRU did not evict unprotected entries");
    check(visible.size() == 1 && invalidations == 2 && late_observed == 1, "evicted projections stayed GPU-visible");
    check(scoped_observed == 3, "released graph metadata still received projection callbacks");
    loan.retire_expert(7, 11, 4);
    loan.retire_expert(7, 11, 4);
    check(visible.empty() && invalidations == 3, "retirement did not invalidate GPU eligibility exactly once");
    check(loan.find_for_exchange({7, 11, 1}, sizes[1]) != nullptr, "retirement freed a live compact field");
    check(loan.pin_existing_projection(7, 11, sizes, existing_offsets, existing_bytes) == first,
          "early projection hit could not revive a deferred retirement");
    check(visible.empty(), "revived projection was republished before its reader boundary");
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
    loan.next_packet();
    check(visible.at(11) == first && publications == 4,
          "revived projection did not become visible at the next boundary");
    loan.retire_expert(7, 11, 4);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
    loan.next_packet();
    check(!loan.find_for_exchange({7, 11, 1}, sizes[1]), "retired projection survived its packet");
    loan.ensure(128);
    arena.zero_();
    check(loan.bytes() == 0, "KV growth did not reclaim compact projections");
    check(!loan.pin_existing_projection(8, 1, large, existing_offsets, existing_bytes),
          "early lookup returned KV-reclaimed pages");
    check(!loan.pin_projection(7, 11, sizes, copy.get(), hit, fill) && uploads == 4,
          "failed projection allocation staged data");
    std::cout << "KV compact projection bytes, metadata hits, geometry, packet protection, LRU, retirement and KV "
                 "growth PASS\n";
}

void check_reused_projection_observer() {
    namespace tb = tyloi::cuda;
    auto storage = tb::empty({4 * int64_t(KvExpertLoan::page)},
                             tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kUInt8));
    KvExpertLoan loan;
    loan.set_reuse_priority(true);
    const auto region = loan.add(storage, 4, KvExpertLoan::page, true);
    std::map<int64_t, bool> reusable;
    int publications = 0;
    loan.observe_projections(3, [&](int64_t, const void* base, const auto&) {
        if (base)
            ++publications;
    });
    loan.observe_projections(
        3, [&](int64_t expert, const void* base, const auto&) { reusable[expert] = base != nullptr; }, {}, true);
    const std::vector<int64_t> sizes = {int64_t(KvExpertLoan::page)};
    std::array<std::size_t, 8> offsets{};
    std::size_t logical = 0;
    bool hit = false;
    const auto stream = mfq_current_cuda_stream();
    for (int64_t expert = 0; expert < 4; ++expert) {
        check(loan.pin_projection(3, expert, sizes, stream, hit,
                                  [&](void* base, const auto&) {
                                      TYLOINFER_NATIVE_CUDA_CHECK(
                                          cudaMemsetAsync(base, int(expert), KvExpertLoan::page, stream));
                                  }) &&
                  !hit,
              "reusable projection fixture failed to allocate");
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
        loan.next_packet();
        check(!reusable.at(expert), "one-use GPU projection displaced a protected RAM image");
        check(loan.pin_existing_projection(3, expert, sizes, offsets, logical) != nullptr && reusable.at(expert),
              "repeated GPU projection was not offered as a RAM eviction candidate");
        check(publications == expert + 1, "reuse notifications changed ordinary projection publication");
    }
    check(!reusable.at(0), "GPU reuse quota demotion retained a RAM eviction hint");
    loan.retire_expert(3, 3, 1);
    check(!reusable.at(3), "retired GPU projection retained a RAM eviction hint");
    loan.set_reuse_priority(false);
    for (const auto& [expert, valid] : reusable)
        check(!valid, "disabled GPU protection retained an eviction hint");
    loan.remove(region);
    std::cout << "GPU projection reuse eligibility, quota demotion and retirement observers PASS\n";
}
} // namespace tyloi::cuda::test::runtime_state
