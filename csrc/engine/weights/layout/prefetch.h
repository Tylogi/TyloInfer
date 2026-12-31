#pragma once

#include "engine/tensor/tensor.h"
#include "engine/weights/moe/policy.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tyloi {
class Residency;
}

namespace tyloi::weights {
class RoutedWeightPool;

// Keep allocations made in this scope outside borrowed expert workspace.
class Resident {
  public:
    enum class Kind { state, dense_weight };
    explicit Resident(Kind kind = Kind::state);
    ~Resident();
    Resident(const Resident&) = delete;
    Resident& operator=(const Resident&) = delete;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class KvRegion {
  public:
    KvRegion() noexcept;
    KvRegion(KvRegion&&) noexcept;
    KvRegion& operator=(KvRegion&&);
    ~KvRegion() noexcept;
    KvRegion(const KvRegion&) = delete;
    KvRegion& operator=(const KvRegion&) = delete;
    void reset();
    void advance(std::int64_t end);
    void protect(std::int64_t end);
    std::size_t bytes() const;

  private:
    friend class ::tyloi::Residency;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class Loan {
  public:
    explicit Loan(Residency& cache);
    Loan(Residency& cache, std::size_t bytes);
    ~Loan();
    Loan(const Loan&) = delete;
    Loan& operator=(const Loan&) = delete;
    Loan(Loan&&) = delete;
    Loan& operator=(Loan&&) = delete;
    std::size_t begin(std::size_t bytes, bool preserve_residency = false, std::size_t contiguous_bytes = 0);
    std::size_t predictor(std::size_t bytes);
    std::size_t transfer_bytes() const;
    void suspend();
    bool resume();
    // Both owners have drained; all borrowed tensors must retire before transfer.
    void transfer_to_current(bool transient_resident = false);
    void set_route_hint(const std::shared_ptr<RoutedWeightPool>& pool, std::shared_ptr<const PrefillRouteJournal> hint);
    /** Move any borrowed outputs to independent storage before stopping the compute timer. */
    void detach(std::span<tensor::Tensor* const> outputs);
    void finish();
    /** Replace the output in place before returning borrowed storage; preserve it if cloning fails. */
    void finish(tensor::Tensor& output);
    /** Detach distinct non-null output slots in place before returning borrowed storage. */
    void finish(std::span<tensor::Tensor* const> outputs);

  private:
    friend class ::tyloi::Residency;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool active_ = false;
};

inline constexpr std::size_t row_prefetch_limit = 64u << 20;

void submit_weight_prefetch(std::packaged_task<void()> job);

// One request's immutable row reads share a worker submission. Each reader
// still owns its individual result and can consume it in any order.
// Submit the group before collecting or replacing its reads.
class RowPrefetchGroup {
  public:
    void require_new_reader(const void* reader) const;
    void add(const void* reader, std::packaged_task<void()> job);
    std::size_t submit();

  private:
    struct Read {
        const void* reader;
        std::packaged_task<void()> run;
    };
    std::vector<Read> jobs_;
};

void submit_row_prefetch(const void* reader, std::packaged_task<void()> job, RowPrefetchGroup* group);

// A workspace loan displaces one logical expert, even when its projections
// occupy different device allocations. Keep its original owner until replay
// can use the recovered image.
class RoutedDisplacements {
  public:
    using Images = PrefillRouteJournal::Images;

    // A request may finish several prefill chunks before the next decode.
    void finish_prefill(PrefillRouteJournal& journal) noexcept;
    const Images* prompt_images(int device) const;
    bool prompt_bundle(std::size_t bundle) const {
        return bundle < prompt_.bundles.size() && prompt_.bundles[bundle] != 0;
    }
    void retire_prompt(int device);
    void consume(int device, std::span<const std::uint64_t> images);

    void register_banks(int device, std::span<const std::uint64_t> banks);

    template <class Present, class Evict>
    void displace(int device, std::uint64_t image, Present present, Evict evict,
                  PrefillRouteJournal* prompt = nullptr) {
        const auto group = members(device, image);
        const auto release = [&](auto key) {
            if (!present(key))
                return;
            record(device, key);
            evict(key);
            if (prompt)
                prompt->displace(device, key);
        };
        for (const auto member : group)
            if (member)
                release(member);
    }

    std::array<std::uint64_t, 3> members(int device, std::uint64_t image) const;

    template <class Ready> const Images* pending(int device, Ready ready) {
        const auto placement = devices_.find(device);
        if (placement == devices_.end())
            return nullptr;
        auto& images = placement->second.displaced;
        std::erase_if(images, ready);
        return images.empty() ? nullptr : &images;
    }

    template <class Banks> static bool contains(const Images* displaced, const Banks& banks, std::size_t expert) {
        return displaced && std::ranges::any_of(banks, [&](auto bank) {
                   return bank && displaced->contains((std::uint64_t(bank) << 32) | expert);
               });
    }

  private:
    struct Placement {
        std::unordered_map<std::uint64_t, std::size_t> by_bank;
        std::vector<std::array<std::uint64_t, 3>> groups;
        Images displaced;
    };
    std::unordered_map<int, Placement> devices_;
    PrefillRouteJournal::Displacements prompt_;

    void record(int device, std::uint64_t image) noexcept;
};

} // namespace tyloi::weights
