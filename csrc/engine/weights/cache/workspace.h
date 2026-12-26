#pragma once

#include "engine/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace tyloi::weights {
class Cache;
class PrefillRouteJournal;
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
    friend class Cache;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class Loan {
  public:
    explicit Loan(Cache& cache);
    Loan(Cache& cache, std::size_t bytes);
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
    void detach(std::span<Tensor* const> outputs);
    void finish();
    /** Replace the output in place before returning borrowed storage; preserve it if cloning fails. */
    void finish(Tensor& output);
    /** Detach distinct non-null output slots in place before returning borrowed storage. */
    void finish(std::span<Tensor* const> outputs);

  private:
    friend class Cache;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool active_ = false;
};

} // namespace tyloi::weights
