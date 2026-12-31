#pragma once

#include "engine/tensor/tensor.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace tyloi::weights {

struct DenseProjections;

class Memory {
    struct Payload {
        std::weak_ptr<void> owner;
        std::size_t bytes;
    };
    struct Backing {
        std::weak_ptr<void> owner;
        const void* identity;
        tensor::Device device;
        std::size_t bytes;
    };
    std::vector<std::weak_ptr<tensor::TensorStorage>> weights_;
    std::vector<Backing> backings_;
    std::vector<std::weak_ptr<DenseProjections>> dense_projections_;
    std::vector<Payload> ple_;

  public:
    void observe(const tensor::Tensor& tensor);
    void observe(const std::shared_ptr<DenseProjections>& weights);
    void observe_ple(const std::shared_ptr<void>& owner, std::size_t bytes);
    std::size_t resident_bytes(int device = -1) const;
    std::size_t resident_bytes(tensor::Device device) const;
    std::size_t ple_bytes() const;

  private:
    std::size_t resident_bytes(int index, const tensor::Device* device) const;
    friend class LoadScope;
};

class AllocationScope {
  public:
    using Log = std::vector<std::weak_ptr<tensor::TensorStorage>>;

    // Selecting a log does not enable recording; inner scopes enable it.
    AllocationScope() : previous_log_(log_), previous_enabled_(enabled_) { enabled_ = true; }
    explicit AllocationScope(Log& log) : previous_log_(log_), previous_enabled_(enabled_) { log_ = &log; }
    ~AllocationScope() {
        log_ = previous_log_;
        enabled_ = previous_enabled_;
    }

    AllocationScope(const AllocationScope&) = delete;
    AllocationScope& operator=(const AllocationScope&) = delete;

    static void record(const std::shared_ptr<tensor::TensorStorage>& storage) {
        if (log_ && enabled_ && storage)
            log_->push_back(storage);
    }

  private:
    static inline thread_local Log* log_ = nullptr;
    static inline thread_local bool enabled_ = false;
    Log* previous_log_;
    bool previous_enabled_;
};

class LoadScope {
    Memory* previous_;
    AllocationScope allocation_;

  public:
    explicit LoadScope(Memory& ledger);
    ~LoadScope();
    LoadScope(const LoadScope&) = delete;
    LoadScope& operator=(const LoadScope&) = delete;
};

void observe_streamed_ple(const std::shared_ptr<void>& owner, std::size_t bytes);
void observe_weight(const tensor::Tensor& tensor);
void observe_dense_projections(const std::shared_ptr<DenseProjections>& weights);
} // namespace tyloi::weights
