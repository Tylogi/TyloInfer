#pragma once

#include "engine/tensor/tensor.h"
#include <utility>
#include <vector>

namespace tyloi::cuda {

// A verification transaction collects readouts in execution order. Packets
// remain request-owned after a cached window is replayed again.
class VerificationReadout {
  public:
    explicit VerificationReadout(std::int64_t rows) : rows_(rows), previous_(current_) { current_ = this; }
    ~VerificationReadout() { current_ = previous_; }
    VerificationReadout(const VerificationReadout&) = delete;
    VerificationReadout& operator=(const VerificationReadout&) = delete;
    static VerificationReadout* current() noexcept { return current_; }
    std::int64_t rows() const noexcept { return rows_; }
    void append(tensor::Tensor packet) { packets_.push_back(std::move(packet)); }
    const std::vector<tensor::Tensor>& packets() const noexcept { return packets_; }

  private:
    std::int64_t rows_;
    VerificationReadout* previous_;
    std::vector<tensor::Tensor> packets_;
    inline static thread_local VerificationReadout* current_ = nullptr;
};

} // namespace tyloi::cuda
