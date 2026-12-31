#pragma once

#include <cstdint>

namespace tyloi::cuda::options {
class VerificationFfnScope {
  public:
    explicit VerificationFfnScope(bool resident) noexcept;
    ~VerificationFfnScope();
    VerificationFfnScope(const VerificationFfnScope&) = delete;
    VerificationFfnScope& operator=(const VerificationFfnScope&) = delete;

  private:
    bool previous_;
};

std::int64_t continuous_ffn_tile();
} // namespace tyloi::cuda::options
