// Private ANE interface and dynamic MIL matmul layout adapted from maderix/ANE
// (MIT; LICENSES/ANE-MIT.txt).
#pragma once

#include <memory>
#include <span>
#include <vector>

namespace tyloi::metal {

class AneMatmul {
  public:
    AneMatmul(int rows, int inner, int columns);
    ~AneMatmul();
    AneMatmul(const AneMatmul&) = delete;
    AneMatmul& operator=(const AneMatmul&) = delete;
    std::vector<float> operator()(std::span<const float> left, std::span<const float> right);
    std::size_t bytes() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tyloi::metal
