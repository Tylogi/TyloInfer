#pragma once

#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace tyloi::encoding {

class UnsupportedTensorFormat : public std::runtime_error {
  public:
    UnsupportedTensorFormat(std::string dtype, std::string_view tensor)
        : std::runtime_error("TyloInfer does not support tensor format " + dtype + ": " + std::string(tensor)),
          dtype_(std::move(dtype)) {}
    const std::string& dtype() const noexcept { return dtype_; }

  private:
    std::string dtype_;
};

} // namespace tyloi::encoding
