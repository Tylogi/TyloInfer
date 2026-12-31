#pragma once

#include "input.h"
#include "engine/requests/media.h"
#include "engine/tensor/tensor.h"

#include <map>
#include <span>

namespace tyloi::models::lfm3::d1 {

struct VisualInput {
    tensor::Tensor features;
    std::vector<std::int64_t> indices;
};

class Vision {
  public:
    Vision(Input& input, tensor::Device device);
    std::size_t bytes() const { return bytes_; }
    VisualInput prepare(const engine::MultimodalInput& input, std::span<const int> prefix) const;

  private:
    Config config_;
    tensor::Device device_;
    std::size_t bytes_ = 0;
    std::map<std::string, tensor::Tensor> weights_;
};

} // namespace tyloi::models::lfm3::d1
