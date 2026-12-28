#pragma once
#include "input.h"
#include <memory>
#include <string>
#include <string_view>

namespace mfq::models::lfm3::d1 {
class Engine {
  public:
    Engine(Input& input, bool fused_projections, bool stream_weights = false);
    ~Engine();
    std::string ready() const;
    std::string evaluate(std::string_view request);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace mfq::models::lfm3::d1
