#pragma once
#include "input.h"
#include "vision.h"
#include "nlohmann/json.hpp"
#include <memory>

namespace tyloi::models::lfm3::d1 {
class Engine {
  public:
    Engine(Input& input, bool fused_projections, bool stream_weights = false);
    ~Engine();
    nlohmann::json ready() const;
    VisualInput prepare_media(const MfqMultimodalInput& input, std::span<const int> prefix) const;
    nlohmann::json evaluate(const nlohmann::json& request, const VisualInput* media = nullptr);
    std::size_t workspace_bytes(std::size_t tokens) const;
    void release();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace tyloi::models::lfm3::d1
