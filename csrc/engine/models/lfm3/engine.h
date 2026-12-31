#pragma once
#include "input.h"
#include "vision.h"
#include <memory>
#include "request.h"

namespace tyloi::weights {
class Metadata;
}

namespace tyloi::models::lfm3::d1 {
class Engine {
  public:
    Engine(Input& input, bool fused_projections, bool stream_weights = false);
    ~Engine();
    weights::Metadata ready() const;
    VisualInput prepare_media(const engine::MultimodalInput& input, std::span<const int> prefix) const;
    weights::Metadata evaluate(const Request& request, const VisualInput* media = nullptr);
    std::size_t workspace_bytes(std::size_t tokens) const;
    void release();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace tyloi::models::lfm3::d1
