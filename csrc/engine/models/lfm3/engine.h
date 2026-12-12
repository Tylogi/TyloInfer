#pragma once
#include "input.h"
#include "nlohmann/json.hpp"
#include <memory>

namespace tyloi::models::lfm3::d1 {
class Engine {
public:
    Engine(Input& input, bool fused_projections, bool stream_weights = false);
    ~Engine();
    nlohmann::json ready() const;
    nlohmann::json evaluate(const nlohmann::json& request);
    std::size_t workspace_bytes(std::size_t tokens) const;
    void release();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
