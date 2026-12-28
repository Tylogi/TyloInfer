#pragma once

#include "engine/requests/decision.h"

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace tyloi::engine {
class Output;
struct EngineRequest;
} // namespace tyloi::engine

struct MfqModelCapabilities;

namespace tyloi::protocol {

// Transport bytes are independent of the loaded model's token limit.
inline constexpr std::size_t decision_payload_bytes = 16 * 1024 * 1024;

struct DecisionQuestion {
    std::string id, type;
    std::vector<std::string> options, legend;
};
struct DecisionRequest {
    engine::DecisionText input;
    std::vector<DecisionQuestion> questions;
    std::string model;
};
DecisionRequest parse_decision_request(std::string_view body, bool allow_conditional = false);
DecisionRequest parse_d1_decision_request(std::string_view body, bool allow_conditional = false);
std::string decision_result_json(const DecisionRequest& request, const std::vector<engine::DecisionReadResult>& reads,
                                 const std::string& default_model);
DecisionRequest parse_runtime_decision(engine::EngineRequest& work, std::string_view body,
                                       const MfqModelCapabilities& capabilities, bool d1);

std::vector<engine::DecisionReadResult> collect_decisions(engine::Output& output,
                                                          const std::function<bool()>& disconnected = {},
                                                          const std::function<void()>& cancel = {});

} // namespace tyloi::protocol
