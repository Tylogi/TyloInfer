#pragma once
#include "instance.h"
#include "models/instances.h"
#include "protocol.h"
#include "instance_memory.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <nlohmann/json.hpp>

namespace tyloi::server {
// The wire shape of one runtime instance; the load job result and runtime observation share it.
inline nlohmann::json instance_json(const InstanceInfo& item) {
    using json = nlohmann::json;
    const auto state = item.state == InstanceInfo::State::loaded ? "loaded" :
        item.state == InstanceInfo::State::unloading ? "unloading" : "failed";
    const auto queued = std::count_if(item.execution.activity.begin(), item.execution.activity.end(),
        [](const auto& request) { return request.phase == "queued"; });
    return {{"instance_id", item.id}, {"model", item.model}, {"artifact_id", item.artifact_id}, {"backend", item.backend},
        {"state", state}, {"format", item.format}, {"context_size", item.capabilities.max_context}, {"max_requests", item.capabilities.max_requests},
        {"default_max_tokens", item.default_max_tokens},
        {"dflash2_draft", item.dflash2_draft.empty() ? json(nullptr) : json(item.dflash2_draft)},
        {"dflash2_enabled", !item.dflash2_draft.empty() && item.policy.dflash2_enabled},
        {"active_requests", item.execution.requests}, {"input_bytes", item.execution.input_bytes},
        {"active_sessions", item.execution.requests - std::min<std::size_t>(item.execution.requests, queued)},
        {"queued_requests", queued}, {"memory", instance_memory(item)},
        {"decisions_available", item.capabilities.decisions},
        {"capabilities", tyloi::protocol::model_capability_profile_json(item.capabilities.capabilities)},
        {"policy", {{"pin", item.policy.pin}, {"idle_ttl_seconds", item.policy.idle_ttl ? json(item.policy.idle_ttl->count()) : json(nullptr)}}},
        {"metrics_age_ms", std::max<std::int64_t>(0, std::chrono::duration_cast<std::chrono::milliseconds>(
            engine::Clock::now() - item.execution.captured).count())},
        {"metrics", item.execution.engine}, {"session_metrics", item.execution.session}};
}
}
