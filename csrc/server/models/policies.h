#pragma once

#include <nlohmann/json.hpp>
#include <atomic>
#include <memory>
#include "engine/load.h"

namespace tyloi::server {
class Storage;

nlohmann::json checked_qsa_kv(const nlohmann::json& value);
nlohmann::json checked_kv_quantization(const nlohmann::json& value);
nlohmann::json checked_kv_memory(const nlohmann::json& value);

// The three runtime policy documents stored in schema_meta. The JSON in and out mirrors the
// pydantic models in tyloinfer/server/protocol/models.py, so the wire shape needs no extra type.
class RuntimePolicies {
public:
    explicit RuntimePolicies(Storage& storage);
    nlohmann::json context_policy() const;
    nlohmann::json put_context_policy(const nlohmann::json& body);
    nlohmann::json inference_policy() const;
    nlohmann::json put_inference_policy(const nlohmann::json& body);
    std::shared_ptr<const std::atomic_bool> mtp_switch();
    nlohmann::json memory_policy() const;
    // Field-rule check without saving; the PUT rejects bad bodies before it accepts the job.
    nlohmann::json check_memory(const nlohmann::json& body) const;
    nlohmann::json put_memory_policy(const nlohmann::json& body);
    engine::EngineOptions::PrefixCacheOptions prefix_options() const;

private:
    Storage& storage_;
    std::shared_ptr<std::atomic_bool> mtp_enabled_;
};

} // namespace tyloi::server
