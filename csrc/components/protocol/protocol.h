#pragma once

#include "runtime_profile.h"
#include "engine/engine.h"

#include "engine/requests/request.h"
#include "engine/requests/processor.h"
#include "chat.h"
#include "nlohmann/json.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tyloi::protocol {

class ApiError final : public std::runtime_error {
public:
    ApiError(
            int status,
            std::string type,
            std::string message,
            std::string param = {})
        : std::runtime_error(std::move(message)),
          status(status),
          type(std::move(type)),
          param(std::move(param)) {}

    int status;
    std::string type;
    std::string param;
};
[[noreturn]] void throw_request_failure(const engine::Failed& failure);

using RequestWork = tyloi::engine::InferenceInput;
using RequestInput = tyloi::engine::InferenceInput;
using RequestMetrics = tyloi::engine::InferenceMetrics;
using CompletionResult = tyloi::engine::InferenceResult;

using MfqModelCapabilityProfile = MfqModelCapabilities;

struct RequestMetricValues {
    size_t prefill_tokens = 0;
    size_t cached_tokens = 0;
    double prefix_restore_ms = 0.0;
    size_t first_step_tokens = 0;
    double generation_ms = 0.0;
    double ttft_ms = 0.0;
    double first_step_ms = 0.0;
    double prefill_ms = 0.0;
    double prefill_tps = 0.0;
    double multimodal_ms = 0.0;
    double model_prefill_ms = 0.0;
    double decode_ms = 0.0;
    double generation_tps = 0.0;
    double decode_tps = 0.0;
};

class RuntimeRequestMetrics {
public:
    RuntimeRequestMetrics();
    void begin();
    void complete(
        const std::string & id,
        bool chat,
        bool stream,
        size_t prompt_tokens,
        const CompletionResult & result,
        const RequestMetricValues & values);
    void fail(const std::string & id = {});
    void progress(const std::string & id, const json & value);
    uint64_t active_requests() const;
    json snapshot(
        const MfqRuntimeTransportConfig & config,
        int64_t max_context,
        bool reloading) const;

private:
    mutable std::mutex mutex_;
    std::chrono::steady_clock::time_point started_steady_;
    int64_t started_unix_ = 0;
    uint64_t active_requests_ = 0;
    uint64_t total_requests_ = 0;
    uint64_t failed_requests_ = 0;
    uint64_t total_prompt_tokens_ = 0;
    uint64_t total_completion_tokens_ = 0;
    json last_request_ = nullptr;
    json live_requests_ = json::object();
};

class ActiveRequest {
public:
    explicit ActiveRequest(RuntimeRequestMetrics & metrics);
    ~ActiveRequest();
    void progress(const std::string & id, const json & value);
    void complete(
        const std::string & id,
        bool chat,
        bool stream,
        size_t prompt_tokens,
        const CompletionResult & result,
        const RequestMetricValues & values);

private:
    RuntimeRequestMetrics & metrics_;
    std::string id_;
    bool completed_ = false;
};

int64_t unix_time_seconds();
std::string request_id(const char * prefix);
int64_t integer_field(
    const json & body,
    const char * name,
    int64_t fallback);
double number_field(
    const json & body,
    const char * name,
    double fallback);
json sampling_params_json(const MfqSamplingParams & sampling);
MfqModelCapabilityProfile architecture_capability_profile(
    const std::string & model_type);
json model_capability_profile_json(
    const MfqModelCapabilityProfile & profile);
json duplex_profile_json(const MfqDuplexSamplingProfile & value);
json tts_profile_json(const MfqTtsSamplingProfile & value);
json chat_template_capabilities_json(
    const tyloi::engine::ChatTemplateCapabilities & capabilities);
bool valid_mfq_session_id(const std::string & session_id);
json runtime_generate_body(const json & params, const std::string & model_type = {});
tyloi::engine::CountTokens parse_token_count_request(const json& body);
json token_count_json(const tyloi::engine::TokenCount& result);
tyloi::engine::ScoreText parse_score_request(const json& body);
json likelihood_result_json(const tyloi::engine::LikelihoodResult& result);
uint64_t parse_seed(const json& body);
RequestInput parse_input(
    const json & body,
    bool chat,
    const MfqSamplingParams & defaults);
RequestMetricValues request_metric_values(
    const CompletionResult & result,
    const RequestMetrics & metrics);
void add_request_runtime_metrics(json& value, const RequestMetrics& metrics);
json request_metric_values_json(
    const RequestMetricValues & values,
    const MfqSamplingParams & sampling);
void log_request_metrics(
    const std::string & id,
    bool chat,
    bool stream,
    size_t prompt_tokens,
    const MfqSamplingParams & sampling,
    const CompletionResult & result,
    const RequestMetricValues & values);
json usage_json(size_t prompt_tokens, int32_t completion_tokens, size_t cached_tokens = 0);
json runtime_generation_event(
    const std::string & event,
    const std::string & request_id,
    int64_t created,
    const std::string & model);
json runtime_generation_result(
    const std::string & request_id,
    int64_t created,
    const std::string & model,
    const CompletionResult & result,
    json usage,
    json metrics);
json chat_diff_json(const common_chat_msg_diff & diff);
/** Engines emit complete tool-call id/name per delta; only arguments stream incrementally. */
void apply_tool_call_delta(std::vector<common_chat_tool_call> & calls, const common_chat_msg_diff & diff);
/** Append-only fragment of a complete identity value; nullopt when the identity changed beyond its prefix. */
std::optional<std::string> identity_fragment(std::string & previous, const std::string & value);
MfqMultimodalInput parse_mfq_vision(const json & value);
std::vector<float> decode_audio_features(
    const std::string & encoded,
    int32_t frames);

} // namespace tyloi::protocol

namespace tyloi::protocol {
std::shared_ptr<engine::Output> submit_request(const engine::ScheduledEngine& engine, engine::EngineRequest request);

class CompletionStream {
public:
    CompletionStream(const engine::ScheduledEngine& engine, RequestWork work, std::string id);
    CompletionStream(std::shared_ptr<engine::Output> request, bool streaming, std::function<void()> cancel);
    ~CompletionStream();
    std::optional<std::vector<common_chat_msg_diff>> next();
    void cancel();
    json progress() const;
    CompletionResult result;
    RequestMetrics metrics;
    std::size_t prompt_tokens = 0;
    bool streaming() const noexcept { return streaming_; }
    const bool include_usage = false;
    const MfqSamplingParams sampling{};
private:
    std::function<void()> cancel_;
    bool streaming_ = false;
    std::shared_ptr<engine::Output> request_;
    bool terminal_ = false;
    std::size_t result_bytes_ = 0;
    std::size_t generated_tokens_ = 0;
    std::size_t first_step_tokens_ = 0;
    std::size_t processed_tokens_ = 0;
    double prefill_ms_ = 0.0;
    double prefill_tps_ = 0.0;
    std::chrono::steady_clock::time_point started_ = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point first_token_;
};

} // namespace tyloi::protocol
