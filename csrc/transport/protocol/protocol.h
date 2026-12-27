#pragma once

#include "profile.h"

#include "engine/requests/chat.h"
#include "engine/requests/request.h"
#include "engine/requests/result.h"

#include <exception>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tyloi::engine {
class ScheduledEngine;
}

namespace tyloi::protocol {

class Runtime;

class ApiError final : public std::runtime_error {
  public:
    ApiError(int status, std::string type, std::string message, std::string param = {})
        : std::runtime_error(std::move(message)), status(status), type(std::move(type)), param(std::move(param)),
          retryable(status == 429 || status == 502 || status == 503 || status == 504) {}

    int status;
    std::string type;
    std::string param;
    bool retryable;
};
ApiError request_error(std::exception_ptr failure);
std::string error_json(const ApiError& error);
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
    ~RuntimeRequestMetrics();
    void begin();
    void complete(const std::string& id, bool chat, bool stream, size_t prompt_tokens, const CompletionResult& result,
                  const RequestMetricValues& values);
    void fail(const std::string& id = {});
    void progress(const std::string& id, std::string_view value);
    uint64_t active_requests() const;
    std::string snapshot(const MfqRuntimeTransportConfig& config, int64_t max_context, bool reloading) const;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

class ActiveRequest {
  public:
    explicit ActiveRequest(RuntimeRequestMetrics& metrics);
    ~ActiveRequest();
    void progress(const std::string& id, std::string_view value);
    void complete(const std::string& id, bool chat, bool stream, size_t prompt_tokens, const CompletionResult& result,
                  const RequestMetricValues& values);

  private:
    RuntimeRequestMetrics& metrics_;
    std::string id_;
    bool completed_ = false;
};

int64_t unix_time_seconds();
std::string request_id(const char* prefix);
MfqModelCapabilityProfile architecture_capability_profile(const std::string& model_type);
bool valid_mfq_session_id(const std::string& session_id);
std::string runtime_generate_body(std::string_view params, const std::string& model_type = {});
engine::CountTokens parse_token_count_request(std::string_view body);
std::string token_count_json(const engine::TokenCount& result);
engine::ScoreText parse_score_request(std::string_view body);
std::string likelihood_result_json(const engine::LikelihoodResult& result);
uint64_t parse_seed(std::string_view body);
RequestInput parse_input(std::string_view body, bool chat, const MfqSamplingParams& defaults);
RequestMetricValues request_metric_values(const CompletionResult& result, const RequestMetrics& metrics);
std::string request_metrics_json(const RequestMetricValues& values, const MfqSamplingParams& sampling,
                                 const RequestMetrics& metrics);
void log_request_metrics(const std::string& id, bool chat, bool stream, size_t prompt_tokens,
                         const MfqSamplingParams& sampling, const CompletionResult& result,
                         const RequestMetricValues& values);
std::string usage_json(size_t prompt_tokens, int32_t completion_tokens, size_t cached_tokens = 0);

std::shared_ptr<engine::Output> submit_request(const engine::ScheduledEngine& engine, engine::EngineRequest request);

class CompletionStream {
  public:
    CompletionStream(const engine::ScheduledEngine& engine, RequestWork work, std::string id);
    CompletionStream(std::shared_ptr<engine::Output> request, bool streaming, std::function<void()> cancel);
    ~CompletionStream();
    std::optional<std::vector<tyloi::engine::ChatMessageDiff>> next();
    void cancel();
    std::string progress() const;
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

// The caller owns the connection. Returning false from the sink cancels and drains generation.
class Generation {
  public:
    Generation(Runtime& runtime, std::string_view params, const std::string& id = {},
               const std::function<bool()>& cancelled = {});
    bool streaming() const noexcept { return completion_.streaming(); }
    const std::string& id() const noexcept { return id_; }
    void cancel();
    bool run(const std::function<bool(std::string)>& emit, const std::function<bool()>& disconnected = {});

  private:
    Generation(Runtime& runtime, RequestInput input, const std::string& id);
    std::string id_;
    std::string model_;
    std::int64_t created_;
    ActiveRequest active_;
    CompletionStream completion_;
};

std::string decide(Runtime& runtime, std::string_view params, const std::string& id,
                   const std::function<bool()>& cancelled = {});
} // namespace tyloi::protocol
