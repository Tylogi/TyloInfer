#include "protocol.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>

namespace tyloi::protocol {
using json = nlohmann::ordered_json;

std::string request_metrics_json(const RequestMetricValues& values, const MfqSamplingParams& sampling,
                                 const RequestMetrics& metrics) {
    json value = {
        {"prefill_tokens", values.prefill_tokens},
        {"cached_tokens", values.cached_tokens},
        {"ttft_ms", values.ttft_ms},
        {"first_step_ms", values.first_step_ms},
        {"first_step_tokens", values.first_step_tokens},
        {"prefill_ms", values.prefill_ms},
        {"prefill_tps", values.prefill_tps},
        {"multimodal_ms", values.multimodal_ms},
        {"model_prefill_ms", values.model_prefill_ms},
        {"decode_ms", values.decode_ms},
        {"decode_tps", values.decode_tps},
        {"generation_ms", values.generation_ms},
        {"generation_tps", values.generation_tps},
        {"sampling",
         {
             {"max_tokens", sampling.max_tokens},
             {"temperature", sampling.temperature},
             {"top_k", sampling.top_k},
             {"top_p", sampling.top_p},
             {"presence_penalty", sampling.presence_penalty},
             {"frequency_penalty", sampling.frequency_penalty},
             {"repetition_penalty", sampling.repetition_penalty},
             {"seed", sampling.seed},
             {"enable_thinking", sampling.enable_thinking},
             {"enable_mtp", sampling.enable_mtp},
             {"mtp_max_draft_tokens", sampling.mtp_max_draft_tokens},
         }},
    };
    value["mtp_available"] = metrics.mtp.available ? 1.0 : 0.0;
    if (metrics.mtp.available) {
        engine::Metrics counters;
        engine::mtp::append_generation_metrics(counters, metrics.mtp);
        for (const auto& [name, number] : counters)
            value[name] = number;
    }
    return value.dump();
}

void log_request_metrics(const std::string& id, bool chat, bool stream, size_t prompt_tokens,
                         const MfqSamplingParams& sampling, const CompletionResult& result,
                         const RequestMetricValues& values) {
    const char* enabled = std::getenv("TYLOINFER_RUNTIME_REQUEST_METRICS");
    if (enabled != nullptr && std::atoi(enabled) == 0)
        return;

    const bool penalties =
        sampling.presence_penalty != 0.0 || sampling.frequency_penalty != 0.0 || sampling.repetition_penalty != 1.0;

    std::ostringstream line;
    line << std::fixed << std::setprecision(3) << "request_metrics"
         << " id=" << id << " endpoint=" << (chat ? "chat" : "completion") << " stream=" << (stream ? 1 : 0)
         << " prompt_tokens=" << prompt_tokens << " prefill_tokens=" << values.prefill_tokens
         << " completion_tokens=" << result.completion_tokens << " max_tokens=" << sampling.max_tokens
         << " ttft_ms=" << values.ttft_ms << " prefill_ms=" << values.prefill_ms
         << " prefill_tps=" << values.prefill_tps << " multimodal_ms=" << values.multimodal_ms
         << " model_prefill_ms=" << values.model_prefill_ms << " decode_ms=" << values.decode_ms
         << " decode_tps=" << values.decode_tps << " generation_ms=" << values.generation_ms
         << " generation_tps=" << values.generation_tps << " temperature=" << sampling.temperature
         << " top_k=" << sampling.top_k << " top_p=" << sampling.top_p
         << " presence_penalty=" << sampling.presence_penalty << " frequency_penalty=" << sampling.frequency_penalty
         << " repetition_penalty=" << sampling.repetition_penalty << " mtp=" << (sampling.enable_mtp ? 1 : 0)
         << " mtp_max_draft_tokens=" << sampling.mtp_max_draft_tokens << " seed=" << sampling.seed
         << " penalties=" << (penalties ? 1 : 0) << " finish_reason=" << result.finish_reason
         << " client_connected=" << (result.client_connected ? 1 : 0);
    static std::mutex log_mutex;
    std::lock_guard<std::mutex> lock(log_mutex);
    std::cerr << line.str() << std::endl;
}

struct RuntimeRequestMetrics::State {
    std::mutex mutex;
    const std::chrono::steady_clock::time_point started_steady = std::chrono::steady_clock::now();
    const int64_t started_unix = unix_time_seconds();
    uint64_t active_requests = 0;
    uint64_t total_requests = 0;
    uint64_t failed_requests = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_completion_tokens = 0;
    json last_request = nullptr;
    json live_requests = json::object();
};

RuntimeRequestMetrics::RuntimeRequestMetrics() : state_(std::make_unique<State>()) {}
RuntimeRequestMetrics::~RuntimeRequestMetrics() = default;
void RuntimeRequestMetrics::begin() {
    std::lock_guard<std::mutex> lock(state_->mutex);
    ++state_->total_requests;
    ++state_->active_requests;
}
void RuntimeRequestMetrics::complete(const std::string& id, bool chat, bool stream, size_t prompt_tokens,
                                     const CompletionResult& result, const RequestMetricValues& values) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (state_->active_requests > 0)
        --state_->active_requests;
    state_->live_requests.erase(id);
    state_->total_prompt_tokens += prompt_tokens;
    state_->total_completion_tokens += static_cast<uint64_t>(std::max<int32_t>(result.completion_tokens, 0));
    state_->last_request = {
        {"id", id},
        {"endpoint", chat ? "chat" : "completion"},
        {"stream", stream},
        {"prompt_tokens", prompt_tokens},
        {"prefill_tokens", values.prefill_tokens},
        {"cached_tokens", values.cached_tokens},
        {"completion_tokens", result.completion_tokens},
        {"ttft_ms", values.ttft_ms},
        {"prefill_ms", values.prefill_ms},
        {"prefill_tps", values.prefill_tps},
        {"multimodal_ms", values.multimodal_ms},
        {"model_prefill_ms", values.model_prefill_ms},
        {"decode_ms", values.decode_ms},
        {"decode_tps", values.decode_tps},
        {"generation_ms", values.generation_ms},
        {"generation_tps", values.generation_tps},
        {"finish_reason", result.finish_reason},
        {"client_connected", result.client_connected},
        {"completed_at", unix_time_seconds()},
    };
}
void RuntimeRequestMetrics::progress(const std::string& id, std::string_view value) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->live_requests[id] = json::parse(value);
}
void RuntimeRequestMetrics::fail(const std::string& id) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->live_requests.erase(id);
    if (state_->active_requests > 0)
        --state_->active_requests;
    ++state_->failed_requests;
}
uint64_t RuntimeRequestMetrics::active_requests() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->active_requests;
}
std::string RuntimeRequestMetrics::snapshot(const MfqRuntimeTransportConfig& config, int64_t max_context,
                                            bool reloading) const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    const double uptime_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - state_->started_steady).count();
    return json{
        {"status", "ok"},
        {"model", config.model_name},
        {"model_type", config.model_type},
        {"max_context", max_context},
        {"context_capacity", config.context_capacity},
        {"reloading", reloading},
        {"vocab_size", config.vocab_size},
        {"started_at", state_->started_unix},
        {"uptime_seconds", uptime_seconds},
        {"active_requests", state_->active_requests},
        {"total_requests", state_->total_requests},
        {"failed_requests", state_->failed_requests},
        {"total_prompt_tokens", state_->total_prompt_tokens},
        {"total_completion_tokens", state_->total_completion_tokens},
        {"last_request", state_->last_request},
        {"live_requests", state_->live_requests},
    }
        .dump();
}
ActiveRequest::ActiveRequest(RuntimeRequestMetrics& metrics) : metrics_(metrics) { metrics_.begin(); }

ActiveRequest::~ActiveRequest() {
    if (!completed_)
        metrics_.fail(id_);
}
void ActiveRequest::progress(const std::string& id, std::string_view value) {
    id_ = id;
    metrics_.progress(id, value);
}
void ActiveRequest::complete(const std::string& id, bool chat, bool stream, size_t prompt_tokens,
                             const CompletionResult& result, const RequestMetricValues& values) {
    metrics_.complete(id, chat, stream, prompt_tokens, result, values);
    completed_ = true;
}
} // namespace tyloi::protocol
