#pragma once

#include "request.h"
#include "engine/metrics.h"
#include "../generation/mtp/metrics.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <variant>
#include <vector>

struct MfqDuplexStepResult {
    std::vector<int64_t> generated_tokens;
    std::vector<int32_t> audio_tokens;
    bool is_listen = false;
    bool end_of_turn = false;
    bool tts_force_flush = false;
    int64_t audio_chunk_index = 0;
    int64_t language_cache_position = 0;
    int64_t audio_cache_position = 0;
    int64_t tts_cache_position = 0;
    double inference_ms = 0.0;
};

struct MfqPrefillTiming {
    size_t prompt_tokens = 0;
    // Language-model prompt evaluation only.
    double llm_ms = 0.0;
    // Vision/audio encoder and multimodal projector work preceding the LLM.
    double multimodal_ms = 0.0;
    // Complete model-side prefill wall time.
    double model_ms = 0.0;
};

namespace tyloi::engine {

struct InferenceMetrics {
    using Clock = std::chrono::steady_clock;

    Clock::time_point started = Clock::now();
    Clock::time_point prefill_end;
    Clock::time_point first_token;
    Clock::time_point last_token;
    std::size_t prefill_tokens = 0;
    std::size_t cached_tokens = 0;
    std::size_t first_step_tokens = 0;
    double prefill_ms = 0.0;
    double multimodal_ms = 0.0;
    double model_prefill_ms = 0.0;
    bool saw_token = false;
    bool saw_prefill = false;
    mtp::GenerationStats mtp;

    void mark_prefill(const MfqPrefillTiming& timing);
    void mark_token(std::size_t tokens = 1);
};

struct InferenceResult {
    std::string text;
    std::string reasoning_text;
    std::vector<ToolCall> tool_calls;
    std::string finish_reason = "length";
    std::int32_t completion_tokens = 0;
    bool client_connected = true;
    bool cancelled = false;
};

struct TokenOutput {
    std::vector<std::int64_t> token_ids;
    std::vector<MessageDiff> diffs;
};

struct PrefillProgress {
    MfqPrefillTiming timing;
    // Prompt state is ready for caching before decode timing starts.
    bool session_boundary = false;
    // The generator can publish the first delta without another execution step.
    bool first_delta_ready = false;
};
using OutputDelta = TokenOutput;
struct UsageUpdate {
    std::size_t prompt_tokens = 0, completion_tokens = 0;
};
// Text/tool output travels only in deltas, so terminals have a bounded size.
struct Completed {
    std::string finish_reason;
    UsageUpdate usage;
    InferenceMetrics metrics;
};
struct Cancelled {
    UsageUpdate usage;
    InferenceMetrics metrics;
};
struct Failed {
    std::string code, message;
    bool retryable = false;
};
using EventData =
    std::variant<PrefillProgress, OutputDelta, UsageUpdate, Completed, Cancelled, Failed, DecisionReadResult>;
struct EngineEvent {
    RequestId id;
    EventData data;
};

class Scheduler;
class Output {
  public:
    std::vector<EngineEvent> wait();
    std::vector<EngineEvent> wait_for(std::chrono::milliseconds timeout);
    bool done() const;

  private:
    friend class Scheduler;
    mutable std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<EngineEvent> events_;
    std::size_t bytes_ = 0;
    bool terminal_ = false;
    std::shared_ptr<std::condition_variable> wake_;
};

inline bool terminal(const EventData& event) {
    return std::holds_alternative<Completed>(event) || std::holds_alternative<Cancelled>(event) ||
           std::holds_alternative<Failed>(event);
}

struct SessionResult {
    std::uint64_t count = 0;
    Metrics metrics;
};
struct TokenCount {
    std::size_t prompt_tokens = 0;
    std::int64_t context_size = 0;
};
struct TokenLikelihood {
    std::vector<std::int64_t> token_ids;
    std::vector<double> token_logprobs;
    double log_likelihood = 0;
};
struct LikelihoodResult {
    std::size_t prompt_tokens = 0;
    std::vector<TokenLikelihood> scores;
};
using ControlResult = std::variant<std::monostate, std::string, MfqDuplexSessionParams, MfqDuplexStepInput,
                                   MfqDuplexStepResult, Metrics, TokenCount, LikelihoodResult>;

} // namespace tyloi::engine

namespace tyloi::planning {
struct YarnLimits {
    bool supported = false;
    int native = 0, maximum = 0;
    double factor = 1;
};
struct Tier {
    Bytes indexer_bytes = 0, raw_bytes = 0, gpu_budget_bytes = 0, ram_required_bytes = 0;
    double fraction = 1;
    std::string cache_mode = "legacy";
    Bytes ram_working_set_bytes = 0, ssd_capacity_bytes = 0;
};
struct Breakdown {
    std::string id;
    Bytes weight_bytes = 0, kv_bytes = 0, qsa_bytes = 0, workspace_bytes = 0, overhead_bytes = 0;
    Bytes total_required_bytes = 0, available_bytes = 0;
};
struct Adjustment {
    std::string field_path, requested, effective, reason;
};
struct Result {
    Settings settings;
    std::optional<CacheProfile> profile;
    YarnLimits yarn;
    std::vector<Breakdown> devices;
    std::vector<Adjustment> adjustments;
    std::vector<std::string> blocking_reasons, warnings;
    std::vector<std::pair<std::string, Bytes>> components;
    std::optional<int> context_size, max_context, paired_context_size;
    double precision = 16, bytes_per_kv_token = 0;
    std::string cache_mode = "legacy";
    bool relative = false;
    std::optional<Bytes> weights_bytes, expert_ram_bytes, expert_ssd_bytes, kv_bytes;
    std::optional<Bytes> ram_budget_bytes;
    std::optional<Bytes> ssd_required_bytes, ssd_available_bytes, resident_bytes, available_bytes;
    Bytes required_ram_bytes = 0;
    std::optional<Tier> tier;
};
} // namespace tyloi::planning
