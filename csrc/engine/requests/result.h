#pragma once

#include "request.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace tyloi::engine::mtp {

inline constexpr int kReportedDraftDepth = 7;

struct GenerationStats {
    bool available = false;
    bool used = false;
    std::uint64_t cycles = 0;
    std::uint64_t drafted_tokens = 0;
    std::uint64_t accepted_tokens = 0;
    std::array<std::uint64_t, kReportedDraftDepth + 1> depth_cycles{};
    std::array<std::uint64_t, kReportedDraftDepth> position_drafted{};
    std::array<std::uint64_t, kReportedDraftDepth> position_accepted{};
    std::array<double, kReportedDraftDepth + 1> measured_depth_ms{};
    int selected_depth = 0;
    std::uint64_t standard_tokens = 0;
    std::uint64_t park_count = 0;
    std::uint64_t reentry_probes = 0;
    // Host wall time, including waits observed in each phase; no extra GPU
    // synchronization is inserted for measurement.
    double target_ms = 0;
    double head_ms = 0;
    double rollback_ms = 0;
};

} // namespace tyloi::engine::mtp

namespace tyloi::engine {

struct PrefillTiming {
    size_t prompt_tokens = 0;
    // Language-model prompt evaluation only.
    double llm_ms = 0.0;
    // Vision/audio encoder and multimodal projector work preceding the LLM.
    double multimodal_ms = 0.0;
    // Complete model-side prefill wall time.
    double model_ms = 0.0;
};

using Metrics = std::vector<std::pair<std::string, double>>;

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

    void mark_prefill(const PrefillTiming& timing);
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
    PrefillTiming timing;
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

inline bool terminal(const EventData& event) {
    return std::holds_alternative<Completed>(event) || std::holds_alternative<Cancelled>(event) ||
           std::holds_alternative<Failed>(event);
}

} // namespace tyloi::engine
