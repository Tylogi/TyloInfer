#include "progress.h"

#include <algorithm>

namespace tyloi::engine {

void DecodeRate::sample(std::size_t next_tokens, double next_seconds) {
    const auto elapsed = next_seconds - seconds;
    if (elapsed < 0.25 || next_tokens < tokens)
        return;
    current = double(next_tokens - tokens) / elapsed;
    peak = std::max(peak, current);
    tokens = next_tokens;
    seconds = next_seconds;
}

RequestActivity request_activity(const std::string& id, std::size_t prompt, const InferenceResult& result,
                                 const InferenceMetrics& metrics, DecodeRate& rate, bool finished,
                                 Clock::time_point now) {
    RequestActivity value;
    value.id = id;
    value.phase = finished ? "completed" : metrics.saw_token ? "generating" : "prefilling";
    value.prompt_tokens = prompt;
    value.processed_tokens = metrics.prefill_tokens;
    value.cached_tokens = metrics.cached_tokens;
    value.generated_tokens = std::max(0, result.completion_tokens);
    value.first_step_tokens = std::min(value.generated_tokens, metrics.first_step_tokens);
    value.prefill_tps = metrics.prefill_ms > 0 ? 1000.0 * metrics.prefill_tokens / metrics.prefill_ms : 0;
    value.elapsed_seconds = std::max(0.0, std::chrono::duration<double>(now - metrics.started).count());
    value.updated_at = std::chrono::duration<double>(now.time_since_epoch()).count();
    if (metrics.saw_token) {
        const auto tokens = value.generated_tokens - value.first_step_tokens;
        const auto generated = std::chrono::duration<double>(metrics.last_token - metrics.first_token).count();
        const auto sampled = finished ? generated : std::chrono::duration<double>(now - metrics.first_token).count();
        rate.sample(tokens, sampled);
        value.average_decode_tps = generated > 0 ? double(tokens) / generated : 0;
        value.decode_tps = finished ? value.average_decode_tps : rate.current;
        value.peak_decode_tps = rate.peak;
    }
    return value;
}

} // namespace tyloi::engine
