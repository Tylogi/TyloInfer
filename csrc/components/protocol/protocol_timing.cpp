#include "protocol.h"

#include <algorithm>
#include <chrono>

namespace tyloi::protocol {

RequestMetricValues request_metric_values(
        const CompletionResult & result, const RequestMetrics & metrics) {
    const auto finished = RequestMetrics::Clock::now();
    RequestMetricValues values;
    values.cached_tokens = metrics.cached_tokens;
    values.prefill_tokens = metrics.saw_prefill
        ? metrics.prefill_tokens
        : 0;
    values.generation_ms =
        std::chrono::duration<double, std::milli>(finished - metrics.started).count();
    values.ttft_ms = metrics.saw_token
        ? std::chrono::duration<double, std::milli>(
              metrics.first_token - metrics.started).count()
        : values.generation_ms;
    if (metrics.saw_token) {
        values.first_step_tokens = std::max<std::size_t>(1, metrics.first_step_tokens);
        if (metrics.prefill_end != RequestMetrics::Clock::time_point{} && metrics.prefill_end <= metrics.first_token)
            values.first_step_ms = std::chrono::duration<double, std::milli>(
                metrics.first_token - metrics.prefill_end).count();
    }
    values.prefill_ms = metrics.saw_prefill ? metrics.prefill_ms : 0.0;
    values.multimodal_ms = metrics.saw_prefill
        ? metrics.multimodal_ms
        : 0.0;
    values.model_prefill_ms = metrics.saw_prefill
        ? metrics.model_prefill_ms
        : 0.0;
    values.prefill_tps = metrics.saw_prefill && metrics.prefill_ms > 0.0
        ? 1000.0 * metrics.prefill_tokens / metrics.prefill_ms
        : 0.0;
    values.decode_ms = metrics.saw_token
        ? std::chrono::duration<double, std::milli>(
              metrics.last_token - metrics.first_token).count()
        : 0.0;
    values.generation_tps = values.generation_ms > 0.0
        ? 1000.0 * result.completion_tokens / values.generation_ms
        : 0.0;
    const auto completion = std::max(result.completion_tokens, 0);
    if (std::size_t(completion) > values.first_step_tokens && values.decode_ms > 0.0)
        values.decode_tps = 1000.0 * (completion - values.first_step_tokens) / values.decode_ms;
    return values;
}

json usage_json(size_t prompt_tokens, int32_t completion_tokens, size_t cached_tokens) {
    return {
        {"prompt_tokens", prompt_tokens},
        {"completion_tokens", completion_tokens},
        {"total_tokens", prompt_tokens + static_cast<size_t>(completion_tokens)},
        {"prompt_tokens_details", {{"cached_tokens", std::min(cached_tokens, prompt_tokens)}}},
    };
}

} // namespace tyloi::protocol
