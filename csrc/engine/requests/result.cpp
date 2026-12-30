#include "result.h"

#include <utility>

namespace tyloi::engine {

InferenceInputError::InferenceInputError(InferenceInputErrorCode input_code, std::string message,
                                         std::string input_field)
    : std::runtime_error(std::move(message)), code(input_code), field(std::move(input_field)) {}

void InferenceMetrics::mark_prefill(const MfqPrefillTiming& timing) {
    prefill_end = Clock::now();
    prefill_tokens = timing.prompt_tokens;
    prefill_ms = timing.llm_ms;
    multimodal_ms = timing.multimodal_ms;
    model_prefill_ms = timing.model_ms;
    saw_prefill = timing.llm_ms > 0.0 || timing.model_ms > 0.0;
}

void InferenceMetrics::mark_token(std::size_t tokens) {
    if (!tokens)
        return;
    const auto now = Clock::now();
    if (!saw_token) {
        first_token = now;
        first_step_tokens = tokens;
        saw_token = true;
    }
    last_token = now;
}

} // namespace tyloi::engine
