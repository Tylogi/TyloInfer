#pragma once

#include "engine/requests/result.h"

#include <cstddef>
#include <string>

namespace tyloi::engine {

struct DecodeRate {
    std::size_t tokens = 0;
    double seconds = 0, current = 0, peak = 0;
    void sample(std::size_t next_tokens, double next_seconds);
};

struct RequestActivity {
    std::string id, phase;
    std::size_t prompt_tokens = 0, processed_tokens = 0, cached_tokens = 0, generated_tokens = 0, first_step_tokens = 0;
    double prefill_tps = 0, decode_tps = 0, average_decode_tps = 0, peak_decode_tps = 0;
    double elapsed_seconds = 0, updated_at = 0;
};

// Read only at scheduler snapshot boundaries, never from a device or transport callback.
RequestActivity request_activity(const std::string& id, std::size_t prompt, const InferenceResult& result,
                                 const InferenceMetrics& metrics, DecodeRate& rate, bool finished,
                                 Clock::time_point now = Clock::now());

} // namespace tyloi::engine
