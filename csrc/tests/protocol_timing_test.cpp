#include "transport/protocol/protocol.h"

#include <nlohmann/json.hpp>

#include <cassert>
#include <chrono>
#include <cmath>

using json = nlohmann::ordered_json;

int main() {
    using namespace std::chrono_literals;
    using namespace tyloi::engine;
    const auto now = InferenceMetrics::Clock::now();
    InferenceMetrics metrics;
    metrics.started = now - 80ms;
    metrics.prefill_end = now - 77ms;
    metrics.first_token = now - 70ms;
    metrics.last_token = now - 20ms;
    metrics.saw_token = true;
    InferenceResult result;
    result.completion_tokens = 6;

    const auto single = tyloi::protocol::request_metric_values(result, metrics);
    assert(std::abs(single.decode_tps - 100.0) < 1e-12);

    metrics.first_step_tokens = 3;
    const auto speculative = tyloi::protocol::request_metric_values(result, metrics);
    assert(speculative.first_step_tokens == 3);
    assert(std::abs(speculative.first_step_ms - 7.0) < 1e-12);
    assert(std::abs(speculative.decode_tps - 60.0) < 1e-12);
    assert(speculative.decode_ms == single.decode_ms);
    assert(speculative.ttft_ms == single.ttft_ms);

    metrics.cached_tokens = 3840;
    const auto cached = tyloi::protocol::request_metric_values(result, metrics);
    assert(cached.cached_tokens == 3840);
    const auto usage = json::parse(tyloi::protocol::usage_json(4096, result.completion_tokens, cached.cached_tokens));
    assert(usage.at("prompt_tokens") == 4096);
    assert(usage.at("prompt_tokens_details").at("cached_tokens") == 3840);
    assert(usage.at("total_tokens") == 4102);
    const auto cold = json::parse(tyloi::protocol::usage_json(4096, result.completion_tokens));
    assert(cold.at("prompt_tokens_details").at("cached_tokens") == 0);
    const auto clamped = json::parse(tyloi::protocol::usage_json(128, 1, 256));
    assert(clamped.at("prompt_tokens_details").at("cached_tokens") == 128);
}
