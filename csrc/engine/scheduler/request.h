#pragma once

#include "../engine.h"
#include "../generation/step.h"
#include "../models/state.h"

#include <memory>

namespace tyloi::text {
class TextProcessor;
}

namespace tyloi::engine {

// Scheduler retires generation before publishing the terminal event.
struct Request {
    EngineRequest submitted;
    std::shared_ptr<Output> outbox;
    InferenceRequest input;
    std::optional<DecisionTokens> decisions;
    std::optional<InferenceOutput> output;
    DecodeRate decode_rate;
    std::unique_ptr<tyloi::models::State> state;
    Generation generation;
    std::exception_ptr error;
    bool started = false, batched = false, done = false;
    bool cancelling = false, finished = false;
    std::size_t input_bytes = 0, pixel_bytes = 0;
    std::optional<Failed> failure;
    // At most one engine quantum waits here; it prevents further execution.
    std::deque<EngineEvent> pending;

    Request(EngineRequest request, std::shared_ptr<Output> box)
        : submitted(std::move(request)), outbox(std::move(box)) {}
    Request(const Request&) = delete;
    Request& operator=(const Request&) = delete;
    Request(Request&&) = delete;
    Request& operator=(Request&&) = delete;

    void complete(std::exception_ptr failure = {}) {
        done = true;
        error = failure;
    }
};

void prepare_request(Request& current, const text::TextProcessor* text, const EngineInfo& info, bool batched,
                     bool mtp_available, const models::DecisionSpec* decision = nullptr);
void finish_request(const RequestId& id, Request& request, bool& healthy, std::vector<EngineEvent>& events);

} // namespace tyloi::engine
