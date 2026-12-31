#pragma once

#include "engine/requests/request.h"
#include "engine/requests/result.h"

#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace tyloi::text {
class Tokenizer;
}

namespace tyloi::engine {

// Generation-phase per-request output state: tracks token streaming, stop
// conditions, cancellation polling, metrics, and teardown errors.
class InferenceOutput {
  public:
    InferenceOutput(const InferenceRequest& request, const text::Tokenizer* tokenizer, std::string request_id);
    ~InferenceOutput();
    InferenceOutput(InferenceOutput&&) noexcept;
    InferenceOutput& operator=(InferenceOutput&&) noexcept;
    InferenceOutput(const InferenceOutput&);
    InferenceOutput& operator=(const InferenceOutput&) = delete;
    TokenOutput append(const std::vector<std::int64_t>& tokens);
    TokenOutput finish();
    bool stopped() const noexcept;
    // Only the execution thread polls between prefill layers.
    std::function<void()> poll_cancellation;
    bool prefill_cancelled() {
        if (!result.cancelled && poll_cancellation)
            poll_cancellation();
        return result.cancelled;
    }
    InferenceResult result;
    InferenceMetrics metrics;
    // Internal teardown result, checked before the terminal event is built.
    std::exception_ptr cleanup_failure;

  private:
    struct ParserState;
    const InferenceRequest* request_;
    std::unique_ptr<ParserState> parser_;
    bool stopped_ = false, finished_ = false;
};

} // namespace tyloi::engine
