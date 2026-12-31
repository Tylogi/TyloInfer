#pragma once

#include "engine/requests/request.h"
#include "engine/requests/result.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::engine {

class Tokenizer;

// Model output assembly: stop sequences and UTF-8 boundaries are independent
// of the wire protocol and of the device executing the model.
class TextEmitter {
  public:
    explicit TextEmitter(std::vector<std::string> stops);
    std::string take() { return std::exchange(output_, {}); }
    bool append(const std::string& piece);
    bool flush();
    bool stopped() const noexcept { return stopped_; }

  private:
    bool emit_prefix(std::size_t limit, bool at_end = false);

    std::vector<std::string> stops_;
    std::string output_;
    std::string pending_;
    bool stopped_ = false;
};

// Engine-owned parser state. append/finish only return values.
class InferenceOutput {
  public:
    InferenceOutput(const InferenceRequest& request, const Tokenizer* tokenizer, std::string request_id);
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
