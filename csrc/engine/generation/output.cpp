#include "output.h"

#include "engine/text/stream.h"
#include "engine/text/tokenizer/tokenizer.h"

#include <memory>
#include <optional>
#include <utility>

namespace tyloi::engine {

struct InferenceOutput::ParserState {
    ParserState(const InferenceRequest& request, const text::Tokenizer& tokenizer, std::string request_id)
        : tokenizer(tokenizer), emitter(request.stops), id(std::move(request_id)) {
        if (request.chat && request.chat_parser && text::needs_chat_parser(*request.chat_parser))
            stream.emplace(request.chat_parser);
    }

    const text::Tokenizer& tokenizer;
    text::TextEmitter emitter;
    std::optional<text::ChatStream> stream;
    std::string id;
    std::string generated;

    void parse(bool partial, InferenceResult& result, TokenOutput& output);
};

InferenceOutput::InferenceOutput(const InferenceRequest& request, const text::Tokenizer* tokenizer,
                                 std::string request_id)
    : request_(&request) {
    if (tokenizer)
        parser_ = std::make_unique<ParserState>(request, *tokenizer, std::move(request_id));
}

InferenceOutput::~InferenceOutput() = default;
// Speculative decoding previews a token without advancing the live stream.
InferenceOutput::InferenceOutput(const InferenceOutput& other)
    : poll_cancellation(other.poll_cancellation), result(other.result), metrics(other.metrics),
      cleanup_failure(other.cleanup_failure), request_(other.request_),
      parser_(other.parser_ ? std::make_unique<ParserState>(*other.parser_) : nullptr), stopped_(other.stopped_),
      finished_(other.finished_) {}

InferenceOutput::InferenceOutput(InferenceOutput&&) noexcept = default;
InferenceOutput& InferenceOutput::operator=(InferenceOutput&&) noexcept = default;

bool InferenceOutput::stopped() const noexcept {
    return stopped_ || result.cancelled || result.completion_tokens >= request_->sampling.max_tokens;
}

void InferenceOutput::ParserState::parse(bool partial, InferenceResult& result, TokenOutput& output) {
    auto piece = emitter.take();
    // With no grammar or assistant prefix the parser only copies the input.
    if (!stream) {
        result.text += piece;
        if (!piece.empty()) {
            MessageDiff diff;
            diff.content_delta = std::move(piece);
            output.diffs.push_back(std::move(diff));
        }
        return;
    }
    generated += piece;
    stream->parse(generated, partial, id, result, output);
}

TokenOutput InferenceOutput::append(const std::vector<std::int64_t>& tokens) {
    TokenOutput output;
    const bool group = parser_ && parser_->stream && tokens.size() > 1 && parser_->stream->grouped();
    bool pending = false;
    for (auto token : tokens) {
        if (stopped())
            break;
        ++result.completion_tokens;
        output.token_ids.push_back(token);
        if ((parser_ && parser_->tokenizer.is_eog(token)) || request_->stop_token_ids.contains(token)) {
            stopped_ = true;
            result.finish_reason = "stop";
            break;
        }
        if (!parser_)
            continue;
        auto& emitter = parser_->emitter;
        emitter.append(parser_->tokenizer.piece(token, request_->preserved_tokens.count(token)));
        if (group)
            pending = true;
        else
            parser_->parse(true, result, output);
        if (emitter.stopped()) {
            stopped_ = true;
            result.finish_reason = "stop";
        }
    }
    // A speculative window publishes a single delta. Stop checks still run per token.
    if (pending)
        parser_->parse(true, result, output);
    metrics.mark_token(output.token_ids.size());
    return output;
}

TokenOutput InferenceOutput::finish() {
    TokenOutput output;
    if (finished_)
        return output;
    finished_ = true;
    // Cancellation discards buffered output, including a pending tool batch.
    if (result.cancelled) {
        result.finish_reason = "cancelled";
        return output;
    }
    const bool exhausted = !stopped_ && result.completion_tokens >= request_->sampling.max_tokens;
    if (parser_) {
        if (!parser_->emitter.stopped())
            parser_->emitter.flush();
        // A token-limited response can end inside a tool's JSON arguments.
        parser_->parse(exhausted, result, output);
    }
    if (exhausted)
        result.finish_reason = "length";
    else if (!result.tool_calls.empty())
        result.finish_reason = "tool_calls";
    return output;
}

} // namespace tyloi::engine
