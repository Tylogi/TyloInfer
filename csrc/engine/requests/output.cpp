#include "output.h"

#include "emitter.h"

#include <algorithm>
#include <memory>
#include <utility>

namespace tyloi::engine {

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

InferenceOutput::InferenceOutput(const InferenceRequest& request, const MfqTokenizer* tokenizer, std::string request_id)
    : request_(request), tokenizer_(tokenizer), id_(std::move(request_id)), emitter_(request.stops) {
    if (tokenizer_ && request_.chat && request_.chat_parser.is_continuation && !request_.chat_parser.echo)
        message_ = common_chat_parse("", true, request_.chat_parser);
}

bool InferenceOutput::stopped() const noexcept {
    return stopped_ || result.cancelled || result.completion_tokens >= request_.sampling.max_tokens;
}

void InferenceOutput::parse(std::string piece, bool partial, TokenOutput& output) {
    if (!tokenizer_)
        return;
    // With no grammar or assistant prefix the parser only copies the input.
    const auto& parser = request_.chat_parser;
    if (!request_.chat ||
        (parser.parser.empty() && parser.generation_prompt.empty() &&
         parser.format == COMMON_CHAT_FORMAT_CONTENT_ONLY && !parser.is_continuation && !parser.debug)) {
        result.text += piece;
        if (!piece.empty()) {
            common_chat_msg_diff diff;
            diff.content_delta = std::move(piece);
            output.diffs.push_back(std::move(diff));
        }
        return;
    }
    generated_ += piece;
    auto parsed = common_chat_parse(generated_, partial, request_.chat_parser);
    if (parsed.empty())
        return;
    if (partial)
        parsed.tool_calls.clear();
    parsed.set_tool_call_ids(tool_ids_, [&] { return "call_" + id_ + "_" + std::to_string(tool_ids_.size()); });
    auto diffs = common_chat_msg_diff::compute_diffs(message_, parsed);
    output.diffs.insert(output.diffs.end(), std::make_move_iterator(diffs.begin()),
                        std::make_move_iterator(diffs.end()));
    message_ = std::move(parsed);
    result.text = message_.content;
    result.reasoning_text = message_.reasoning_content;
    result.tool_calls = message_.tool_calls;
}

TokenOutput InferenceOutput::append(const std::vector<std::int64_t>& tokens) {
    TokenOutput output;
    const bool group = request_.chat && tokens.size() > 1 && !request_.chat_parser.parser.empty();
    bool pending = false;
    for (auto token : tokens) {
        if (stopped())
            break;
        ++result.completion_tokens;
        output.token_ids.push_back(token);
        if (tokenizer_ ? tokenizer_->is_eog(token) : request_.stop_token_ids.contains(token)) {
            stopped_ = true;
            result.finish_reason = "stop";
            break;
        }
        if (!tokenizer_)
            continue;
        emitter_.append(tokenizer_->piece(token, request_.preserved_tokens.count(token)));
        if (group)
            pending = true;
        else
            parse(emitter_.take(), true, output);
        if (emitter_.stopped()) {
            stopped_ = true;
            result.finish_reason = "stop";
        }
    }
    // A speculative window publishes a single delta. Stop checks still run per token.
    if (pending)
        parse(emitter_.take(), true, output);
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
    if (!emitter_.stopped())
        emitter_.flush();
    const bool exhausted = !stopped_ && result.completion_tokens >= request_.sampling.max_tokens;
    // A token-limited response can end inside a tool's JSON arguments.
    parse(emitter_.take(), exhausted, output);
    if (exhausted)
        result.finish_reason = "length";
    else if (!result.tool_calls.empty())
        result.finish_reason = "tool_calls";
    return output;
}

} // namespace tyloi::engine
