#include "stream.h"

#include "chat/format.h"
#include "engine/util/strings.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace tyloi::text {

TextEmitter::TextEmitter(std::vector<std::string> stops) : stops_(std::move(stops)) {
    stops_.erase(std::remove(stops_.begin(), stops_.end(), std::string{}), stops_.end());
}

bool TextEmitter::append(const std::string& piece) {
    if (stopped_)
        return false;
    pending_ += piece;
    std::size_t stop_pos = std::string::npos;
    for (const auto& stop : stops_) {
        const std::size_t pos = pending_.find(stop);
        if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
            stop_pos = pos;
        }
    }
    if (stop_pos != std::string::npos) {
        if (!emit_prefix(stop_pos, true))
            return false;
        pending_.clear();
        stopped_ = true;
        return false;
    }

    std::size_t retain = 0;
    for (const auto& stop : stops_) {
        const std::size_t max_prefix = std::min(stop.size() - 1, pending_.size());
        for (std::size_t n = 1; n <= max_prefix; ++n) {
            if (pending_.compare(pending_.size() - n, n, stop, 0, n) == 0) {
                retain = std::max(retain, n);
            }
        }
    }
    return emit_prefix(pending_.size() - retain);
}

bool TextEmitter::flush() { return emit_prefix(pending_.size(), true); }

bool TextEmitter::emit_prefix(std::size_t limit, bool at_end) {
    pending_.erase(0, util::append_utf8_prefix(pending_, limit, at_end, output_));
    return true;
}

bool needs_chat_parser(const chat::ParserPlan& plan) {
    const auto& parser = plan.params;
    return !parser.parser.empty() || !parser.generation_prompt.empty() ||
           parser.format != chat::COMMON_CHAT_FORMAT_CONTENT_ONLY || parser.is_continuation || parser.debug;
}

ChatStream::ChatStream(std::shared_ptr<const chat::ParserPlan> plan) : plan_(std::move(plan)) {
    if (!plan_)
        throw std::invalid_argument("chat stream requires a parser plan");
    if (plan_->params.is_continuation && !plan_->params.echo)
        previous_ = chat::common_chat_parse("", true, plan_->params);
}

bool ChatStream::grouped() const { return !plan_->params.parser.empty(); }

void ChatStream::parse(const std::string& generated, bool partial, const std::string& request_id,
                       engine::InferenceResult& result, engine::TokenOutput& output) {
    auto parsed = chat::common_chat_parse(generated, partial, plan_->params);
    if (chat::message_empty(parsed))
        return;
    chat::set_tool_call_ids(parsed, previous_, request_id);
    auto diffs = chat::compute_diffs(previous_, parsed);
    if (output.diffs.empty())
        output.diffs = std::move(diffs);
    else
        output.diffs.insert(output.diffs.end(), std::make_move_iterator(diffs.begin()),
                            std::make_move_iterator(diffs.end()));
    previous_ = std::move(parsed);
    result.text = previous_.content;
    result.reasoning_text = previous_.reasoning_content;
    // Fragments can stream immediately, but only a finished call may be executed.
    if (!partial)
        result.tool_calls = previous_.tool_calls;
}

} // namespace tyloi::text
