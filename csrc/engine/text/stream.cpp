#include "stream.h"

#include "chat/templates.h"
#include "engine/util/strings.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace tyloi::engine {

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

bool needs_chat_parser(const ParserPlan& plan) { return parser_needs_stream(plan); }

ChatStream::ChatStream(std::shared_ptr<const ParserPlan> plan) : plan_(std::move(plan)) {
    if (!plan_)
        throw std::invalid_argument("chat stream requires a parser plan");
    parser_init_continuation(*plan_, previous_);
}

bool ChatStream::grouped() const { return parser_grouped(*plan_); }

void ChatStream::parse(const std::string& generated, bool partial, const std::string& request_id,
                       InferenceResult& result, TokenOutput& output) {
    parser_step(*plan_, generated, partial, request_id, previous_, result, output);
}

} // namespace tyloi::engine
