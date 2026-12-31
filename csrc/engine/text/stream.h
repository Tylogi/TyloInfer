#pragma once

#include "engine/requests/chat.h"
#include "engine/requests/result.h"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::text {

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

bool needs_chat_parser(const chat::ParserPlan& plan);

class ChatStream {
  public:
    explicit ChatStream(std::shared_ptr<const chat::ParserPlan> plan);
    bool grouped() const;
    void parse(const std::string& generated, bool partial, const std::string& request_id,
               engine::InferenceResult& result, engine::TokenOutput& output);

  private:
    std::shared_ptr<const chat::ParserPlan> plan_;
    engine::Message previous_;
};

} // namespace tyloi::text
