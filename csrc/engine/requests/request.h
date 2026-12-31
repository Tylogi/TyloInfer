#pragma once

#include "chat.h"
#include "media.h"
#include "sampling.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace tyloi::engine {

// Describes the portion of a rendered prompt whose KV state is stable across
// requests. A runtime may retain this exact token prefix after generation and
// reuse it only when the next request starts with the same token sequence.
struct PromptCachePlan {
    std::string session_id;
    size_t stable_prefix_tokens = 0;
    bool cache_output_tokens = false;
    size_t system_prefix_tokens = 0;
    size_t minimum_cached_tokens = 0;
};

struct DecisionTextRead {
    std::string prompt, state, instructions, type;
    std::vector<std::string> labels, option_texts;
    bool binary = false;
};

struct DecisionText {
    std::vector<DecisionTextRead> reads;
    std::map<std::string, std::string> chat_template_kwargs;
    std::string cache_salt;
    std::string model_format_request;
    bool prefix_cache = true, full_vocabulary = true;
};

struct DecisionTokenRead {
    std::vector<std::int64_t> prompt, labels;
    std::int64_t bidirectional_prefix = 0;
    std::string type;
};

struct DecisionTokens {
    std::vector<DecisionTokenRead> reads;
    std::string cache_salt;
    bool prefix_cache, full_vocabulary;
};

struct DecisionReadResult {
    std::vector<double> probabilities;
    std::size_t prompt_tokens = 0, cached_tokens = 0;
    double prefill_ms = 0.0, confidence = 0.0;
    std::optional<double> label_mass;
    std::optional<bool> argmax_is_label;
    std::optional<double> score;
};

enum class InferenceInputErrorCode {
    Invalid,
    Unsupported,
    ContextLength,
    PrefixCacheMiss,
};

class InferenceInputError final : public std::runtime_error {
  public:
    InferenceInputError(InferenceInputErrorCode code, std::string message, std::string field = {});

    InferenceInputErrorCode code;
    std::string field;
};

struct InferenceInput {
    bool chat = true;
    bool stream = false;
    bool include_usage = false;
    std::string prompt;
    std::optional<ChatInput> chat_input;
    std::vector<std::string> stops;
    SamplingParams sampling;
    PromptCachePlan cache_plan;
    std::optional<MultimodalInput> media;
    bool prefix_cache_enabled = true;
    std::optional<std::size_t> benchmark_prompt_tokens;
    bool default_output_limit = false;
    std::unordered_set<std::int64_t> stop_token_ids;
};

struct InferenceRequest {
    bool chat = true;
    bool stream = false;
    bool include_usage = false;
    std::shared_ptr<const text::chat::ParserPlan> chat_parser;
    std::unordered_set<std::int64_t> preserved_tokens;
    std::vector<std::int64_t> prompt;
    std::vector<std::string> stops;
    std::unordered_set<std::int64_t> stop_token_ids;
    SamplingParams sampling;
    PromptCachePlan cache_plan;
    TokenConstraintPtr token_constraint;
    std::optional<MultimodalInput> vision;
};

using RequestId = std::string;
using Clock = std::chrono::steady_clock;

struct EngineRequest {
    RequestId id;
    InferenceInput input;
    std::optional<Clock::time_point> deadline;
    int priority = 0;
    // Pretokenized prompts bypass templating but still use the admitted model for streamed output.
    std::vector<std::int64_t> token_ids;
    std::optional<DecisionText> decision;
};

} // namespace tyloi::engine
