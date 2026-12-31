#pragma once

#include "engine/requests/chat.h"
#include "engine/requests/result.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <unordered_set>
#include <variant>
#include <vector>

namespace tyloi::engine {

struct DuplexSessionParams {
    std::vector<int64_t> system_prefix;
    std::vector<int64_t> system_suffix;
    std::vector<float> reference_audio_features;
    int32_t reference_audio_frames = 0;
    std::vector<int64_t> special_ids;
    std::vector<int64_t> forbidden_ids;
    bool greedy = false;
    double temperature = 0.7;
    int32_t top_k = 100;
    double top_p = 0.8;
    double listen_probability_scale = 1.0;
    double repetition_penalty = 1.05;
    int32_t repetition_window = 512;
    double length_penalty = 1.0;
    double tts_temperature = 0.8;
    double tts_repetition_penalty = 1.05;
    uint64_t seed = 0;
};

struct DuplexStepInput {
    std::vector<float> audio_features;
    std::vector<int64_t> text_tokens;
    int32_t audio_frames = 0;
    int64_t audio_prefix_extra_frames = 0;
    int64_t audio_suffix_extra_frames = 0;
    int32_t max_new_speak_tokens = 20;
    bool force_listen = false;
    bool force_speak = false;
};

struct DuplexStepResult {
    std::vector<int64_t> generated_tokens;
    std::vector<int32_t> audio_tokens;
    bool is_listen = false;
    bool end_of_turn = false;
    bool tts_force_flush = false;
    int64_t audio_chunk_index = 0;
    int64_t language_cache_position = 0;
    int64_t audio_cache_position = 0;
    int64_t tts_cache_position = 0;
    double inference_ms = 0.0;
};

struct SessionCommand {
    enum class Kind { fork, close, clear, trim, budget, refresh, memory_budget, metrics } kind;
    std::string source, target;
    std::uint64_t bytes = 0;
    std::optional<std::uint64_t> disk_bytes;
    std::optional<std::uint64_t> weight_bytes;
    std::optional<std::uint64_t> ram_bytes;
};

struct SessionResult {
    std::uint64_t count = 0;
    Metrics metrics;
};

struct DecodeTokens {
    std::vector<std::int64_t> tokens;
    std::unordered_set<std::int64_t> excluded;
};

struct PrepareDuplex {
    std::string prompt;
    DuplexSessionParams parameters;
};

struct PrepareDuplexStep {
    std::string text;
    DuplexStepInput input;
};

struct StopDuplex {};
struct GetMetrics {};

struct CountTokens {
    std::string prompt;
    std::optional<ChatInput> chat;
};

struct ScoreText {
    std::string prompt;
    std::vector<std::string> continuations;
    bool next_token = false;
    std::function<bool()> cancelled;
};

struct ScoreTokens {
    std::vector<std::vector<std::int64_t>> sequences;
    std::vector<std::vector<std::int64_t>> targets;
    std::size_t prompt_tokens = 0;
    bool next_token = false;
};

struct TokenCount {
    std::size_t prompt_tokens = 0;
    std::int64_t context_size = 0;
};

struct TokenLikelihood {
    std::vector<std::int64_t> token_ids;
    std::vector<double> token_logprobs;
    double log_likelihood = 0;
};

struct LikelihoodResult {
    std::size_t prompt_tokens = 0;
    std::vector<TokenLikelihood> scores;
};

using ControlRequest = std::variant<DecodeTokens, PrepareDuplex, PrepareDuplexStep, DuplexSessionParams,
                                    DuplexStepInput, StopDuplex, GetMetrics, CountTokens, ScoreText, ScoreTokens>;

using ControlResult = std::variant<std::monostate, std::string, DuplexSessionParams, DuplexStepInput, DuplexStepResult,
                                   Metrics, TokenCount, LikelihoodResult>;

} // namespace tyloi::engine
