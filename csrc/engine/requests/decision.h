#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tyloi::models {

enum class DecisionAttention { causal, bidirectional, prefix_bidirectional };

struct DecisionSpec {
    std::vector<std::string> codes;
    std::vector<std::int64_t> token_ids;
    DecisionAttention attention = DecisionAttention::causal;
    double temperature = 1.0;
    std::array<double, 3> primitive_temperatures{1.0, 1.0, 1.0};
    std::vector<std::pair<std::size_t, double>> question_temperatures;
    std::optional<std::size_t> max_tokens;
    bool vocabulary_readout = false;
    bool question_header = false;

    double temperature_for(std::string_view primitive, std::size_t questions) const;
};

} // namespace tyloi::models

namespace tyloi::engine {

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

} // namespace tyloi::engine
