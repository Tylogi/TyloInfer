#pragma once

#include <cstdint>
#include <string_view>

namespace tyloi::models {

enum class TargetTapSource { layer_output, next_attention_input };

struct TargetTapStreams {
    std::int64_t count;
    TargetTapSource source;
    constexpr TargetTapStreams(std::int64_t count, TargetTapSource source = TargetTapSource::layer_output)
        : count(count), source(source) {}
};

// A draft requests logical layer numbers. Some targets expose their state at
// the next block's attention input, after the residual streams have been mixed.
struct TargetTapPlan {
    TargetTapSource source;
    constexpr bool at_input() const { return source == TargetTapSource::next_attention_input; }
    constexpr std::string_view feature_key() const { return at_input() ? "\nattention-input" : ""; }
    constexpr std::int64_t available_layers(std::int64_t blocks) const {
        return at_input() && blocks > 0 ? blocks - 1 : blocks;
    }
    constexpr TargetTapStreams streams(std::int64_t residual_streams) const {
        return {at_input() ? 1 : residual_streams, source};
    }
    constexpr std::int64_t target(std::int64_t block) const { return at_input() ? block - 1 : block; }
    constexpr bool needs_output(const auto& taps, std::int64_t block) const {
        return !at_input() && taps.contains(block);
    }
    template <class Value> constexpr Value* input_slot(const auto& taps, std::int64_t block, Value& input) const {
        return at_input() && block > 0 && taps.contains(target(block), source) ? &input : nullptr;
    }
    constexpr void capture_input(auto& taps, std::int64_t block, const auto& input) const {
        if (at_input()) {
            if (block > 0)
                taps.capture(target(block), input);
        }
    }
    constexpr void capture_output(auto& taps, std::int64_t block, const auto& output) const {
        if (!at_input())
            taps.capture(target(block), output);
    }
    constexpr void capture(auto& taps, std::int64_t block, const auto& input, const auto& output) const {
        capture_input(taps, block, input);
        capture_output(taps, block, output);
    }
};

} // namespace tyloi::models
