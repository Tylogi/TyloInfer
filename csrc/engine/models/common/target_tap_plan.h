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
template <TargetTapSource Source> struct TargetTapPlan {
    static constexpr bool at_input = Source == TargetTapSource::next_attention_input;
    static constexpr std::string_view feature_key = at_input ? "\nattention-input" : "";
    static constexpr std::int64_t available_layers(std::int64_t blocks) {
        return at_input && blocks > 0 ? blocks - 1 : blocks;
    }
    static constexpr TargetTapStreams streams(std::int64_t residual_streams) {
        return {at_input ? 1 : residual_streams, Source};
    }
    static constexpr std::int64_t target(std::int64_t block) { return at_input ? block - 1 : block; }
    static constexpr bool needs_output(const auto& taps, std::int64_t block) {
        return !at_input && taps.contains(block);
    }
    template <class Value> static constexpr Value* input_slot(const auto& taps, std::int64_t block, Value& input) {
        return at_input && block > 0 && taps.contains(target(block), Source) ? &input : nullptr;
    }
    static constexpr void capture_input(auto& taps, std::int64_t block, const auto& input) {
        if constexpr (at_input) {
            if (block > 0)
                taps.capture(target(block), input);
        }
    }
    static constexpr void capture_output(auto& taps, std::int64_t block, const auto& output) {
        if constexpr (!at_input)
            taps.capture(target(block), output);
    }
    static constexpr void capture(auto& taps, std::int64_t block, const auto& input, const auto& output) {
        capture_input(taps, block, input);
        capture_output(taps, block, output);
    }
};

} // namespace tyloi::models
