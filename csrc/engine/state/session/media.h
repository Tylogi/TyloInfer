#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace tyloi {

// Each frame group occupies one span. Groups from the same video share a key.
struct MediaSpan {
    std::size_t begin, end;
    std::string key;
    std::size_t columns;

    bool operator==(const MediaSpan&) const = default;
};

inline std::vector<MediaSpan> media_prefix(std::span<const MediaSpan> media, std::size_t tokens) {
    std::vector<MediaSpan> prefix;
    for (const auto& item : media) {
        if (item.begin >= tokens)
            break;
        prefix.push_back(item);
        prefix.back().end = std::min(item.end, tokens);
    }
    return prefix;
}

inline bool matches_media_prefix(std::span<const MediaSpan> saved, std::span<const MediaSpan> current,
                                 std::size_t tokens) {
    // Linear text positions cannot be extended with a three-axis visual suffix.
    if (saved.empty() || current.empty())
        return saved.empty() && current.empty();
    for (const auto& span : saved) {
        if (current.empty())
            return false;
        const auto& item = current.front();
        if (span.begin != item.begin || span.end != std::min(item.end, tokens) || span.columns != item.columns ||
            span.key != item.key)
            return false;
        current = current.subspan(1);
    }
    return current.empty() || current.front().begin >= tokens;
}

// A checkpoint must not inherit the position offset of later frames.
inline std::int64_t media_position_delta(std::span<const MediaSpan> prefix) {
    std::int64_t delta = 0;
    for (const auto& item : prefix) {
        const auto count = item.end - item.begin;
        const auto rows = (count + item.columns - 1) / item.columns;
        delta -= count - std::max(rows, std::min(item.columns, count));
    }
    return delta;
}

} // namespace tyloi
