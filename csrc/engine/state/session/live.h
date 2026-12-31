#pragma once

#include "engine/tensor/tensor.h"
#include "engine/state/session/media.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace tyloi::models {
struct Mtp;
}

namespace tyloi::state {

// Describes the committed contents of an idle request's existing storage.
// It owns no additional KV or recurrent-state allocation.
struct LiveSession {
    std::vector<std::int64_t> tokens;
    std::string session, input_key;
    std::uint64_t revision = 0;
    const models::Mtp* predictor = nullptr;
    std::int64_t predictor_position = 0;
    tensor::Tensor last_hidden;
    std::vector<MediaSpan> media_spans;

    bool matches(std::int64_t position, const std::vector<std::int64_t>& prompt, std::size_t limit,
                 const std::string& requested_session, const std::string& key, std::uint64_t current_revision,
                 const models::Mtp* requested_predictor, std::int64_t current_predictor_position,
                 std::span<const MediaSpan> media = {}) const {
        return position > 0 && std::uint64_t(position) == tokens.size() && tokens.size() < prompt.size() &&
               tokens.size() <= limit && session == requested_session && input_key == key &&
               revision == current_revision && predictor == requested_predictor &&
               matches_media_prefix(media_spans, media, tokens.size()) &&
               (!predictor || (last_hidden && predictor_position == current_predictor_position)) &&
               std::equal(tokens.begin(), tokens.end(), prompt.begin());
    }
};

} // namespace tyloi::state
