#pragma once

#include "engine/models/session/state.h"

namespace tyloi::models::hy4_flash {

SessionBlockPayload encode_block(const TextSessionState&, std::size_t block_size, std::size_t index);
TextSessionState decode_session(const std::vector<SessionBlockPayload>&, const std::vector<std::int64_t>& tokens,
                                std::size_t block_size);
bool exact(const SessionBlockPayload&, bool predictor = false);

} // namespace tyloi::models::hy4_flash
