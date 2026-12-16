#pragma once

#include "engine/models/session/paged.h"
#include "engine/state/session/prefix_blocks.h"

struct TextSessionState;

namespace tyloi::models::qwen4_exp {

SessionBlockPayload encode_block(const TextSessionState&, std::size_t, std::size_t);
TextSessionState decode_session(const std::vector<SessionBlockPayload>&,
                                const std::vector<int64_t>&, std::size_t);
TextSessionState decode_prefix(tyloi::cache::PrefixBlockStore&,
    std::vector<tyloi::cache::BlockHash>& blocks, const std::vector<std::int64_t>& prompt);
bool exact(const SessionBlockPayload&, bool predictor = false);
bool checkpoint_needs_update(const SessionBlockPayload&, const TextSessionState&);

} // namespace tyloi::models::qwen4_exp
