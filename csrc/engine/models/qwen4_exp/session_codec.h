#pragma once

#include "engine/models/session/paged.h"
#include "engine/state/session/prefix_blocks.h"

namespace tyloinfer::qsa { struct RamKvReadSource; }
struct TextSessionState;

namespace tyloi::models::qwen4_exp {

SessionBlockPayload encode_block(const TextSessionState&, std::size_t, std::size_t);
TextSessionState decode_session(const std::vector<SessionBlockPayload>&,
                                const std::vector<int64_t>&, std::size_t);
TextSessionState decode_prefix(tyloi::cache::PrefixBlockStore&,
    std::vector<tyloi::cache::BlockHash>& blocks, const std::vector<std::int64_t>& prompt);
using LegacyPageReader = std::function<std::pair<SessionBlockPayload,
    std::shared_ptr<const tyloinfer::qsa::RamKvReadSource>>(std::size_t)>;
// Offline import only. The caller must validate the legacy identity, page checksums and token chain.
TextSessionState decode_legacy_ram_prefix(std::size_t pages, const LegacyPageReader&,
    const std::vector<std::int64_t>& tokens, std::size_t block_size);
bool exact(const SessionBlockPayload&);
bool checkpoint_needs_update(const SessionBlockPayload&, const TextSessionState&);

} // namespace tyloi::models::qwen4_exp
