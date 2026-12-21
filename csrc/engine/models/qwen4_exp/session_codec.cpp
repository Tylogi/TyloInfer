#include "engine/models/qwen4_exp/session_codec.h"
#include "engine/models/session/codec.h"

#include "engine/models/session/snapshot.h"
#include "engine/models/session/ram_session.h"
#include "engine/models/qwen4_exp/snapshot.h"
#include "engine/ops/ops.h"
#include "engine/state/kv/qsa/session.h"

#include <algorithm>
#include <array>

namespace tyloi::models::qwen4_exp {

static constexpr auto& session_magic = SessionBlockMagic::qwen4_exp;

#include "engine/models/common/qwen4/session_codec.inc"

} // namespace tyloi::models::qwen4_exp
