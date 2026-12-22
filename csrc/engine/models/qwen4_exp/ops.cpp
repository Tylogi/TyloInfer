#include "engine/models/qwen4_exp/ops.h"
#include "engine/models/qwen4_exp/state.h"
#include "engine/models/common/target_taps.h"
#include "engine/models/common/mtp.h"
#include "engine/weights/cache/workspace.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>
#include "engine/models/qwen4_exp/runtime_family.h"

namespace tyloi::models::qwen4_exp {
static const char* family_model_type(const Config&) { return family_role; }
#include "engine/models/common/qwen4/ops.inc"
} // namespace tyloi::models::qwen4_exp
