#include "engine/models/qwen4_exp/batch.h"
#include "engine/models/common/mtp.h"
#include "engine/models/common/target_taps.h"
#include "engine/models/qwen4_exp/ops.h"
#include "engine/weights/cache/workspace.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>
#include "engine/models/qwen4_exp/runtime_family.h"

namespace tyloi::models::qwen4_exp {
#include "engine/models/common/qwen4/batch.inc"
} // namespace tyloi::models::qwen4_exp
