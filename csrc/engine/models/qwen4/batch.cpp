#include "engine/models/qwen4/batch.h"
#include "engine/models/common/mtp.h"
#include "engine/models/common/target_taps.h"
#include "engine/models/qwen4/ops.h"
#include "engine/weights/cache/workspace.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>
#include "engine/models/qwen4/runtime_family.h"

namespace tyloi::models::qwen4 {
#include "engine/models/common/qwen4/batch.inc"
} // namespace tyloi::models::qwen4
