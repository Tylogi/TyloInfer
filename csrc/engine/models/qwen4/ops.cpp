#include "engine/models/qwen4/ops.h"
#include "engine/models/qwen4/state.h"
#include "engine/models/common/target_taps.h"
#include "engine/models/common/mtp.h"
#include "engine/weights/cache/workspace.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>
#include "engine/models/qwen4/runtime_family.h"

namespace tyloi::models::qwen4 {
static const char* family_model_type(const Config& config) {
    return config.experts ? "qwen4_moe" : family_role;
}
#include "engine/models/common/qwen4/ops.inc"
} // namespace tyloi::models::qwen4
