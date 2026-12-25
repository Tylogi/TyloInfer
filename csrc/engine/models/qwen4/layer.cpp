#include "engine/models/qwen4/layer.h"
#include "engine/models/qwen4/state.h"
#include "engine/weights/moe/batch.h"

#include <stdexcept>
#include <utility>
#include <vector>
#include "engine/models/qwen4/runtime_family.h"

namespace tyloi::models::qwen4 {
#include "engine/models/common/qwen4/layer.inc"
} // namespace tyloi::models::qwen4
