#include "engine/models/qwen4_exp/layer.h"
#include "engine/models/qwen4_exp/state.h"
#include "engine/weights/moe/batch.h"

#include <stdexcept>
#include <utility>
#include <vector>
#include "engine/models/qwen4_exp/runtime_family.h"

namespace tyloi::models::qwen4_exp {
#include "engine/models/common/qwen4/layer.inc"
} // namespace tyloi::models::qwen4_exp
