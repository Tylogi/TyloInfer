#include "engine/models/qwen4/predictor.h"
#include "engine/models/common/predictor_reset.h"
#include "engine/models/qwen4/state.h"
#include "engine/models/qwen4/layer.h"
#include "engine/config.h"
#include "engine/ops/ops.h"
#include "engine/ops/residual.h"
#include "engine/ops/ffn.h"
#include "engine/ops/qsa.h"
#include "engine/weights/cache/workspace.h"
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace tyloi::models::qwen4 {

#include "engine/models/common/qwen4/predictor.inc"

} // namespace tyloi::models::qwen4
