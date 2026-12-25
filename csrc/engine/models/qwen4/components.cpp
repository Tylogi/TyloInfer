#include "engine/models/qwen4/components.h"

#include "engine/models/common/qsa.h"
#include "engine/models/load.h"
#include "engine/models/qwen4/ops.h"
#include "engine/models/qwen4/predictor.h"
#include "engine/weights/loader.h"

#include "engine/models/dflash2/load.h"
#include "engine/models/qwen4/runtime_family.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace tyloi::models::qwen4 {

#include "engine/models/common/qwen4/components.inc"

} // namespace tyloi::models::qwen4
