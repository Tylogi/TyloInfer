#include "engine/models/qwen4/ops.h"
#include "engine/models/qwen4/load.h"
#include "engine/models/qwen4/factory.h"
#include "engine/models/qwen4/components.h"
#include "engine/models/qwen4/layer.h"
#include "engine/weights/loader.h"
#include "engine/weights/cache/workspace.h"
#include "engine/weights/encoding/dense/blob.h"
#include "engine/weights/memory.h"
#include "engine/weights/source/read.h"
#include "engine/weights/group.h"
#include "engine/weights/moe/experts.h"
#include "engine/models/qwen4/predictor.h"
#include "engine/ops/ffn.h"
#include "engine/ops/gdn.h"
#include "engine/ops/qsa.h"
#include "engine/ops/residual.h"

#include "engine/models/load.h"
#include "engine/models/common/load.h"
#include "engine/models/source/model_config.h"
#include "engine/models/source/model_graph.h"
#include "engine/models/source/model.h"
#include "engine/weights/cache/cache.h"

#include <algorithm>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include "engine/models/qwen4/runtime_family.h"

namespace tyloi::models::qwen4 {
constexpr bool configure_final_residual = true;
#include "engine/models/common/qwen4/load.inc"
} // namespace tyloi::models::qwen4
