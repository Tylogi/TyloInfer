#include "engine/models/qwen4_exp/ops.h"
#include "engine/models/qwen4_exp/load.h"
#include "engine/models/qwen4_exp/factory.h"
#include "engine/models/qwen4_exp/components.h"
#include "engine/models/qwen4_exp/layer.h"
#include "engine/weights/loader.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/tensor/encoding/dense/blob.h"
#include "engine/weights/memory.h"
#include "engine/weights/source/source.h"
#include "engine/weights/moe/spec.h"
#include "engine/models/qwen4_exp/predictor.h"
#include "engine/ops/ffn.h"
#include "engine/ops/gdn.h"
#include "engine/ops/qsa.h"
#include "engine/ops/residual.h"

#include "engine/models/load.h"
#include "engine/models/common/load.h"
#include "engine/models/source/model_config.h"
#include "engine/models/source/model_graph.h"
#include "engine/models/source/model.h"
#include "engine/residency.h"

#include <algorithm>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include "engine/models/qwen4_exp/runtime_family.h"

namespace tyloi::models::qwen4_exp {
constexpr bool configure_final_residual = false;
#include "engine/models/common/qwen4/load.inc"
} // namespace tyloi::models::qwen4_exp
