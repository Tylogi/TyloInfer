#include "engine/models/qwen4/state.h"
#include "engine/models/qwen4/ops.h"
#include "engine/models/session/snapshot.h"
#include "engine/models/qwen4/snapshot.h"
#include "engine/models/qwen4/predictor.h"
#include "engine/models/session/state.h"
#include "engine/weights/layout/prefetch.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>

namespace tyloi::models::qwen4 {

std::string State::session_cache_key() const {
    if (!model_.device.is_metal())
        return {};
    return model_.activation_type == tensor::kBFloat16 ? "metal-qwen4-bf16" : "metal-qwen4-fp16";
}

static constexpr auto session_kind = TextSessionStateKind::Qwen4;

#include "engine/models/common/qwen4/state.inc"

} // namespace tyloi::models::qwen4
