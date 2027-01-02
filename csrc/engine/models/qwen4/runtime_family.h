#pragma once

#include "engine/models/common/target_tap_plan.h"
#include "engine/models/qwen4/variant.h"

namespace tyloi::models::qwen4 {

constexpr TargetTapPlan target_tap_plan(Variant variant) {
    return {variant == Variant::preview ? TargetTapSource::layer_output : TargetTapSource::next_attention_input};
}

} // namespace tyloi::models::qwen4
