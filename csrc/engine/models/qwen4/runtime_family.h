#pragma once

#include "engine/models/common/target_tap_plan.h"

namespace tyloi::models::qwen4 {
namespace family = ::tyloi::models::qwen4;
inline constexpr char family_role[] = "qwen4";
inline constexpr TargetTapPlan<TargetTapSource::next_attention_input> target_tap_plan{};
} // namespace tyloi::models::qwen4
