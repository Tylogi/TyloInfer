#pragma once

#include "engine/models/common/target_tap_plan.h"

namespace tyloi::models::qwen4_exp {
namespace family = ::tyloi::models::qwen4_exp;
inline constexpr char family_role[] = "qwen4_exp";
inline constexpr TargetTapPlan<TargetTapSource::layer_output> target_tap_plan{};
} // namespace tyloi::models::qwen4_exp
