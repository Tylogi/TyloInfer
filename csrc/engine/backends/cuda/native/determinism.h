#pragma once

#include "env.h"

namespace tyloi::cuda {

inline constexpr char deterministic_option[] = "TYLOINFER_DETERMINISTIC";

inline bool deterministic() {
    return env_flag(deterministic_option, false);
}

} // namespace tyloi::cuda
