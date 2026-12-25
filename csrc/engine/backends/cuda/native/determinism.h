#pragma once

#include "env.h"

namespace tyloi::cuda {

inline constexpr char deterministic_option[] = "TYLOINFER_DETERMINISTIC";

// Set once by the CLI before starting worker threads.
inline bool deterministic_requested = false;

inline bool deterministic() {
    return deterministic_requested || env_flag(deterministic_option, false);
}

} // namespace tyloi::cuda
