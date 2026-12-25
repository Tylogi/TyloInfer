#pragma once

#include "env.h"
#include <atomic>

namespace tyloi::cuda {

inline constexpr char deterministic_option[] = "TYLOINFER_DETERMINISTIC";

// Set once by the CLI before starting worker threads.
inline std::atomic<bool> deterministic_requested{false};

inline bool deterministic() {
    return deterministic_requested.load(std::memory_order_relaxed) || env_flag(deterministic_option, false);
}

} // namespace tyloi::cuda
