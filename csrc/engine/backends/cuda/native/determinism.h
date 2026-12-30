#pragma once

#include <atomic>

namespace tyloi::cuda {

// Set once by the CLI before starting worker threads.
inline std::atomic<bool> deterministic_requested{false};

inline bool deterministic() {
    return deterministic_requested.load(std::memory_order_relaxed);
}

} // namespace tyloi::cuda
