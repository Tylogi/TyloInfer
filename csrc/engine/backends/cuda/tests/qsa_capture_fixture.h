#pragma once

#include "engine/backends/cuda/executor/graph/window.h"
#include <exception>

namespace qsa_test {
template <class Forward> void capture(tyloi::cuda::DecodeWindow& window, Forward&& forward) {
    auto recording = window.begin_capture();
    while (recording->next()) {
        bool warm;
        try {
            forward();
            warm = recording->finish();
        } catch (...) {
            if (!recording->retry(std::current_exception()))
                throw;
            warm = true;
        }
        if (!warm)
            break;
        recording->pause();
        recording->resume();
    }
    recording->complete();
}

} // namespace qsa_test
