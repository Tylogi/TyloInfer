#pragma once

#include "engine/backends/cuda/executor/graph/window.h"

#include <exception>

namespace tyloi::cuda::test {

template <class Forward, class Restore, class Release = void (*)()>
void capture_test_window(DecodeWindow& window, Forward&& forward, Restore&& restore, Release release = +[] {}) {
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
        restore();
        release();
        recording->release_warm_outputs();
        recording->pause();
        recording->resume();
    }
    recording->complete();
}

} // namespace tyloi::cuda::test
