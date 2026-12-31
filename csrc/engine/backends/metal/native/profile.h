#pragma once

#include <algorithm>
#include <string_view>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

#include "stream.h"
#include "engine/executor.h"

namespace tyloi::metal {

// Host wall time includes explicit evaluation and completion waits.
std::unique_ptr<tyloi::Executor::Timer> timer(std::shared_ptr<Stream> stream);
std::unique_ptr<tyloi::Executor::Profile> profile(std::shared_ptr<Stream> stream, const char* name);

inline void eval_with_timing(mlx::core::array& value) {
    tyloi::profiling::measure([&value]() { tyloi::metal::eval(value); });
}

inline void eval_with_timing(std::vector<mlx::core::array> values) {
    tyloi::profiling::measure([values = std::move(values)]() mutable { tyloi::metal::eval(std::move(values)); });
}

inline void profile_eval(std::string_view component, mlx::core::array& value) {
    tyloi::profiling::component(component, [&value]() { tyloi::metal::eval(value); });
}

inline void profile_eval(std::string_view component, std::vector<mlx::core::array> values) {
    tyloi::profiling::component(component,
                                [values = std::move(values)]() mutable { tyloi::metal::eval(std::move(values)); });
}

} // namespace tyloi::metal
