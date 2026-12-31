#pragma once

#include "engine/models/qwen4_exp/ops.h"

namespace tyloi::models::qwen4_exp {

std::unique_ptr<Model> make_model(tensor::Device target, bool enable_optimizations = true);
bool optimization_package_available() noexcept;

} // namespace tyloi::models::qwen4_exp
