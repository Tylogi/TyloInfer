#pragma once

#include "engine/models/qwen4/model.h"

namespace tyloi::models::qwen4 {

std::unique_ptr<Model> make_model(tensor::Device target, Variant variant, bool enable_optimizations = true);
bool optimization_package_available() noexcept;

} // namespace tyloi::models::qwen4
