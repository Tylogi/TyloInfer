#include "engine/models/qwen4_exp/factory.h"

namespace tyloi::models::qwen4_exp {

bool optimization_package_available() noexcept { return false; }

std::unique_ptr<Model> make_model(Device, bool) {
    return std::make_unique<Model>();
}

} // namespace tyloi::models::qwen4_exp
