#include "engine/models/qwen4_exp/factory.h"

#if TYLOINFER_QWEN4_OPTIMIZATION_PACKAGE
#include "optimizations/qwen4/model.h"
#include <cstdlib>
#include <stdexcept>
#endif

namespace tyloi::models::qwen4_exp {

bool optimization_package_available() noexcept {
#if TYLOINFER_QWEN4_OPTIMIZATION_PACKAGE
    return true;
#else
    return false;
#endif
}

std::unique_ptr<Model> make_model(Device target, bool enable_optimizations) {
#if TYLOINFER_QWEN4_OPTIMIZATION_PACKAGE
    if (enable_optimizations && target.is_cuda()) {
        const auto* configured = std::getenv("TYLOINFER_MODEL_OPTIMIZATIONS");
        const std::string_view selection = configured ? configured : "auto";
        if (selection == "off") return std::make_unique<Model>();
        if (selection != "auto")
            throw std::invalid_argument("TYLOINFER_MODEL_OPTIMIZATIONS must be auto or off");
        return std::make_unique<optimizations::qwen4::Model>();
    }
#endif
    return std::make_unique<Model>();
}

} // namespace tyloi::models::qwen4_exp
