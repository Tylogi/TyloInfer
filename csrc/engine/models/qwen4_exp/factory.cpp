#include "engine/models/qwen4_exp/factory.h"

#if TYLOINFER_DYNAMIC_OPTIMIZATIONS
#include "optimizations/qwen4/model.h"
#include "optimizations/qwen4/bridge.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include <cstdlib>
#include <stdexcept>
#endif

namespace tyloi::models::qwen4_exp {

bool optimization_package_available() noexcept {
#if TYLOINFER_DYNAMIC_OPTIMIZATIONS
    return optimizations::qwen4::available();
#else
    return false;
#endif
}

std::unique_ptr<Model> make_model(Device target, bool enable_optimizations) {
#if TYLOINFER_DYNAMIC_OPTIMIZATIONS
    if (enable_optimizations && target.is_cuda()) {
        const auto* configured = std::getenv("TYLOINFER_MODEL_OPTIMIZATIONS");
        const std::string_view selection = configured ? configured : "auto";
        if (selection == "off") return std::make_unique<Model>();
        const MfqCudaGuard guard(target);
        if (!optimization_package_available()) return std::make_unique<Model>();
        if (selection != "auto")
            throw std::invalid_argument("TYLOINFER_MODEL_OPTIMIZATIONS must be auto or off");
        return std::make_unique<optimizations::qwen4::Model>();
    }
#endif
    return std::make_unique<Model>();
}

} // namespace tyloi::models::qwen4_exp
