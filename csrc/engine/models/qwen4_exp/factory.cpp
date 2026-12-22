#include "engine/models/qwen4_exp/factory.h"

#if TYLOINFER_DYNAMIC_OPTIMIZATIONS
#include "engine/plugins/qwen4/model.h"
#include "engine/plugins/qwen4/bridge.h"
#include "engine/plugins/cuda.h"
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
    if (enable_optimizations && target.is_cuda() && plugins::cuda_selection() != "off")
        return std::make_unique<optimizations::qwen4::RoutedModel>(target);
#endif
    return std::make_unique<Model>();
}

} // namespace tyloi::models::qwen4_exp
