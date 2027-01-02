#include "engine/models/qwen4/factory.h"

#if TYLOINFER_DYNAMIC_OPTIMIZATIONS
#include "engine/plugins/qwen4/model.h"
#include "engine/plugins/qwen4/bridge.h"
#endif

namespace tyloi::models::qwen4 {

bool optimization_package_available() noexcept {
#if TYLOINFER_DYNAMIC_OPTIMIZATIONS
    return optimizations::qwen4::available();
#else
    return false;
#endif
}

std::unique_ptr<Model> make_model(tensor::Device target, Variant variant, bool enable_optimizations) {
#if TYLOINFER_DYNAMIC_OPTIMIZATIONS
    if (enable_optimizations && variant == Variant::preview && target.is_cuda())
        return std::make_unique<optimizations::qwen4::RoutedModel>(target);
    if (enable_optimizations && variant == Variant::released && optimizations::qwen4::select_package(target))
        return std::make_unique<optimizations::qwen4::Model>();
#endif
    return std::make_unique<Model>(variant);
}

} // namespace tyloi::models::qwen4
