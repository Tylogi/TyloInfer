#include "engine/models/dflash2/load.h"
#if TYLOINFER_HAS_CUDA
#include "engine/models/dflash2/model.h"
#endif
#if TYLOINFER_HAS_METAL
#include "engine/backends/metal/models/dflash2.h"
#endif

namespace tyloi::models::dflash2 {
std::unique_ptr<Mtp> load_predictor(const CausalModel& target, const std::filesystem::path& path, Device device,
                                    std::int64_t hidden, std::int64_t vocabulary, std::int64_t layers,
                                    std::string_view feature_key) {
#if TYLOINFER_HAS_CUDA
    if (device.is_cuda()) {
        auto draft = load(target, path, device, hidden, vocabulary, layers);
        draft->cache_key.append(feature_key);
        return draft;
    }
#endif
#if TYLOINFER_HAS_METAL
    if (device.is_metal())
        return metal::load_dflash2(target, path, hidden, vocabulary, layers, feature_key);
#endif
    throw std::invalid_argument("DFlash2 requires a supported accelerator backend");
}
} // namespace tyloi::models::dflash2
