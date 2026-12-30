#pragma once
#include "engine/plugins/loader.h"
#include <cuda_runtime_api.h>

namespace tyloi::plugins {
// Resolve once on the loading thread, with the destination device current.
inline const void* cuda_interface(std::string_view package, const char* name, uint32_t version) noexcept {
    static const TyloInferPluginHostV1 host{sizeof(TyloInferPluginHostV1), TYLOINFER_PLUGIN_ABI, CUDART_VERSION / 1000,
                                            sizeof(void*) * 8, nullptr};
    try {
        const auto* plugin = load(package, host);
        char error[256]{};
        if (!plugin || plugin->probe(error, sizeof(error)) != 1)
            return nullptr;
        return plugin->get_interface(name, version);
    } catch (...) {
        return nullptr;
    }
}
} // namespace tyloi::plugins
