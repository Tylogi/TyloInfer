#pragma once
#include "engine/plugins/loader.h"
#include "engine/backends/cuda/native/env.h"
#include <cuda_runtime_api.h>
#include <cstdlib>

namespace tyloi::plugins {
inline std::string_view cuda_selection() noexcept {
    const auto* setting = std::getenv("TYLOINFER_MODEL_OPTIMIZATIONS");
    return setting ? setting : "auto";
}

inline const char* TYLOINFER_PLUGIN_CALL cuda_environment(const char* name) noexcept {
    try {
        return cuda::env_lookup(name);
    } catch (...) {
        return nullptr;
    }
}

// Resolve once on the loading thread, with the destination device current.
inline const void* cuda_interface(std::string_view package, const char* name, uint32_t version) noexcept {
    static const TyloInferPluginHostV1 host{sizeof(TyloInferPluginHostV1), TYLOINFER_PLUGIN_ABI, CUDART_VERSION / 1000,
                                            sizeof(void*) * 8, cuda_environment};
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
