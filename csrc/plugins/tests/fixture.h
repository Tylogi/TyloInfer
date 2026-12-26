#pragma once

#include "plugins/abi.h"

namespace {
int32_t TYLOINFER_PLUGIN_CALL probe(char*, size_t) { return 1; }
const void* TYLOINFER_PLUGIN_CALL get_interface(const char*, uint32_t) { return nullptr; }

constexpr TyloInferPluginV1 fixture(uint32_t abi) {
    return {sizeof(TyloInferPluginV1), abi, TYLOINFER_PLUGIN_CUDA, 12, "fixture", "1", probe, get_interface};
}
} // namespace
