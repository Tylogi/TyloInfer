#pragma once
#include "plugins/abi.h"
#include <filesystem>
#include <string_view>

namespace tyloi::plugins {
// Loaded modules remain mapped until process exit: captured graphs retain code pointers.
// Missing or incompatible files are not cached, allowing installation before model reload.
const TyloInferPluginV1* load(std::string_view id, const TyloInferPluginHostV1& host);
std::filesystem::path directory();
bool compatible(const TyloInferPluginV1* plugin, std::string_view id,
    const TyloInferPluginHostV1& host) noexcept;
}
