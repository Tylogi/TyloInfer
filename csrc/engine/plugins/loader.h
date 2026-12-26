#pragma once
#include "plugins/abi.h"
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace tyloi::plugins {
// Loaded modules remain mapped until process exit: captured graphs retain code pointers.
// Missing or incompatible files are not cached, allowing installation before model reload.
const TyloInferPluginV1* load(std::string_view id, const TyloInferPluginHostV1& host);
std::filesystem::path directory();
bool loaded(std::string_view id);
std::vector<std::string> loaded_packages();
// Serialize the final install with library loading; mapped code cannot be replaced.
bool replace_installation(std::string_view id, const std::function<void()>& commit);
bool compatible(const TyloInferPluginV1* plugin, std::string_view id, const TyloInferPluginHostV1& host) noexcept;
} // namespace tyloi::plugins
