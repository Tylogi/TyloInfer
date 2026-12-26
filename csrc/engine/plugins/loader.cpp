#include "engine/plugins/loader.h"
#include <cstdlib>
#include <cstdio>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace tyloi::plugins {
namespace {
#ifdef _WIN32
using Module = HMODULE;
void close(Module handle) { FreeLibrary(handle); }
#else
using Module = void*;
void close(Module handle) { dlclose(handle); }
#endif
struct Entry {
    Module module;
    const TyloInferPluginV1* api;
};
struct Registry {
    std::mutex mutex;
    std::map<std::string, Entry> modules;
    std::set<std::string> reported;
};
Registry& registry() {
    static auto* value = new Registry;
    return *value;
}
std::filesystem::path executable() {
    std::vector<wchar_t> wide;
#ifdef _WIN32
    wide.resize(512);
    for (;;) {
        const auto count = GetModuleFileNameW(nullptr, wide.data(), DWORD(wide.size()));
        if (!count)
            return {};
        if (count < wide.size())
            return std::filesystem::path(std::wstring(wide.data(), count));
        wide.resize(wide.size() * 2);
    }
#else
    std::vector<char> bytes(512);
    for (;;) {
        const auto count = readlink("/proc/self/exe", bytes.data(), bytes.size());
        if (count < 0)
            return {};
        if (size_t(count) < bytes.size())
            return std::filesystem::path(std::string(bytes.data(), size_t(count)));
        bytes.resize(bytes.size() * 2);
    }
#endif
}
void report(Registry& state, const std::string& id, const char* reason) {
    if (state.reported.insert(id + ":" + reason).second)
        std::fprintf(stderr, "Optimization plugin %s unavailable (%s); using the generic implementation.\n", id.c_str(),
                     reason);
}
} // namespace
std::filesystem::path directory() {
#ifdef _WIN32
    if (const auto* setting = _wgetenv(L"TYLOINFER_PLUGIN_DIR"); setting && *setting)
        return std::filesystem::absolute(setting);
#else
    if (const auto* setting = std::getenv("TYLOINFER_PLUGIN_DIR"); setting && *setting)
        return std::filesystem::absolute(setting);
#endif
    const auto path = executable();
    if (path.empty())
        return {};
    return path.parent_path() / "plugins";
}
bool compatible(const TyloInferPluginV1* plugin, std::string_view id, const TyloInferPluginHostV1& host) noexcept {
    return plugin && plugin->struct_size >= sizeof(TyloInferPluginV1) && plugin->abi_version == TYLOINFER_PLUGIN_ABI &&
           plugin->backend == TYLOINFER_PLUGIN_CUDA && plugin->cuda_runtime_major == host.cuda_runtime_major &&
           plugin->id && id == plugin->id && plugin->version && plugin->probe && plugin->get_interface;
}
std::vector<std::string> loaded_packages() {
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    std::vector<std::string> result;
    result.reserve(state.modules.size());
    for (const auto& entry : state.modules)
        result.push_back(entry.first);
    return result;
}

bool loaded(std::string_view id) {
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    return state.modules.count(std::string(id)) != 0;
}
bool replace_installation(std::string_view id, const std::function<void()>& commit) {
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    if (state.modules.count(std::string(id)))
        return false;
    commit();
    return true;
}
const TyloInferPluginV1* load(std::string_view id, const TyloInferPluginHostV1& host) {
    if (id.empty() || id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") != id.npos)
        return nullptr;
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    const std::string key(id);
    std::error_code disabled_error;
    if (std::filesystem::exists(directory() / "cuda" / key / ".disabled", disabled_error) || disabled_error)
        return nullptr;
    if (auto found = state.modules.find(key); found != state.modules.end())
        return compatible(found->second.api, id, host) ? found->second.api : nullptr;
    const auto root = directory();
    if (root.empty())
        return nullptr;
#ifdef _WIN32
    const auto path = root / "cuda" / key / ("tyloinfer-opt-" + key + ".dll");
#else
    const auto path = root / "cuda" / key / ("tyloinfer-opt-" + key + ".so");
#endif
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error))
        return nullptr;
#ifdef _WIN32
    auto module =
        LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    auto query = module ? reinterpret_cast<TyloInferPluginQuery>(GetProcAddress(module, "tyloinfer_optimization_query"))
                        : nullptr;
#else
    auto module = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    auto query =
        module ? reinterpret_cast<TyloInferPluginQuery>(dlsym(module, "tyloinfer_optimization_query")) : nullptr;
#endif
    if (!module) {
        report(state, key, "library dependencies");
        return nullptr;
    }
    const TyloInferPluginV1* api = nullptr;
    try {
        if (query)
            api = query(&host);
    } catch (...) {
        report(state, key, "invalid entry point");
    }
    if (!compatible(api, id, host)) {
        close(module);
        report(state, key, "incompatible interface");
        return nullptr;
    }
    state.modules.emplace(key, Entry{module, api});
    return api;
}
} // namespace tyloi::plugins
