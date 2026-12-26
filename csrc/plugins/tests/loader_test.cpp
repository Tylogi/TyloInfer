#include "engine/plugins/loader.h"
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <string>
namespace fs = std::filesystem;
using namespace tyloi::plugins;
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
void root(const fs::path& path) {
#ifdef _WIN32
    _wputenv_s(L"TYLOINFER_PLUGIN_DIR", path.c_str());
#else
    setenv("TYLOINFER_PLUGIN_DIR", path.c_str(), 1);
#endif
}
int main(int argc, char** argv) try {
    require(argc == 4, "fixture arguments missing");
    const auto target = fs::absolute(argv[3]);
    root(target);
    const TyloInferPluginHostV1 host{sizeof(TyloInferPluginHostV1), TYLOINFER_PLUGIN_ABI, 12, sizeof(void*) * 8,
                                     nullptr};
    require(!load("../fixture", host), "plugin ID escaped its directory");
    const auto folder = target / "cuda" / "fixture";
    const auto file = folder / ("tyloinfer-opt-fixture" + fs::path(argv[1]).extension().string());
    fs::create_directories(folder);
    fs::remove(file);
    require(!load("fixture", host), "absent plugin selected");
    require(loaded_packages().empty(), "missing package reported loaded");
    fs::copy_file(argv[1], file);
    require(!load("fixture", host), "incompatible ABI selected");
    fs::copy_file(argv[2], file, fs::copy_options::overwrite_existing);
    const auto* api = load("fixture", host);
    require(api, "installation after a failed lookup was ignored");
    require(loaded_packages() == std::vector<std::string>{"fixture"}, "incorrect mapped package list");
    require(loaded("fixture"), "mapped package was not reported");
    bool replaced = false;
    require(!replace_installation("fixture", [&] { replaced = true; }) && !replaced, "mapped library was replaced");
    {
        std::ofstream disabled(folder / ".disabled");
    }
    require(!load("fixture", host), "disabled package selected for a new model");
    require(api->probe(nullptr, 0) == 1, "disabling a package invalidated an existing model");
    fs::remove(folder / ".disabled");
    require(load("fixture", host) == api, "re-enabling a mapped package failed");
    auto invalid = *api;
    invalid.struct_size = 0;
    require(!compatible(&invalid, "fixture", host), "truncated table accepted");
    invalid = *api;
    invalid.id = "wrong";
    require(!compatible(&invalid, "fixture", host), "different model package accepted");
    invalid = *api;
    invalid.cuda_runtime_major++;
    require(!compatible(&invalid, "fixture", host), "incompatible CUDA runtime accepted");
    invalid = *api;
    invalid.probe = nullptr;
    require(!compatible(&invalid, "fixture", host), "missing probe accepted");
    invalid = *api;
    invalid.get_interface = nullptr;
    require(!compatible(&invalid, "fixture", host), "missing interface accepted");
    invalid = *api;
    invalid.backend = 99;
    require(!compatible(&invalid, "fixture", host), "different backend accepted");
    root(target / "empty");
    require(load("fixture", host) == api && api->probe(nullptr, 0) == 1,
            "loaded module lifetime changed with installation directory");
    std::cout << "late installation, incompatible ABI, metadata and module lifetime passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
