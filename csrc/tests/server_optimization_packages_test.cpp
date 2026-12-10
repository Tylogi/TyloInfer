#include "plugins/packages.h"
#include "api/http.h"
#include "engine/plugins/loader.h"
#include "storage/files.h"
#include <fstream>
#include <iostream>
#include <thread>

using namespace tyloi::server;
using json = nlohmann::json;
namespace fs = std::filesystem;
void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }

int main() try {
    const auto root = fs::current_path() / ("package-test-" + normalize_uuid({}));
    fs::create_directories(root);
    struct Cleanup { fs::path root; ~Cleanup() { std::error_code ec; fs::remove_all(root, ec); } } cleanup{root};
    const std::string payload = "fixture package data";
    const auto payload_file = root / "payload";
    { std::ofstream file(payload_file); file << payload; }
    const auto digest = hub::hash(payload_file, {});
    json manifest{{"schema", 1}, {"id", "fixture"}, {"version", "1.0.0"}, {"abi", 1}, {"backend", "cuda"},
        {"cuda_runtime_major", TYLOINFER_TEST_CUDA_RUNTIME_MAJOR}};
#ifdef _WIN32
    manifest["platform"] = "Windows"; manifest["library"] = "tyloinfer-opt-fixture.dll";
#else
    manifest["platform"] = "Linux"; manifest["library"] = "tyloinfer-opt-fixture.so";
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    manifest["architecture"] = "aarch64";
#else
    manifest["architecture"] = "x86_64";
#endif
    const auto id = manifest.at("id").get<std::string>();
    const auto library = manifest.at("library").get<std::string>();
    const std::string official = "https://github.com/Tylogi/TyloInfer/releases/download/test/";
    manifest["files"] = json::array({{{"name", library}, {"size", payload.size()}, {"sha256", digest}, {"url", official + "library"}},
        {{"name", "LICENSE"}, {"size", payload.size()}, {"sha256", digest}, {"url", official + "license"}}});
    manifest["download_bytes"] = payload.size() * 2;
    httplib::Server http;
    std::atomic<bool> bad_bytes{false};
    http.Get("/Tylogi/TyloInfer/releases/latest/download/optimization-packages.json", [&](const auto&, auto& response) {
        response.set_content(json{{"schema", 1}, {"packages", json::array({manifest})}}.dump(), "application/json");
    });
    http.Get("/Tylogi/TyloInfer/releases/download/test/(.+)", [&](const auto&, auto& response) {
        response.set_content(bad_bytes ? std::string(payload.size(), 'x') : payload, "application/octet-stream");
    });
    const int port = http.bind_to_any_port("127.0.0.1");
    require(port > 0, "fixture bind failed");
    std::thread thread([&] { http.listen_after_bind(); });
    struct Stop { httplib::Server& server; std::thread& thread; ~Stop() { server.stop(); thread.join(); } } stop{http, thread};
    OptimizationPackages packages(root / "plugins", {{"http://127.0.0.1:" + std::to_string(port), {}}, {}, true});
    auto catalog = packages.list(true);
    require(catalog["data"].size() == 1 && catalog["catalog_error"].is_null(), "catalog not usable");
    std::atomic<bool> cancelled{false};
    double progress = 0;
    Jobs::Control control{cancelled, [&](const std::string&, double value, json) { progress = value; }};
    packages.install(id, manifest["version"], control);
    require(progress == 1, "install progress incomplete");
    auto installed = packages.list()["data"][0];
    require(installed["installed"] && installed["enabled"], "install not visible");
    packages.configure(id, false);
    require(!packages.list()["data"][0]["enabled"], "disable not saved");
    bad_bytes = true;
    bool rejected = false;
    try { packages.install(id, manifest["version"], control); } catch (const Hub::Error&) { rejected = true; }
    require(rejected, "corrupt payload accepted");
    require(!packages.list()["data"][0]["enabled"], "failed update changed installed settings");
    bad_bytes = false;
    packages.install(id, manifest["version"], control);
    require(!packages.list()["data"][0]["enabled"], "update reset disabled setting");
    manifest["files"][0]["name"] = "../escape";
    packages.list(true); rejected = false;
    try { packages.install(id, manifest["version"], control); } catch (const ApiError&) { rejected = true; }
    require(rejected && !fs::exists(root / "escape"), "unsafe filename accepted");
    manifest["files"][0]["name"] = library;
    manifest["files"][0]["url"] = "https://untrusted.invalid/library";
    packages.list(true); rejected = false;
    try { packages.install(id, manifest["version"], control); } catch (const ApiError&) { rejected = true; }
    require(rejected, "untrusted release accepted");
    std::cout << "catalog, download, integrity, update, settings and path checks passed\n";
    return 0;
} catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
