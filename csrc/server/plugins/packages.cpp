#include "packages.h"
#include "api/http.h"
#include "storage/files.h"
#include "engine/plugins/loader.h"
#include <fstream>
#include <cstdlib>
#include <map>
#include <set>

namespace tyloi::server {
namespace {
using json = nlohmann::json;
namespace fs = std::filesystem;
constexpr const char* origin = "https://github.com";
constexpr const char* release_root = "/Tylogi/TyloInfer/releases/download/";
constexpr const char* catalog_path = "/Tylogi/TyloInfer/releases/latest/download/optimization-packages.json";
#ifdef _WIN32
constexpr const char* platform = "Windows";
constexpr const char* extension = ".dll";
#else
constexpr const char* platform = "Linux";
constexpr const char* extension = ".so";
#endif
std::string library(const std::string& id) { return "tyloinfer-opt-" + id + extension; }
json read(const fs::path& path) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec) || fs::file_size(path, ec) > (1 << 20) || ec) return nullptr;
    std::ifstream stream(path);
    return json::parse(stream, nullptr, false);
}
bool supported(const json& item) {
    if (!item.is_object() || !item.contains("architecture") || !item["architecture"].is_string() ||
        !item.contains("schema") || !item["schema"].is_number_integer() ||
        !item.contains("abi") || !item["abi"].is_number_integer() ||
        !item.contains("backend") || !item["backend"].is_string() ||
        !item.contains("platform") || !item["platform"].is_string() ||
        !item.contains("cuda_runtime_major") || !item["cuda_runtime_major"].is_number_integer()) return false;
    const auto arch = item.value("architecture", "");
    return item.value("schema", 0) == 1 && item.value("abi", 0) == TYLOINFER_PLUGIN_ABI &&
        item.value("backend", "") == "cuda" && item.value("platform", "") == platform &&
        item.value("cuda_runtime_major", 0) == TYLOINFER_SERVER_CUDA_RUNTIME_MAJOR &&
#if defined(__aarch64__) || defined(_M_ARM64)
        (arch == "aarch64" || arch == "ARM64");
#else
        (arch == "AMD64" || arch == "x86_64");
#endif
}
bool hash_text(const std::string& text) {
    return text.size() == 64 && text.find_first_not_of("0123456789abcdef") == text.npos;
}
bool allowed_file(const std::string& name, const std::string& id) {
    return name == library(id) || name == "LICENSE" ||
        (name.rfind("LICENSES/", 0) == 0 && name.size() > 9 &&
         name.substr(9).find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") == std::string::npos &&
         name.substr(9) != "." && name.substr(9) != "..");
}
std::string asset_path(const std::string& url) {
    const std::string prefix = std::string(origin) + release_root;
    if (url.rfind(prefix, 0) != 0 || url.find_first_of("?#\\\r\n") != url.npos ||
        url.find("..") != url.npos || url.find('%') != url.npos)
        throw ApiError(400, "invalid_optimization_package", "Package assets must belong to an official release");
    return url.substr(std::string(origin).size());
}
}
OptimizationPackages::OptimizationPackages(fs::path root, hub::Fetch source)
    : root_(std::move(root)), source_(std::move(source)) {}
void OptimizationPackages::identifier(const std::string& id) {
    if (id.empty() || id.size() > 64 || id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") != id.npos)
        throw ApiError(400, "invalid_optimization_package", "Invalid optimization package ID");
}
json OptimizationPackages::list(bool refresh) {
    std::lock_guard lock(mutex_);
    if (refresh) {
        try {
            auto incoming = json::parse(hub::get(source_, catalog_path, {}));
            if (!incoming.is_object() || incoming.value("schema", 0) != 1 || !incoming.contains("packages") ||
                !incoming["packages"].is_array() || incoming["packages"].size() > 128)
                throw std::runtime_error("Invalid optimization catalog");
            for (const auto& item : incoming["packages"]) {
                identifier(item.at("id").get<std::string>());
                (void)supported(item);
                if (!item.at("version").is_string() || !item.at("files").is_array()) throw std::runtime_error("Invalid package entry");
            }
            catalog_ = std::move(incoming["packages"]); catalog_error_.clear();
        } catch (const std::exception&) {
            catalog_error_ = "The package catalog is unavailable. Installed packages remain usable.";
        }
    }
    std::map<std::string, json> entries;
    for (const auto& item : catalog_) if (supported(item))
        entries[item.at("id").get<std::string>()] = {{"id", item["id"]}, {"available_version", item["version"]},
            {"download_bytes", item.value("download_bytes", std::uint64_t(0))}, {"installed", false},
            {"enabled", false}, {"compatible", true}, {"loaded", false}};
    std::error_code error;
    const auto base = root_ / "cuda";
    for (const auto& folder : fs::directory_iterator(base, error)) {
        if (!folder.is_directory()) continue;
        const auto id = folder.path().filename().string();
        try { identifier(id); } catch (...) { continue; }
        const auto metadata = read(folder.path() / "plugin.json");
        if (!metadata.is_object() || !metadata.contains("id") || metadata["id"] != id ||
            !metadata.contains("version") || !metadata["version"].is_string() ||
            !fs::is_regular_file(folder.path() / library(id), error)) continue;
        auto& entry = entries[id];
        entry["id"] = id; entry["installed"] = true;
        entry["installed_version"] = metadata.value("version", "");
        entry["compatible"] = supported(metadata);
        entry["enabled"] = !fs::exists(folder.path() / ".disabled");
        entry["loaded"] = plugins::loaded(id);
    }
    auto data = json::array();
    for (auto& item : entries) data.push_back(std::move(item.second));
    const auto* disabled = std::getenv("TYLOINFER_MODEL_OPTIMIZATIONS");
    return {{"data", std::move(data)}, {"catalog_error", catalog_error_.empty() ? json(nullptr) : json(catalog_error_)},
        {"globally_disabled", disabled && std::string(disabled) == "off"}, {"backend", "cuda"}};
}
json OptimizationPackages::configure(const std::string& id, bool enabled) {
    identifier(id);
    std::lock_guard lock(mutex_);
    const auto folder = root_ / "cuda" / id;
    if (!fs::is_regular_file(folder / library(id)))
        throw ApiError(404, "optimization_package_missing", "Install this package before enabling it");
    const auto flag = folder / ".disabled";
    if (enabled) fs::remove(flag);
    else { std::ofstream file(flag); if (!file) throw ApiError(500, "optimization_package_write_failed", "Could not save package settings"); }
    return {{"id", id}, {"enabled", enabled}, {"applies_on", "model_reload"}};
}
json OptimizationPackages::install(const std::string& id, const std::string& version, const Jobs::Control& job) {
    identifier(id);
    std::unique_lock installation(install_mutex_, std::try_to_lock);
    if (!installation.owns_lock()) throw ApiError(409, "optimization_install_busy", "Another optimization package is being installed");
    json manifest;
    {
        std::lock_guard lock(mutex_);
        for (const auto& item : catalog_) if (item["id"] == id && item["version"] == version && supported(item)) manifest = item;
    }
    if (manifest.is_null()) throw ApiError(404, "optimization_package_missing", "Refresh the catalog and choose an available package");
    if (plugins::loaded(id)) throw ApiError(409, "optimization_restart_required", "Restart Core before updating a loaded package");
    const auto& files = manifest.at("files");
    if (files.empty() || files.size() > 32) throw ApiError(400, "invalid_optimization_package", "Invalid package files");
    std::set<std::string> names;
    std::uint64_t total = 0, received = 0;
    for (const auto& file : files) {
        const auto name = file.at("name").get<std::string>();
        const auto size = file.at("size").get<std::uint64_t>();
        if (!allowed_file(name, id) || !names.insert(name).second || !hash_text(file.at("sha256").get<std::string>()) ||
                size > (2ULL << 30) || total + size > (2ULL << 30))
            throw ApiError(400, "invalid_optimization_package", "Invalid package file metadata");
        (void)asset_path(file.at("url").get<std::string>()); total += size;
    }
    if (!names.count(library(id)) || !names.count("LICENSE"))
        throw ApiError(400, "invalid_optimization_package", "The package is missing its library or license");
    const auto base = root_ / "cuda";
    fs::create_directories(base);
    const auto stage = base / (".install-" + id);
    if (fs::exists(stage)) throw ApiError(409, "optimization_install_incomplete", "A previous package install needs cleanup before retrying");
    fs::create_directory(stage);
    try {
        Hub::Control control; control.cancelled = [&] { return job.cancelled.load(); };
        for (const auto& file : files) {
            job.checkpoint();
            const auto name = file.at("name").get<std::string>();
            const auto size = file.at("size").get<std::uint64_t>();
            fs::create_directories((stage / name).parent_path());
            hub::save(source_, asset_path(file.at("url").get<std::string>()),
                {name, file.at("sha256").get<std::string>(), size}, stage / name, control,
                [&](std::uint64_t done) { job.progress("downloading", double(received + done) / std::max<std::uint64_t>(1, total),
                    {{"received_bytes", received + done}, {"total_bytes", total}}); });
            received += size;
        }
        auto metadata = manifest; metadata.erase("files"); metadata.erase("download_bytes");
        metadata["library"] = library(id);
        for (const auto& file : files) if (file["name"] == library(id)) metadata["sha256"] = file["sha256"];
        write_json(stage / "plugin.json", metadata);
        job.checkpoint();
        std::lock_guard commit_lock(mutex_);
        const auto destination = base / id, previous = base / (".previous-" + id);
        if (fs::exists(previous)) throw ApiError(409, "optimization_install_incomplete", "A previous package update needs cleanup");
        const bool replacing = fs::exists(destination);
        if (replacing && fs::exists(destination / ".disabled")) { std::ofstream flag(stage / ".disabled"); }
        if (!plugins::replace_installation(id, [&] {
            if (replacing) fs::rename(destination, previous);
            try { fs::rename(stage, destination); }
            catch (...) { if (replacing) fs::rename(previous, destination); throw; }
        })) throw ApiError(409, "optimization_restart_required", "Restart Core before updating a loaded package");
        std::error_code ignored; if (replacing) fs::remove_all(previous, ignored);
        job.progress("installed", 1);
        return {{"id", id}, {"version", version}, {"applies_on", "model_reload"}};
    } catch (...) {
        std::error_code ignored; fs::remove_all(stage, ignored);
        job.checkpoint();
        throw;
    }
}
}
