#pragma once
#include "hub/fetch.h"
#include "jobs/jobs.h"
#include <mutex>
#include <nlohmann/json.hpp>

namespace tyloi::server {
class OptimizationPackages {
public:
    explicit OptimizationPackages(std::filesystem::path root,
        hub::Fetch source = {{"https://github.com", {}}, {}, false});
    nlohmann::json list(bool refresh = false);
    nlohmann::json configure(const std::string& id, bool enabled);
    nlohmann::json install(const std::string& id, const std::string& version, const Jobs::Control& control);
private:
    std::filesystem::path root_;
    hub::Fetch source_;
    std::mutex mutex_;
    std::mutex install_mutex_;
    nlohmann::json catalog_ = nlohmann::json::array();
    std::string catalog_error_;
    static void identifier(const std::string& id);
};
}
