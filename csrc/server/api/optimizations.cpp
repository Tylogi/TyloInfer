#include "handlers.h"
#include "http.h"
#include "plugins/packages.h"
namespace tyloi::server {
void optimizations_list(const Services& services, const httplib::Request& request, httplib::Response& response) {
    if (services.backend != "cuda") { set_json(response, {{"data", nlohmann::json::array()}, {"backend", services.backend}}); return; }
    auto result = services.optimizations.list(request.get_param_value("refresh") == "true");
    const auto recent = services.jobs.list(1, 0, {}, "optimization.install");
    if (!recent.at("data").empty() && !Jobs::terminal(recent.at("data")[0])) result["active_install"] = recent.at("data")[0];
    set_json(response, result);
}
void optimization_configure(const Services& services, const httplib::Request& request, httplib::Response& response) {
    const auto body = parse_json(request);
    if (!body.is_object() || body.size() != 1 || !body.contains("enabled") || !body["enabled"].is_boolean())
        throw ApiError(400, "invalid_request", "An enabled boolean is required");
    set_json(response, services.optimizations.configure(request.matches[1], body["enabled"].get<bool>()));
}
void optimization_install(const Services& services, const httplib::Request& request, httplib::Response& response) {
    const auto body = parse_json(request);
    if (!body.is_object() || body.size() != 1 || !body.contains("version") || !body["version"].is_string() || body["version"].get<std::string>().size() > 64)
        throw ApiError(400, "invalid_request", "A package version is required");
    if (services.backend != "cuda") throw ApiError(400, "optimization_backend_unsupported", "CUDA optimization packages require the CUDA backend");
    auto& packages = services.optimizations;
    const auto id = request.matches[1].str(), version = body["version"].get<std::string>();
    const auto job = services.jobs.submit("optimization.install", {{"package", id}, {"version", version}},
        [&packages, id, version](const Jobs::Control& control) { return packages.install(id, version, control); });
    set_json(response, services.jobs.get(job), 202);
}
}
