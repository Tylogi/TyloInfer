#pragma once
#include "instance.h"
#include "models/instances.h"
#include <algorithm>
#include <nlohmann/json.hpp>

namespace tyloi::server {
// Physical capacity is shared by the catalog, download estimates and runtime views.
inline nlohmann::json runtime_capacity(const EngineInstances& instances) {
    using json = nlohmann::json;
    const auto [total, available] = host_memory_bytes();
    auto devices = json::array();
    for (const auto& device : instances.device_memory())
        devices.push_back({{"id", device.id}, {"name", device.name},
            {"memory_total_bytes", device.total}, {"memory_available_bytes", std::min(device.available, device.total)},
            {"unified_memory", device.unified}});
    const bool discrete = std::any_of(devices.begin(), devices.end(), [](const auto& device) {
        return !device.at("unified_memory").template get<bool>();
    });
    json result{{"host_memory_total_bytes", total ? json(total) : json(nullptr)},
        {"host_memory_available_bytes", total ? json(available) : json(nullptr)},
        {"memory_architecture", devices.empty() ? "unknown" : discrete ? "discrete" : "unified"},
        {"unified_memory", devices.empty() ? json(nullptr) : json(!discrete)}, {"gpu_devices", devices}};
    if (!devices.empty()) {
        result["device_memory_total_bytes"] = devices.front().at("memory_total_bytes");
        result["device_free_bytes"] = devices.front().at("memory_available_bytes");
    }
    return result;
}
}
