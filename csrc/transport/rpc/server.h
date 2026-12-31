#pragma once

#include "convert.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tyloi::rpc {

struct HardwareDevice {
    std::string id;
    std::string name;
    std::string architecture;
    std::optional<std::uint64_t> total_bytes;
    std::optional<std::uint64_t> available_bytes;
    std::optional<std::uint64_t> reserved_bytes;
    std::optional<double> utilization_percent;
    std::optional<double> temperature_celsius;
    bool unified = false;
};

struct HardwareInfo {
    std::string os;
    std::string backend;
    std::uint32_t plugin_abi = 0;
    std::int32_t cuda_runtime_major = 0;
    std::int32_t cuda_runtime_minor = 0;
    std::string driver_version;
    std::string metal_feature_set;
    std::string hip_runtime_version;
    std::string cpu_model;
    std::uint32_t cpu_physical_cores = 0;
    std::uint32_t cpu_logical_cores = 0;
    std::optional<std::uint64_t> total_ram_bytes;
    std::optional<std::uint64_t> available_ram_bytes;
    std::string memory_architecture;
    std::optional<std::uint64_t> commit_limit_bytes;
    std::optional<std::uint64_t> commit_available_bytes;
    std::optional<std::uint64_t> cuda_managed_kv_bytes;
    std::optional<std::uint64_t> cuda_staging_bytes;
    std::vector<HardwareDevice> devices;
};

class WorkerProcess {
  public:
    virtual ~WorkerProcess() = default;
    virtual const std::string& address() const = 0;
    virtual const std::string& token() const = 0;
    virtual int wait() = 0;
    virtual void terminate() = 0;
};

using DeviceBytes = std::vector<std::pair<std::string, std::uint64_t>>;

struct Control {
    HardwareInfo (*hardware)();
    void (*refresh)(HardwareInfo&);
    Inspection (*inspect)(const InspectRequest&);
    std::string (*decode)(const DecodeRequest&);
    planning::Model (*metadata)(const InspectRequest&);
    std::function<planning::Result(planning::Request, const std::string&, const HardwareInfo&)> plan;
    std::function<void(const std::string&, const DeviceBytes&, std::uint64_t)> calibrate;
    std::function<bool(const std::string&, const HardwareInfo&, std::uint64_t, std::uint64_t)> reserve_budget;
    std::function<void(const std::string&)> rollback_budget;
    std::function<void(const std::string&)> release;
    std::function<std::unique_ptr<WorkerProcess>(const std::string& visible_devices)> spawn;
    std::function<void()> owner_lost;
};

class Server {
  public:
    Server(const std::string& address, const std::filesystem::path& endpoint_file, Control control);
    ~Server();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tyloi::rpc
