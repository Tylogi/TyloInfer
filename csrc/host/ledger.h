#pragma once

#include "engine/plan.h"
#include "transport/rpc/server.h"

#include <map>
#include <mutex>

namespace tyloi::host {
class Ledger {
  public:
    planning::Result plan(planning::Request request, const std::string& id, const rpc::HardwareInfo& sample);
    void calibrate(const std::string& id, const rpc::DeviceBytes& measured, std::uint64_t ram);
    bool reserve_budget(const std::string& id, const rpc::HardwareInfo& sample, std::uint64_t gpu, std::uint64_t ram);
    void rollback_budget(const std::string& id);
    void release(const std::string& id);

  private:
    struct Reservation {
        std::map<std::string, std::uint64_t> devices;
        std::uint64_t ram = 0, disk = 0;
        std::uint64_t pending_ram = 0, pending_per_device = 0;
        bool unified = false;
        bool active = false;
    };
    std::mutex mutex_;
    std::map<std::string, Reservation> entries_;
};
} // namespace tyloi::host
