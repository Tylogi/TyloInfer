#pragma once

#include "engine/plan.h"
#include "transport/rpc/server.h"

#include <map>
#include <mutex>

namespace tyloi::host {
class Ledger {
  public:
    planning::Result plan(planning::Request request, const std::string& id);
    void calibrate(const std::string& id, const rpc::DeviceBytes& measured, std::uint64_t ram);
    void release(const std::string& id);

  private:
    struct Reservation {
        std::map<std::string, std::uint64_t> devices;
        std::uint64_t ram = 0, disk = 0;
        bool active = false;
    };
    std::mutex mutex_;
    std::map<std::string, Reservation> entries_;
};
} // namespace tyloi::host
