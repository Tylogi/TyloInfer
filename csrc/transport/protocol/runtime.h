#pragma once

#include "protocol.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>

namespace tyloi::engine {
class ScheduledEngine;
}

namespace tyloi::protocol {

class Runtime {
  public:
    Runtime(const MfqRuntimeTransportConfig& config, const engine::ScheduledEngine& engine,
            const engine::ScheduledEngine& decisions);

    const MfqRuntimeTransportConfig& config;
    const engine::ScheduledEngine& engine;
    const engine::ScheduledEngine& decisions;
    MfqSamplingParams sampling_defaults;
    MfqModelCapabilities capabilities;
    MfqModelCapabilities decision_inputs;
    RuntimeRequestMetrics metrics;
    const bool duplex;

    std::string command(std::string_view op, std::string_view params, bool duplex_active);
    bool cancel(std::string_view params, const std::function<bool(const std::string&)>& mark = {});

  private:
    std::atomic<bool> reloading{false};
    std::atomic<std::int64_t> active_context;
    std::mutex control_mutex_;
};

} // namespace tyloi::protocol
