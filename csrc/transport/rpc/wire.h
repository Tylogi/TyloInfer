#pragma once

#include "server.h"
#include "plan.pb.h"

namespace tyloi::rpc {
std::int64_t unix_ms();
void snapshot(const HardwareInfo& sample, HardwareSnapshot& out);
void metrics(const HardwareInfo& sample, DynamicMetrics& out);
void inspection(Inspection sample, ModelInspection& out);
} // namespace tyloi::rpc
