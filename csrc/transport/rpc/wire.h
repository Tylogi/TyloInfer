#pragma once

#include "server.h"
#include "plan.pb.h"

namespace tyloi::rpc {
std::int64_t unix_ms();
void profile(const planning::CacheProfile& src, CacheProfile& out);
void yarn_limits(const planning::YarnLimits& src, YarnLimits& out);
void plan_model(const Control& control, const PlanModelRequest& request, PlanResult& out, bool reserve = false);
void snapshot(const HardwareInfo& sample, HardwareSnapshot& out);
void metrics(const HardwareInfo& sample, DynamicMetrics& out);
void inspection(Inspection sample, ModelInspection& out);
} // namespace tyloi::rpc
