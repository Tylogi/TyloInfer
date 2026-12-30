#pragma once

#include "transport/rpc/server.h"

namespace tyloi::host {

using HardwareDevice = tyloi::rpc::HardwareDevice;
using HardwareInfo = tyloi::rpc::HardwareInfo;

// CPU identity is cached; refresh_hardware updates host/device metrics in place.
HardwareInfo sample_hardware();
void refresh_hardware(HardwareInfo& hardware);
#if TYLOINFER_CLI_HIP
std::string hardware();
#endif

} // namespace tyloi::host
