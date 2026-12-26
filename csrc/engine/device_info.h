#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace tyloi {
struct DeviceMemoryInfo {
    std::string id, name;
    std::uint64_t total = 0, available = 0;
    bool unified = false;
};
namespace cuda {
std::vector<DeviceMemoryInfo> device_memory_info();
}
namespace metal {
std::vector<DeviceMemoryInfo> device_memory_info();
}
} // namespace tyloi
