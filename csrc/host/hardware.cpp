// Hardware snapshot for the resident C++ host (docs/architecture/native-host.md).
// The interface is one function; every platform sample stays behind it and
// unknown values are reported as JSON null, never zero.
#include "engine/memory/host.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <fstream>
#include <regex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winreg.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#if TYLOINFER_CLI_CUDA
#include "engine/memory/cuda_workspace.h"
#include <cuda.h>
#if defined(__linux__)
#include <dlfcn.h>
#endif
#endif

#if TYLOINFER_CLI_HIP
#include <hip/hip_runtime.h>
#endif

namespace tyloi::host {
namespace {

using nlohmann::json;

bool is_unified_cpu(const std::string& name) {
    static const std::regex pattern(R"(^Apple M\d+( (Pro|Max|Ultra))?$)");
    return std::regex_match(name, pattern);
}

bool is_unified_gpu(const std::string& name) {
    static const std::regex pattern(R"(\bGB10\b|\bMI300A\b|\bRadeon\s+(80[456]0S|8065S)\b)",
                                    std::regex_constants::icase);
    return std::regex_search(name, pattern);
}

struct CpuInfo {
    json name = nullptr;
    json cores = nullptr;
};

std::string trim(std::string text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos)
        return {};
    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

CpuInfo sample_cpu_details() {
    CpuInfo info;
#if defined(__APPLE__)
    char brand[128] = {};
    auto size = std::size_t(sizeof(brand));
    if (sysctlbyname("machdep.cpu.brand_string", brand, &size, nullptr, 0) == 0 && brand[0])
        info.name = brand;
    int cores = 0;
    size = sizeof(cores);
    if (sysctlbyname("hw.physicalcpu", &cores, &size, nullptr, 0) == 0 && cores > 0)
        info.cores = cores;
#elif defined(__linux__)
    // Mirror the Python worker: model name (or Hardware) plus distinct
    // (physical id, core id) pairs from /proc/cpuinfo.
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line, physical_id, core_id;
    std::set<std::pair<std::string, std::string>> physical_cores;
    while (std::getline(cpuinfo, line)) {
        if (trim(line).empty()) {
            physical_id.clear();
            core_id.clear();
            continue;
        }
        const auto colon = line.find(':');
        if (colon == std::string::npos)
            continue;
        const auto key = trim(line.substr(0, colon));
        const auto value = trim(line.substr(colon + 1));
        if (info.name.is_null() && (key == "model name" || key == "Hardware")) {
            info.name = value;
        } else if (key == "physical id") {
            physical_id = value;
        } else if (key == "core id") {
            core_id = value;
            if (!physical_id.empty())
                physical_cores.emplace(physical_id, core_id);
        }
    }
    if (!physical_cores.empty())
        info.cores = physical_cores.size();
#elif defined(_WIN32)
    char name[512] = {};
    auto size = DWORD(sizeof(name));
    if (RegGetValueA(HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                     "ProcessorNameString", RRF_RT_REG_SZ, nullptr, name, &size) == ERROR_SUCCESS)
        info.name = name;
    // One RelationProcessorCore entry per physical core.
    DWORD bytes = 0;
    if (!GetLogicalProcessorInformation(nullptr, &bytes) && GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
        std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> entries(bytes /
                                                                  sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
        if (GetLogicalProcessorInformation(entries.data(), &bytes)) {
            std::uint64_t cores = 0;
            for (const auto& entry : entries)
                if (entry.Relationship == RelationProcessorCore)
                    ++cores;
            if (cores)
                info.cores = cores;
        }
    }
#endif
    return info;
}

const CpuInfo& sample_cpu() {
    static const CpuInfo info = sample_cpu_details();
    return info;
}

json sample_host_memory() {
    json host{{"totalBytes", nullptr},
              {"availableBytes", nullptr},
              {"commitLimitBytes", nullptr},
              {"commitAvailableBytes", nullptr}};
    try {
        const auto sample = tyloi::sample_host_memory();
        host["totalBytes"] = sample.total_bytes;
        host["availableBytes"] = sample.available_bytes;
        if (sample.commit_available_bytes)
            host["commitAvailableBytes"] = *sample.commit_available_bytes;
#if defined(_WIN32)
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (GlobalMemoryStatusEx(&status))
            host["commitLimitBytes"] = status.ullTotalPageFile;
#endif
    } catch (...) {
    }
    return host;
}

#if TYLOINFER_CLI_CUDA
// NVML, soft-loaded: a context-bound query only sees what this process freed, while NVML
// counts the whole card, and a host on a machine without the NVIDIA driver must still start.
struct NvmlMemory {
    std::uint64_t total, free_, used;
};
struct Nvml {
    int (*by_bus_id)(const char*, void**) = nullptr;
    int (*memory_info)(void*, NvmlMemory*) = nullptr;
};

Nvml load_nvml() {
    Nvml nvml;
#if defined(_WIN32)
    const auto handle = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!handle)
        return Nvml{};
    const auto init =
        reinterpret_cast<int (*)()>(reinterpret_cast<void*>(GetProcAddress(handle, "nvmlInit_v2")));
    nvml.by_bus_id = reinterpret_cast<decltype(nvml.by_bus_id)>(
        reinterpret_cast<void*>(GetProcAddress(handle, "nvmlDeviceGetHandleByPciBusId_v2")));
    nvml.memory_info = reinterpret_cast<decltype(nvml.memory_info)>(
        reinterpret_cast<void*>(GetProcAddress(handle, "nvmlDeviceGetMemoryInfo")));
#else
    const auto handle = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    if (!handle)
        return Nvml{};
    const auto init = reinterpret_cast<int (*)()>(dlsym(handle, "nvmlInit_v2"));
    nvml.by_bus_id =
        reinterpret_cast<decltype(nvml.by_bus_id)>(dlsym(handle, "nvmlDeviceGetHandleByPciBusId_v2"));
    nvml.memory_info = reinterpret_cast<decltype(nvml.memory_info)>(dlsym(handle, "nvmlDeviceGetMemoryInfo"));
#endif
    if (!init || !nvml.by_bus_id || !nvml.memory_info || init() != 0)
        return Nvml{};
    return nvml;
}

bool nvml_device_free(const Nvml& nvml, CUdevice device, std::uint64_t& free_bytes) {
    char bus_id[32] = {};
    if (cuDeviceGetPCIBusId(bus_id, sizeof(bus_id), device) != CUDA_SUCCESS)
        return false;
    void* handle = nullptr;
    NvmlMemory memory{};
    if (nvml.by_bus_id(bus_id, &handle) != 0 || nvml.memory_info(handle, &memory) != 0)
        return false;
    free_bytes = memory.free_;
    return true;
}

json sample_devices() {
    json devices = json::array();
    // Driver API without creating a context, so the host never reserves GPU memory.
    if (cuInit(0) != CUDA_SUCCESS)
        return devices;
    int count = 0;
    if (cuDeviceGetCount(&count) != CUDA_SUCCESS)
        return devices;
    // Resolved only once a CUDA device exists, so the NVIDIA driver is known to be installed.
    static const Nvml nvml = load_nvml();
    for (int index = 0; index < count; ++index) {
        CUdevice device;
        if (cuDeviceGet(&device, index) != CUDA_SUCCESS)
            continue;
        char name[256] = {};
        if (cuDeviceGetName(name, sizeof(name), device) != CUDA_SUCCESS)
            continue;
        json entry{{"id", std::to_string(index)},
                   {"name", name},
                   {"totalBytes", nullptr},
                   {"availableBytes", nullptr},
                   {"unified", is_unified_gpu(name)}};
        std::size_t total = 0;
        if (cuDeviceTotalMem_v2(&total, device) == CUDA_SUCCESS && total > 0)
            entry["totalBytes"] = static_cast<std::uint64_t>(total);
        std::uint64_t free_bytes = 0;
        if (nvml.memory_info && nvml_device_free(nvml, device, free_bytes))
            entry["availableBytes"] = free_bytes;
        devices.push_back(std::move(entry));
    }
    return devices;
}
#elif TYLOINFER_CLI_HIP
json sample_devices() {
    json devices = json::array();
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess)
        return devices;
    for (int index = 0; index < count; ++index) {
        hipDeviceProp_t props{};
        if (hipGetDeviceProperties(&props, index) != hipSuccess)
            continue;
        json entry{{"id", std::to_string(index)},
                   {"name", props.name},
                   {"totalBytes", nullptr},
                   {"availableBytes", nullptr},
                   {"unified", is_unified_gpu(props.name)}};
        if (props.totalGlobalMem > 0)
            entry["totalBytes"] = static_cast<std::uint64_t>(props.totalGlobalMem);
        // hipMemGetInfo lazily initializes a context; acceptable for a one-shot query.
        std::size_t free_bytes = 0, total_bytes = 0;
        if (hipSetDevice(index) == hipSuccess && hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess)
            entry["availableBytes"] = free_bytes;
        devices.push_back(std::move(entry));
    }
    return devices;
}
#else
json sample_devices() {
    return json::array();
}
#endif

} // namespace

// Shape follows app/shared/inference/hardware.ts; unknown values are null.
json hardware() {
    const auto& cpu = sample_cpu();
    auto devices = sample_devices();
    std::string architecture = "unknown";
    if (!devices.empty()) {
        bool unified = true;
        for (const auto& device : devices)
            unified = unified && device.value("unified", false);
        architecture = unified ? "unified" : "discrete";
    } else if (!cpu.name.is_null() && is_unified_cpu(cpu.name.get<std::string>())) {
        architecture = "unified";
    }
    return {
#if TYLOINFER_CLI_CUDA
            {"backend", "cuda"},
            {"cudaWorkspace", {{"managedKvBytes", cuda::workspace::managed_kv_bytes},
                               {"stagingBytes", cuda::workspace::staging_bytes}}},
#elif TYLOINFER_CLI_METAL
            {"backend", "metal"},
#elif TYLOINFER_CLI_HIP
            {"backend", "hip"},
#else
            {"backend", "cpu"},
#endif
            {"cpuName", cpu.name},
            {"cpuCores", cpu.cores},
            {"memoryArchitecture", architecture},
            {"host", sample_host_memory()},
            {"devices", devices}};
}

} // namespace tyloi::host