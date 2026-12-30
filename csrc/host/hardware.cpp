// Sample once into typed values for RPC and the transitional command line.
#include "host/hardware.h"
#include "engine/memory/host.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <regex>
#include <set>
#include <string>
#include <thread>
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

#if TYLOINFER_CLI_CUDA || defined(TYLOINFER_HOST_CUDA_MAJOR)
#if TYLOINFER_CLI_CUDA
#include <cuda.h>
#endif
#if !defined(_WIN32)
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

#if TYLOINFER_CLI_CUDA || TYLOINFER_CLI_HIP || defined(TYLOINFER_HOST_CUDA_MAJOR)
bool is_unified_gpu(const std::string& name) {
    static const std::regex pattern(R"(\bGB10\b|\bMI300A\b|\bRadeon\s+(80[456]0S|8065S)\b)",
                                    std::regex_constants::icase);
    return std::regex_search(name, pattern);
}

#endif

struct CpuInfo {
    std::string name;
    std::uint32_t cores = 0;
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
        if (info.name.empty() && (key == "model name" || key == "Hardware")) {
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
        info.cores = static_cast<std::uint32_t>(physical_cores.size());
#elif defined(_WIN32)
    char name[512] = {};
    auto size = DWORD(sizeof(name));
    if (RegGetValueA(HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", "ProcessorNameString",
                     RRF_RT_REG_SZ, nullptr, name, &size) == ERROR_SUCCESS)
        info.name = name;
    // One RelationProcessorCore entry per physical core.
    DWORD bytes = 0;
    if (!GetLogicalProcessorInformation(nullptr, &bytes) && GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
        std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> entries(bytes / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
        if (GetLogicalProcessorInformation(entries.data(), &bytes)) {
            std::uint32_t cores = 0;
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

#if TYLOINFER_CLI_CUDA || defined(TYLOINFER_HOST_CUDA_MAJOR)
// NVML, soft-loaded: a context-bound query only sees what this process freed, while NVML
// counts the whole card, and a host on a machine without the NVIDIA driver must still start.
struct NvmlMemory {
    std::uint64_t total, free_, used;
};
struct NvmlUtilization {
    unsigned int gpu, memory;
};
struct Nvml {
    int (*by_bus_id)(const char*, void**) = nullptr;
    int (*device_count)(unsigned int*) = nullptr;
    int (*device_by_index)(unsigned int, void**) = nullptr;
    int (*device_name)(void*, char*, unsigned int) = nullptr;
    int (*capability)(void*, int*, int*) = nullptr;
    int (*memory_info)(void*, NvmlMemory*) = nullptr;
    int (*utilization_rates)(void*, NvmlUtilization*) = nullptr;
    int (*system_driver_version)(char*, unsigned int) = nullptr;
};

Nvml load_nvml() {
    Nvml nvml;
#if defined(_WIN32)
    const auto handle = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!handle)
        return Nvml{};
    const auto init = reinterpret_cast<int (*)()>(reinterpret_cast<void*>(GetProcAddress(handle, "nvmlInit_v2")));
    nvml.by_bus_id = reinterpret_cast<decltype(nvml.by_bus_id)>(
        reinterpret_cast<void*>(GetProcAddress(handle, "nvmlDeviceGetHandleByPciBusId_v2")));
    nvml.device_count = reinterpret_cast<decltype(nvml.device_count)>(
        reinterpret_cast<void*>(GetProcAddress(handle, "nvmlDeviceGetCount_v2")));
    nvml.device_by_index = reinterpret_cast<decltype(nvml.device_by_index)>(
        reinterpret_cast<void*>(GetProcAddress(handle, "nvmlDeviceGetHandleByIndex_v2")));
    nvml.device_name = reinterpret_cast<decltype(nvml.device_name)>(
        reinterpret_cast<void*>(GetProcAddress(handle, "nvmlDeviceGetName")));
    nvml.capability = reinterpret_cast<decltype(nvml.capability)>(
        reinterpret_cast<void*>(GetProcAddress(handle, "nvmlDeviceGetCudaComputeCapability")));
    nvml.memory_info = reinterpret_cast<decltype(nvml.memory_info)>(
        reinterpret_cast<void*>(GetProcAddress(handle, "nvmlDeviceGetMemoryInfo")));
    nvml.utilization_rates = reinterpret_cast<decltype(nvml.utilization_rates)>(
        reinterpret_cast<void*>(GetProcAddress(handle, "nvmlDeviceGetUtilizationRates")));
    nvml.system_driver_version = reinterpret_cast<decltype(nvml.system_driver_version)>(
        reinterpret_cast<void*>(GetProcAddress(handle, "nvmlSystemGetDriverVersion")));
#else
    const auto handle = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    if (!handle)
        return Nvml{};
    const auto init = reinterpret_cast<int (*)()>(dlsym(handle, "nvmlInit_v2"));
    nvml.by_bus_id = reinterpret_cast<decltype(nvml.by_bus_id)>(dlsym(handle, "nvmlDeviceGetHandleByPciBusId_v2"));
    nvml.device_count = reinterpret_cast<decltype(nvml.device_count)>(dlsym(handle, "nvmlDeviceGetCount_v2"));
    nvml.device_by_index =
        reinterpret_cast<decltype(nvml.device_by_index)>(dlsym(handle, "nvmlDeviceGetHandleByIndex_v2"));
    nvml.device_name = reinterpret_cast<decltype(nvml.device_name)>(dlsym(handle, "nvmlDeviceGetName"));
    nvml.capability = reinterpret_cast<decltype(nvml.capability)>(dlsym(handle, "nvmlDeviceGetCudaComputeCapability"));
    nvml.memory_info = reinterpret_cast<decltype(nvml.memory_info)>(dlsym(handle, "nvmlDeviceGetMemoryInfo"));
    nvml.utilization_rates =
        reinterpret_cast<decltype(nvml.utilization_rates)>(dlsym(handle, "nvmlDeviceGetUtilizationRates"));
    nvml.system_driver_version =
        reinterpret_cast<decltype(nvml.system_driver_version)>(dlsym(handle, "nvmlSystemGetDriverVersion"));
#endif
    if (!init || !nvml.memory_info || init() != 0)
        return Nvml{};
    return nvml;
}

const Nvml& loaded_nvml() {
    static const Nvml nvml = load_nvml();
    return nvml;
}

void device_metrics(const Nvml& nvml, void* handle, HardwareDevice& device) {
    int major = 0, minor = 0;
    if (nvml.capability && nvml.capability(handle, &major, &minor) == 0)
        device.architecture = std::to_string(major) + "." + std::to_string(minor);
    NvmlMemory memory{};
    if (nvml.memory_info && nvml.memory_info(handle, &memory) == 0) {
        if (!device.total_bytes)
            device.total_bytes = memory.total;
        device.available_bytes = memory.free_;
    }
    NvmlUtilization rates{};
    if (nvml.utilization_rates && nvml.utilization_rates(handle, &rates) == 0)
        device.utilization_percent = rates.gpu;
}

std::vector<HardwareDevice> sample_devices() {
    std::vector<HardwareDevice> devices;
    const auto& nvml = loaded_nvml();
#if TYLOINFER_CLI_CUDA
    int count = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&count) != CUDA_SUCCESS)
        return devices;
    for (int index = 0; index < count; ++index) {
        char name[256] = {};
        CUdevice device;
        if (cuDeviceGet(&device, index) != CUDA_SUCCESS || cuDeviceGetName(name, sizeof(name), device) != CUDA_SUCCESS)
            continue;
        auto& entry = devices.emplace_back();
        entry.id = std::to_string(index);
        entry.name = name;
        entry.unified = is_unified_gpu(name);
        std::size_t total = 0;
        if (cuDeviceTotalMem_v2(&total, device) == CUDA_SUCCESS && total > 0)
            entry.total_bytes = total;
        char bus_id[32] = {};
        void* handle = nullptr;
        if (nvml.by_bus_id && cuDeviceGetPCIBusId(bus_id, sizeof(bus_id), device) == CUDA_SUCCESS &&
            nvml.by_bus_id(bus_id, &handle) == 0)
            device_metrics(nvml, handle, entry);
    }
#else
    unsigned int count = 0;
    if (!nvml.device_count || !nvml.device_by_index || !nvml.device_name || nvml.device_count(&count) != 0)
        return devices;
    for (unsigned int index = 0; index < count; ++index) {
        void* handle = nullptr;
        char name[256] = {};
        if (nvml.device_by_index(index, &handle) != 0 || nvml.device_name(handle, name, sizeof(name)) != 0)
            continue;
        auto& entry = devices.emplace_back();
        entry.id = std::to_string(index);
        entry.name = name;
        entry.unified = is_unified_gpu(name);
        device_metrics(nvml, handle, entry);
    }
#endif
    return devices;
}
#elif TYLOINFER_CLI_HIP
std::vector<HardwareDevice> sample_devices() {
    std::vector<HardwareDevice> devices;
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess)
        return devices;
    for (int index = 0; index < count; ++index) {
        hipDeviceProp_t props{};
        if (hipGetDeviceProperties(&props, index) != hipSuccess)
            continue;
        auto& entry = devices.emplace_back();
        entry.id = std::to_string(index);
        entry.name = props.name;
        entry.unified = is_unified_gpu(props.name);
        if (props.totalGlobalMem > 0)
            entry.total_bytes = static_cast<std::uint64_t>(props.totalGlobalMem);
        // hipMemGetInfo lazily initializes a context; acceptable for a one-shot query.
        std::size_t free_bytes = 0, total_bytes = 0;
        if (hipSetDevice(index) == hipSuccess && hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess)
            entry.available_bytes = free_bytes;
    }
    return devices;
}
#else
std::vector<HardwareDevice> sample_devices() { return {}; }
#endif

std::string platform_name() {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__)
    return "macos";
#elif defined(__linux__)
    return "linux";
#else
    return "unknown";
#endif
}

std::string backend_name() {
#if defined(TYLOINFER_HOST_BACKEND)
    return TYLOINFER_HOST_BACKEND;
#elif defined(TYLOINFER_HOST_CUDA_MAJOR)
    return "cuda";
#elif TYLOINFER_CLI_CUDA
    return "cuda";
#elif TYLOINFER_CLI_METAL
    return "metal";
#elif TYLOINFER_CLI_HIP
    return "hip";
#else
    return "cpu";
#endif
}

std::string cuda_driver_version() {
#if TYLOINFER_CLI_CUDA
    int version = 0;
    if (cuDriverGetVersion(&version) == CUDA_SUCCESS && version > 0)
        return std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
#elif defined(TYLOINFER_HOST_CUDA_MAJOR)
    const auto& nvml = loaded_nvml();
    if (nvml.system_driver_version) {
        char version[80] = {};
        if (nvml.system_driver_version(version, sizeof(version)) == 0 && version[0])
            return version;
    }
#endif
    return {};
}

void sample_host_memory(HardwareInfo& result) {
    result.total_ram_bytes.reset();
    result.available_ram_bytes.reset();
    result.commit_limit_bytes.reset();
    result.commit_available_bytes.reset();
    try {
        const auto sample = tyloi::sample_host_memory();
        result.total_ram_bytes = sample.total_bytes;
        result.available_ram_bytes = sample.available_bytes;
        result.commit_available_bytes = sample.commit_available_bytes;
#if defined(_WIN32)
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (GlobalMemoryStatusEx(&status))
            result.commit_limit_bytes = status.ullTotalPageFile;
#endif
    } catch (...) {
    }
}

void sample_runtime_info(HardwareInfo& result) {
    result.os = platform_name();
    result.backend = backend_name();
#if defined(TYLOINFER_HOST_PLUGIN_ABI)
    result.plugin_abi = TYLOINFER_HOST_PLUGIN_ABI;
#endif
#if defined(TYLOINFER_HOST_CUDA_MAJOR)
    result.cuda_runtime_major = TYLOINFER_HOST_CUDA_MAJOR;
#elif TYLOINFER_CLI_CUDA
    result.cuda_runtime_major = CUDA_VERSION / 1000;
#endif
#if defined(TYLOINFER_HOST_CUDA_MINOR)
    result.cuda_runtime_minor = TYLOINFER_HOST_CUDA_MINOR;
#elif TYLOINFER_CLI_CUDA
    result.cuda_runtime_minor = (CUDA_VERSION % 1000) / 10;
#endif
    result.driver_version = cuda_driver_version();
#if TYLOINFER_CLI_HIP
    int hip_version = 0;
    if (hipRuntimeGetVersion(&hip_version) == hipSuccess && hip_version > 0)
        result.hip_runtime_version = std::to_string(hip_version);
#endif
}

void sample_memory_architecture(HardwareInfo& result) {
    if (!result.devices.empty()) {
        bool unified = true;
        for (const auto& device : result.devices)
            unified = unified && device.unified;
        result.memory_architecture = unified ? "unified" : "discrete";
    } else if (is_unified_cpu(result.cpu_model)) {
        result.memory_architecture = "unified";
    } else {
        result.memory_architecture = "unknown";
    }
}

void sample_workspace(HardwareInfo& result) {
#if TYLOINFER_CLI_CUDA || defined(TYLOINFER_HOST_CUDA_MAJOR)
    result.cuda_managed_kv_bytes = tyloi::cuda_managed_kv_bytes();
    result.cuda_staging_bytes = tyloi::cuda_staging_bytes();
#else
    result.cuda_managed_kv_bytes.reset();
    result.cuda_staging_bytes.reset();
#endif
}

} // namespace

HardwareInfo sample_hardware() {
    HardwareInfo result;
    const auto& cpu = sample_cpu();
    result.cpu_model = cpu.name;
    result.cpu_physical_cores = cpu.cores;
    result.cpu_logical_cores = std::thread::hardware_concurrency();
    sample_runtime_info(result);
    refresh_hardware(result);
    sample_memory_architecture(result);
    sample_workspace(result);
    return result;
}

void refresh_hardware(HardwareInfo& hardware) {
    sample_host_memory(hardware);
    hardware.devices = sample_devices();
}

std::string hardware() {
    const auto sample = sample_hardware();
    const auto value = [](const auto& bytes) { return bytes ? json(*bytes) : json(nullptr); };
    auto devices = json::array();
    for (const auto& device : sample.devices)
        devices.push_back({{"id", device.id},
                           {"name", device.name},
                           {"totalBytes", value(device.total_bytes)},
                           {"availableBytes", value(device.available_bytes)},
                           {"unified", device.unified}});
    json result{{"backend", sample.backend},
                {"cpuName", sample.cpu_model.empty() ? json(nullptr) : json(sample.cpu_model)},
                {"cpuCores", sample.cpu_physical_cores ? json(sample.cpu_physical_cores) : json(nullptr)},
                {"memoryArchitecture", sample.memory_architecture},
                {"host",
                 {{"totalBytes", value(sample.total_ram_bytes)},
                  {"availableBytes", value(sample.available_ram_bytes)},
                  {"commitLimitBytes", value(sample.commit_limit_bytes)},
                  {"commitAvailableBytes", value(sample.commit_available_bytes)}}},
                {"devices", std::move(devices)}};
    if (sample.cuda_managed_kv_bytes && sample.cuda_staging_bytes)
        result["cudaWorkspace"] = {{"managedKvBytes", *sample.cuda_managed_kv_bytes},
                                   {"stagingBytes", *sample.cuda_staging_bytes}};
    return result.dump();
}

} // namespace tyloi::host
