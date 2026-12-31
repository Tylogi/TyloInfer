#include "hardware.h"
#include "ledger.h"
#include "process.h"

namespace tyloi::host {
// Simulate two GPUs so concurrent admission uses the real ledger even in a CPU-only build.
HardwareInfo sample_hardware() {
    HardwareInfo result;
    result.os = "fixture";
    result.backend = "cuda";
    result.memory_architecture = "discrete";
    result.total_ram_bytes = result.available_ram_bytes = 16ull << 30;
    for (const auto* id : {"0", "1"}) {
        HardwareDevice device;
        device.id = id;
        device.total_bytes = device.available_bytes = 4ull << 30;
        result.devices.push_back(device);
    }
    return result;
}

rpc::Control supervisor_control(const std::filesystem::path& worker) {
    auto ledger = std::make_shared<Ledger>();
    return {sample_hardware,
            [](HardwareInfo&) {},
            [](const rpc::InspectRequest&) { return rpc::Inspection{}; },
            [](const rpc::DecodeRequest&) { return std::string{}; },
            [](const rpc::InspectRequest& request) {
                planning::Model result;
                result.architecture = "controlled-worker";
                result.default_context_size = 8;
                result.paths.push_back(request.model_path.string());
                result.profile.emplace().max_context = 8;
                result.tensors.push_back({"fixture", 2ull << 30, "F32", {1ll << 29}});
                return result;
            },
            [ledger](planning::Request request, const std::string& id, const rpc::HardwareInfo& sample) {
                return ledger->plan(std::move(request), id, sample);
            },
            [ledger](const std::string& id, const rpc::DeviceBytes& measured, std::uint64_t ram) {
                ledger->calibrate(id, measured, ram);
            },
            [ledger](const std::string& id, const rpc::HardwareInfo& sample, std::uint64_t gpu, std::uint64_t ram) {
                return ledger->reserve_budget(id, sample, gpu, ram);
            },
            [ledger](const std::string& id) { ledger->rollback_budget(id); },
            [ledger](const std::string& id) { ledger->release(id); },
            [worker](const std::string& devices) { return std::make_unique<Process>(worker, devices, ""); },
            [] {}};
}
} // namespace tyloi::host
