#include "server.h"
#include "wire.h"

#include <chrono>
#include <limits>
#include <stdexcept>

namespace tyloi::rpc {
namespace {
std::int32_t dimension(std::int64_t n) {
    if (n < 0 || n > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("Invalid model dimension");
    return static_cast<std::int32_t>(n);
}

void identify(const HardwareInfo& sample, std::size_t index, DeviceId* id) {
    id->set_index(static_cast<int>(index));
    if (sample.backend == "cuda")
        id->set_backend(BACKEND_KIND_CUDA);
    else if (sample.backend == "metal")
        id->set_backend(BACKEND_KIND_METAL);
    else if (sample.backend == "hip")
        id->set_backend(BACKEND_KIND_HIP);
    else
        id->set_backend(BACKEND_KIND_CPU);
}
} // namespace

std::int64_t unix_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

void snapshot(const HardwareInfo& sample, HardwareSnapshot& out) {
    out.set_os(sample.os);
    out.set_backend(sample.backend);
    out.set_cpu_model(sample.cpu_model);
    out.set_cpu_physical_cores(sample.cpu_physical_cores);
    out.set_cpu_logical_cores(sample.cpu_logical_cores);
    out.set_total_ram_bytes(sample.total_ram_bytes.value_or(0));
    if (sample.available_ram_bytes)
        out.set_available_ram_bytes(*sample.available_ram_bytes);
    out.set_memory_architecture(sample.memory_architecture);
    if (sample.commit_limit_bytes)
        out.set_commit_limit_bytes(*sample.commit_limit_bytes);
    if (sample.commit_available_bytes)
        out.set_commit_available_bytes(*sample.commit_available_bytes);
    if (sample.cuda_managed_kv_bytes)
        out.set_cuda_managed_kv_bytes(*sample.cuda_managed_kv_bytes);
    if (sample.cuda_staging_bytes)
        out.set_cuda_staging_bytes(*sample.cuda_staging_bytes);
    out.set_sampled_at_unix_ms(unix_ms());
    out.set_plugin_abi(sample.plugin_abi);
    out.set_cuda_runtime_major(sample.cuda_runtime_major);
    out.set_cuda_runtime_minor(sample.cuda_runtime_minor);
    out.set_driver_version(sample.driver_version);
    out.set_metal_feature_set(sample.metal_feature_set);
    out.set_hip_runtime_version(sample.hip_runtime_version);
    for (std::size_t i = 0; i < sample.devices.size(); ++i) {
        const auto& device = sample.devices[i];
        auto* info = out.add_devices();
        identify(sample, i, info->mutable_id());
        info->set_name(device.name);
        info->set_architecture(device.architecture);
        info->set_total_vram_bytes(device.total_bytes.value_or(0));
        if (device.available_bytes)
            info->set_free_vram_bytes(*device.available_bytes);
        info->set_reserved_by_host_bytes(device.reserved_bytes.value_or(0));
        info->set_utilization_percent(device.utilization_percent.value_or(0));
        if (device.temperature_celsius)
            info->set_temperature_celsius(*device.temperature_celsius);
        info->set_unified_memory(device.unified);
    }
}

void metrics(const HardwareInfo& sample, DynamicMetrics& out) {
    out.set_sampled_at_unix_ms(unix_ms());
    for (std::size_t i = 0; i < sample.devices.size(); ++i) {
        const auto& device = sample.devices[i];
        auto* metric = out.add_devices();
        identify(sample, i, metric->mutable_device());
        if (device.total_bytes && device.available_bytes && *device.total_bytes >= *device.available_bytes)
            metric->set_used_vram_bytes(*device.total_bytes - *device.available_bytes);
        metric->set_utilization_percent(device.utilization_percent.value_or(0));
    }
}

void inspection(Inspection sample, ModelInspection& out) {
    out.set_architecture(std::move(sample.architecture));
    out.set_format(std::move(sample.format));
    out.set_total_weight_bytes(sample.total_weight_bytes);
    out.set_num_layers(dimension(sample.num_layers));
    out.set_hidden_size(dimension(sample.hidden_size));
    out.set_vocab_size(dimension(sample.vocab_size));
    out.set_native_context_length(dimension(sample.native_context_length));
    out.set_default_context_size(dimension(sample.default_context_size));
    out.set_sparse_attention(sample.sparse_attention);
    if (sample.decision_vocabulary_readout)
        out.set_decision_vocabulary_readout(*sample.decision_vocabulary_readout);
    if (sample.vision_resident)
        out.set_vision_resident(*sample.vision_resident);
    out.mutable_qsa_cache_layout()->insert(sample.qsa_cache_layout.begin(), sample.qsa_cache_layout.end());
    if (sample.cache_profile)
        profile(*sample.cache_profile, *out.mutable_cache_profile());
    if (sample.yarn)
        yarn_limits(*sample.yarn, *out.mutable_yarn());
    auto* caps = out.mutable_capabilities();
    caps->set_chat(sample.capabilities.chat);
    caps->set_tools(sample.capabilities.tools);
    caps->set_thinking(sample.capabilities.thinking);
    caps->set_vision(sample.capabilities.vision);
    caps->set_video(sample.capabilities.video);
    caps->set_audio_in(sample.capabilities.audio_in);
    caps->set_audio_duplex(sample.capabilities.audio_duplex);
    caps->set_decision(sample.capabilities.decision);
    caps->set_mtp(sample.capabilities.mtp);
    caps->set_prefix_cache(sample.capabilities.prefix_cache);
    out.set_graph_json(std::move(sample.graph_json));
    out.set_config_json(std::move(sample.config_json));
    for (auto& path : sample.paths)
        out.add_paths(std::move(path));
    for (auto& warning : sample.warnings)
        out.add_warnings(std::move(warning));
    for (auto& [key, value] : sample.metadata)
        (*out.mutable_metadata())[key] = std::move(value);
    out.set_tensor_count(sample.tensor_count);
    for (auto& tensor : sample.tensors) {
        auto* entry = out.add_tensors();
        entry->set_name(std::move(tensor.name));
        entry->set_dtype(std::move(tensor.dtype));
        entry->set_nbytes(tensor.nbytes);
        entry->mutable_shape()->Assign(tensor.shape.begin(), tensor.shape.end());
        entry->mutable_expert_bytes()->Assign(tensor.expert_bytes.begin(), tensor.expert_bytes.end());
        entry->set_granularity(std::move(tensor.granularity));
    }
    if (sample.next_offset)
        out.set_next_page_token(std::to_string(*sample.next_offset));
}
} // namespace tyloi::rpc
