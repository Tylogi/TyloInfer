#include "wire.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace tyloi::rpc {
namespace {
namespace p = planning;

p::CacheProfile read_profile(const CacheProfile& src) {
    p::CacheProfile dst;
    if (src.max_context() < 1)
        throw std::invalid_argument("Invalid cache context length");
    dst.max_context = src.max_context();
    dst.fixed_bytes = src.fixed_bytes();
    if (src.has_packed_kv_group()) {
        if (!src.packed_kv_group())
            throw std::invalid_argument("Empty packed KV group");
        dst.packed_kv_group = src.packed_kv_group();
    }
    for (const auto& item : src.fixed_components()) {
        auto& f = dst.fixed_components.emplace_back();
        f.name = item.name();
        f.group = item.group();
        f.layers = item.layers();
        f.bytes = item.bytes();
        if (item.has_max_rows())
            f.max_rows = item.max_rows();
        if (item.has_int8_bytes())
            f.int8_bytes = item.int8_bytes();
    }
    for (const auto& item : src.components()) {
        if (!item.tokens_per_row())
            throw std::invalid_argument("Missing KV row length");
        auto& row = dst.components.emplace_back();
        row.group = item.group();
        row.name = item.name();
        row.layers = item.layers();
        row.bytes_per_row = item.bytes_per_row();
        row.tokens_per_row = item.tokens_per_row();
        row.allocation = item.allocation();
        row.minimum_rows = item.minimum_rows();
        row.row_rounding = item.row_rounding();
        row.active_after = item.active_after();
        row.subgroup = item.subgroup();
        if (item.has_head_dimension())
            row.head_dimension = item.head_dimension();
        if (item.has_kv_heads())
            row.kv_heads = item.kv_heads();
        if (item.has_max_read_rows_per_token())
            row.max_read_rows_per_token = item.max_read_rows_per_token();
        if (item.has_int8_bytes_per_row())
            row.int8_bytes_per_row = item.int8_bytes_per_row();
    }
    if (src.has_weight_memory()) {
        const auto& w = src.weight_memory();
        dst.weight_memory = p::WeightMemory{w.stream_vram_bytes(), w.stream_ram_bytes(), w.resident_vram_bytes()};
    }
    if (src.has_transient_attention()) {
        const auto& a = src.transient_attention();
        dst.transient_attention = p::TransientAttention{a.projection(), a.score(), a.tile(), a.ffn(), a.output()};
    }
    return dst;
}

p::Model model(const Control& control, const ModelSourceSpec& source, const ModelInspection* data) {
    if (!data) {
        auto path = [](const std::string& s) {
            if (s.empty() || s.find('\0') != std::string::npos)
                throw std::invalid_argument("Invalid model path");
            return std::filesystem::path(std::u8string(s.begin(), s.end()));
        };
        InspectRequest input;
        input.model_path = path(source.model_path());
        if (!std::filesystem::exists(input.model_path))
            throw p::Error("model_not_found", "Model not found");
        if (source.has_config_path()) {
            (void)path(source.config_path());
            input.config_path = source.config_path();
        }
        for (const auto& companion : source.companion_paths())
            input.companion_paths.push_back(path(companion));
        return control.metadata(input);
    }
    if (!data->next_page_token().empty() ||
        (data->tensor_count() && data->tensor_count() != static_cast<std::uint64_t>(data->tensors_size())))
        throw std::invalid_argument("Planning requires a complete model inspection");
    p::Model result;
    result.architecture = data->architecture();
    if (!data->config_json().empty())
        result.config_json = data->config_json();
    result.paths.assign(data->paths().begin(), data->paths().end());
    result.default_context_size = data->default_context_size();
    result.sparse_attention = data->sparse_attention();
    result.structured_decisions = data->capabilities().decision();
    result.decision_vocabulary_readout = data->decision_vocabulary_readout();
    result.vision_resident = data->vision_resident();
    result.qsa_cache_layout.insert(data->qsa_cache_layout().begin(), data->qsa_cache_layout().end());
    if (data->has_cache_profile())
        result.profile = read_profile(data->cache_profile());
    result.tensors.reserve(data->tensors_size());
    for (const auto& t : data->tensors())
        result.tensors.push_back({t.name(), t.nbytes(), t.dtype(), {t.shape().begin(), t.shape().end()}});
    return result;
}

std::string id(const DeviceId& device) {
    if (!device.uuid().empty())
        return device.uuid();
    if (!device.has_index() || device.index() < 0)
        throw std::invalid_argument("Missing device ID");
    return std::to_string(device.index());
}

p::Hardware capacity(const HardwareSnapshot& src, const PlanModelRequest& request) {
    if (src.stale())
        throw p::Error("hardware_stale", "Device memory sample expired");
    p::Hardware hw;
    hw.backend = src.backend();
    hw.unified = src.memory_architecture() == "unified" || hw.backend == "cpu";
    if (src.has_available_ram_bytes())
        hw.available_ram_bytes = src.available_ram_bytes();
    if (src.has_commit_available_bytes())
        hw.commit_available_bytes = src.commit_available_bytes();
    if (src.has_cuda_managed_kv_bytes())
        hw.managed_kv_bytes = src.cuda_managed_kv_bytes();
    if (src.has_cuda_staging_bytes())
        hw.staging_bytes = src.cuda_staging_bytes();
    std::unordered_set<std::string> identifiers;
    for (const auto& device : src.devices()) {
        auto& dest = hw.devices.emplace_back();
        dest.id = id(device.id());
        if (!identifiers.insert(dest.id).second)
            throw std::invalid_argument("Duplicate hardware device ID");
        dest.unified = device.unified_memory();
        if (device.has_free_vram_bytes())
            dest.available_bytes = device.free_vram_bytes();
        dest.reserved_bytes = device.reserved_by_host_bytes();
    }
    if (request.has_ssd_available_bytes())
        hw.ssd_available_bytes = request.ssd_available_bytes();
    hw.reserved_ram_bytes = request.reserved_ram_bytes();
    hw.reserved_ssd_bytes = request.reserved_ssd_bytes();
    return hw;
}

void context_settings(const ContextSpec& context, p::Settings& out) {
    if (context.has_max_tokens())
        out.context_size = context.max_tokens();
    if (context.has_max_context_size())
        out.max_context_size = context.max_context_size();
    out.automatic_context = context.automatic();
    out.yarn = context.enable_yarn();
    if (context.has_yarn_factor())
        out.yarn_factor = context.yarn_factor();
    if (context.has_yarn_original_max_tokens())
        out.yarn_original_max_tokens = context.yarn_original_max_tokens();
    if ((out.context_size && *out.context_size <= 0) || (out.max_context_size && *out.max_context_size <= 0) ||
        (out.yarn_factor && (!std::isfinite(*out.yarn_factor) || *out.yarn_factor <= 1)) ||
        (out.yarn_original_max_tokens && *out.yarn_original_max_tokens <= 0))
        throw std::invalid_argument("Invalid context limits");
}

constexpr std::pair<QsaMode, std::string_view> modes[] = {{QSA_MODE_LEGACY, "legacy"}, {QSA_MODE_AUTOMATIC, "auto"},
                                                          {QSA_MODE_FP16, "fp16"},     {QSA_MODE_AFFINE8, "affine8"},
                                                          {QSA_MODE_TQ4, "tq4"},       {QSA_MODE_ADAPTIVE, "auto"}};
constexpr std::pair<KvPlacementMode, std::string_view> placements[] = {{KV_PLACEMENT_MODE_AUTO, "auto"},
                                                                       {KV_PLACEMENT_MODE_VRAM, "vram"},
                                                                       {KV_PLACEMENT_MODE_RAM, "ram"},
                                                                       {KV_PLACEMENT_MODE_AUTO_SSD, "auto_ssd"}};
constexpr std::pair<KvAllocationMode, std::string_view> allocations[] = {
    {KV_ALLOCATION_MODE_DYNAMIC, "dynamic"},
    {KV_ALLOCATION_MODE_PREALLOCATED, "preallocated"},
    {KV_ALLOCATION_MODE_SAFE, "safe"},
    {KV_ALLOCATION_MODE_STREAMING, "streaming"}};

template <class T, std::size_t N> std::string name(const std::pair<T, std::string_view> (&values)[N], T value) {
    for (const auto& [key, label] : values)
        if (value == key)
            return std::string(label);
    throw std::invalid_argument("Unknown cache setting");
}

template <class T, std::size_t N> T code(const std::pair<T, std::string_view> (&values)[N], std::string_view value) {
    for (const auto& [key, label] : values)
        if (value == label)
            return key;
    throw std::invalid_argument("Unknown projected cache setting");
}

p::Settings settings(const LoadSpec& spec) {
    p::Settings s;
    context_settings(spec.context(), s);
    const auto& placement = spec.placement();
    std::unordered_set<std::string> selected;
    for (const auto& device : placement.devices()) {
        auto identifier = id(device);
        if (!selected.insert(identifier).second)
            throw std::invalid_argument("Duplicate placement device ID");
        s.device_ids.push_back(std::move(identifier));
    }
    if (!placement.split_ratios().empty()) {
        if (placement.split_ratios_size() != placement.devices_size())
            throw std::invalid_argument("Device split count does not match placement");
        double total = 0;
        for (double ratio : placement.split_ratios()) {
            total += ratio;
            if (!std::isfinite(total) || ratio <= 0)
                throw std::invalid_argument("Invalid device split ratio");
        }
    }
    s.split_ratios.assign(placement.split_ratios().begin(), placement.split_ratios().end());
    if (placement.has_stream_layer_weights())
        s.stream_layers = placement.stream_layer_weights();
    if (placement.has_ssd_streaming())
        s.stream_experts = placement.ssd_streaming();
    if (placement.has_moe_host_cache_bytes())
        s.expert_host_limit = placement.moe_host_cache_bytes();
    s.moe_gpu_cache_bytes = placement.moe_gpu_cache_bytes();
    const auto& batch = spec.batching();
    if (batch.has_reserve_percent()) {
        if (batch.reserve_percent() > 90)
            throw std::invalid_argument("Invalid memory reserve");
        s.reserve_percent = static_cast<int>(batch.reserve_percent());
    }
    if (batch.has_max_concurrent_requests()) {
        if (batch.max_concurrent_requests() < 1)
            throw std::invalid_argument("Invalid concurrency");
        s.max_concurrent_requests = batch.max_concurrent_requests();
    }
    if (batch.has_workspace_bytes())
        s.workspace_bytes = batch.workspace_bytes();
    if (batch.has_resident_budget_bytes())
        s.resident_memory_bytes = batch.resident_budget_bytes();
    if (!spec.prefix_cache().has_enabled() || spec.prefix_cache().enabled())
        s.prefix_cache_ram_bytes = spec.prefix_cache().ram_bytes();
    const auto& kv = spec.kv();
    if (kv.placement())
        s.kv_placement = name(placements, kv.placement());
    if (kv.allocation())
        s.kv_allocation = name(allocations, kv.allocation());
    if (kv.qsa_mode())
        s.qsa_mode = name(modes, kv.qsa_mode());
    if (kv.has_preallocate())
        s.kv_ram_preallocated = kv.preallocate();
    if (kv.has_gpu_budget_bytes())
        s.kv_gpu_budget_bytes = kv.gpu_budget_bytes();
    if (kv.has_ram_budget_bytes())
        s.kv_ram_budget_bytes = kv.ram_budget_bytes();
    if (kv.has_key_bits() || kv.has_value_bits()) {
        const double k = kv.has_key_bits() ? kv.key_bits() : kv.value_bits();
        const double v = kv.has_value_bits() ? kv.value_bits() : k;
        const double bits = (k + v) / 2;
        if (!std::isfinite(bits) || std::floor(bits) != k || std::ceil(bits) != v)
            throw std::invalid_argument("Invalid K/V precision");
        s.kv_quantization_bits = bits;
    } else if (kv.precision() == KV_PRECISION_MODE_FP16)
        s.kv_quantization_bits = 0;
    else if (kv.precision() == KV_PRECISION_MODE_INT8)
        s.kv_quantization_bits = 8;
    else if (kv.precision() != KV_PRECISION_MODE_AUTO && kv.precision() != KV_PRECISION_MODE_UNSPECIFIED)
        throw std::invalid_argument("Missing K/V precision");
    return s;
}

void projection(const p::Result& result, const LoadSpec& spec, EffectiveLoadSpec& out) {
    *out.mutable_requested() = spec;
    auto& effective = *out.mutable_effective();
    effective = spec;
    const auto& s = result.settings;
    if (result.context_size)
        effective.mutable_context()->set_max_tokens(*result.context_size);
    if (s.yarn && result.yarn.supported) {
        auto* context = effective.mutable_context();
        context->set_yarn_original_max_tokens(result.yarn.native);
        context->set_yarn_factor(result.yarn.factor);
    }
    if (result.paired_context_size)
        effective.mutable_paired_decision()->mutable_context()->set_max_tokens(*result.paired_context_size);
    auto* kv = effective.mutable_kv();
    if (s.kv_quantization_bits) {
        const auto bits = *s.kv_quantization_bits;
        kv->set_precision(!bits             ? KV_PRECISION_MODE_FP16
                          : result.relative ? KV_PRECISION_MODE_INT8
                                            : KV_PRECISION_MODE_TURBOQUANT);
        if (bits && !result.relative) {
            kv->set_key_bits(std::floor(bits));
            kv->set_value_bits(std::ceil(bits));
        } else {
            kv->clear_key_bits();
            kv->clear_value_bits();
        }
    }
    kv->set_placement(code(placements, s.kv_placement));
    kv->set_qsa_mode(code(modes, result.cache_mode));
    if (s.kv_ram_preallocated)
        kv->set_preallocate(*s.kv_ram_preallocated);
    if (s.kv_gpu_budget_bytes)
        kv->set_gpu_budget_bytes(*s.kv_gpu_budget_bytes);
    if (s.kv_ram_budget_bytes)
        kv->set_ram_budget_bytes(*s.kv_ram_budget_bytes);
    for (const auto& a : result.adjustments) {
        auto* dst = out.add_adjustments();
        dst->set_field_path(a.field_path);
        dst->set_requested(a.requested);
        dst->set_effective(a.effective);
        dst->set_reason(a.reason);
    }
}

} // namespace

void write_plan(const p::Result& result, const PlanModelRequest& request, const HardwareSnapshot& hw, PlanResult& out) {
    projection(result, request.load_spec(), *out.mutable_projected_spec());
    out.set_feasible(result.blocking_reasons.empty());
    for (const auto& reason : result.blocking_reasons)
        out.add_blocking_reasons(reason);
    for (const auto& warning : result.warnings)
        out.add_warnings(warning);
    out.set_required_ram_bytes(result.required_ram_bytes);
    if (result.ssd_required_bytes)
        out.set_required_ssd_bytes(*result.ssd_required_bytes);
    if (result.max_context)
        out.set_max_feasible_context(*result.max_context);
    if (result.context_size)
        out.set_context_size(*result.context_size);
    out.set_bytes_per_kv_token(result.bytes_per_kv_token);
    out.set_precision(result.precision);
    out.set_relative(result.relative);
    out.set_cache_mode(code(modes, result.cache_mode));
    if (result.weights_bytes)
        out.set_weights_bytes(*result.weights_bytes);
    if (result.expert_ram_bytes)
        out.set_expert_ram_bytes(*result.expert_ram_bytes);
    if (result.expert_ssd_bytes)
        out.set_expert_ssd_bytes(*result.expert_ssd_bytes);
    if (result.kv_bytes)
        out.set_kv_bytes(*result.kv_bytes);
    if (result.ram_budget_bytes)
        out.set_ram_budget_bytes(*result.ram_budget_bytes);
    if (result.ssd_available_bytes)
        out.set_ssd_available_bytes(*result.ssd_available_bytes);
    if (result.resident_bytes)
        out.set_resident_bytes(*result.resident_bytes);
    if (result.available_bytes)
        out.set_available_bytes(*result.available_bytes);
    if (result.profile)
        profile(*result.profile, *out.mutable_cache_profile());
    yarn_limits(result.yarn, *out.mutable_yarn());
    if (result.tier) {
        const auto& t = *result.tier;
        auto* dst = out.mutable_tier();
        dst->set_indexer_bytes(t.indexer_bytes);
        dst->set_raw_bytes(t.raw_bytes);
        dst->set_gpu_budget_bytes(t.gpu_budget_bytes);
        dst->set_ram_required_bytes(t.ram_required_bytes);
        dst->set_fraction(t.fraction);
        dst->set_ram_working_set_bytes(t.ram_working_set_bytes);
        dst->set_ssd_capacity_bytes(t.ssd_capacity_bytes);
    }
    if (request.has_include_breakdown() && !request.include_breakdown())
        return;
    for (const auto& d : result.devices) {
        auto* device = out.add_per_device();
        const auto it = std::find_if(hw.devices().begin(), hw.devices().end(),
                                     [&](const auto& info) { return id(info.id()) == d.id; });
        if (it != hw.devices().end())
            *device->mutable_device() = it->id();
        else
            device->mutable_device()->set_uuid(d.id);
        device->set_weight_bytes(d.weight_bytes);
        device->set_kv_bytes(d.kv_bytes);
        device->set_qsa_bytes(d.qsa_bytes);
        device->set_workspace_bytes(d.workspace_bytes);
        device->set_overhead_bytes(d.overhead_bytes);
        device->set_total_required_bytes(d.total_required_bytes);
        device->set_available_bytes(d.available_bytes);
    }
    for (const auto& [label, bytes] : result.components) {
        auto* c = out.add_components();
        c->set_name(label);
        c->set_bytes(bytes);
    }
}

void yarn_limits(const planning::YarnLimits& src, YarnLimits& dst) {
    dst.set_supported(src.supported);
    if (src.native)
        dst.set_native(src.native);
    if (src.maximum)
        dst.set_maximum(src.maximum);
    dst.set_factor(src.factor);
}

void profile(const planning::CacheProfile& src, CacheProfile& dst) {
    dst.set_max_context(src.max_context);
    dst.set_fixed_bytes(src.fixed_bytes);
    if (src.packed_kv_group)
        dst.set_packed_kv_group(*src.packed_kv_group);
    for (const auto& f : src.fixed_components) {
        auto* item = dst.add_fixed_components();
        item->set_name(f.name);
        item->set_group(f.group);
        item->set_layers(f.layers);
        item->set_bytes(f.bytes);
        if (f.max_rows)
            item->set_max_rows(*f.max_rows);
        if (f.int8_bytes)
            item->set_int8_bytes(*f.int8_bytes);
    }
    for (const auto& row : src.components) {
        auto* item = dst.add_components();
        item->set_group(row.group);
        item->set_name(row.name);
        item->set_layers(row.layers);
        item->set_bytes_per_row(row.bytes_per_row);
        item->set_tokens_per_row(row.tokens_per_row);
        item->set_allocation(row.allocation);
        item->set_minimum_rows(row.minimum_rows);
        item->set_row_rounding(row.row_rounding);
        item->set_active_after(row.active_after);
        item->set_subgroup(row.subgroup);
        if (row.head_dimension)
            item->set_head_dimension(*row.head_dimension);
        if (row.kv_heads)
            item->set_kv_heads(*row.kv_heads);
        if (row.max_read_rows_per_token)
            item->set_max_read_rows_per_token(*row.max_read_rows_per_token);
        if (row.int8_bytes_per_row)
            item->set_int8_bytes_per_row(*row.int8_bytes_per_row);
    }
    if (src.weight_memory) {
        auto* w = dst.mutable_weight_memory();
        w->set_stream_vram_bytes(src.weight_memory->stream_vram_bytes);
        w->set_stream_ram_bytes(src.weight_memory->stream_ram_bytes);
        w->set_resident_vram_bytes(src.weight_memory->resident_vram_bytes);
    }
    if (src.transient_attention) {
        auto* a = dst.mutable_transient_attention();
        a->set_projection(src.transient_attention->projection);
        a->set_score(src.transient_attention->score);
        a->set_tile(src.transient_attention->tile);
        a->set_ffn(src.transient_attention->ffn);
        a->set_output(src.transient_attention->output);
    }
}

void plan_model(const Control& control, const PlanModelRequest& request, PlanResult& out) {
    HardwareSnapshot sampled;
    if (!request.has_hardware())
        snapshot(control.hardware(), sampled);
    const auto& hw = request.has_hardware() ? request.hardware() : sampled;
    write_plan(control.plan(prepare_plan(control, request, hw), {}, {}), request, hw, out);
}

planning::Request prepare_plan(const Control& control, const PlanModelRequest& request, const HardwareSnapshot& hw) {
    const auto& spec = request.load_spec();
    planning::Request input;
    input.hardware = capacity(hw, request);
    input.settings = settings(spec);
    input.model = model(control, spec.source(), request.has_model() ? &request.model() : nullptr);
    input.settings.raw_int8 =
        request.has_raw_int8() ? request.raw_int8() : input.hardware.backend == "cuda" && !input.model.sparse_attention;
    if (spec.speculative().has_draft_model() || request.has_draft())
        input.draft =
            model(control, spec.speculative().draft_model(), request.has_draft() ? &request.draft() : nullptr);
    if (spec.paired_decision().has_source() || request.has_paired()) {
        const auto& pair = spec.paired_decision();
        input.paired = model(control, pair.source(), request.has_paired() ? &request.paired() : nullptr);
        input.paired_settings.stream_layers = !pair.full_vram();
        context_settings(pair.context(), input.paired_settings);
    }
    return input;
}
} // namespace tyloi::rpc
