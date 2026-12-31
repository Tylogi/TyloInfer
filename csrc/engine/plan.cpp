#include "engine/plan.h"

#include "engine/memory/host.h"
#include "engine/weights/layout/placement.h"
#include "engine/weights/moe/policy.h"
#include "engine/weights/source/meta.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <unordered_set>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tyloi::planning {
namespace {
using Metadata = tyloi::weights::Metadata;
constexpr Bytes max_safe_integer = (Bytes{1} << 53) - 1;

Bytes add(Bytes a, Bytes b) {
    if (a > max_safe_integer || b > max_safe_integer || b > max_safe_integer - a)
        throw Error("kv_memory_unsupported", "Planning byte count overflows");
    return a + b;
}

Bytes multiply(Bytes a, Bytes b) {
    if (a > max_safe_integer || b > max_safe_integer || (a && b > max_safe_integer / a))
        throw Error("kv_memory_unsupported", "Planning byte count overflows");
    return a * b;
}

const weights::Metadata* field(const weights::Metadata& value, std::string_view name) {
    const auto* result = value.find(name);
    return result && result->is_object() ? result : nullptr;
}

weights::Metadata config_for(const Model& model) {
    const auto result = weights::Metadata::try_parse(model.config_json.empty() ? "{}" : model.config_json);
    return result.is_object() ? result : weights::Metadata::object();
}

const weights::Metadata& text_for(const weights::Metadata& config) {
    if (const auto* text = field(config, "text_config"))
        return *text;
    if (const auto* text = field(config, "language_config"))
        return *text;
    return config;
}

std::string kind_for(const weights::Metadata& config) {
    const auto& text = text_for(config);
    if (const auto* kind = text.find("model_type"); kind && kind->is_string())
        return kind->get<std::string>();
    if (const auto* kind = config.find("model_type"); kind && kind->is_string())
        return kind->get<std::string>();
    return {};
}

bool packed_raw_kv(const CacheProfile& profile) {
    const auto raw = std::any_of(profile.components.begin(), profile.components.end(),
                                 [](const CacheComponent& item) { return item.name == "raw_kv"; });
    if (!raw)
        return false;
    return std::all_of(profile.components.begin(), profile.components.end(), [](const CacheComponent& item) {
        return item.name != "raw_kv" || (item.group == "GQA" && item.head_dimension && item.kv_heads && item.layers);
    });
}

struct WeightCount {
    bool known = false;
    Bytes total = 0;
    Bytes experts = 0;
};

WeightCount weights(const Model& model) {
    if (model.tensors.empty())
        return {};
    WeightCount result{true};
    std::unordered_set<std::string_view> names;
    for (const auto& tensor : model.tensors)
        names.insert(tensor.name);
    for (const auto& tensor : model.tensors) {
        bool duplicate = false;
        const auto marker = tensor.name.find(".mlp.experts.");
        if (marker != std::string::npos) {
            const auto begin = marker + std::string_view(".mlp.experts.").size();
            const auto dot = tensor.name.find('.', begin);
            if (dot != std::string::npos && dot != begin && tensor.name.find_first_not_of("0123456789", begin) == dot) {
                const auto generic = tensor.name.substr(0, marker + std::string_view(".mlp.experts.").size()) +
                                     tensor.name.substr(dot + 1);
                duplicate = names.contains(generic);
            }
        }
        if (duplicate || tensor.name.ends_with(".associative_memory.embedding.weight") ||
            tensor.name.ends_with(".engram.embed.weight") ||
            tensor.name.find(".position_embedding.ngram.shard.") != std::string::npos)
            continue;
        if (tensor.nbytes > max_safe_integer)
            return {};
        result.total = add(result.total, tensor.nbytes);
        if (tensor.name.starts_with("experts.") || tensor.name.find(".experts.") != std::string::npos ||
            tensor.name.find(".expert_") != std::string::npos ||
            (tensor.name.find("ffn_") != std::string::npos && tensor.name.find("_exps") != std::string::npos))
            result.experts = add(result.experts, tensor.nbytes);
    }
    return result;
}

struct LegacyComponent {
    std::string name;
    Bytes bytes = 0;
};

std::vector<LegacyComponent> legacy_components(const CacheProfile& profile, int context, double precision, bool cuda,
                                               int slots) {
    if (context < 0 || slots < 1)
        throw Error("kv_memory_unsupported", "Invalid KV capacity or layout value");
    std::vector<LegacyComponent> result;
    result.reserve(profile.fixed_components.size() + profile.components.size());
    for (const auto& item : profile.fixed_components) {
        const auto label = item.group.empty() ? item.name : item.group + " " + item.name;
        result.push_back({label, multiply(fixed_kv_bytes(item, precision, context), static_cast<Bytes>(slots))});
    }
    for (const auto& item : profile.components) {
        Bytes rows = 0;
        if (cuda) {
            rows = (static_cast<Bytes>(context) + item.tokens_per_row - 1) / item.tokens_per_row;
        } else if (context > static_cast<int>(item.active_after)) {
            rows = static_cast<Bytes>(context) / item.tokens_per_row;
            if (item.row_rounding != "floor" && static_cast<Bytes>(context) % item.tokens_per_row)
                ++rows;
            rows = std::max(rows, item.minimum_rows);
            if (item.allocation == "power_of_two" && rows) {
                Bytes power = 1;
                while (power < rows) {
                    if (power > max_safe_integer / 2)
                        throw Error("kv_memory_unsupported", "KV capacity arithmetic overflow");
                    power *= 2;
                }
                rows = power;
            }
        }
        const auto label = item.group.empty() ? item.name : item.group + " " + item.name;
        result.push_back(
            {label, multiply(multiply(rows, raw_kv_row_bytes(item, precision)), static_cast<Bytes>(slots))});
    }
    return result;
}

bool checkpoint_source(const Model& model) {
    return std::any_of(model.paths.begin(), model.paths.end(), [](std::string path) {
        std::transform(path.begin(), path.end(), path.begin(), [](unsigned char ch) { return std::tolower(ch); });
        return path.ends_with(".tq") || path.ends_with(".gguf") || path.find(".gguf.part-") != std::string::npos;
    });
}

Bytes reserve(Bytes value, int percent) {
    if (percent < 0 || percent > 90)
        throw Error("invalid_configuration", "Memory reserve must be 0-90 percent");
    const auto keep = static_cast<Bytes>(100 - percent);
    return value / 100 * keep + (value % 100) * keep / 100;
}

std::optional<Bytes> host_available(const Hardware& hardware) {
    if (!hardware.available_ram_bytes && !hardware.commit_available_bytes)
        return {};
    memory::HostMemorySample sample;
    const auto available = hardware.available_ram_bytes.value_or(hardware.commit_available_bytes.value_or(0));
    sample.total_bytes = available;
    sample.available_bytes = available;
    sample.commit_available_bytes = hardware.commit_available_bytes;
    return memory::host_memory_headroom(sample);
}

std::optional<Bytes> subtract(std::optional<Bytes> value, Bytes amount) {
    if (!value)
        return {};
    return *value > amount ? *value - amount : 0;
}

struct DeviceView {
    std::string id;
    std::optional<Bytes> available;
};

std::optional<Bytes> budget(std::optional<Bytes> free, const Settings& settings) {
    if (const auto cap = settings.resident_memory_bytes)
        free = std::min(free.value_or(*cap), *cap);
    if (!free)
        return {};
    return reserve(*free, settings.reserve_percent);
}

std::vector<DeviceView> devices(const Hardware& hardware, const Settings& settings) {
    std::vector<DeviceView> result;
    auto append = [&](const Device& device) {
        auto free = subtract(device.available_bytes, device.reserved_bytes);
        if (settings.device_ids.size() <= 1)
            free = budget(free, settings);
        else if (free)
            free = reserve(*free, settings.reserve_percent);
        result.push_back({device.id, free});
    };
    if (settings.device_ids.empty()) {
        if (!hardware.devices.empty())
            append(hardware.devices.front());
        return result;
    }
    for (const auto& id : settings.device_ids) {
        const auto it = std::find_if(hardware.devices.begin(), hardware.devices.end(),
                                     [&](const Device& device) { return device.id == id; });
        if (it == hardware.devices.end())
            throw Error("invalid_configuration", "Unknown device identifier: " + id);
        append(*it);
    }
    return result;
}

std::optional<Bytes> capacity(const Hardware& hw, const Settings& settings, const std::vector<DeviceView>& selected) {
    if (hw.unified)
        return budget(subtract(host_available(hw), hw.reserved_ram_bytes), settings);
    if (selected.empty())
        return budget({}, settings);
    Bytes total = 0;
    for (const auto& device : selected) {
        if (!device.available)
            return {};
        total = add(total, *device.available);
    }
    if (selected.size() > 1 && settings.resident_memory_bytes)
        total = std::min(total, reserve(*settings.resident_memory_bytes, settings.reserve_percent));
    return total;
}

std::vector<Breakdown> distribute(const std::vector<DeviceView>& devices, const Settings& settings, Bytes weights,
                                  Bytes kv, Bytes qsa, Bytes workspace, Bytes overhead) {
    std::vector<Breakdown> result(devices.size());
    if (devices.empty())
        return result;
    if (weights < devices.size()) {
        result.front().weight_bytes = weights;
    } else {
        std::vector<int> ranks(devices.size());
        std::iota(ranks.begin(), ranks.end(), 0);
        for (const auto& slice : weights::plan_tensor_parallel_slices(weights, 1, ranks, settings.split_ratios))
            result[slice.device].weight_bytes = slice.size();
    }
    // Attention state and the workspace live on the primary rank.
    result.front().kv_bytes = kv;
    result.front().qsa_bytes = qsa;
    result.front().workspace_bytes = workspace;
    result.front().overhead_bytes = overhead;
    for (std::size_t i = 0; i < devices.size(); ++i) {
        auto& d = result[i];
        d.id = devices[i].id;
        d.available_bytes = devices[i].available.value_or(0);
        d.total_required_bytes =
            add(add(d.weight_bytes, add(d.kv_bytes, d.qsa_bytes)), add(d.workspace_bytes, d.overhead_bytes));
    }
    return result;
}

int context_limit(int limit, const Settings& settings, YarnLimits& yarn) {
    if (settings.yarn) {
        if (!yarn.supported)
            throw Error("yarn_unsupported", "Model does not support YaRN");
        const auto original = settings.yarn_original_max_tokens.value_or(yarn.native);
        const auto factor = settings.yarn_factor.value_or(yarn.factor);
        if (original > yarn.native || factor > yarn.factor)
            throw Error("invalid_configuration", "YaRN exceeds the model's supported range");
        yarn.native = original;
        yarn.factor = factor;
        limit = yarn.maximum = static_cast<int>(std::floor(original * factor));
    }
    return std::min(limit, settings.max_context_size.value_or(limit));
}

struct Auxiliary {
    CacheProfile profile;
    Settings settings;
    Bytes weights = 0, staging = 0;
    int context = 0;

    Auxiliary(const Model& model, Settings options, bool cuda) : settings(std::move(options)) {
        auto cache = model.profile ? model.profile : cache_profile(model, cuda);
        const auto count = planning::weights(model);
        if (!cache || !count.known)
            throw Error("metadata_unavailable", "Missing auxiliary model metadata");
        profile = std::move(*cache);
        auto yarn = settings.yarn ? yarn_limits(model) : YarnLimits{};
        const auto limit = context_limit(profile.max_context, settings, yarn);
        const int fallback = !settings.automatic_context && model.default_context_size > 0
                                 ? std::min(model.default_context_size, limit)
                                 : limit;
        context = settings.context_size.value_or(fallback);
        if (context > limit)
            throw Error("model_context_limit", "Auxiliary context exceeds model limit");
        weights = count.total;
        if (cuda && profile.weight_memory) {
            const auto& memory = *profile.weight_memory;
            weights = settings.stream_layers ? memory.stream_vram_bytes : memory.resident_vram_bytes;
            if (settings.stream_layers)
                staging = std::min(memory.stream_ram_bytes, memory.stream_vram_bytes);
        }
    }

    Tier cache(int tokens, bool cuda) const {
        if (cuda)
            return checkpoint(profile, tokens, settings);
        Tier value;
        for (const auto& item :
             legacy_components(profile, tokens, settings.kv_quantization_bits.value_or(16), false, 1))
            value.raw_bytes = add(value.raw_bytes, item.bytes);
        value.gpu_budget_bytes = value.raw_bytes;
        return value;
    }
};

struct Evaluation {
    std::optional<Tier> tier;
    Bytes fixed = 0, ram_resident = 0, ram_cap = 0;
    Bytes ssd_capacity = 0, ssd_required = 0, expert_ram = 0, expert_ssd = 0;
    Bytes resident = 0, required_ram = 0;
    std::vector<Breakdown> breakdown;
    std::string reason;
};

struct Planner {
    explicit Planner(const Request& input)
        : request(input), model(input.model), settings(input.settings), cuda(input.hardware.backend == "cuda") {}

    const Request& request;
    const Model& model;
    Settings settings;
    bool cuda;
    std::optional<CacheProfile> profile;
    std::string mode;
    double precision = 16;
    int slots = 1;
    WeightCount weight;
    std::optional<Auxiliary> draft, paired;
    std::vector<DeviceView> devices;
    std::optional<Bytes> available;

    Evaluation evaluate(int context, const std::optional<Tier>& lower_bound = {}) const {
        Evaluation result;
        if (!profile || !weight.known) {
            result.reason = "metadata_unavailable";
            return result;
        }
        Tier value;
        if (lower_bound)
            value = *lower_bound;
        else if (mode != "legacy")
            value = qsa(model, context, settings, mode);
        else if (cuda)
            value = checkpoint(*profile, context, settings);
        else {
            for (const auto& item : legacy_components(*profile, context, precision, false, 1))
                value.raw_bytes = add(value.raw_bytes, item.bytes);
            value.gpu_budget_bytes = value.raw_bytes;
        }
        if (slots > 1) {
            value.indexer_bytes = multiply(value.indexer_bytes, slots);
            value.raw_bytes = multiply(value.raw_bytes, slots);
            value.gpu_budget_bytes = multiply(value.gpu_budget_bytes, slots);
            value.ram_required_bytes = multiply(value.ram_required_bytes, slots);
            value.ram_working_set_bytes = multiply(value.ram_working_set_bytes, slots);
            value.ssd_capacity_bytes = multiply(value.ssd_capacity_bytes, slots);
        }
        result.tier = value;
        const bool managed = profile->packed_kv_group.has_value() ||
                             (mode == "legacy" && std::any_of(profile->components.begin(), profile->components.end(),
                                                              [](const CacheComponent& item) {
                                                                  return item.name == "raw_kv" && item.group == "QSA";
                                                              }));
        const Bytes floor =
            settings.workspace_bytes.value_or(cuda ? (managed ? request.hardware.managed_kv_bytes.value_or(1ull << 30)
                                                              : request.hardware.staging_bytes.value_or(1ull << 30))
                                                   : 0);
        Bytes workspace = floor;
        if (cuda && profile->transient_attention) {
            const auto& transient = *profile->transient_attention;
            const auto attention =
                add(transient.projection, multiply(std::min<Bytes>(transient.tile, context), transient.score));
            workspace = std::max(floor, multiply(context, add(std::max(attention, transient.ffn), transient.output)));
        }
        const Bytes state =
            mode == "legacy"
                ? (profile->packed_kv_group
                       ? multiply(slots, std::accumulate(profile->fixed_components.begin(),
                                                         profile->fixed_components.end(), Bytes{0},
                                                         [&](Bytes sum, const FixedComponent& item) {
                                                             return add(sum, fixed_kv_bytes(item, precision, context));
                                                         }))
                       : 0)
                : multiply(slots, profile->fixed_bytes);
        const auto memory = cuda ? profile->weight_memory : std::nullopt;
        if (memory && (memory->stream_vram_bytes > max_safe_integer || memory->stream_ram_bytes > max_safe_integer ||
                       memory->resident_vram_bytes > max_safe_integer))
            throw Error("weight_memory_unsupported", "Invalid streamed weight memory estimate");
        const Bytes routed = request.hardware.unified ? 0 : weight.experts;
        const Bytes gpu_experts = std::min(routed, settings.moe_gpu_cache_bytes);
        const Bytes cold = routed - gpu_experts;
        const bool stream_experts = cuda && settings.stream_experts && checkpoint_source(model);
        const Bytes loaded_weights = memory && settings.stream_layers ? memory->stream_vram_bytes
                                     : memory                         ? memory->resident_vram_bytes
                                                                      : weight.total - cold;
        const Bytes layer_staging =
            memory && settings.stream_layers ? std::min(memory->stream_ram_bytes, memory->stream_vram_bytes) : 0;
        Bytes auxiliary_weights = 0, auxiliary_kv = 0, auxiliary_ram = 0;
        auto include = [&](const Auxiliary& other, int tokens) {
            const auto cache = other.cache(tokens, cuda);
            auxiliary_weights = add(auxiliary_weights, other.weights);
            auxiliary_kv = add(auxiliary_kv, cache.gpu_budget_bytes);
            auxiliary_ram = add(auxiliary_ram, add(other.staging, cache.ram_required_bytes));
        };
        if (draft)
            include(*draft, context);
        if (paired)
            include(*paired, paired->context);
        const Bytes reserved =
            add(add(layer_staging, stream_experts ? 0 : cold), add(settings.prefix_cache_ram_bytes, auxiliary_ram));
        auto host = subtract(host_available(request.hardware), request.hardware.reserved_ram_bytes);
        if (host)
            host = reserve(*host, settings.reserve_percent);
        const Bytes host_free = host.value_or(0);
        const auto working_weights = add(loaded_weights, auxiliary_weights);
        const auto kv = add(auxiliary_kv, mode == "legacy" ? value.gpu_budget_bytes : 0);
        const auto encoded = mode == "legacy" ? 0 : value.gpu_budget_bytes;
        const Bytes gpu = add(add(working_weights, workspace), add(add(kv, encoded), state));
        result.breakdown = distribute(devices, settings, working_weights, kv, encoded, workspace, state);
        const Bytes host_room = request.hardware.unified ? (host_free > gpu ? host_free - gpu : 0) : host_free;
        const Bytes room = host_room > reserved ? host_room - reserved : 0;
        const Bytes cap = std::min(settings.kv_ram_budget_bytes.value_or(room), room);
        const Bytes ram = settings.kv_placement == "auto_ssd" && mode == "legacy"
                              ? std::min(value.ram_required_bytes, cap)
                              : value.ram_required_bytes;
        const Bytes ssd = settings.kv_placement != "auto_ssd"                              ? 0
                          : mode != "legacy"                                               ? value.ssd_capacity_bytes
                          : settings.kv_ram_preallocated && !*settings.kv_ram_preallocated ? value.ram_required_bytes
                          : value.ram_required_bytes > ram ? value.ram_required_bytes - ram
                                                           : 0;
        result.ssd_capacity = ssd;
        result.ssd_required =
            add(ssd, settings.kv_placement == "auto_ssd"
                         ? mode == "legacy" ? std::min<Bytes>(64ull << 20, value.raw_bytes) : 64ull << 20
                         : 0);
        result.fixed = state;
        result.ram_resident = ram;
        result.ram_cap = cap;
        result.expert_ram =
            stream_experts
                ? std::min(cold, std::min(settings.expert_host_limit.value_or(cold), room > ram ? room - ram : 0))
                : cold;
        result.expert_ssd = cold - result.expert_ram;
        const auto host_residency = add(add(ram, reserved), stream_experts ? result.expert_ram : 0);
        result.resident = request.hardware.unified ? add(gpu, host_residency) : gpu;
        result.required_ram = request.hardware.unified ? result.resident : host_residency;
        if (!available)
            result.reason = "device_memory_unavailable";
        else if (result.resident > *available ||
                 (!request.hardware.unified &&
                  std::any_of(result.breakdown.begin(), result.breakdown.end(),
                              [](const Breakdown& d) { return d.total_required_bytes > d.available_bytes; })))
            result.reason = "memory_limit";
        else if (!request.hardware.unified && !host && (ram + reserved > 0 || cold > 0))
            result.reason = "host_memory_unavailable";
        else if (!stream_experts &&
                 !weights::moe_preload_fits_host(cold, std::min(host_free, settings.expert_host_limit.value_or(cold))))
            result.reason = "memory_limit";
        else if (ram > cap || reserved > host_free)
            result.reason = "kv_memory_insufficient";
        else if (settings.kv_placement == "auto_ssd" && !request.hardware.ssd_available_bytes)
            result.reason = "kv_ssd_unavailable";
        else if (settings.kv_placement == "auto_ssd" &&
                 result.ssd_required >
                     subtract(request.hardware.ssd_available_bytes, request.hardware.reserved_ssd_bytes).value_or(0))
            result.reason = "kv_ssd_insufficient";
        return result;
    }
};

void add_adjustment(Result& result, std::string path, std::string requested, std::string effective,
                    std::string reason) {
    if (requested != effective)
        result.adjustments.push_back({std::move(path), std::move(requested), std::move(effective), std::move(reason)});
}

} // namespace

Result plan(Request input) {
    if (input.model.architecture.empty())
        input.model.architecture = kind_for(config_for(input.model));
    if (!input.hardware.devices.empty() && std::all_of(input.hardware.devices.begin(), input.hardware.devices.end(),
                                                       [](const Device& d) { return d.unified; }))
        input.hardware.unified = true;
    if (input.hardware.unified) {
        for (const auto& device : input.hardware.devices)
            input.hardware.reserved_ram_bytes = add(input.hardware.reserved_ram_bytes, device.reserved_bytes);
    }
    Planner planner{input};
    const bool cuda = planner.cuda;
    planner.profile = planner.model.profile ? planner.model.profile : cache_profile(planner.model, cuda);
    planner.weight = weights(planner.model);
    planner.devices = devices(input.hardware, planner.settings);
    planner.available = capacity(input.hardware, planner.settings, planner.devices);
    if (planner.settings.kv_allocation == "safe") {
        const auto config = config_for(planner.model);
        const auto& text = text_for(config);
        const bool sparse =
            planner.model.sparse_attention || text.find("indexer_head_dim") || text.find("index_head_dim");
        planner.settings.kv_placement = sparse ? "ram" : "vram";
        planner.settings.kv_ram_preallocated = true;
    }
    planner.mode = cache_mode(planner.model, planner.settings, cuda);
    const bool packed = planner.profile && packed_raw_kv(*planner.profile);
    const bool packed_group = planner.profile && planner.profile->packed_kv_group.has_value();
    if (planner.mode == "legacy" && !planner.settings.kv_quantization_bits && cuda &&
        supported_bits(planner.model, 8, cuda) &&
        (!planner.settings.qsa_mode || *planner.settings.qsa_mode == "legacy") &&
        ((planner.settings.automatic_context && packed_group) ||
         ((planner.settings.automatic_context || planner.settings.raw_int8) && packed)))
        planner.settings.kv_quantization_bits = 8;
    planner.slots =
        planner.settings.kv_allocation == "safe" ? std::max(1, planner.settings.max_concurrent_requests) : 1;
    planner.precision = planner.mode == "affine8" || planner.mode == "auto" ? 8
                        : planner.mode == "tq4"                             ? 4
                        : planner.settings.kv_quantization_bits && *planner.settings.kv_quantization_bits > 0
                            ? *planner.settings.kv_quantization_bits
                            : 16;
    if (planner.settings.kv_ram_preallocated && !*planner.settings.kv_ram_preallocated &&
        planner.settings.kv_placement != "auto_ssd")
        throw Error("kv_ssd_required", "Disabling RAM preallocation requires SSD KV");

    Result result;
    result.settings = planner.settings;
    result.profile = planner.profile;
    result.cache_mode = planner.mode;
    result.precision = planner.precision;
    result.relative = validate_kv(planner.model, planner.settings, cuda);
    result.yarn = yarn_limits(planner.model);
    if (planner.weight.known)
        result.weights_bytes = planner.weight.total;
    int maximum = planner.profile ? planner.profile->max_context : planner.settings.max_context_size.value_or(0);
    try {
        maximum = context_limit(maximum, planner.settings, result.yarn);
        if (input.draft) {
            Settings options;
            options.kv_placement = planner.settings.kv_placement;
            planner.draft.emplace(*input.draft, options, cuda);
        }
        if (input.paired)
            planner.paired.emplace(*input.paired, input.paired_settings, cuda);

    } catch (const Error& error) {
        if (error.code == "invalid_configuration")
            throw;
        result.blocking_reasons.push_back(error.code);
        return result;
    }
    if (planner.draft)
        maximum = std::min(maximum, planner.draft->profile.max_context);
    const int native_default = planner.model.default_context_size;
    int context =
        planner.settings.context_size.value_or(native_default > 0 && !planner.settings.automatic_context
                                                   ? std::min(native_default, maximum > 0 ? maximum : native_default)
                                                   : maximum);
    int fitted = maximum;
    const auto attempt = [&](int value) {
        try {
            return planner.evaluate(value);
        } catch (const Error& error) {
            if (error.code != "kv_budget_below_indexer" && error.code != "kv_vram_insufficient" &&
                error.code != "kv_dynamic_unavailable")
                throw;
            Evaluation output;
            output.reason = error.code;
            return output;
        }
    };
    if (maximum > 0 && planner.profile && planner.weight.known && planner.available) {
        Evaluation top = attempt(maximum);
        if (top.reason.empty())
            fitted = maximum;
        else {
            const bool curved =
                cuda && planner.mode == "legacy" && !input.settings.kv_gpu_budget_bytes &&
                planner.settings.kv_allocation != "dynamic" &&
                (planner.settings.kv_placement == "auto" || planner.settings.kv_placement == "auto_ssd");
            if (!curved) {
                int low = 0, high = maximum;
                while (low < high) {
                    const int mid = high - (high - low) / 2;
                    if (!attempt(mid).reason.empty())
                        high = mid - 1;
                    else
                        low = mid;
                }
                fitted = low;
            } else {
                // Raw rows grow while the GPU fraction falls. Bound each tier independently before pruning.
                const auto search = [&](auto&& self, int lo, int hi) -> int {
                    if (attempt(hi).reason.empty())
                        return hi;
                    if (lo == hi)
                        return 0;
                    const auto low = checkpoint(*planner.profile, lo, planner.settings);
                    auto lower = tier(hi, low.indexer_bytes, low.raw_bytes);
                    lower.ram_required_bytes = low.raw_bytes - (low.gpu_budget_bytes - low.indexer_bytes);
                    if (!planner.evaluate(lo, lower).reason.empty())
                        return 0;
                    const int mid = lo + (hi - lo) / 2;
                    const int upper = self(self, mid + 1, hi);
                    return upper ? upper : self(self, lo, mid);
                };
                fitted = search(search, 1, maximum);
            }
        }
        if (planner.settings.automatic_context && !planner.settings.context_size)
            context = fitted;
    }
    auto evaluation = context > 0 ? attempt(context) : Evaluation{};
    result.context_size = context;
    result.max_context = fitted;
    if (planner.paired) {
        result.paired_context_size = planner.paired->context;
        if (!input.paired_settings.context_size)
            add_adjustment(result, "paired_decision.context.max_tokens", "", std::to_string(planner.paired->context),
                           input.paired_settings.automatic_context ? "Paired model context limit"
                                                                   : "Paired model default context");
    }
    result.available_bytes = planner.available;
    result.ssd_available_bytes = subtract(input.hardware.ssd_available_bytes, input.hardware.reserved_ssd_bytes);
    if (evaluation.tier) {
        result.tier = evaluation.tier;
        result.expert_ram_bytes = evaluation.expert_ram;
        result.expert_ssd_bytes = evaluation.expert_ssd;
        result.kv_bytes =
            planner.mode == "legacy"
                ? add(evaluation.fixed, add(evaluation.tier->indexer_bytes, evaluation.tier->raw_bytes))
                : add(evaluation.fixed, add(evaluation.tier->gpu_budget_bytes,
                                            add(evaluation.tier->ram_required_bytes, evaluation.ssd_capacity)));
        if (planner.mode == "legacy")
            result.tier->ram_working_set_bytes = evaluation.ram_resident;
        result.tier->ssd_capacity_bytes = evaluation.ssd_capacity;
        result.ssd_required_bytes = evaluation.ssd_required;
        result.resident_bytes = evaluation.resident;
        result.required_ram_bytes = evaluation.required_ram;
        result.bytes_per_kv_token =
            context > 0 ? static_cast<double>(evaluation.tier->raw_bytes + evaluation.tier->indexer_bytes) /
                              static_cast<double>(context)
                        : 0;
        if (cuda) {
            if (planner.settings.kv_allocation != "safe" &&
                (planner.mode == "legacy" || input.settings.kv_gpu_budget_bytes))
                result.settings.kv_gpu_budget_bytes = evaluation.tier->gpu_budget_bytes;
            if (planner.mode == "legacy" || planner.settings.kv_allocation == "safe" ||
                input.settings.kv_ram_budget_bytes)
                result.settings.kv_ram_budget_bytes =
                    std::min(input.settings.kv_ram_budget_bytes.value_or(evaluation.ram_resident), evaluation.ram_cap);
            if (input.settings.qsa_mode)
                result.settings.qsa_mode = planner.mode;
        }
        result.ram_budget_bytes = result.settings.kv_ram_budget_bytes.value_or(evaluation.ram_resident);
        if (planner.mode != "legacy")
            result.settings.kv_ram_budget_bytes =
                subtract(result.settings.kv_ram_budget_bytes, evaluation.tier->ram_working_set_bytes);
        if (planner.mode == "legacy") {
            for (const auto& item :
                 legacy_components(*planner.profile, context, planner.precision, cuda, planner.slots))
                result.components.emplace_back(item.name, item.bytes);
        } else {
            result.components = {{"Fixed state", evaluation.fixed},
                                 {"QSA GPU", evaluation.tier->gpu_budget_bytes},
                                 {"QSA RAM", evaluation.tier->ram_required_bytes},
                                 {"QSA SSD", evaluation.ssd_capacity}};
        }
        result.devices = std::move(evaluation.breakdown);
    }
    std::string reason = evaluation.reason;
    if (planner.profile && context > maximum)
        reason = "model_context_limit";
    else if (context < 1) {
        if (!planner.profile || !planner.weight.known)
            reason = "metadata_unavailable";
        else {
            reason = attempt(1).reason;
            if (reason.empty())
                reason = "memory_limit";
        }
    } else if (!planner.profile || !planner.weight.known) {
        reason = "metadata_unavailable";
    }
    if (!reason.empty())
        result.blocking_reasons.push_back(reason);
    if (planner.settings.kv_allocation == "safe")
        add_adjustment(result, "kv.placement", input.settings.kv_placement, planner.settings.kv_placement,
                       "safe allocation selects a compatible placement");
    if (input.settings.kv_ram_preallocated != planner.settings.kv_ram_preallocated)
        add_adjustment(result, "kv.preallocate", input.settings.kv_ram_preallocated ? "false" : "", "true",
                       "safe allocation requires preallocation");
    if (result.context_size && !input.settings.context_size)
        add_adjustment(result, "context.max_tokens", "", std::to_string(*result.context_size),
                       planner.settings.automatic_context ? "Largest feasible context" : "Model default context");
    if (!input.settings.kv_quantization_bits && result.settings.kv_quantization_bits)
        add_adjustment(result, "kv.precision", "", std::to_string(static_cast<int>(result.precision)),
                       "Native KV store supports packed rows");
    if (!input.settings.qsa_mode || *input.settings.qsa_mode != result.cache_mode)
        add_adjustment(result, "kv.qsa_mode", input.settings.qsa_mode.value_or(""), result.cache_mode,
                       "Cache encoding for this model and placement");
    if (result.settings.kv_gpu_budget_bytes &&
        input.settings.kv_gpu_budget_bytes != result.settings.kv_gpu_budget_bytes)
        add_adjustment(result, "kv.gpu_budget_bytes",
                       input.settings.kv_gpu_budget_bytes ? std::to_string(*input.settings.kv_gpu_budget_bytes) : "",
                       std::to_string(*result.settings.kv_gpu_budget_bytes), "GPU allocation for the selected context");
    if (result.settings.kv_ram_budget_bytes &&
        input.settings.kv_ram_budget_bytes != result.settings.kv_ram_budget_bytes)
        add_adjustment(result, "kv.ram_budget_bytes",
                       input.settings.kv_ram_budget_bytes ? std::to_string(*input.settings.kv_ram_budget_bytes) : "",
                       std::to_string(*result.settings.kv_ram_budget_bytes),
                       "RAM available after resident allocations and QSA working memory");
    return result;
}

} // namespace tyloi::planning
