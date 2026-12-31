#include "engine/plan.h"

#include "engine/state/kv/layout.h"
#include "engine/state/kv/precision.h"
#include "engine/tensor/encoding/qsa/image.h"
#include "engine/weights/source/meta.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace tyloi::planning {
namespace {

constexpr Bytes max_safe = (Bytes(1) << 53) - 1;

[[noreturn]] void invalid(std::string code, std::string message) { throw Error(std::move(code), message); }

Bytes safe_integer(Bytes value, std::string_view code,
                   std::string_view message = "Invalid KV capacity or layout value") {
    if (value > max_safe)
        invalid(std::string(code), std::string(message));
    return value;
}

Bytes add(Bytes a, Bytes b, std::string_view code = "kv_memory_unsupported",
          std::string_view message = "KV capacity arithmetic overflow") {
    if (a > max_safe || b > max_safe || b > max_safe - a)
        invalid(std::string(code), std::string(message));
    return a + b;
}

Bytes multiply(Bytes a, Bytes b, std::string_view code = "kv_memory_unsupported",
               std::string_view message = "KV capacity arithmetic overflow") {
    if (a > max_safe || b > max_safe || (b && a > max_safe / b))
        invalid(std::string(code), std::string(message));
    return a * b;
}

Bytes ceil_div(Bytes value, Bytes divisor, std::string_view code = "kv_memory_unsupported",
               std::string_view message = "Invalid KV capacity or layout value") {
    if (!divisor)
        invalid(std::string(code), std::string(message));
    const auto result = value / divisor + (value % divisor != 0);
    return safe_integer(result, code, message);
}

Bytes scaled_ceil(Bytes value, double fraction, std::string_view code = "kv_memory_unsupported") {
    if (!std::isfinite(fraction) || fraction < 0 || value > max_safe)
        invalid(std::string(code), "Invalid KV capacity or layout value");
    const auto scaled = std::ceil(static_cast<double>(value) * fraction);
    if (!std::isfinite(scaled) || scaled < 0 || scaled > static_cast<double>(max_safe))
        invalid(std::string(code), "Invalid KV capacity or layout value");
    return static_cast<Bytes>(scaled);
}

const tyloi::weights::Metadata& object_or_empty(const tyloi::weights::Metadata& value) {
    static const tyloi::weights::Metadata empty = tyloi::weights::Metadata::object();
    return value.is_object() ? value : empty;
}

tyloi::weights::Metadata config_object(const Model& model) {
    const auto parsed = tyloi::weights::Metadata::try_parse(model.config_json);
    if (!parsed.is_object())
        return tyloi::weights::Metadata::object();
    return parsed;
}

const tyloi::weights::Metadata& text_config(const tyloi::weights::Metadata& config) {
    if (const auto* text = config.find("text_config"); text && !text->is_null())
        return object_or_empty(*text);
    return config;
}

std::optional<Bytes> metadata_integer(const tyloi::weights::Metadata& object, std::string_view name,
                                      Bytes minimum = 0) {
    const auto* field = object.find(name);
    if (!field || !field->is_number())
        return {};
    try {
        if (field->is_number_integer()) {
            const auto value = field->get<std::uint64_t>();
            if (value > max_safe || value < minimum)
                return {};
            return value;
        }
        const auto value = field->get<double>();
        if (!std::isfinite(value) || std::floor(value) != value || value < static_cast<double>(minimum) ||
            value > static_cast<double>(max_safe))
            return {};
        return static_cast<Bytes>(value);
    } catch (const std::exception&) {
        return {};
    }
}

Bytes required_metadata_integer(const tyloi::weights::Metadata& object, std::string_view name, std::string_view code,
                                Bytes minimum = 0) {
    if (const auto value = metadata_integer(object, name, minimum))
        return *value;
    invalid(std::string(code), "Invalid KV capacity or layout value");
}

Bytes metadata_integer_or(const tyloi::weights::Metadata& object, std::string_view name, Bytes fallback,
                          std::string_view code, Bytes minimum = 0) {
    if (const auto* field = object.find(name); field && !field->is_null()) {
        if (const auto value = metadata_integer(object, name, minimum))
            return *value;
        invalid(std::string(code), "Invalid KV capacity or layout value");
    }
    if (fallback < minimum)
        invalid(std::string(code), "Invalid KV capacity or layout value");
    return fallback;
}

std::string metadata_string(const tyloi::weights::Metadata& object, std::string_view name) {
    const auto* field = object.find(name);
    return field && field->is_string() ? field->get<std::string>() : std::string{};
}

Bytes layout_value(const Model& model, std::string_view name, Bytes minimum = 0) {
    const auto found = model.qsa_cache_layout.find(std::string(name));
    if (found == model.qsa_cache_layout.end() || found->second < minimum)
        invalid("qsa_cache_unsupported", "Invalid KV capacity or layout value");
    return safe_integer(found->second, "qsa_cache_unsupported");
}

bool starts_with(std::string_view value, std::string_view prefix) {
    return value.size() >= prefix.size() && value.compare(0, prefix.size(), prefix) == 0;
}

bool uses_qsa(std::string_view kind) {
    return kind == "qwen4" || kind == "qwen4_text" || kind == "qwen4_moe" || kind == "qwen4_moe_text" ||
           starts_with(kind, "qwen4_exp");
}

bool uses_latent(std::string_view kind) { return kind == "hy_v4_flash"; }
bool uses_relative(std::string_view kind) { return kind == "inkling2_loop"; }

Tier checked_tier(Tier result) {
    safe_integer(result.indexer_bytes, "kv_memory_unsupported");
    safe_integer(result.raw_bytes, "kv_memory_unsupported");
    safe_integer(result.gpu_budget_bytes, "kv_memory_unsupported");
    safe_integer(result.ram_required_bytes, "kv_memory_unsupported");
    safe_integer(result.ram_working_set_bytes, "kv_memory_unsupported");
    safe_integer(result.ssd_capacity_bytes, "kv_memory_unsupported");
    return result;
}

} // namespace

Bytes fixed_kv_bytes(const FixedComponent& item, double bits, std::optional<int> context) {
    const auto bytes = bits == 8 && item.int8_bytes ? *item.int8_bytes : item.bytes;
    safe_integer(bytes, "kv_memory_unsupported");
    if (!context || !item.max_rows || (*context >= 0 && static_cast<Bytes>(*context) >= *item.max_rows))
        return bytes;
    if (*context < 0)
        invalid("kv_memory_unsupported", "Invalid KV capacity or layout value");
    const auto numerator = multiply(bytes, static_cast<Bytes>(*context));
    if (numerator % *item.max_rows)
        invalid("kv_memory_unsupported", "Invalid KV capacity or layout value");
    return numerator / *item.max_rows;
}

Bytes raw_kv_row_bytes(const CacheComponent& item, double bits) {
    safe_integer(item.bytes_per_row, "kv_memory_unsupported");
    if (!bits || bits == 16)
        return item.bytes_per_row;

    const auto words = [](Bytes dimension, Bytes component_bits) {
        if (dimension > static_cast<Bytes>(std::numeric_limits<int>::max()) ||
            component_bits > static_cast<Bytes>(std::numeric_limits<int>::max()))
            invalid("kv_memory_unsupported", "Packed KV geometry is unavailable");
        try {
            return static_cast<Bytes>(
                state::kv_packed_width(static_cast<int>(dimension), static_cast<int>(component_bits)));
        } catch (const std::exception&) {
            invalid("kv_memory_unsupported", "Packed KV geometry is unavailable");
        }
    };

    if (item.name == "latent_kv" && item.head_dimension && item.layers && item.layers != 0) {
        const double rotary = static_cast<double>(item.bytes_per_row) / (2 * static_cast<double>(item.layers)) -
                              static_cast<double>(*item.head_dimension);
        if (rotary > 0 && std::floor(rotary) == rotary) {
            const auto key = words(*item.head_dimension, static_cast<Bytes>(std::ceil(bits)));
            const auto value = words(static_cast<Bytes>(rotary), static_cast<Bytes>(std::floor(bits)));
            return multiply(multiply(item.layers, add(key, value)), 4);
        }
    }
    if (item.name != "raw_kv")
        return item.bytes_per_row;
    if (bits == 8 && item.int8_bytes_per_row)
        return safe_integer(*item.int8_bytes_per_row, "kv_memory_unsupported");
    if (!item.head_dimension || !item.kv_heads || !item.layers)
        invalid("kv_memory_unsupported", "Packed KV geometry is unavailable");
    const auto key = words(*item.head_dimension, static_cast<Bytes>(std::floor(bits)));
    const auto value = words(*item.head_dimension, static_cast<Bytes>(std::ceil(bits)));
    return multiply(multiply(item.layers, *item.kv_heads), multiply(add(key, value), 4));
}

Tier tier(int context, Bytes indexer, Bytes raw, std::optional<Bytes> gpu) {
    if (context < 0)
        invalid("kv_memory_unsupported", "Invalid KV capacity or layout value");
    safe_integer(indexer, "kv_memory_unsupported");
    safe_integer(raw, "kv_memory_unsupported");
    if (gpu)
        safe_integer(*gpu, "kv_memory_unsupported");
    const auto fraction = state::kv_resident_fraction(context);
    const auto budget = gpu ? *gpu : add(indexer, scaled_ceil(raw, fraction));
    if (budget < indexer)
        invalid("kv_budget_below_indexer", "VRAM KV budget must be at least " + std::to_string(indexer) + " bytes");
    const auto total = add(indexer, raw);
    return checked_tier({indexer, raw, budget, total > budget ? total - budget : 0, fraction, "legacy", 0, 0});
}

Tier checkpoint(const CacheProfile& profile, int context, const Settings& settings) {
    if (context < 0)
        invalid("kv_memory_unsupported", "Invalid KV capacity or layout value");
    safe_integer(profile.fixed_bytes, "kv_memory_unsupported");
    Bytes indexer = 0;
    for (const auto& item : profile.fixed_components)
        if (starts_with(item.name, "indexer"))
            indexer = add(indexer, item.bytes);

    const double bits = settings.kv_quantization_bits.value_or(0);
    const bool dynamic = settings.kv_allocation == "dynamic";
    const auto placement = settings.kv_placement;
    if (dynamic && (placement == "ram" || placement == "auto_ssd"))
        invalid("kv_dynamic_unavailable", "Dynamic VRAM requires GPU-resident KV");
    const auto group = profile.packed_kv_group;
    const bool packed = group && *group != 0;
    if (packed && dynamic && bits)
        invalid("kv_dynamic_unavailable", "Dynamic KV requires a resident cache");

    if (!packed && profile.fixed_bytes < indexer)
        invalid("kv_memory_unsupported", "Invalid KV capacity or layout value");
    Bytes raw = packed ? 0 : profile.fixed_bytes - indexer;
    if (!packed) {
        for (const auto& item : profile.fixed_components) {
            const auto priced = fixed_kv_bytes(item, bits);
            if (priced >= item.bytes)
                raw = add(raw, priced - item.bytes);
            else if (raw < item.bytes - priced)
                invalid("kv_memory_unsupported", "Invalid KV capacity or layout value");
            else
                raw -= item.bytes - priced;
        }
    }
    for (const auto& item : profile.components) {
        const auto rows = ceil_div(static_cast<Bytes>(context), item.tokens_per_row);
        const auto size = multiply(rows, raw_kv_row_bytes(item, bits));
        if (item.subgroup == "indexer" || starts_with(item.name, "indexer"))
            indexer = add(indexer, size);
        else
            raw = add(raw, size);
    }

    std::optional<Bytes> budget = settings.kv_gpu_budget_bytes;
    if (placement == "vram" || dynamic) {
        const auto required = add(indexer, raw);
        if (!budget)
            budget = required;
        if (*budget < required)
            invalid(dynamic ? "kv_dynamic_unavailable" : "kv_vram_insufficient",
                    "GPU-resident KV budget cannot hold the target context");
    } else if (placement == "ram" && !budget) {
        budget = indexer;
    }
    auto result = tier(context, indexer, raw, budget);
    if (packed && result.ram_required_bytes && placement != "ram") {
        const auto found = std::find_if(profile.components.begin(), profile.components.end(),
                                        [](const auto& item) { return item.name == "latent_kv"; });
        if (found != profile.components.end() && found->layers) {
            const auto block = multiply(*group, raw_kv_row_bytes(*found, bits)) / found->layers;
            if (!block)
                invalid("kv_memory_unsupported", "Invalid KV capacity or layout value");
            const auto resident = (raw - result.ram_required_bytes) / block * block;
            result.ram_required_bytes = raw - resident;
        }
    }
    const auto row = !packed && context ? raw / static_cast<Bytes>(context) : 0;
    if (placement == "ram")
        result.ram_required_bytes = raw;
    else if (row)
        result.ram_required_bytes = multiply(ceil_div(result.ram_required_bytes, row), row);
    return checked_tier(result);
}

Tier qsa(const Model& model, int context, const Settings& settings, const std::string& mode) {
    const auto config = config_object(model);
    const auto& text = text_config(config);
    if (layout_value(model, "tokens_per_block") != 4)
        invalid("qsa_cache_unsupported", "QSA cache layout must use four-token blocks");
    const auto quantum_tokens = layout_value(model, "quantize_tokens", 4);
    if (quantum_tokens % 4)
        invalid("qsa_cache_unsupported", "QSA quantization batch must contain whole four-token blocks");

    const auto layer_field = text.find("layer_types");
    Bytes count = 0;
    if (layer_field) {
        if (!layer_field->is_array())
            invalid("qsa_cache_unsupported", "Invalid QSA layer types");
        for (const auto& layer : layer_field->elements()) {
            if (!layer.is_string())
                invalid("qsa_cache_unsupported", "Invalid QSA layer types");
            const auto kind = layer.get<std::string>();
            if (kind == "full_attention" || kind == "indexed_attention")
                count = add(count, 1, "qsa_cache_unsupported");
        }
    } else {
        const auto layers = required_metadata_integer(text, "num_hidden_layers", "qsa_cache_unsupported", 1);
        const auto interval = metadata_integer_or(text, "full_attention_interval", 4, "qsa_cache_unsupported", 1);
        count = layers / interval;
    }
    bool predictor = false;
    for (const auto& tensor : model.tensors)
        predictor = predictor || starts_with(tensor.name, "predictor.block.") || starts_with(tensor.name, "mtp.");
    if (predictor)
        count = add(count, metadata_integer_or(text, "mtp_num_hidden_layers", 1, "qsa_cache_unsupported", 1),
                    "qsa_cache_unsupported");

    const auto heads = required_metadata_integer(text, "num_key_value_heads", "qsa_cache_unsupported", 1);
    const auto width = required_metadata_integer(text, "head_dim", "qsa_cache_unsupported", 1);
    const auto index = required_metadata_integer(text, "indexer_head_dim", "qsa_cache_unsupported", 1);
    if (context < 1)
        invalid("qsa_cache_unsupported", "Invalid KV capacity or layout value");
    if (!count || width > 1024 || !text.find("indexer_compress_ratio") ||
        !text.at("indexer_compress_ratio").is_number() || text.at("indexer_compress_ratio").get<double>() != 4)
        invalid("qsa_cache_unsupported", "Invalid adaptive QSA geometry");

    const Bytes padded = width <= 256 ? 256 : width <= 512 ? 512 : 1024;
    const auto rows = multiply(multiply(heads, 4), padded / 256);
    Bytes blocks = 0;
    Bytes raw = 0;
    try {
        const state::QsaLayout geometry{context,
                                        static_cast<std::int64_t>(heads),
                                        static_cast<std::int64_t>(width),
                                        static_cast<std::int64_t>(width),
                                        static_cast<std::int64_t>(index),
                                        4,
                                        tensor::kFloat16};
        blocks = safe_integer(static_cast<Bytes>(geometry.pooled_rows()), "qsa_cache_unsupported");
        raw = multiply(count, safe_integer(static_cast<Bytes>(geometry.raw_bytes()), "qsa_cache_unsupported"),
                       "qsa_cache_unsupported");
    } catch (const std::exception&) {
        invalid("qsa_cache_unsupported", "QSA tensor geometry overflow");
    }
    const auto align = [](Bytes value, Bytes boundary) {
        return multiply(ceil_div(value, boundary, "qsa_cache_unsupported"), boundary, "qsa_cache_unsupported");
    };
    const auto fp16 = multiply(multiply(2, rows), 512, "qsa_cache_unsupported");
    const auto affine = multiply(
        2, add(align(multiply(3, rows, "qsa_cache_unsupported"), 4), multiply(rows, 256, "qsa_cache_unsupported")),
        "qsa_cache_unsupported");
    const auto tq4 =
        multiply(2, static_cast<Bytes>(tyloi::encoding::qsa::ram_tq4_image_bytes(rows)), "qsa_cache_unsupported");
    const auto quantum = quantum_tokens / 4;
    Bytes payload = 0, disk_image = 0;
    if (mode == "auto") {
        const auto protected_blocks = ceil_div(blocks, 10, "qsa_cache_unsupported");
        const auto mixed = add(multiply(blocks, tq4, "qsa_cache_unsupported"),
                               multiply(add(protected_blocks, quantum - 1, "qsa_cache_unsupported"), affine - tq4,
                                        "qsa_cache_unsupported"),
                               "qsa_cache_unsupported");
        payload = std::min(multiply(blocks, affine, "qsa_cache_unsupported"), mixed);
        disk_image = affine;
    } else {
        const auto canonical = mode == "fp16" ? fp16 : mode == "affine8" ? affine : mode == "tq4" ? tq4 : 0;
        if (!canonical)
            invalid("qsa_cache_unsupported", "Invalid QSA cache mode");
        payload = multiply(blocks, canonical, "qsa_cache_unsupported");
        disk_image = canonical;
    }
    const auto archive =
        add(multiply(index, 8, "qsa_cache_unsupported"),
            multiply(state::qsa_index_record_width(index), 2, "qsa_cache_unsupported"), "qsa_cache_unsupported");
    const auto metadata = multiply(multiply(count, blocks, "qsa_cache_unsupported"),
                                   layout_value(model, "host_block_metadata_bytes"), "qsa_cache_unsupported");
    const auto indexer = multiply(multiply(count, blocks, "qsa_cache_unsupported"),
                                  add(multiply(state::qsa_index_record_width(index), 2, "qsa_cache_unsupported"),
                                      layout_value(model, "gpu_view_bytes"), "qsa_cache_unsupported"),
                                  "qsa_cache_unsupported");
    const auto selected =
        add(metadata_integer_or(text, "indexer_budget", 2048, "qsa_cache_unsupported", 1), 6, "qsa_cache_unsupported") /
        4;
    const auto staging =
        multiply(multiply(layout_value(model, "graph_query_capacity", 1), selected, "qsa_cache_unsupported"),
                 align(fp16, 16), "qsa_cache_unsupported");
    const auto codec_io = multiply(
        multiply(2, quantum, "qsa_cache_unsupported"),
        add(add(add(fp16, affine, "qsa_cache_unsupported"), tq4, "qsa_cache_unsupported"), 64, "qsa_cache_unsupported"),
        "qsa_cache_unsupported");
    const auto tails = multiply(
        count,
        add(multiply(multiply(multiply(multiply(4, heads, "qsa_cache_unsupported"),
                                       add(width, padded, "qsa_cache_unsupported"), "qsa_cache_unsupported"),
                              2, "qsa_cache_unsupported"),
                     4, "qsa_cache_unsupported"),
            multiply(multiply(4, index, "qsa_cache_unsupported"), 4, "qsa_cache_unsupported"), "qsa_cache_unsupported"),
        "qsa_cache_unsupported");
    Bytes working = add(add(add(metadata, staging, "qsa_cache_unsupported"), codec_io, "qsa_cache_unsupported"), tails,
                        "qsa_cache_unsupported");
    const bool ssd = settings.kv_placement == "auto_ssd";
    if (ssd)
        working = add(working, multiply(count, 5 * (Bytes(1) << 20), "qsa_cache_unsupported"), "qsa_cache_unsupported");
    const auto ram =
        ssd ? working
            : add(working,
                  multiply(count,
                           add(payload, multiply(blocks, archive, "qsa_cache_unsupported"), "qsa_cache_unsupported"),
                           "qsa_cache_unsupported"),
                  "qsa_cache_unsupported");
    Bytes shared = 0;
    if (const auto found = model.qsa_cache_layout.find("shared_vram_cache_bytes");
        found != model.qsa_cache_layout.end())
        shared = safe_integer(found->second, "qsa_cache_unsupported");
    const auto kind = metadata_string(text, "model_type").empty() ? metadata_string(config, "model_type")
                                                                  : metadata_string(text, "model_type");
    if ((kind == "qwen4" || kind == "qwen4_text") &&
        model.qsa_cache_layout.find("dense_shared_vram_cache_bytes") != model.qsa_cache_layout.end())
        shared = layout_value(model, "dense_shared_vram_cache_bytes");
    const auto private_cache =
        model.qsa_cache_layout.find("private_vram_cache_bytes_per_layer") == model.qsa_cache_layout.end()
            ? 0
            : layout_value(model, "private_vram_cache_bytes_per_layer");
    const auto required_gpu =
        add(add(add(add(indexer, staging, "qsa_cache_unsupported"), tails, "qsa_cache_unsupported"), shared,
                "qsa_cache_unsupported"),
            multiply(count, private_cache, "qsa_cache_unsupported"), "qsa_cache_unsupported");
    const auto gpu = settings.kv_gpu_budget_bytes.value_or(required_gpu);
    if (gpu < required_gpu)
        invalid("kv_budget_below_indexer",
                "QSA descriptors, indexer and staging need " + std::to_string(required_gpu) + " bytes");
    return checked_tier({indexer, raw, gpu, ram, 0, mode, working,
                         ssd ? multiply(multiply(count, blocks, "qsa_cache_unsupported"),
                                        add(disk_image, archive, "qsa_cache_unsupported"), "qsa_cache_unsupported")
                             : 0});
}

std::string cache_mode(const Model& model, const Settings& settings, bool cuda) {
    const auto config = config_object(model);
    const auto& text = text_config(config);
    std::optional<std::string> requested = settings.qsa_mode;
    if (!requested && settings.kv_quantization_bits && *settings.kv_quantization_bits == 0)
        requested = "legacy";
    if (requested && *requested == "legacy")
        return "legacy";
    if (!requested && (!cuda || model.qsa_cache_layout.find("tokens_per_block") == model.qsa_cache_layout.end() ||
                       model.qsa_cache_layout.at("tokens_per_block") != 4))
        return "legacy";
    const auto kind = metadata_string(text, "model_type").empty() ? metadata_string(config, "model_type")
                                                                  : metadata_string(text, "model_type");
    if (!uses_qsa(kind)) {
        if (requested && *requested != "auto")
            invalid("qsa_cache_unsupported", "This model does not use the encoded QSA cache");
        return "legacy";
    }
    const auto placement = settings.kv_placement.empty() ? "auto" : settings.kv_placement;
    const auto head = metadata_integer(text, "head_dim");
    const bool compatible = (placement == "ram" || placement == "auto" || placement == "auto_ssd") &&
                            settings.kv_allocation != "dynamic" &&
                            (!settings.kv_quantization_bits || *settings.kv_quantization_bits == 0) &&
                            text.find("indexer_compress_ratio") && text.at("indexer_compress_ratio").is_number() &&
                            text.at("indexer_compress_ratio").get<double>() == 4 && head && *head > 0 && *head <= 1024;
    if (!compatible) {
        if (requested && *requested != "auto")
            invalid("qsa_cache_unsupported",
                    "Explicit QSA precision requires four-token blocks and RAM or automatic placement");
        return "legacy";
    }
    return requested.value_or("affine8");
}

bool supported_bits(const Model& model, double bits, bool cuda) {
    const auto& kind = model.architecture;
    if (!state::kv_bits_valid(bits))
        return false;
    if (model.structured_decisions && (kind == "lfm3" || kind == "lfm3_d1"))
        return false;
    if (uses_relative(kind))
        return cuda && bits == 8;
    if (uses_latent(kind) && std::floor(bits) != bits)
        return false;
    for (const auto value : {2., 2.5, 3., 3.5, 4., 6., 8.})
        if (bits == value)
            return true;
    return false;
}

bool validate_kv(const Model& model, const Settings& settings, bool cuda) {
    const auto& kind = model.architecture;
    if (!settings.kv_allocation.empty()) {
        const bool allowed = settings.kv_allocation == "dynamic" || settings.kv_allocation == "preallocated" ||
                             (cuda && (settings.kv_allocation == "safe" || settings.kv_allocation == "streaming"));
        if (!allowed)
            invalid("kv_allocation_unsupported", "Safe and streaming KV require CUDA");
    }
    if (settings.qsa_mode &&
        (cuda ? (*settings.qsa_mode != "legacy" && *settings.qsa_mode != "auto" && *settings.qsa_mode != "fp16" &&
                 *settings.qsa_mode != "affine8" && *settings.qsa_mode != "tq4")
              : *settings.qsa_mode != "legacy"))
        invalid("qsa_cache_unsupported", "Encoded QSA cache requires a CUDA runtime");
    if (!settings.kv_placement.empty() && settings.kv_placement != "auto" && settings.kv_placement != "vram" &&
        settings.kv_placement != "ram" && (!cuda || settings.kv_placement != "auto_ssd"))
        invalid("kv_placement_unsupported", "SSD KV requires a CUDA runtime");
    const bool latent = uses_latent(kind);
    const bool has_bits = settings.kv_quantization_bits.has_value();
    const double bits = settings.kv_quantization_bits.value_or(0);
    if (settings.kv_allocation == "dynamic" &&
        (settings.kv_placement == "ram" || settings.kv_placement == "auto_ssd" || (cuda && latent && bits)))
        invalid("kv_dynamic_unavailable", "Dynamic KV requires a GPU-resident, non-streamed cache");
    if (bits && !supported_bits(model, bits, cuda))
        invalid("kv_quantization_unavailable", "The model does not support the requested KV precision");
    if (!uses_relative(kind) || !has_bits)
        return false;
    return cuda;
}

} // namespace tyloi::planning
