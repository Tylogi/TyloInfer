#include "engine/plan.h"
#include "engine/state/kv/layout.h"

#include "engine/weights/source/meta.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tyloi::planning {
namespace {

using Metadata = tyloi::weights::Metadata;

// Product APIs expose byte counts as JavaScript numbers.
constexpr Bytes kSafeInteger = (Bytes{1} << 53) - 1;
constexpr Bytes kMaxContext = 2'147'483'647;

std::optional<Bytes> integer(const Metadata* value, Bytes minimum = 1) {
    if (value == nullptr || !value->is_number())
        return {};
    try {
        if (value->is_number_unsigned()) {
            const auto number = value->get<std::uint64_t>();
            if (number < minimum || number > kSafeInteger)
                return {};
            return number;
        }
        if (value->is_number_integer()) {
            const auto number = value->get<std::int64_t>();
            if (number < 0 || static_cast<Bytes>(number) < minimum || static_cast<Bytes>(number) > kSafeInteger)
                return {};
            return static_cast<Bytes>(number);
        }
        const auto number = value->get<double>();
        if (!std::isfinite(number) || std::floor(number) != number || number < 0 || number < minimum ||
            number > static_cast<double>(kSafeInteger))
            return {};
        return static_cast<Bytes>(number);
    } catch (...) {
        return {};
    }
}

std::optional<Bytes> number(const Metadata& object, std::string_view key, std::optional<Bytes> fallback = {},
                            Bytes minimum = 1) {
    if (const auto* value = object.find(key))
        return integer(value, minimum);
    if (!fallback || *fallback < minimum || *fallback > kSafeInteger)
        return {};
    return fallback;
}

std::optional<Bytes> add(Bytes left, Bytes right) {
    if (left > kSafeInteger || right > kSafeInteger || right > kSafeInteger - left)
        return {};
    return left + right;
}

std::optional<Bytes> multiply(Bytes left, Bytes right) {
    if (left > kSafeInteger || right > kSafeInteger || (left != 0 && right > kSafeInteger / left))
        return {};
    return left * right;
}

std::optional<Bytes> multiply(std::initializer_list<Bytes> values) {
    Bytes result = 1;
    for (const auto value : values) {
        const auto next = multiply(result, value);
        if (!next)
            return {};
        result = *next;
    }
    return result;
}

std::optional<Bytes> subtract(Bytes left, Bytes right) {
    return right <= left ? std::optional<Bytes>{left - right} : std::nullopt;
}

const Metadata* object_field(const Metadata& object, std::string_view key) {
    const auto* value = object.find(key);
    return value != nullptr && value->is_object() ? value : nullptr;
}

const Metadata* text_config(const Metadata& root) {
    if (!root.is_object())
        return nullptr;
    if (const auto* value = root.find("text_config"))
        return value->is_object() ? value : nullptr;
    return &root;
}

std::optional<std::string> string_field(const Metadata& object, std::string_view key) {
    const auto* value = object.find(key);
    if (value == nullptr || !value->is_string())
        return {};
    return value->get<std::string>();
}

bool truthy(const Metadata* value) {
    if (value == nullptr || value->is_null())
        return false;
    if (value->is_boolean())
        return value->get<bool>();
    if (value->is_number()) {
        try {
            return value->get<double>() != 0.0;
        } catch (...) {
            return false;
        }
    }
    if (value->is_string())
        return !value->get<std::string>().empty();
    return true;
}

bool is_qsa(std::string_view kind) {
    return kind == "qwen4" || kind == "qwen4_text" || kind == "qwen4_moe" || kind == "qwen4_moe_text" ||
           kind.starts_with("qwen4_exp");
}

bool is_yarn_architecture(std::string_view kind) {
    return kind == "qwen3_5" || kind == "qwen3_5_moe" || kind == "qwen3_5_text" || kind == "qwen3_5_moe_text" ||
           kind == "qwen4" || kind == "qwen4_text" || kind == "qwen4_exp" || kind == "qwen4_exp_text" ||
           kind == "qwen4_moe" || kind == "qwen4_moe_text";
}

std::optional<std::vector<std::string>> layer_types(const Metadata& text, Bytes layers,
                                                    std::initializer_list<std::string_view> allowed) {
    const auto* value = text.find("layer_types");
    if (value == nullptr || !value->is_array() || value->elements().size() != layers)
        return {};
    std::vector<std::string> result;
    result.reserve(value->elements().size());
    for (const auto& item : value->elements()) {
        if (!item.is_string())
            return {};
        const auto type = item.get<std::string>();
        if (std::find(allowed.begin(), allowed.end(), type) == allowed.end())
            return {};
        result.push_back(type);
    }
    return result;
}

Bytes count_layers(const std::vector<std::string>& types, std::string_view kind) {
    return static_cast<Bytes>(std::count(types.begin(), types.end(), kind));
}

bool starts_with(std::string_view value, std::string_view prefix) {
    return value.size() >= prefix.size() && value.substr(0, prefix.size()) == prefix;
}

std::optional<std::string> block_layer(std::string_view name) {
    constexpr std::string_view prefix = "model.block.";
    if (!starts_with(name, prefix))
        return {};
    const auto begin = prefix.size();
    const auto end = name.find('.', begin);
    if (end == std::string_view::npos || end == begin)
        return {};
    for (std::size_t index = begin; index < end; ++index)
        if (name[index] < '0' || name[index] > '9')
            return {};
    return std::string(name.substr(begin, end - begin));
}

std::string normalize_d1_name(std::string name) {
    constexpr std::string_view prefix = "model.language_model.";
    if (starts_with(name, prefix))
        name.erase(0, prefix.size());
    for (const auto prefix_name : {std::string_view{"layers."}, std::string_view{"blk."}}) {
        if (!starts_with(name, prefix_name))
            continue;
        const auto dot = name.find('.', prefix_name.size());
        if (dot == prefix_name.size() || dot == std::string::npos)
            break;
        const auto index = std::string_view(name).substr(prefix_name.size(), dot - prefix_name.size());
        if (std::all_of(index.begin(), index.end(), [](char value) { return value >= '0' && value <= '9'; })) {
            name = "model.block." + std::string(index) + name.substr(dot);
        }
        break;
    }
    if (name == "embed_tokens.weight" || name == "token_embd.weight")
        return "model.token_embedding.weight";
    if (name == "embedding_norm.weight" || name == "output_norm.weight")
        return "model.output_norm.weight";
    return name;
}

bool linear_attention_special(std::string_view name) {
    const auto marker = name.find(".linear_attention.");
    if (marker == std::string_view::npos)
        return false;
    return name.ends_with(".a") || name.ends_with(".dt_bias");
}

std::optional<Metadata> config_for(const Model& model) {
    if (model.config_json.empty())
        return {};
    auto config = Metadata::try_parse(model.config_json);
    return config.is_object() ? std::optional<Metadata>{std::move(config)} : std::nullopt;
}

} // namespace

std::optional<WeightMemory> decision_weight_memory(const Model& model) {
    try {
        const auto config = config_for(model);
        if (!config || model.tensors.empty())
            return {};
        const auto& root = *config;
        const bool d1 = [&] {
            const auto* architectures = root.find("architectures");
            return architectures != nullptr && architectures->is_array() && architectures->elements().size() == 1 &&
                   architectures->elements().front().is_string() &&
                   architectures->elements().front().get<std::string>() == "D1Model";
        }();
        std::map<std::string, Bytes, std::less<>> layers;
        Bytes tables = 0, resident = 0;
        for (const auto& tensor : model.tensors) {
            auto name = d1 ? normalize_d1_name(tensor.name) : tensor.name;
            const auto layer = block_layer(name);
            const bool table = name == "model.token_embedding.weight" || name == "model.output.weight";
            const bool tower = d1 && starts_with(name, "model.vision_tower.");
            const bool resident_vision =
                model.vision_resident &&
                (starts_with(name, "vision.") || tower || (d1 && starts_with(name, "model.multi_modal_projector.")));
            if (!layer && !table && !resident_vision && name != "model.output_norm.weight")
                continue;

            if (tensor.nbytes > kSafeInteger)
                return {};
            auto size = tensor.nbytes;
            if (!tensor.shape.empty() && (tensor.dtype == "BF16" || tensor.dtype == "F16" || tensor.dtype == "F32")) {
                const bool fp32 =
                    tensor.dtype == "F32" || name.find("norm") != std::string::npos || linear_attention_special(name);
                Bytes count = ((!d1 && fp32) || (tower && tensor.shape.size() == 1)) ? 4 : 2;
                for (const auto dimension : tensor.shape) {
                    if (dimension <= 0 || static_cast<Bytes>(dimension) > kSafeInteger)
                        return {};
                    const auto next = multiply(count, static_cast<Bytes>(dimension));
                    if (!next)
                        return {};
                    count = *next;
                }
                size = count;
            }
            if (layer) {
                const auto existing = layers[*layer];
                const auto plus = existing == 0 ? std::optional<Bytes>{0} : add(existing, 255);
                if (!plus)
                    return {};
                const auto base = ((*plus) / 256) * 256;
                if (base > kSafeInteger)
                    return {};
                const auto total = add(base, size);
                if (!total)
                    return {};
                layers[*layer] = *total;
            } else if (table) {
                const auto total = add(tables, size);
                if (!total)
                    return {};
                tables = *total;
            } else {
                const auto total = add(resident, size);
                if (!total)
                    return {};
                resident = *total;
            }
        }
        if (layers.empty())
            return {};
        if (!model.decision_vocabulary_readout) {
            const auto* text = object_field(root, "text_config");
            const auto& source = text != nullptr ? *text : root;
            const auto hidden = number(source, "hidden_size");
            if (!hidden)
                return {};
            const auto readout = multiply({255, *hidden, 4});
            if (!readout)
                return {};
            const auto total = add(resident, *readout);
            if (!total)
                return {};
            resident = *total;
        }
        Bytes largest = 0, streamed = tables;
        for (const auto& [unused, size] : layers) {
            static_cast<void>(unused);
            largest = std::max(largest, size);
            const auto total = add(streamed, size);
            if (!total)
                return {};
            streamed = *total;
        }
        const auto stream_vram = add(multiply(2, largest).value_or(kSafeInteger + 1), resident);
        const auto resident_vram = add(streamed, resident);
        if (!stream_vram || !resident_vram)
            return {};
        return WeightMemory{*stream_vram, streamed, *resident_vram};
    } catch (...) {
        return {};
    }
}

std::optional<CacheProfile> cache_profile(const Model& model, bool cuda) {
    try {
        const auto config = config_for(model);
        if (!config)
            return {};
        const auto& root = *config;
        const auto* text_ptr = text_config(root);
        if (text_ptr == nullptr)
            return {};
        const auto& text = *text_ptr;
        const auto kind_value = string_field(text, "model_type");
        const auto root_kind = string_field(root, "model_type");
        if (text.find("model_type") != nullptr && !kind_value)
            return {};
        if (!kind_value && root.find("model_type") != nullptr && !root_kind)
            return {};
        const auto kind = kind_value ? *kind_value : (root_kind ? *root_kind : model.architecture);
        if (kind.empty())
            return {};
        const auto maximum = number(text, "max_position_embeddings");
        const auto layers = number(text, "num_hidden_layers");
        if (!maximum || !layers || *maximum > kMaxContext || *layers == 0)
            return {};
        CacheProfile profile;
        profile.max_context = static_cast<int>(*maximum);
        auto state = [&](std::string group, std::string name, Bytes count, Bytes bytes,
                         std::optional<Bytes> int8_bytes = {}) -> bool {
            if (!count || !bytes)
                return true;
            const auto total = add(profile.fixed_bytes, bytes);
            if (!total || (int8_bytes && *int8_bytes == 0))
                return false;
            profile.fixed_bytes = *total;
            profile.fixed_components.push_back(
                FixedComponent{std::move(group), std::move(name), count, bytes, int8_bytes, std::nullopt});
            return true;
        };
        auto rows = [&](std::string group, std::string name, Bytes count, Bytes size, std::string allocation = "exact",
                        Bytes minimum_rows = 0, std::string row_rounding = "ceil", std::string subgroup = {},
                        std::optional<Bytes> head_dimension = {}, std::optional<Bytes> kv_heads = {},
                        std::optional<Bytes> max_read_rows = {}, std::optional<Bytes> int8_bytes_per_row = {},
                        Bytes tokens_per_row = 1) -> bool {
            if (!count)
                return true;
            const auto bytes = multiply(count, size);
            if (!bytes || !*bytes)
                return false;
            profile.components.push_back(CacheComponent{std::move(group), std::move(name), count, *bytes,
                                                        tokens_per_row, std::move(allocation), minimum_rows,
                                                        std::move(row_rounding), 0, std::move(subgroup), head_dimension,
                                                        kv_heads, max_read_rows, int8_bytes_per_row});
            return true;
        };
        auto window_rows = [&]() -> std::optional<Bytes> {
            const auto window = number(text, "sliding_window");
            if (!window)
                return {};
            if (!cuda)
                return window;
            const auto expanded = add(*window, 7);
            return expanded ? std::optional<Bytes>{std::min(*maximum, *expanded)} : std::nullopt;
        };
        const bool qsa = is_qsa(kind);

        const auto* architectures = root.find("architectures");
        const bool d1 = architectures != nullptr && architectures->is_array() &&
                        architectures->elements().size() == 1 && architectures->elements().front().is_string() &&
                        architectures->elements().front().get<std::string>() == "D1Model";
        if (cuda && kind == "lfm3" && root_kind && *root_kind == "lfm3_vl" && d1) {
            const auto heads = number(text, "num_attention_heads");
            const auto dim = number(text, "head_dim");
            const auto hidden = number(text, "hidden_size");
            const auto kv_heads = number(text, "num_key_value_heads");
            const auto intermediate = number(text, "intermediate_size");
            if (!heads || !dim || !hidden || !kv_heads || !intermediate)
                return {};
            const auto query = multiply(*heads, *dim), kv = multiply(*kv_heads, *dim);
            if (!query || !kv)
                return {};
            const auto projection =
                add(multiply(16, *query).value_or(kSafeInteger + 1),
                    multiply(2, add(*query,
                                    add(multiply(2, *kv).value_or(kSafeInteger + 1), *heads).value_or(kSafeInteger + 1))
                                    .value_or(kSafeInteger + 1))
                        .value_or(kSafeInteger + 1));
            const auto ffn = add(multiply(8, *hidden).value_or(kSafeInteger + 1),
                                 multiply(6, *intermediate).value_or(kSafeInteger + 1));
            const auto output = multiply(4, *hidden);
            if (!projection || !ffn || !output)
                return {};
            const auto score = multiply(*heads, 8);
            if (!score)
                return {};
            profile.transient_attention = TransientAttention{*projection, *score, 256, *ffn, *output};
        } else if (kind == "deepseek_v4") {
            const auto dim = number(text, "head_dim"), index = number(text, "index_head_dim");
            const auto* ratios = text.find("compress_ratios");
            if (!dim || !index || ratios == nullptr || !ratios->is_array() || ratios->elements().size() < *layers)
                return {};
            std::vector<Bytes> active;
            active.reserve(*layers);
            for (Bytes i = 0; i < *layers; ++i) {
                const auto ratio = integer(&ratios->elements().at(i), 0);
                if (!ratio || (*ratio != 0 && *ratio != 4 && *ratio != 128))
                    return {};
                active.push_back(*ratio);
            }
            const auto sliding = number(text, "sliding_window");
            const auto bytes = sliding ? multiply({*layers, *sliding, *dim, 2}) : std::nullopt;
            if (!bytes || !state("MLA", "sliding_window", *layers, *bytes))
                return {};
            for (const auto ratio : {Bytes{4}, Bytes{128}}) {
                const auto count = static_cast<Bytes>(std::count(active.begin(), active.end(), ratio));
                const auto width = ratio == 4 ? add(*dim, *index) : std::optional<Bytes>{*dim};
                const auto state_bytes =
                    width ? multiply({count, ratio, *width, ratio == 4 ? Bytes{12} : Bytes{4}}) : std::nullopt;
                if (!width || !state_bytes ||
                    !state("MLA", "compression_state_" + std::to_string(ratio), count, *state_bytes))
                    return {};
                if (!rows("MLA", "compressed_kv", count, multiply(2, *dim).value_or(kSafeInteger + 1), "exact", 0,
                          "ceil", {}, {}, {}, {}, {}, ratio))
                    return {};
                if (ratio == 4 && !rows("MLA", "indexer_key", count, multiply(2, *index).value_or(kSafeInteger + 1),
                                        "exact", 0, "ceil", "indexer", {}, {}, {}, {}, ratio))
                    return {};
            }
        } else if (kind == "hy_v4_flash") {
            const auto types =
                layer_types(text, *layers, {"sliding_attention", "index_pool_attention", "full_attention"});
            const auto* pool = object_field(text, "index_pool");
            if (!types || pool == nullptr)
                return {};
            const auto index = number(*pool, "key_head_dim"), group = number(*pool, "group_size"),
                       budget = number(*pool, "token_budget");
            const auto rank = number(text, "kv_lora_rank");
            const auto rotary = number(text, "rotary_dim", {}, 0);
            if (!index || !group || !budget || !rank || !rotary)
                return {};
            const auto width = add(*rank, *rotary);
            if (!width)
                return {};
            const auto sliding = count_layers(*types, "sliding_attention"),
                       indexed = count_layers(*types, "index_pool_attention"),
                       full = count_layers(*types, "full_attention");
            if (cuda)
                profile.packed_kv_group = *group;
            const auto window = sliding ? number(text, "sliding_window") : std::optional<Bytes>{0};
            if (!window)
                return {};
            const auto sliding_bytes = multiply({sliding, *window, *width, 2});
            if (!sliding_bytes || !state("MLA", "sliding_window", sliding, *sliding_bytes))
                return {};
            if (sliding && cuda)
                profile.fixed_components.back().max_rows = *window;
            const auto pending_group = cuda ? *group : *group - 1;
            const auto pending = multiply({indexed, pending_group, *index, 8});
            if (!pending || !state("MLA", "index_pool_pending", indexed, *pending))
                return {};
            if (!cuda) {
                const auto selection = multiply({indexed, *budget, 4});
                if (!selection || !state("MLA", "indexer_selection", indexed, *selection))
                    return {};
            }
            const auto allocation = cuda ? std::string{"exact"} : std::string{"power_of_two"};
            const auto minimum = cuda ? Bytes{0} : Bytes{16};
            if (!rows("MLA", "latent_kv", indexed, multiply(2, *width).value_or(kSafeInteger + 1), allocation, minimum,
                      "ceil", {}, *rank, {}, *budget) ||
                !rows("MLA", "latent_kv", full, multiply(2, *width).value_or(kSafeInteger + 1), allocation, minimum,
                      "ceil", {}, *rank) ||
                !rows("MLA", "index_pool", indexed,
                      cuda ? multiply(2, add(*index, 2).value_or(kSafeInteger + 1)).value_or(kSafeInteger + 1)
                           : multiply(4, *index).value_or(kSafeInteger + 1),
                      allocation, minimum, cuda ? "ceil" : "floor", "indexer", {}, {}, {}, {}, *group))
                return {};
        } else if (kind == "inkling2_loop") {
            const auto types = layer_types(text, *layers, {"sliding_attention", "full_attention"});
            const auto heads = number(text, "num_key_value_heads"), dim = number(text, "head_dim");
            if (!types || !heads || !dim)
                return {};
            const auto size = multiply({*heads, *dim, 4});
            if (!size)
                return {};
            const auto int8_row = cuda && *dim % 16 == 0 ? multiply({*heads, *dim + 16, 2}) : std::optional<Bytes>{};
            const auto sliding = count_layers(*types, "sliding_attention"),
                       full = count_layers(*types, "full_attention");
            const auto window = sliding ? window_rows() : std::optional<Bytes>{0};
            if (!window)
                return {};
            const auto sliding_rows = multiply(sliding, *window);
            const auto fixed = sliding_rows ? multiply(*sliding_rows, *size) : std::nullopt;
            const auto int8_fixed =
                int8_row && sliding_rows ? multiply(*sliding_rows, *int8_row) : std::optional<Bytes>{};
            if (!fixed || !state("GQA", "sliding_window", sliding, *fixed, int8_fixed))
                return {};
            if (!cuda) {
                const auto shortconv = number(text, "shortconv_state_elements", Bytes{0}, 0);
                const auto bytes = shortconv ? multiply(2, *shortconv) : std::nullopt;
                if (!bytes || !state("GQA", "short_convolution", *layers, *bytes))
                    return {};
            }
            if (!rows("GQA", "raw_kv", full, *size, cuda ? "exact" : "power_of_two", cuda ? 0 : 16, "ceil", {}, *dim,
                      *heads, {}, int8_row ? multiply(full, *int8_row) : std::optional<Bytes>{}))
                return {};
        } else if (qsa || kind == "qwen3_5" || kind == "qwen3_5_text" || kind == "qwen3_5_moe" ||
                   kind == "qwen3_5_moe_text" || kind == "qwen3_next" || kind == "sensenova_loop") {
            Bytes linear = 0;
            const auto* types = text.find("layer_types");
            if (kind == "sensenova_loop" && (types == nullptr || !types->is_array())) {
                const auto* pattern = text.find("recurrent_layer_pattern");
                if (pattern == nullptr || !pattern->is_array() || pattern->elements().size() != *layers)
                    return {};
                for (const auto& item : pattern->elements()) {
                    if (!item.is_boolean())
                        return {};
                    if (item.get<bool>())
                        ++linear;
                }
            } else if (types != nullptr && types->is_array()) {
                const auto parsed =
                    layer_types(text, *layers, {"linear_attention", "full_attention", "indexed_attention"});
                if (!parsed)
                    return {};
                for (const auto& type : *parsed) {
                    if (type == "indexed_attention" && !qsa)
                        return {};
                }
                linear = count_layers(*parsed, "linear_attention");
            } else {
                const auto interval = number(text, "full_attention_interval", Bytes{4});
                if (!interval)
                    return {};
                const auto skipped = *layers / *interval;
                const auto remaining = subtract(*layers, skipped);
                if (!remaining)
                    return {};
                linear = *remaining;
            }
            if (linear) {
                const auto heads = number(text, "linear_num_value_heads"), dim = number(text, "linear_value_head_dim"),
                           key_heads = number(text, "linear_num_key_heads"),
                           key_dim = number(text, "linear_key_head_dim"),
                           kernel = number(text, "linear_conv_kernel_dim");
                if (!heads || !dim || !key_heads || !key_dim || !kernel || *dim != *key_dim || *kernel == 0)
                    return {};
                const auto channels = multiply({2 * *key_heads + *heads, *dim});
                const auto recurrent = multiply({linear, 4, *heads, *dim, *dim});
                const auto convolution = multiply({linear, 4, *kernel - 1, channels.value_or(kSafeInteger + 1)});
                if (!channels || !recurrent || !convolution || !state("GDN", "recurrent_state", linear, *recurrent) ||
                    !state("GDN", "convolution_state", linear, *convolution))
                    return {};
                if (!qsa &&
                    !state("GDN", "reset_template", linear, add(*recurrent, *convolution).value_or(kSafeInteger + 1)))
                    return {};
            }
            Bytes predictor = 0;
            for (const auto& tensor : model.tensors)
                if (starts_with(tensor.name, "predictor.block.") || starts_with(tensor.name, "mtp.")) {
                    predictor = number(text, "mtp_num_hidden_layers", Bytes{1}, 0).value_or(0);
                    break;
                }
            const auto full = add(*layers - linear, predictor);
            if (!full)
                return {};
            if (*full) {
                const auto heads = number(text, "num_key_value_heads"), dim = number(text, "head_dim");
                if (!heads || !dim)
                    return {};
                const auto budget = qsa ? number(text, "indexer_budget") : std::optional<Bytes>{};
                if (qsa && text.find("indexer_budget") != nullptr && !budget)
                    return {};
                if (!rows(qsa ? "QSA" : "GQA", "raw_kv", *full, multiply({*heads, *dim, 4}).value_or(kSafeInteger + 1),
                          "power_of_two", 16, "ceil", {}, *dim, *heads, budget))
                    return {};
            }
            if (qsa) {
                const auto index = number(text, "indexer_head_dim"), ratio = number(text, "indexer_compress_ratio");
                if (!index || !ratio)
                    return {};
                const Bytes record = cuda ? state::qsa_index_record_width(*index) : *index;
                if (cuda && !rows("QSA", "indexer_key", *full, multiply(2, record).value_or(kSafeInteger + 1)))
                    return {};
                const auto tail_row =
                    add(multiply({add(*ratio, 5).value_or(kSafeInteger + 1), *index, 2}).value_or(kSafeInteger + 1), 2);
                if (!tail_row)
                    return {};
                if (!cuda &&
                    !state("QSA", "indexer_tail", *full, multiply(*full, *tail_row).value_or(kSafeInteger + 1)))
                    return {};
                if (!rows("QSA", "indexer_pooled", *full, multiply(cuda ? 2 : 4, record).value_or(kSafeInteger + 1),
                          cuda ? "exact" : "power_of_two", cuda ? 0 : 16, cuda ? "ceil" : "floor", "indexer", {}, {},
                          {}, {}, *ratio))
                    return {};
                const auto* ple = text.find("ple_layer_ids");
                if (ple != nullptr && !ple->is_array())
                    return {};
                const auto ple_count = ple == nullptr ? Bytes{0} : static_cast<Bytes>(ple->elements().size());
                if (ple_count) {
                    const auto kernel = number(text, "ple_conv_kernel_size"), ngram = number(text, "ngram_size"),
                               hc = number(text, "hc_count"), hidden = number(text, "hidden_size");
                    if (!kernel || !ngram || !hc || !hidden || *kernel == 0)
                        return {};
                    const auto bytes = multiply({ple_count, 4, *kernel - 1, *ngram, *hc, *hidden});
                    if (!bytes || !state("PLE", "convolution_state", ple_count, *bytes))
                        return {};
                }
            }
        } else if (kind == "qwen2" || kind == "qwen3" || kind == "qwen3_moe" || kind == "llama" || kind == "mistral" ||
                   kind == "minicpm" || kind == "minicpmo") {
            if (truthy(text.find("sliding_window")))
                return {};
            const auto query = number(text, "num_attention_heads");
            const auto heads = query ? number(text, "num_key_value_heads", *query) : std::nullopt;
            const auto hidden = number(text, "hidden_size");
            const auto dim = query && hidden ? number(text, "head_dim", *hidden / *query) : std::nullopt;
            if (!query || !heads || !hidden || !dim)
                return {};
            if (!rows(*query > *heads ? "GQA" : "MHA", "raw_kv", *layers,
                      multiply({*heads, *dim, 4}).value_or(kSafeInteger + 1), "power_of_two", 16, "ceil", {}, *dim,
                      *heads))
                return {};
        } else {
            return {};
        }
        if (model.structured_decisions) {
            if (const auto memory = decision_weight_memory(model))
                profile.weight_memory = *memory;
        }
        return profile;
    } catch (...) {
        return {};
    }
}

YarnLimits yarn_limits(const Model& model) {
    YarnLimits result;
    try {
        const auto config = config_for(model);
        if (!config)
            return result;
        const auto& root = *config;
        const Metadata* text = &root;
        if (const auto* value = root.find("text_config"); value != nullptr && !value->is_null())
            text = value->is_object() ? value : nullptr;
        if (text == nullptr)
            return result;
        const auto kind_value = string_field(*text, "model_type");
        const auto root_kind = string_field(root, "model_type");
        if (text->find("model_type") != nullptr && !kind_value)
            return result;
        const auto kind =
            kind_value ? *kind_value : (!model.architecture.empty() ? model.architecture : root_kind.value_or(""));
        const Metadata* params = text;
        if (const auto* value = text->find("rope_parameters"); value != nullptr && !value->is_null())
            params = value->is_object() ? value : nullptr;
        else if (const auto* value = text->find("rope_scaling"); value != nullptr && !value->is_null())
            params = value->is_object() ? value : nullptr;
        static const Metadata empty = Metadata::object();
        if (params == nullptr)
            params = &empty;
        const Metadata* rope = params;
        if (const auto* value = params->find("full_attention"); value != nullptr && !value->is_null())
            rope = value->is_object() ? value : nullptr;
        if (rope == nullptr)
            rope = &empty;
        const auto type = string_field(*rope, "rope_type").value_or(string_field(*rope, "type").value_or("default"));
        const Metadata* context_value =
            type == "yarn" ? rope->find("original_max_position_embeddings") : text->find("max_position_embeddings");
        if (type == "yarn" && context_value == nullptr)
            context_value = text->find("max_position_embeddings");
        const auto native = integer(context_value);
        if (native && *native > kMaxContext)
            return result;
        const auto factor_value = rope->find("factor");
        const auto factor = factor_value ? (factor_value->is_number() ? factor_value->get<double>()
                                                                      : std::numeric_limits<double>::quiet_NaN())
                                         : 4.0;
        const auto maximum_double =
            native && std::isfinite(factor) ? std::floor(static_cast<double>(*native) * factor) : 0.0;
        const bool supported = native && std::isfinite(factor) && maximum_double > static_cast<double>(*native) &&
                               maximum_double <= static_cast<double>(kMaxContext) && is_yarn_architecture(kind) &&
                               (type == "default" || type == "yarn");
        if (native)
            result.native = static_cast<int>(*native);
        if (maximum_double > 0 && maximum_double <= kMaxContext)
            result.maximum = supported ? static_cast<int>(maximum_double) : result.native;
        else
            result.maximum = result.native;
        result.supported = supported;
        result.factor = supported && std::isfinite(factor) ? factor : 1.0;
    } catch (...) {
        return YarnLimits{};
    }
    return result;
}

} // namespace tyloi::planning
