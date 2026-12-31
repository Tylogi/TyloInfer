#include "engine/models/source/gguf_source.h"

#include "engine/models/lfm3/assets.h"
#include "engine/models/source/gguf.h"
#include "engine/models/source/legacy_names.h"
#include "engine/weights/source/formats.h"
#include "engine/weights/source/source.h"

#include "engine/tensor/encoding/ggml/include/ggml.h"
#include "engine/weights/source/meta.h"

#include <algorithm>
#include <charconv>
#include <map>
#include <set>
#include <utility>

namespace tyloi::models {
namespace {

std::string vision_name(const std::string& name) {
    if (name == "v.position_embd.weight")
        return "vision.position_embedding.weight";
    if (name == "v.patch_embd.bias")
        return "vision.patch_embedding.bias";
    const auto dot = name.rfind('.');
    if (dot == std::string::npos || (name.substr(dot) != ".weight" && name.substr(dot) != ".bias"))
        throw std::runtime_error("unsupported Qwen mmproj tensor: " + name);
    const auto stem = name.substr(0, dot);
    const auto suffix = name.substr(dot);
    if (stem == "v.post_ln")
        return "vision.merger.norm" + suffix;
    if (stem == "mm.0")
        return "vision.merger.mlp.up" + suffix;
    if (stem == "mm.2")
        return "vision.merger.mlp.down" + suffix;
    if (stem.starts_with("v.blk.")) {
        static const std::map<std::string, std::string> roles{{"ln1", "norm1"},
                                                              {"ln2", "norm2"},
                                                              {"attn_qkv", "attention.qkv"},
                                                              {"attn_out", "attention.output"},
                                                              {"ffn_up", "mlp.up"},
                                                              {"ffn_down", "mlp.down"}};
        const auto end = stem.find('.', 6);
        if (end != std::string::npos && roles.contains(stem.substr(end + 1)))
            return "vision.block." + stem.substr(6, end - 6) + "." + roles.at(stem.substr(end + 1)) + suffix;
    }
    throw std::runtime_error("unsupported Qwen mmproj tensor: " + name);
}

weights::gguf::Record vision_patch(const weights::gguf::ShardTensorInfo& first,
                                   const weights::gguf::ShardTensorInfo& second, std::int64_t hidden) {
    if (hidden <= 0 || hidden > 16384 || first.shape != std::vector<std::int64_t>{hidden, 3, 16, 16} ||
        first.shape != second.shape || first.type != second.type || first.nbytes != second.nbytes || !first.nbytes ||
        first.nbytes % (hidden * 3) ||
        (first.type != GGML_TYPE_F32 && first.type != GGML_TYPE_F16 && first.type != GGML_TYPE_BF16))
        throw std::runtime_error("invalid Qwen mmproj temporal patches");
    auto result = weights::gguf::prepare(first, "vision.patch_embedding.weight", {hidden, 3, 2, 16, 16});
    result.inline_bytes = result.prefix;
    result.inline_bytes.resize(result.prefix.size() + first.nbytes * 2);
    const auto stride = first.nbytes / (hidden * 3);
    // GGUF splits the two frames. The encoder expects [out, channel, time, y, x].
    std::vector<std::byte> frame(first.nbytes);
    for (const auto* part : {&first, &second}) {
        const auto record = weights::gguf::prepare(*part, part->name, part->shape);
        record.read(record.prefix.size(), frame.data(), frame.size());
        auto* dst = result.inline_bytes.data() + result.prefix.size() + (part == &first ? 0 : stride);
        for (std::size_t offset = 0; offset < frame.size(); offset += stride)
            std::copy_n(frame.data() + offset, stride, dst + 2 * offset);
    }
    result.tensor.nbytes = result.inline_bytes.size();
    return result;
}

struct Nextn {
    std::int64_t backbone = 0, layers = 0;
};

Nextn nextn_geometry(const weights::Metadata& blocks, const weights::Metadata& value) {
    if (!value.is_number_integer())
        throw std::runtime_error("invalid GGUF NextN layer count: expected an integer");
    const auto layers = value.get<std::int64_t>();
    if (!blocks.is_number_integer())
        throw std::runtime_error("GGUF NextN requires an integer block count");
    const auto count = blocks.get<std::int64_t>();
    if (layers < 0 || layers >= count)
        throw std::runtime_error("invalid GGUF NextN layer count");
    return {count - layers, layers};
}

std::optional<std::string> nextn_name(const std::string& stored, Nextn geometry, std::string_view architecture) {
    if (stored.starts_with("predictor."))
        return stored;
    const auto [backbone, layers] = geometry;
    if (layers <= 0 || !stored.starts_with("blk."))
        return {};
    const auto dot = stored.find('.', 4);
    if (dot == std::string::npos)
        return {};
    std::int64_t layer = 0;
    const auto parsed = std::from_chars(stored.data() + 4, stored.data() + dot, layer);
    if (parsed.ec != std::errc{} || parsed.ptr != stored.data() + dot || layer < backbone || layer >= backbone + layers)
        return {};
    const auto suffix = stored.substr(dot + 1);
    static const std::map<std::string, std::string> names{
        {"nextn.eh_proj.weight", "predictor.fusion.weight"},
        {"nextn.enorm.weight", "predictor.embedding_norm.weight"},
        {"nextn.hnorm.weight", "predictor.hidden_norm.weight"},
        {"nextn.shared_head_norm.weight", "predictor.output_norm.weight"},
        {"nextn.embed_tokens.weight", "predictor.token_embedding.weight"},
        {"nextn.shared_head_head.weight", "predictor.output.weight"},
        {"nextn.hc_head_norm.weight", "predictor.mhc.pre.norm.weight"},
        {"nextn.hc_head_down.weight", "predictor.mhc.pre.down.weight"},
        {"nextn.hc_head_up.weight", "predictor.mhc.pre.up.weight"},
    };
    if (const auto it = names.find(suffix); it != names.end())
        return it->second;
    const auto name = gguf_name(stored, architecture);
    const auto prefix = "model.block." + std::to_string(layer) + ".";
    if (!name.starts_with(prefix))
        throw std::runtime_error("unsupported GGUF NextN tensor: " + stored);
    return "predictor.block." + std::to_string(layer - backbone) + "." + name.substr(prefix.size());
}

weights::HadamardTransforms prism_transforms(const weights::Metadata& meta, std::string_view architecture,
                                             const std::unordered_map<std::string, weights::gguf::Record>& records) {
    const auto version = meta.at("prism.hadamard.version").get<int>();
    const auto block = meta.value("prism.hadamard.block_size", std::int64_t{0});
    const auto mode = meta.value("prism.hadamard.sign_mode", std::string{});
    if ((version != 1 && version != 2) || block < 1 || block > INT32_MAX || (block & (block - 1)) ||
        meta.value("prism.hadamard.transform", std::string{}) != "normalized-sylvester-walsh-hadamard" ||
        meta.value("prism.hadamard.axis", std::string{}) != "input-last-dimension" ||
        (mode != "explicit" && mode != "identity"))
        throw std::runtime_error("unsupported GGUF Hadamard transform metadata");
    if (!meta.value("prism.hadamard.inverse_weight_names", weights::Metadata(weights::Metadata::Array{}))
             .elements()
             .empty() ||
        meta.value("prism.hadamard.tied_output", false) || meta.value("prism.hadamard.gdn_v_grouped", false))
        throw std::runtime_error("GGUF inverse embedding or grouped GDN Hadamard layout is unsupported");
    std::map<std::int64_t, std::vector<std::int8_t>> signs;
    if (mode == "explicit") {
        const auto widths = meta.at("prism.hadamard.sign_widths").get<std::vector<std::int64_t>>();
        const auto values = meta.at("prism.hadamard.sign_values").get<std::vector<int>>();
        std::size_t offset = 0;
        for (const auto width : widths) {
            if (width < 1 || width % block || std::uint64_t(width) > values.size() - offset || signs.contains(width))
                throw std::runtime_error("invalid GGUF Hadamard sign widths");
            auto& pattern = signs[width];
            pattern.reserve(static_cast<std::size_t>(width));
            for (std::int64_t column = 0; column < width; ++column) {
                const auto sign = values[offset++];
                if (sign != 1 && sign != -1)
                    throw std::runtime_error("invalid GGUF Hadamard sign value");
                pattern.push_back(static_cast<std::int8_t>(sign));
            }
        }
        if (widths.empty() || offset != values.size())
            throw std::runtime_error("GGUF Hadamard sign vector lengths differ");
    }
    weights::HadamardTransforms transforms;
    const auto weights = meta.at("prism.hadamard.weight_names").get<std::vector<std::string>>();
    if (weights.empty())
        throw std::runtime_error("GGUF Hadamard weight list is empty");
    for (const auto& stored : weights) {
        const auto name = gguf_name(stored, architecture);
        const auto record = records.find(name);
        if (record == records.end() || !record->second.tensor.shape || record->second.tensor.shape->size() < 2 ||
            !record->second.tensor.dtype.starts_with("GGUF_") || transforms.contains(name))
            throw std::runtime_error("invalid or unsupported GGUF Hadamard weight");
        const auto width = record->second.tensor.shape->back();
        if (width < 1 || width % block || (mode == "explicit" && !signs.contains(width)))
            throw std::runtime_error("GGUF Hadamard weight has no compatible sign vector");
        weights::HadamardTransform transform{block, {}};
        if (mode == "explicit")
            transform.signs = signs.at(width);
        transforms.emplace(name, std::move(transform));
    }
    return transforms;
}

std::vector<std::byte> deepseek_engram_asset(const weights::Metadata& meta, const weights::Metadata& config) {
    const auto& text = config.at("text_config");
    const auto layers = text.value("engram_layer_ids", std::vector<std::int64_t>{});
    if (layers.empty())
        return {};
    const auto rows = text.at("engram_num_embeddings").get<std::vector<std::int64_t>>();
    const auto vocab = text.at("vocab_size").get<std::int64_t>();
    const auto compressed = text.at("engram_compressed_vocab_size").get<std::int64_t>();
    const auto ngram = text.at("engram_max_ngram_size").get<std::int64_t>();
    const auto heads = text.at("engram_n_heads").get<std::int64_t>();
    if (vocab <= 0 || vocab > INT32_MAX || compressed <= 0 || compressed > INT32_MAX || ngram < 2 ||
        ngram > INT32_MAX || heads <= 0 || heads > INT32_MAX || layers.size() != rows.size() ||
        layers.size() > INT32_MAX || meta.at("deepseek41.engram.layer_ids") != layers ||
        meta.at("deepseek41.engram.rows") != rows || meta.at("deepseek41.engram.compressed_vocab_size") != compressed ||
        std::uint64_t(ngram - 1) * std::uint64_t(heads) > SIZE_MAX / layers.size())
        throw std::runtime_error("DeepSeek GGUF Engram dimensions disagree");
    const auto primes = meta.at("deepseek41.engram.primes").get<std::vector<std::int64_t>>();
    const auto multipliers = meta.at("deepseek41.engram.multipliers").get<std::vector<std::uint64_t>>();
    const auto tokens = meta.at("deepseek41.engram.token_map").get<std::vector<std::int64_t>>();
    const auto pad = meta.at("deepseek41.engram.pad_id").get<std::int64_t>();
    const auto buckets = std::size_t(ngram - 1) * std::size_t(heads);
    if (primes.size() != layers.size() * buckets || std::uint64_t(ngram) > SIZE_MAX / layers.size() ||
        multipliers.size() != layers.size() * std::size_t(ngram) || tokens.size() != std::size_t(vocab) || pad < 0 ||
        pad >= compressed ||
        std::ranges::any_of(
            tokens, [=](auto t) { return t < 0 || t >= compressed; }) ||
        std::ranges::any_of(multipliers, [](auto m) { return !(m & 1) || m > INT64_MAX; }))
        throw std::runtime_error("DeepSeek GGUF Engram hash metadata is invalid");
    const auto pad_token = text.at("engram_pad_token_id").get<std::int64_t>();
    if (pad_token < 0 || pad_token >= vocab || tokens[pad_token] != pad)
        throw std::runtime_error("DeepSeek GGUF Engram pad token differs");
    const auto layer_count = text.at("num_hidden_layers").get<std::int64_t>();
    std::set<std::int64_t> unique;
    std::vector<std::int64_t> offsets(primes.size());
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        if (layers[layer] < 0 || layers[layer] >= layer_count || !unique.insert(layers[layer]).second)
            throw std::runtime_error("DeepSeek GGUF Engram layer is invalid");
        std::int64_t offset = 0;
        for (std::size_t i = layer * buckets; i < (layer + 1) * buckets; ++i) {
            if (primes[i] <= 0 || primes[i] > INT64_MAX - offset)
                throw std::runtime_error("DeepSeek GGUF Engram bucket overflow");
            offsets[i] = offset;
            offset += primes[i];
        }
        if (offset != rows[layer])
            throw std::runtime_error("DeepSeek GGUF Engram bucket extent differs");
    }
    std::vector<std::byte> result;
    for (const auto c : std::string_view("MFQENGR1"))
        result.push_back(std::byte(c));
    const auto append = [&](std::uint64_t bits, unsigned width) {
        for (unsigned i = 0; i < width; ++i)
            result.push_back(std::byte(bits >> (i * 8)));
    };
    for (const auto v : {vocab, compressed, std::int64_t(layers.size()), ngram, heads, pad})
        append(v, 4);
    for (const auto v : layers)
        append(v, 4);
    for (const auto v : rows)
        append(v, 8);
    for (const auto v : primes)
        append(v, 8);
    for (const auto v : offsets)
        append(v, 8);
    for (const auto v : multipliers)
        append(v, 8);
    for (const auto v : tokens)
        append(v, 4);
    return result;
}

} // namespace

struct GgufSource::Impl {
    std::vector<std::filesystem::path> paths;
    std::vector<std::shared_ptr<const weights::gguf::File>> files;
    io::FileReadMode default_read_mode = io::FileReadMode::Buffered;
    std::string arch;
    std::string family;
    std::unordered_map<std::string, std::string> metadata;
    weights::HadamardTransforms hadamard;
    std::vector<weights::TensorMetadata> tensors;
    std::unordered_map<std::string, weights::gguf::Record> records;
    std::unordered_map<std::string, std::vector<std::byte>> asset_data;
    std::vector<std::string> assets;
};

GgufSource::GgufSource(const std::filesystem::path& path, std::vector<std::filesystem::path> companions)
    : impl_(std::make_shared<Impl>()) {
    const auto split_count = weights::gguf::splits(path);
    auto inputs = weights::gguf::paths(path, split_count);
    const auto model_shards = inputs.size();
    inputs.insert(inputs.end(), companions.begin(), companions.end());
    std::vector<std::filesystem::path> weight_files;
    for (const auto& input : inputs) {
        const auto parts = weights::gguf::physical_paths(input);
        weight_files.insert(weight_files.end(), parts.begin(), parts.end());
    }
    const auto io = weights::model_read_policy(weight_files);

    weights::Metadata meta = weights::Metadata::object(), shapes = weights::Metadata::object();
    weights::Metadata vision;
    bool qwen_grid = false;
    std::optional<std::int64_t> image_id, video_id;
    Nextn primary_nextn;
    auto add_record = [&](std::string name, weights::gguf::Record record) {
        if (impl_->records.contains(name))
            throw std::runtime_error("duplicate GGUF tensor: " + name);
        shapes[name] = *record.tensor.shape;
        impl_->tensors.push_back(record.tensor);
        impl_->records.emplace(std::move(name), std::move(record));
    };
    for (std::size_t shard = 0; shard < inputs.size(); ++shard) {
        weights::gguf::Shard source(inputs[shard], shard < model_shards ? split_count : 1, shard, io);
        for (const auto& part : source.source_paths()) {
            if (std::find(impl_->paths.begin(), impl_->paths.end(), part) != impl_->paths.end())
                throw std::runtime_error("GGUF companion duplicates a model shard");
            impl_->paths.push_back(part);
        }
        impl_->files.push_back(source.retain_file());
        if (shard == 0) {
            impl_->default_read_mode = weights::gguf::file_read_stats(*impl_->files.back()).mode;
            meta = source.metadata();
            if (!meta.contains("general.architecture"))
                throw std::runtime_error("GGUF has no architecture");
            impl_->arch = meta["general.architecture"].get<std::string>();
            qwen_grid = impl_->arch == "qwen35" || impl_->arch == "qwen4exp";
            if (qwen_grid && !companions.empty()) {
                image_id = source.token_id("<|image_pad|>");
                video_id = source.token_id("<|video_pad|>");
            }
            impl_->asset_data[weights::kTokenizerGgufAsset] = source.tokenizer();
            if (qwen_grid || impl_->arch == "sensenova_loop" || impl_->arch == "hy_v4_flash") {
                primary_nextn = nextn_geometry(meta.at(impl_->arch + ".block_count"),
                                               meta.value(impl_->arch + ".nextn_predict_layers", weights::Metadata(0)));
            }
        }
        const bool primary = shard < model_shards;
        const auto companion_arch = primary ? weights::Metadata{} : source.scalar("general.architecture");
        if (companion_arch == "clip" && qwen_grid) {
            const auto clip = source.metadata();
            const auto deepstack =
                clip.value("clip.vision.is_deepstack_layers", weights::Metadata(weights::Metadata::Array{}));
            if (!image_id || !video_id || clip.at("clip.projector_type") != "qwen3vl_merger" ||
                clip.at("clip.has_vision_encoder") != true || clip.at("clip.vision.patch_size") != 16 ||
                clip.at("clip.vision.spatial_merge_size") != 2 ||
                clip.at("clip.vision.projection_dim") != meta.at(impl_->arch + ".embedding_length") ||
                !deepstack.is_array() ||
                std::ranges::any_of(deepstack.elements(), [](const weights::Metadata& v) { return v != false; }))
                throw std::runtime_error("incompatible Qwen vision projector");
            std::optional<weights::gguf::ShardTensorInfo> first, second;
            for (std::int64_t i = 0; i < source.count(); ++i) {
                const auto raw = source.tensor(i);
                if (raw.name == "v.patch_embd.weight")
                    first = raw;
                else if (raw.name == "v.patch_embd.weight.1")
                    second = raw;
                else {
                    const auto name = vision_name(raw.name);
                    add_record(name, weights::gguf::prepare(raw, name, raw.shape));
                }
            }
            if (!first || !second)
                throw std::runtime_error("missing Qwen mmproj temporal patch");
            const auto hidden = clip.at("clip.vision.embedding_length").get<std::int64_t>();
            add_record("vision.patch_embedding.weight", vision_patch(*first, *second, hidden));
            vision = {{"hidden_size", hidden},
                      {"intermediate_size", clip.at("clip.vision.feed_forward_length")},
                      {"depth", clip.at("clip.vision.block_count")},
                      {"num_heads", clip.at("clip.vision.attention.head_count")},
                      {"patch_size", 16},
                      {"temporal_patch_size", 2},
                      {"spatial_merge_size", 2},
                      {"out_hidden_size", clip.at("clip.vision.projection_dim")},
                      {"layer_norm_eps", clip.at("clip.vision.attention.layer_norm_epsilon")},
                      {"num_position_embeddings", shapes.at("vision.position_embedding.weight").at(0)}};
            continue;
        }
        auto nextn = primary ? primary_nextn : Nextn{};
        bool nextn_companion = false;
        if (companion_arch == "qwen35" || companion_arch == "qwen4exp") {
            const auto family = companion_arch.get<std::string>();
            const auto prefix = family + ".";
            const auto layers = source.scalar(prefix + "nextn_predict_layers");
            if (!layers.is_null())
                nextn = nextn_geometry(source.scalar(prefix + "block_count"), layers);
            nextn_companion = nextn.layers > 0;
            if (nextn_companion) {
                if (impl_->arch != family || nextn.backbone != primary_nextn.backbone)
                    throw std::runtime_error("Qwen MTP companion backbone differs");
                const auto validate = [&](std::string_view suffix) {
                    const auto key = prefix + std::string(suffix);
                    const auto expected = meta.find(key);
                    if (expected && source.scalar(key) != *expected)
                        throw std::runtime_error("Qwen MTP companion geometry differs: " + key);
                };
                for (const auto* suffix :
                     {"embedding_length", "attention.head_count", "attention.head_count_kv", "attention.key_length",
                      "rope.dimension_count", "rope.freq_base", "attention.layer_norm_rms_epsilon"})
                    validate(suffix);
                if (companion_arch == "qwen35")
                    validate("feed_forward_length");
                else
                    for (const auto* suffix :
                         {"expert_count", "expert_feed_forward_length", "hyper_connection.count",
                          "hyper_connection.low_rank", "attention.indexer.head_count", "attention.indexer.key_length"})
                        validate(suffix);
            }
        }
        std::unordered_map<std::string, std::string> predictor_names;
        const bool raw_predictor = companion_arch == "qwen4exp-mtp";
        if (raw_predictor) {
            const auto names = source.names();
            if (impl_->arch != "qwen4exp")
                throw std::runtime_error("Qwen4 MTP companion requires a Qwen4 backbone");
            std::int64_t predictor_layers = 0;
            constexpr std::string_view layer_prefix = "mtp.layers.";
            for (const auto& name : names) {
                if (name.starts_with("predictor."))
                    predictor_names.emplace(name, name);
                if (!name.starts_with(layer_prefix))
                    continue;
                const auto end = name.find('.', layer_prefix.size());
                if (end == std::string::npos)
                    throw std::runtime_error("invalid GGUF predictor layer name");
                std::int64_t layer = 0;
                const auto parsed = std::from_chars(name.data() + layer_prefix.size(), name.data() + end, layer);
                if (parsed.ec != std::errc{} || parsed.ptr != name.data() + end || layer < 0 ||
                    std::uint64_t(layer) >= names.size())
                    throw std::runtime_error("invalid GGUF predictor layer index");
                predictor_layers = std::max(predictor_layers, layer + 1);
            }
            const auto aliases = legacy_names("qwen4_exp_text",
                                              weights::Metadata{{"model_type", "qwen4_exp_text"},
                                                                {"num_hidden_layers", meta.at("qwen4exp.block_count")},
                                                                {"mtp_num_hidden_layers", predictor_layers}}
                                                  .dump(),
                                              names);
            for (const auto& [canonical, stored] : aliases.canonical_to_stored)
                if (canonical.rfind("predictor.", 0) == 0)
                    predictor_names.emplace(stored, canonical);
            if (predictor_names.size() != names.size())
                throw std::runtime_error("GGUF MTP companion contains unsupported predictor tensors");
        }
        auto trellis_state_bits = primary ? weights::Metadata{} : source.scalar("agention.trellis.state_bits");
        if (trellis_state_bits.is_null())
            trellis_state_bits = meta.value("agention.trellis.state_bits", weights::Metadata{});
        for (std::int64_t i = 0; i < source.count(); ++i) {
            const auto raw = source.tensor(i);
            auto shape = raw.shape;
            auto name = raw.name;
            const auto predictor = nextn_name(raw.name, nextn, impl_->arch);
            if (nextn_companion && !predictor)
                continue;
            if (raw.type >= GGML_TYPE_TQ2_T && raw.type <= GGML_TYPE_TQK4 && trellis_state_bits != 15)
                throw std::runtime_error("Gyro GGUF requires agention.trellis.state_bits=15");
            if (raw_predictor)
                name = predictor_names.at(raw.name);
            else if (predictor)
                name = *predictor;
            else
                name = gguf_name(raw.name, impl_->arch);
            const auto add_rows = [&](const std::string& key, std::int64_t begin, std::int64_t count) {
                const auto type = static_cast<ggml_type>(raw.type);
                if (shape.size() != 2 || shape[1] <= 0 || shape[1] % ggml_blck_size(type) || begin < 0 || count <= 0 ||
                    begin > shape[0] || count > shape[0] - begin)
                    throw std::runtime_error("invalid packed GGUF row slice");
                const auto row_bytes = ggml_row_size(type, shape[1]);
                if (!row_bytes || raw.nbytes % row_bytes || raw.nbytes / row_bytes != std::uint64_t(shape[0]))
                    throw std::runtime_error("packed GGUF row extent differs from payload");
                auto slice = raw;
                slice.tensor_offset += begin * row_bytes;
                slice.nbytes = count * row_bytes;
                add_record(key, weights::gguf::prepare(slice, key, {count, shape[1]}));
            };
            if (impl_->arch == "sensenova_loop" || impl_->arch == "qwen4exp") {
                const bool joint = name.ends_with(".linear_attention.qkv_gate.weight");
                if (joint || name.ends_with(".linear_attention.beta_alpha.weight")) {
                    const auto type = static_cast<ggml_type>(raw.type);
                    const auto heads = meta.at(impl_->arch + ".ssm.time_step_rank").get<std::int64_t>();
                    const auto state = meta.at(impl_->arch + ".ssm.state_size").get<std::int64_t>();
                    const auto keys = meta.at(impl_->arch + ".ssm.group_count").get<std::int64_t>();
                    const auto width = meta.at(impl_->arch + ".embedding_length").get<std::int64_t>();
                    if (width <= 0 || heads <= 0 || state <= 0 || keys <= 0 || shape.size() != 2 || shape[1] != width ||
                        shape[0] <= 0 || shape[0] % 2 || width % ggml_blck_size(type))
                        throw std::runtime_error("invalid packed GDN geometry");
                    const auto half = shape[0] / 2;
                    if (joint ? (half % state || keys >= half / state || heads != half / state - keys) : half != heads)
                        throw std::runtime_error("packed GDN rows differ from metadata");
                    const std::string_view packed_suffix = joint ? "qkv_gate.weight" : "beta_alpha.weight";
                    const auto root = name.substr(0, name.size() - packed_suffix.size());
                    const auto trailing = joint ? heads * state : heads;
                    const auto leading = shape[0] - trailing;
                    add_rows(root + (joint ? "qkv.weight" : "beta.weight"), 0, leading);
                    add_rows(root + (joint ? "gate.weight" : "alpha.weight"), leading, trailing);
                    continue;
                }
            }
            if (impl_->arch == "qwen4exp" && name.ends_with(".mhc.down_inject.weight")) {
                const auto streams = meta.at("qwen4exp.hyper_connection.count").get<std::int64_t>();
                const auto rank = meta.at("qwen4exp.hyper_connection.low_rank").get<std::int64_t>();
                const auto hidden = meta.at("qwen4exp.embedding_length").get<std::int64_t>();
                if (streams <= 0 || rank <= 0 || hidden <= 0 ||
                    shape != std::vector<std::int64_t>{rank + streams, streams * hidden})
                    throw std::runtime_error("packed hyper-connection projections differ from metadata");
                const auto root = name.substr(0, name.size() - std::string_view("down_inject.weight").size());
                add_rows(root + "pre.down.weight", 0, rank);
                add_rows(root + "post.inject.weight", rank, streams);
                continue;
            }
            if (impl_->arch == "hy_v4_flash" && name == "per_layer_token_embd.weight") {
                const auto width = meta.at("hy_v4_flash.embedding_length_per_layer_input").get<std::int64_t>();
                if (raw.type != GGML_TYPE_F8_E4M3 || shape.size() != 2 || width <= 0 || shape.back() != width)
                    throw std::runtime_error("invalid Hy4 GGUF Engram table encoding or row width");
                name = "model.associative_memory.embedding.weight";
            }
            if (impl_->arch == "qwen4exp") {
                if (name == "per_layer_token_embd.weight") {
                    const auto layers = meta.at("qwen4exp.ple.layers").get<std::vector<std::int64_t>>();
                    if (layers.size() != 1)
                        throw std::runtime_error("GGUF PLE table requires one declared layer");
                    name = "model.block." + std::to_string(layers.front()) + ".position_embedding.ngram.shard.0.weight";
                }
                if (name.find(".mlp.shared_expert.router.weight") != std::string::npos && shape.size() == 1)
                    shape.insert(shape.begin(), 1);
            }
            if (impl_->records.count(name))
                throw std::runtime_error("duplicate GGUF tensor: " + name);
            const bool engram_rows =
                impl_->arch == "deepseek41" && name.ends_with(".associative_memory.embedding.weight");
            if (engram_rows && meta.value("deepseek41.engram.encoding", std::string{}) != "e4m3_e8m0_32_row264")
                throw std::runtime_error("unsupported DeepSeek GGUF Engram row encoding");
            auto record = weights::gguf::prepare(raw, name, std::move(shape), engram_rows);
            if (impl_->arch == "qwen4exp" && name == "predictor.fusion.weight") {
                auto split = weights::gguf::split_fusion(
                    record, raw.type, meta.at("qwen4exp.embedding_length").get<std::int64_t>(),
                    {"predictor.fusion.embedding.weight", "predictor.fusion.hidden.weight"});
                for (auto& projection : split) {
                    const auto key = projection.tensor.name;
                    add_record(key, std::move(projection));
                }
            }
            const bool norm_delta = impl_->arch == "qwen4exp" &&
                                    (!raw_predictor || raw.name.starts_with("predictor.")) &&
                                    name.find("norm.weight") != std::string::npos &&
                                    name.find(".linear_attention.norm.weight") == std::string::npos &&
                                    !name.ends_with(".attention.indexer.pre_key_norm.weight");
            const bool decay_log = impl_->arch == "qwen4exp" && name.find(".linear_attention.a") != std::string::npos &&
                                   name.size() >= 2 && name.substr(name.size() - 2) == ".a";
            if (norm_delta || decay_log)
                weights::gguf::normalize(record, raw, decay_log);
            add_record(std::move(name), std::move(record));
        }
    }
    constexpr std::string_view gu_map = ".ffn_exps_gu_type";
    constexpr std::string_view down_map = ".ffn_exps_down_type";
    std::set<std::string> mixed_layers;
    for (const auto& [name, _] : impl_->records) {
        if (!name.starts_with("blk."))
            continue;
        for (const auto suffix : {gu_map, down_map})
            if (name.ends_with(suffix))
                mixed_layers.insert(name.substr(0, name.size() - suffix.size()));
    }
    weights::Metadata::Object mixed_experts;
    for (const auto& layer : mixed_layers) {
        for (const std::string_view role : {"gate", "up", "down"}) {
            const auto prefix = layer + ".ffn_" + std::string(role) + "_exps.";
            const auto name = gguf_name(prefix + "weight", impl_->arch);
            if (impl_->records.contains(name))
                continue;
            const auto type_map = impl_->records.find(layer + std::string(role == "down" ? down_map : gu_map));
            if (type_map == impl_->records.end())
                throw std::runtime_error("GGUF mixed expert type map is missing");
            std::vector<std::string> banks;
            weights::Metadata::Array layout;
            auto combined = weights::gguf::join_experts(name, prefix, type_map->second, impl_->records, layout, banks);
            mixed_experts.emplace(name, std::move(layout));
            for (const auto& bank : banks) {
                impl_->records.erase(bank);
                shapes.fields().erase(bank);
            }
            std::erase_if(impl_->tensors,
                          [&](const auto& tensor) { return std::ranges::find(banks, tensor.name) != banks.end(); });
            add_record(name, std::move(combined));
        }
    }
    if (!mixed_experts.empty())
        impl_->metadata["gguf_mixed_experts"] = weights::Metadata(std::move(mixed_experts)).dump();
    if (meta.contains("prism.hadamard.version")) {
        impl_->hadamard = prism_transforms(meta, impl_->arch, impl_->records);
        auto descriptors = weights::Metadata::object();
        for (const auto& [name, transform] : impl_->hadamard)
            descriptors[name] = {{"block_size", transform.block_size}, {"signs", transform.signs}};
        impl_->metadata["gguf_hadamard"] = descriptors.dump();
        impl_->metadata["gguf_requires_hadamard"] = "true";
    }
    // A detached prediction head has no backbone configuration or PLE tables.
    const auto has_prefix = [&](std::string_view prefix) {
        return std::ranges::any_of(impl_->tensors, [&](const auto& tensor) { return tensor.name.starts_with(prefix); });
    };
    const bool head_only = has_prefix("predictor.block.") && !has_prefix("model.block.");
    if (!head_only && impl_->arch == "qwen4exp") {
        const auto blocks = meta.at("qwen4exp.block_count").get<std::int64_t>();
        const auto join_indexer = [&](const std::string& root) {
            const auto q = impl_->records.find(root + "query.weight");
            const auto k = impl_->records.find(root + "key.weight");
            if (q == impl_->records.end() && k == impl_->records.end())
                return;
            if (q == impl_->records.end() || k == impl_->records.end())
                throw std::runtime_error("GGUF indexer query/key pair is incomplete");
            const auto name = root + "query_key.weight";
            auto joined = weights::gguf::join(name, q->second, k->second);
            impl_->records.erase(root + "query.weight");
            impl_->records.erase(root + "key.weight");
            impl_->tensors.erase(std::remove_if(impl_->tensors.begin(), impl_->tensors.end(),
                                                [&](const weights::TensorMetadata& tensor) {
                                                    return tensor.name == root + "query.weight" ||
                                                           tensor.name == root + "key.weight";
                                                }),
                                 impl_->tensors.end());
            shapes.fields().erase(root + "query.weight");
            shapes.fields().erase(root + "key.weight");
            shapes[name] = joined.tensor.shape.value();
            impl_->tensors.push_back(joined.tensor);
            impl_->records.emplace(name, std::move(joined));
        };
        for (std::int64_t block = 0; block < blocks; ++block)
            join_indexer("model.block." + std::to_string(block) + ".attention.indexer.");
        for (std::int64_t block = 0;; ++block) {
            const auto root = "predictor.block." + std::to_string(block) + ".attention.";
            if (!impl_->records.contains(root + "query.weight"))
                break;
            join_indexer(root + "indexer.");
        }
        const auto layers = meta.at("qwen4exp.ple.layers").get<std::vector<std::int64_t>>();
        for (const auto layer : layers) {
            const auto root = "model.block." + std::to_string(layer) + ".position_embedding.ngram.";
            for (const auto* key : {"layer_multipliers", "head_offsets", "head_vocab_sizes"}) {
                const auto values = meta.at(std::string("qwen4exp.ple.") + key).get<std::vector<std::int64_t>>();
                const auto name = root + key;
                auto record = weights::gguf::integers(name, values);
                shapes[name] = record.tensor.shape.value();
                impl_->tensors.push_back(record.tensor);
                impl_->records.emplace(name, std::move(record));
            }
        }
    }
    weights::Metadata model_config;
    if (head_only) {
        model_config = {{"model_type", "mtp"}};
    } else if (lfm3::d1::matches_gguf(meta.value("general.architecture", std::string{}),
                                      meta.value("lfm3.decision.type", std::string{}))) {
        const auto config = lfm3::d1::model_config(path);
        if (!lfm3::d1::matches_model_config(config))
            throw std::invalid_argument("D1 GGUF requires a matching D1Model config.json");
        model_config = weights::Metadata::parse(config);
    } else {
        model_config = gguf_config(meta, shapes, impl_->arch);
    }
    if (meta.value("clip.has_vision_encoder", false) && (meta.contains("clip.projector_type") || has_prefix("mm.")))
        model_config["asset_kind"] = "mmproj";
    if (!vision.is_null()) {
        model_config["vision_config"] = std::move(vision);
        model_config["image_token_id"] = *image_id;
        model_config["video_token_id"] = *video_id;
    }
    if (model_config.value("model_type", std::string{}) == "qwen4_moe_text")
        impl_->family = "qwen4_moe";
    if (impl_->arch == "deepseek41") {
        auto asset = deepseek_engram_asset(meta, model_config);
        if (!asset.empty())
            impl_->asset_data["__mfq_asset__/deepseek-v41-engram-v1.bin"] = std::move(asset);
    }
    const auto config = model_config.dump();
    impl_->asset_data[std::string(weights::kModelConfigAsset)] =
        std::vector<std::byte>(reinterpret_cast<const std::byte*>(config.data()),
                               reinterpret_cast<const std::byte*>(config.data() + config.size()));
    for (const auto& [name, data] : impl_->asset_data)
        impl_->assets.push_back(name);
    impl_->metadata["source_format"] = "\"gguf\"";
    impl_->metadata["tensor_shapes"] = shapes.dump();
    impl_->metadata["gguf_metadata"] = meta.dump();
}

GgufSource::~GgufSource() = default;
const std::vector<std::filesystem::path>& GgufSource::source_paths() const noexcept { return impl_->paths; }
std::string_view GgufSource::architecture() const noexcept {
    return impl_->family.empty() ? impl_->arch : impl_->family;
}
TensorLayout GgufSource::tensor_layout() const noexcept {
    if (impl_->arch == "qwen35" || impl_->arch == "sensenova_loop")
        return {0.0, false, true};
    return {};
}
const std::unordered_map<std::string, std::string>& GgufSource::metadata() const noexcept { return impl_->metadata; }
const weights::HadamardTransforms* GgufSource::hadamard_transforms() const noexcept { return &impl_->hadamard; }
const std::vector<weights::TensorMetadata>& GgufSource::tensors() const noexcept { return impl_->tensors; }
const weights::TensorMetadata* GgufSource::find_tensor(std::string_view name) const noexcept {
    const auto it = impl_->records.find(std::string(name));
    return it == impl_->records.end() ? nullptr : &it->second.tensor;
}
GgufSource::TensorReader GgufSource::tensor_reader(std::string_view name) const {
    const auto it = impl_->records.find(std::string(name));
    if (it == impl_->records.end())
        throw std::out_of_range("GGUF tensor not found: " + std::string(name));
    return [record = it->second](std::uint64_t offset, std::byte* destination, std::size_t size) {
        record.read(offset, destination, size);
    };
}
std::optional<weights::TensorFileRange> GgufSource::tensor_file_range(std::string_view name) const {
    const auto it = impl_->records.find(std::string(name));
    if (it == impl_->records.end())
        return std::nullopt;
    return it->second.file_range();
}
GgufSource::TensorReader GgufSource::mapped_tensor_reader(std::string_view name) const {
    const auto range = tensor_file_range(name);
    return range ? tyloi::weights::mapped_reader(range->path, range->offset, range->nbytes) : TensorReader{};
}
GgufSource::TensorBatchReader GgufSource::mapped_tensor_batch_reader(std::string_view name) const {
    const auto range = tensor_file_range(name);
    return range ? tyloi::weights::mapped_batch_reader(range->path, range->offset, range->nbytes) : TensorBatchReader{};
}
io::FileReadStats GgufSource::file_read_stats() const noexcept {
    io::FileReadStats result;
    for (const auto& file : impl_->files)
        io::add_file_read_stats(result, weights::gguf::file_read_stats(*file));
    result.mode = impl_->default_read_mode;
    return result;
}
GgufSource::TensorBatchReader GgufSource::tensor_batch_reader(std::string_view name) const {
    const auto it = impl_->records.find(std::string(name));
    if (it == impl_->records.end())
        throw std::out_of_range("GGUF tensor not found: " + std::string(name));
    return [record = it->second](const std::vector<encoding::ReadSpan>& spans) { record.read(spans); };
}
void GgufSource::read_range_into(std::string_view name, std::uint64_t offset, std::byte* destination,
                                 std::size_t size) const {
    const auto it = impl_->records.find(std::string(name));
    if (it == impl_->records.end())
        throw std::out_of_range("GGUF tensor not found: " + std::string(name));
    it->second.read(offset, destination, size);
}
const std::vector<std::string>& GgufSource::assets() const noexcept { return impl_->assets; }
bool GgufSource::has_asset(std::string_view name) const noexcept {
    return impl_->asset_data.count(std::string(name)) != 0;
}
std::vector<std::byte> GgufSource::read_asset(std::string_view name) const {
    return impl_->asset_data.at(std::string(name));
}
std::optional<ModelGraph> GgufSource::model_graph() const { return std::nullopt; }

} // namespace tyloi::models
