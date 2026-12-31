#include "engine/models/source/generated_assets.h"
#include "engine/tensor/encoding/sq/fp8_blob.h"
#include "engine/models/source/hf_source.h"
#include "engine/models/source/mfq.h"
#include "engine/models/source/mfq_source.h"
#include "engine/models/source/model_config.h"
#include "engine/weights/source/source.h"
#include "engine/tensor/encoding/readers/tq_rows.h"
#include "engine/tensor/encoding/error.h"
#include "engine/weights/moe/profile.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void test_generated_assets() {
    const auto positions = tyloi::models::minicpmo45_resampler_position_asset(2, 2, 8);
    const std::uint16_t last[] = {0x3f57, 0x3c24, 0x3f0a, 0x3f80, 0x3f57, 0x3c24, 0x3f0a, 0x3f80};
    require(positions.size() == 84 && !std::memcmp(positions.data(), "MFQRSPB1", 8) &&
                !std::memcmp(positions.data() + 68, last, sizeof(last)),
            "resampler position cache changed");
    const auto hashes = tyloi::models::deepseek_v41_engram_asset(
        R"({"engram_compressed_vocab_size":5,"engram_layer_ids":[0,3],"engram_num_embeddings":[60,120],
            "engram_max_ngram_size":3,"engram_n_heads":2,"engram_vocab_size":10,"engram_pad_token_id":0})",
        R"({"decoder":{"type":"ByteLevel"},"model":{"vocab":{"a":0,"A":1,"b":2,"Ġ":3,"Ã©":4,"e":5,"ï¼¡":6,"Ã":7}}})");
    const std::int64_t multipliers[] = {1174986923077707427, 497668646328925161,  75582810984899603,
                                        545540622125872003,  1618355506490183527, 215583191526232045};
    const std::int32_t map[] = {0, 0, 1, 2, 3, 3, 0, 4};
    require(hashes.size() == 264 && !std::memcmp(hashes.data() + 184, multipliers, sizeof(multipliers)) &&
                !std::memcmp(hashes.data() + 232, map, sizeof(map)),
            "Engram tokenizer map or hash changed");
}

void test_checkpoint_profile_identity() {
    using Metadata = std::unordered_map<std::string, std::string>;
    using tyloi::weights::expert_startup_profile;
    const auto profile = expert_startup_profile(Metadata{{"general.name", "Qwen3.8-Flash-Next"}});
    require(!profile.ranks.empty(), "known checkpoint name did not select its startup ranks");
    for (const auto& metadata : {Metadata{{"gguf_metadata", R"({"general.name":"Qwen3.8-Flash-Next-GSQ-RCO"})"}},
                                 Metadata{{"checkpoint_id", R"("example/Qwen3.8-Flash-Next")"}},
                                 Metadata{{"hf_config", R"({"checkpoint_id":"example/Qwen3.8-Flash-Next"})"}},
                                 Metadata{{"hf_config", R"({"_name_or_path":"hf://example/Qwen3.8-Flash-Next"})"}}}) {
        const auto selected = expert_startup_profile(metadata);
        require(selected.ranks.data() == profile.ranks.data() &&
                    selected.experts_per_layer == profile.experts_per_layer,
                "equivalent declared checkpoint identity selected different expert ranks");
    }
    for (const auto& metadata :
         {Metadata{
              {"hf_config", R"({"model_type":"qwen4_exp","text_config":{"num_experts":512,"num_hidden_layers":48}})"},
              {"source_revision", R"("0000000000000000000000000000000000000000")"}},
          Metadata{{"checkpoint_id", "example/other-checkpoint"}, {"general.name", "Qwen3.8-Flash-Next"}},
          Metadata{{"general.name", "Qwen3.8-Flash-Next/local"}},
          Metadata{{"hf_config", R"({"_name_or_path":"models/Qwen3.8-Flash-Next"})"}},
          Metadata{{"hf_config", R"({"_name_or_path":"/models/Qwen3.8-Flash-Next"})"}},
          Metadata{{"hf_config", R"({"_name_or_path":"C:\\models\\Qwen3.8-Flash-Next"})"}},
          Metadata{{"hf_config", "{"}, {"gguf_metadata", R"({"general.name":512})"}}}) {
        require(expert_startup_profile(metadata).ranks.empty(),
                "missing or unrelated checkpoint identity selected startup expert ranks");
    }
}

template <typename T> void write_scalar(std::ofstream& stream, T value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void write_string(std::ofstream& stream, std::string_view value) {
    write_scalar(stream, static_cast<std::uint32_t>(value.size()));
    stream.write(value.data(), static_cast<std::streamsize>(value.size()));
}

std::string graph_json() {
    return R"json({
        "schema_version": 1,
        "architecture": "qwen3_5",
        "canonical_naming": {
            "namespace": "mfq.tensor",
            "version": 1,
            "component_roots": ["model"]
        },
        "topology": {"text_layers": 1, "vision_layers": 0, "predictor_layers": 0},
        "graph": {
            "kind": "causal_lm",
            "backbone": "qwen3_5",
            "components": [{
                "kind": "text",
                "tensor_root": "model",
                "implementation": "qwen3_5"
            }]
        },
        "capabilities": ["text"]
    })json";
}

void write_mfq(const std::filesystem::path& path, std::string_view tensor_name = "model.token_embedding.weight",
               std::int64_t elements = 1, std::string_view asset_name = "__mfq_asset__/model_config.json") {
    const std::string config = R"({"model_type":"qwen3_5"})";
    const bool tinfer = asset_name.find("__tinfer_asset__/") == 0;
    std::ofstream stream(path, std::ios::binary);
    stream.write("MFQ1", 4);
    write_scalar<std::uint32_t>(stream, 2);
    write_string(stream, "qwen3_5");
    write_scalar<std::uint32_t>(stream, tinfer ? 1 : 0);
    if (tinfer) {
        write_string(stream, "runtime_assets");
        write_string(stream,
                     R"({"version":1,"assets":{"model_config.json":{"record":"__tinfer_asset__/model_config.json"}}})");
    }
    write_scalar<std::uint32_t>(stream, 2);
    write_string(stream, tensor_name);
    write_string(stream, "BF16");
    write_scalar<std::uint64_t>(stream, 12 + 2 * elements);
    write_string(stream, asset_name);
    write_string(stream, "BLOB");
    write_scalar<std::uint64_t>(stream, config.size());
    write_scalar<std::uint32_t>(stream, 1);
    write_scalar<std::int64_t>(stream, elements);
    std::vector<char> tensor(static_cast<std::size_t>(2 * elements));
    for (std::size_t i = 0; i < tensor.size(); ++i)
        tensor[i] = static_cast<char>(i * 17 + 3);
    tensor[0] = 0x12;
    tensor[1] = 0x34;
    stream.write(tensor.data(), static_cast<std::streamsize>(tensor.size()));
    stream.write(config.data(), static_cast<std::streamsize>(config.size()));
}

void test_tq_archive_and_retired_formats(const std::filesystem::path& root) {
    constexpr std::string_view name = "model.token_embedding.weight";
    std::vector<std::byte> payload(64 + 8 + 8 + 32);
    std::memcpy(payload.data(), "RTRELL05", 8);
    const auto integer = [&](std::size_t offset, std::uint64_t value, int bytes) {
        for (int i = 0; i < bytes; ++i)
            payload[offset + i] = std::byte(value >> (8 * i));
    };
    integer(8, 5, 4);
    integer(12, 1, 4);
    integer(16, 256, 8);
    integer(24, 16, 4);
    integer(28, 32, 4);
    const auto write = [&](const std::filesystem::path& path, std::string_view dtype) {
        std::ofstream stream(path, std::ios::binary);
        stream.write("MFQ1", 4);
        write_scalar<std::uint32_t>(stream, 2);
        write_string(stream, "qwen3_5");
        write_scalar<std::uint32_t>(stream, 1);
        write_string(stream, "tq_shapes");
        write_string(stream, R"({"model.token_embedding.weight":[1,256]})");
        write_scalar<std::uint32_t>(stream, 1);
        write_string(stream, name);
        write_string(stream, dtype);
        write_scalar<std::uint64_t>(stream, payload.size());
        stream.write(reinterpret_cast<const char*>(payload.data()), payload.size());
    };
    const auto path = root / "archive.tq";
    write(path, "TQ");
    {
        auto source = tyloi::open_model_source(path);
        const auto* tensor = source->find_tensor(name);
        require(tensor && tensor->dtype == "TQ" && tensor->shape && *tensor->shape == std::vector<std::int64_t>{1, 256},
                "TQ container tensor metadata was not loaded");
        require(source->read(name) == payload, "TQ container changed packed row bytes");
        tyloi::encoding::TqRows rows(payload.size(), source->tensor_reader(name));
        const auto packed = rows.slice_rows(0, 1);
        require(packed.size() == payload.size() && std::memcmp(packed.data(), payload.data(), payload.size()) == 0,
                "TQ archive did not preserve its row reader");
    }
    for (const auto* dtype :
         {"NINT", "NINT5", "NVQ", "NVQ3J-L", "MFE", "MFED", "NPQ", "NEPQ", "MXFP4-SQ", "MXFP8-SQ", "FP8-128SQ"}) {
        write(path, dtype);
        bool rejected = false;
        try {
            static_cast<void>(tyloi::open_model_source(path));
        } catch (const tyloi::encoding::UnsupportedTensorFormat& error) {
            rejected = error.dtype() == dtype;
        }
        require(rejected, "retired MFQ encoding was accepted as a TQ archive");
    }
}

void test_legacy_hf_config(const std::filesystem::path& root) {
    const auto write = [&](const std::filesystem::path& path, std::string_view config) {
        std::ofstream stream(path, std::ios::binary);
        stream.write("MFQ1", 4);
        write_scalar<std::uint32_t>(stream, 2);
        write_string(stream, "qwen3_5");
        write_scalar<std::uint32_t>(stream, 1);
        write_string(stream, "hf_config");
        write_string(stream, config);
        write_scalar<std::uint32_t>(stream, 1);
        write_string(stream, "model.token_embedding.weight");
        write_string(stream, "BF16");
        write_scalar<std::uint64_t>(stream, 2);
        stream.write("\x12\x34", 2);
    };
    const auto legacy = root / "legacy-hf-config.tq";
    write(legacy, R"({"model_type":"qwen3_5"})");
    tyloi::models::MfqSource source(legacy);
    require(tyloi::models::config_json(source) == R"({"model_type":"qwen3_5"})",
            "legacy header hf_config was not returned as the model config");
    const auto oversized = root / "legacy-hf-config-oversized.tq";
    write(oversized, std::string((4u << 20) + 1, ' '));
    bool rejected = false;
    try {
        tyloi::models::MfqSource oversized_source(oversized);
    } catch (const std::runtime_error& error) {
        rejected = std::string(error.what()).find("4 MiB") != std::string::npos;
    }
    require(rejected, "legacy hf_config above 4 MiB was not rejected");
}

void write_hf(const std::filesystem::path& root) {
    std::filesystem::create_directories(root / ".mfq-assets" / "hf");
    std::ofstream(root / "config.json") << R"({"model_type":"qwen3_5"})";
    std::ofstream(root / ".mfq-assets" / "model_graph.json") << graph_json();
    std::ofstream(root / ".mfq-assets" / "hf" / "source_tensor_map.json")
        << R"({"schema":"mfq.hf-source-map","version":1,"canonical_to_source":{"model.token_embedding.weight":"raw.embed.weight","model.blocks.0.mlp.experts.0.gate.weight":"raw.e0.weight","model.blocks.0.mlp.experts.0.gate.weight_scale":"raw.e0.scale","model.blocks.0.mlp.experts.1.gate.weight":"raw.e1.weight","model.blocks.0.mlp.experts.1.gate.weight_scale":"raw.e1.scale"}})";
    const std::string header =
        R"({"raw.embed.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"raw.e0.weight":{"dtype":"I8","shape":[1,16],"data_offsets":[2,18]},"raw.e0.scale":{"dtype":"F8_E8M0","shape":[1,1],"data_offsets":[18,19]},"raw.e1.weight":{"dtype":"I8","shape":[1,16],"data_offsets":[19,35]},"raw.e1.scale":{"dtype":"F8_E8M0","shape":[1,1],"data_offsets":[35,36]}})";
    std::ofstream stream(root / "model.safetensors", std::ios::binary);
    write_scalar<std::uint64_t>(stream, header.size());
    stream.write(header.data(), static_cast<std::streamsize>(header.size()));
    const char tensor[] = {0x12, 0x34};
    stream.write(tensor, sizeof(tensor));
    std::array<char, 34> experts{};
    experts[0] = 0x45;
    experts[16] = 0x7f;
    experts[17] = 0x46;
    experts[33] = 0x7e;
    stream.write(experts.data(), experts.size());
}

void test_compressed_tensors(const std::filesystem::path& root) {
    std::filesystem::create_directories(root);
    const auto write = [&](std::string_view header, std::string_view format, std::string_view groups) {
        std::ofstream(root / "config.json")
            << R"({"model_type":"qwen3_5","quantization_config":{"quant_method":"compressed-tensors","format":")"
            << format << R"(","config_groups":)" << groups << "}}";
        std::ofstream stream(root / "model.safetensors", std::ios::binary);
        write_scalar<std::uint64_t>(stream, header.size());
        stream << header;
        if (format == "pack-quantized") {
            write_scalar<std::int64_t>(stream, 1);
            write_scalar<std::int64_t>(stream, 32);
        }
        stream << std::string(20, '\0');
    };
    write(R"({"proj.weight_shape":{"dtype":"I64","shape":[2],"data_offsets":[0,16]},
              "proj.weight_packed":{"dtype":"I32","shape":[1,4],"data_offsets":[16,32]},
              "proj.weight_scale":{"dtype":"F32","shape":[1,1],"data_offsets":[32,36]}})",
          "pack-quantized", R"({"group_0":{"targets":["proj"],"weights":{
              "type":"int","num_bits":4,"strategy":"group","group_size":32}}})");
    {
        const tyloi::models::HfSource source(root);
        const auto* weight = source.find_tensor("proj.weight_packed");
        require(weight && weight->dtype == "GGUF_Q4_1" && weight->nbytes == 20, "packed INT4 group not applied");
    }
    const std::string group = R"({"targets":["Linear"],"weights":{
        "type":"float","num_bits":8,"strategy":"channel","symmetric":true}})";
    const auto write_fp8 = [&](std::string_view groups) {
        write(R"({"proj.weight":{"dtype":"F8_E4M3","shape":[1,16],"data_offsets":[0,16]},
                  "proj.weight_scale":{"dtype":"F32","shape":[1],"data_offsets":[16,20]}})",
              "float-quantized", groups);
    };
    for (const auto& groups : {R"({"group_0":{"targets":["ignored"]},"group_1":)" + group + "}", "[" + group + "]"}) {
        write_fp8(groups);
        const tyloi::models::HfSource source(root);
        const auto* weight = source.find_tensor("proj.weight");
        require(weight && weight->dtype == "FP8-E4M3-CHANNEL" && weight->nbytes == 44, "FP8 group not applied");
    }
    write_fp8(R"({"group_0":)" + group + R"(,"group_1":)" + group + "}");
    try {
        (void)tyloi::models::HfSource(root);
        throw std::runtime_error("ambiguous FP8 groups accepted");
    } catch (const std::invalid_argument& error) {
        require(std::string_view(error.what()) == "FP8 weight matches multiple quantization groups",
                "unexpected FP8 validation error");
    }
}

void write_hf_mxfp8(const std::filesystem::path& root) {
    std::filesystem::create_directories(root);
    std::ofstream(root / "config.json") << R"({"model_type":"qwen3_5"})";
    const std::string header =
        R"({"block128.weight":{"dtype":"F8_E4M3","shape":[128,128],"data_offsets":[0,16384]},"block128.scale":{"dtype":"F8_E8M0","shape":[1,1],"data_offsets":[16384,16385]},"block32.weight":{"dtype":"F8_E4M3","shape":[33,64],"data_offsets":[16385,18497]},"block32.scale":{"dtype":"F8_E8M0","shape":[2,2],"data_offsets":[18497,18501]},"row32.weight":{"dtype":"F8_E4M3","shape":[3,64],"data_offsets":[18501,18693]},"row32.scale":{"dtype":"F8_E8M0","shape":[3,2],"data_offsets":[18693,18699]}})";
    std::ofstream stream(root / "model.safetensors", std::ios::binary);
    write_scalar<std::uint64_t>(stream, header.size());
    stream.write(header.data(), static_cast<std::streamsize>(header.size()));
    const std::vector<char> payload(18699);
    stream.write(payload.data(), static_cast<std::streamsize>(payload.size()));
}

void write_hf_fp8_128(const std::filesystem::path& root, bool explicit_source_map = false) {
    std::filesystem::create_directories(root);
    std::ofstream(root / "config.json") << R"({"model_type":"qwen3_5"})";
    if (explicit_source_map) {
        std::filesystem::create_directories(root / ".mfq-assets" / "hf");
        std::ofstream(root / ".mfq-assets" / "hf" / "source_tensor_map.json")
            << R"({"schema":"mfq.hf-source-map","version":1,"canonical_to_source":{"model.block.0.linear_attention.gate.weight":"block.weight","model.block.0.linear_attention.gate.weight_scale":"block.weight_scale_inv"}})";
    }
    const std::string header =
        R"({"block.weight":{"dtype":"F8_E4M3","shape":[128,128],"data_offsets":[0,16384]},"block.weight_scale_inv":{"dtype":"BF16","shape":[1,1],"data_offsets":[16384,16386]}})";
    std::ofstream stream(root / "model.safetensors", std::ios::binary);
    write_scalar<std::uint64_t>(stream, header.size());
    stream.write(header.data(), static_cast<std::streamsize>(header.size()));
    std::array<char, 16384> values{};
    values.front() = 0x12;
    values.back() = 0x34;
    stream.write(values.data(), static_cast<std::streamsize>(values.size()));
    const std::array<char, 2> bf16_one = {static_cast<char>(0x80), static_cast<char>(0x3f)};
    stream.write(bf16_one.data(), static_cast<std::streamsize>(bf16_one.size()));
}

void require_bytes(const std::vector<std::byte>& bytes) {
    require(bytes.size() == 14, "unexpected tensor byte count");
    require(std::to_integer<unsigned char>(bytes[12]) == 0x12 && std::to_integer<unsigned char>(bytes[13]) == 0x34,
            "unexpected tensor bytes");
}

void write_shared_fixture(const std::filesystem::path& path, int index, std::string_view name,
                          std::string_view architecture = "test-shared") {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream stream(path, std::ios::binary);
    stream.write("MFQ1", 4);
    write_scalar<std::uint32_t>(stream, 2);
    write_string(stream, architecture);
    write_scalar<std::uint32_t>(stream, 4);
    for (const auto& field : std::vector<std::pair<std::string, std::string>>{{"split.no", std::to_string(index)},
                                                                              {"split.count", "3"},
                                                                              {"split.tensors.count", "3"},
                                                                              {"split.records.count", "3"}}) {
        write_string(stream, field.first);
        write_string(stream, field.second);
    }
    write_scalar<std::uint32_t>(stream, 1);
    write_string(stream, name);
    write_string(stream, "BF16");
    write_scalar<std::uint64_t>(stream, 14);
    write_scalar<std::uint32_t>(stream, 1);
    write_scalar<std::int64_t>(stream, 1);
    write_scalar<std::uint16_t>(stream, static_cast<std::uint16_t>(index + 10));
}

void test_shared_engram_shards(const std::filesystem::path& root, const std::string& suffix) {
    const std::string table_name = "model.block.1.associative_memory.embedding.weight";
    const auto shared = root / "Engram" / ("model-EW-Engram-MXFP8-00002-of-00003" + suffix);
    write_shared_fixture(shared, 1, table_name);
    const auto unrelated = root / "Engram" / ("other-EW-Engram-MXFP8-00002-of-00003" + suffix);
    write_shared_fixture(unrelated, 1, table_name);
    const auto shard = tyloi::weights::archive::read(shared);
    tyloi::models::check_engram(shard.path, shard.records);
    require(shard.path == std::filesystem::canonical(shared) && shard.records.size() == 1 &&
                shard.records.front().tensor.name == table_name,
            "explicit Engram archive read included unrelated model shards");
    const auto& record = shard.records.front();
    for (auto mode : {tyloi::io::FileReadMode::Buffered, tyloi::io::FileReadMode::Direct}) {
        tyloi::io::FileRangeReader reader(shard.path, mode);
        std::vector<std::byte> bytes(record.tensor.nbytes);
        reader.read(record.offset, bytes.data(), bytes.size());
        require(bytes.size() == 14 && std::to_integer<int>(bytes[12]) == 11, "explicit Engram shard read failed");
    }
    bool incomplete_rejected = false;
    try {
        tyloi::models::MfqSource incomplete(shared);
    } catch (const std::runtime_error&) {
        incomplete_rejected = true;
    }
    require(incomplete_rejected, "normal model loading accepted an Engram-only shard");
    for (const std::string precision : {"Q2.5", "Q3"}) {
        const auto first = root / precision / ("model-EW-" + precision + "-00001-of-00003" + suffix);
        const auto last = root / precision / ("model-EW-" + precision + "-00003-of-00003" + suffix);
        write_shared_fixture(first, 0, "model.token_embedding.weight");
        write_shared_fixture(last, 2, "model.output.weight");
        for (auto mode : {tyloi::io::FileReadMode::Buffered, tyloi::io::FileReadMode::Direct}) {
            tyloi::models::MfqSource source(last, mode);
            require(source.source_paths().size() == 3, "shared checkpoint lost shards");
            require(source.source_paths()[1] == std::filesystem::canonical(shared),
                    "shared table was copied or not resolved");
            const auto bytes = source.read(table_name);
            require(bytes.size() == 14 && std::to_integer<int>(bytes[12]) == 11,
                    "shared table read returned incorrect bytes");
        }
        const auto entrypoint = root / precision / ("model-EW-" + precision + suffix);
        std::filesystem::rename(first, entrypoint);
        for (const auto& entry : {entrypoint, last}) {
            tyloi::models::MfqSource source(entry);
            require(source.source_paths().size() == 3, "root entrypoint lost shards");
            require(source.source_paths()[0] == std::filesystem::canonical(entrypoint),
                    "root entrypoint was not resolved");
            require(source.source_paths()[1] == std::filesystem::canonical(shared),
                    "root entrypoint lost shared table");
        }
        write_shared_fixture(first, 0, "model.token_embedding.weight");
        bool duplicate_rejected = false;
        try {
            tyloi::models::MfqSource source(entrypoint);
        } catch (const std::runtime_error&) {
            duplicate_rejected = true;
        }
        require(duplicate_rejected, "ambiguous root entrypoint was accepted");
        std::filesystem::remove(first);
        std::filesystem::rename(entrypoint, first);
    }
    const auto first = root / "Q3" / ("model-EW-Q3-00001-of-00003" + suffix);
    auto rejects = [&] {
        try {
            tyloi::models::MfqSource source(first);
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    };
    const auto duplicate = root / "Engram" / ("model-EW-Engram-MXFP4-00002-of-00003" + suffix);
    write_shared_fixture(duplicate, 1, table_name);
    require(rejects(), "ambiguous shared table precision was guessed");
    std::filesystem::remove(duplicate);
    write_shared_fixture(shared, 1, "model.output.other.weight");
    require(rejects(), "shared filename allowed a non-table substitution");
    bool table_only_rejected = false;
    try {
        const auto invalid = tyloi::weights::archive::read(shared);
        tyloi::models::check_engram(invalid.path, invalid.records);
    } catch (const std::runtime_error&) {
        table_only_rejected = true;
    }
    require(table_only_rejected, "explicit Engram reader accepted non-table weights");
    write_shared_fixture(shared, 1, table_name, "wrong-architecture");
    require(rejects(), "shared table from incompatible architecture was accepted");
    std::filesystem::remove(shared);
    require(rejects(), "missing shared Engram table was accepted");
    const auto other_suffix = suffix == ".mfq" ? ".tq" : ".mfq";
    const auto other = root / "Engram" / (std::string("model-EW-Engram-MXFP8-00002-of-00003") + other_suffix);
    write_shared_fixture(other, 1, table_name);
    require(rejects(), "shared shards from different container suffixes were mixed");
    std::filesystem::remove(other);
    // An ordinary complete checkpoint remains loadable beside unusable tables.
    write_shared_fixture(root / "Q3" / ("model-EW-Q3-00002-of-00003" + suffix), 1, table_name);
    write_shared_fixture(shared, 1, "invalid.weight");
    tyloi::models::MfqSource legacy(first);
    require(legacy.source_paths()[1].parent_path().filename() == "Q3", "legacy shard was replaced");
}

void test_tinfer_assets(const std::filesystem::path& root) {
    const auto file = root / "tinfer-assets.tq";
    write_mfq(file, "model.token_embedding.weight", 1, "__tinfer_asset__/model_config.json");
    tyloi::models::MfqSource source(file);
    require(source.has_asset("__mfq_asset__/model_config.json"), "Tinfer config asset was not normalized");
    require(source.tensors().size() == 1, "Tinfer assets leaked into tensor enumeration");
    require(source.assets() == std::vector<std::string>{"__mfq_asset__/model_config.json"},
            "Tinfer asset list differs");
    require(source.read_asset("__mfq_asset__/model_config.json").size() > 0, "Tinfer asset read failed");
    require(source.header().metadata.at("runtime_assets").find("__tinfer_asset__/") == std::string::npos,
            "Tinfer manifest still references unnormalized asset records");
}

void test_tq_reserved_descriptor_bits() {
    std::vector<std::uint8_t> payload(64 + 8 + 8 + 32);
    std::memcpy(payload.data(), "RTRELL05", 8);
    tyloi::encoding::TqLayout::integer(payload.data() + 8, 5, 4);
    tyloi::encoding::TqLayout::integer(payload.data() + 12, 1, 4);
    tyloi::encoding::TqLayout::integer(payload.data() + 16, 256, 4);
    tyloi::encoding::TqLayout::integer(payload.data() + 24, 16, 4);
    tyloi::encoding::TqLayout::integer(payload.data() + 28, 32, 4);
    tyloi::encoding::TqRows rows(payload.size(), [&](auto offset, auto* output, auto bytes) {
        std::memcpy(output, payload.data() + offset, bytes);
    });
    require(rows.slice_rows(0, 1) == payload, "valid TQ row changed");
    for (const int bit : {35, 36, 37, 38, 39, 56, 63}) {
        tyloi::encoding::TqLayout::integer(payload.data() + 64, std::uint64_t(1) << bit, 8);
        bool rejected = false;
        try {
            rows.slice_rows(0, 1);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "reserved TQ descriptor bit was accepted");
    }
}

} // namespace

int main() {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = std::filesystem::temp_directory_path() / ("mfq-model-source-test-" + std::to_string(nonce));
    try {
        std::filesystem::create_directories(root);
        test_generated_assets();
        test_checkpoint_profile_identity();
        test_shared_engram_shards(root / "shared-mfq", ".mfq");
        test_shared_engram_shards(root / "shared-tq", ".tq");
        test_shared_engram_shards(root / "shared-tq-upper", ".TQ");
        test_tinfer_assets(root);
        test_tq_reserved_descriptor_bits();
        test_tq_archive_and_retired_formats(root);
        test_legacy_hf_config(root);
        test_compressed_tensors(root / "compressed-tensors");
        const auto mfq_path = root / "model.mfq";
        const auto legacy_mfq_path = root / "legacy-model.mfq";
        const auto legacy_gguf_path = root / "legacy-gguf-model.mfq";
        const auto hf_path = root / "hf";
        write_mfq(mfq_path);
        write_mfq(root / "mapped-large.mfq", "model.token_embedding.weight", 131072);
        write_mfq(legacy_mfq_path, "model.language_model.embed_tokens.weight");
        write_mfq(legacy_gguf_path, "token_embd.weight");
        write_hf(hf_path);
        write_hf_mxfp8(root / "hf-mxfp8");
        write_hf_fp8_128(root / "hf-fp8-128");
        write_hf_fp8_128(root / "hf-fp8-128-explicit", true);

        {
            tyloi::models::MfqSource mfq_source(mfq_path);
            tyloi::models::MfqSource legacy_mfq_source(legacy_mfq_path);
            tyloi::models::MfqSource legacy_gguf_source(legacy_gguf_path);
            tyloi::models::HfSource hf_source(hf_path);
            const tyloi::ModelSource& generic_hf = hf_source;
            require(!generic_hf.mapped_tensor_reader("model.token_embedding.weight"),
                    "unmapped source must advertise an empty mapped reader");
            require(!generic_hf.mapped_tensor_batch_reader("model.token_embedding.weight"),
                    "unmapped source must advertise an empty mapped batch reader");
            const auto opened_mfq = tyloi::open_model_source(mfq_path);
            const auto opened_hf = tyloi::open_model_source(hf_path);

            // The retained reader must outlive the source and preserve canonical
            // legacy-name binding, including strict tensor-relative bounds.
            auto retained = [&] {
                tyloi::models::MfqSource temporary(legacy_gguf_path);
                return temporary.tensor_reader("model.token_embedding.weight");
            }();
            std::vector<std::byte> retained_bytes(14);
            retained(0, retained_bytes.data(), retained_bytes.size());
            require_bytes(retained_bytes);
            bool range_rejected = false;
            try {
                retained(13, retained_bytes.data(), 2);
            } catch (const std::out_of_range&) {
                range_rejected = true;
            }
            require(range_rejected, "retained reader accepted out-of-range bytes");
            retained = {}; // Close the independently owned file before cleanup.

            for (auto mode : {tyloi::io::FileReadMode::Buffered, tyloi::io::FileReadMode::Direct}) {
                auto batch = [&] {
                    tyloi::models::MfqSource temporary(legacy_gguf_path, mode);
                    return temporary.tensor_batch_reader("model.token_embedding.weight");
                }();
                require(bool(batch), "retained source is missing its batch reader");
                std::vector<std::byte> actual(14);
                batch({{8, actual.data() + 8, 6}, {0, actual.data(), 5}, {5, actual.data() + 5, 3}});
                require_bytes(actual);
                bool rejected = false;
                try {
                    batch({{13, actual.data(), 2}});
                } catch (const std::out_of_range&) {
                    rejected = true;
                }
                require(rejected, "batched reader accepted bytes beyond the canonical tensor");
            }

            {
                auto mapped = [&] {
                    tyloi::models::MfqSource temporary(legacy_gguf_path);
                    return temporary.mapped_tensor_reader("model.token_embedding.weight");
                }();
                std::vector<std::byte> all(14);
                mapped(0, all.data(), all.size());
                require_bytes(all);
                const auto view = [&] {
                    const tyloi::models::HfSource temporary(hf_path);
                    constexpr std::string_view name = "model.token_embedding.weight";
                    require(!temporary.tensor_file_range_at(name, 11, 3), "file interval crosses the virtual header");
                    const auto range = temporary.tensor_file_range_at(name, 12, 2);
                    require(range && range->nbytes == 2, "tensor has no retained file interval");
                    return tyloi::weights::mapped_tensor_data(range->path, range->offset, range->nbytes);
                }();
                tyloi::weights::release_mapped_tensor_pages();
                require(view && std::equal(all.begin() + 12, all.end(), view.get()),
                        "read-only file view lost its offset or backing owner");
                for (std::size_t offset = 0; offset <= all.size(); ++offset)
                    for (std::size_t count = 0; count <= all.size() - offset; ++count) {
                        std::vector<std::byte> part(count);
                        mapped(offset, part.data(), count);
                        require(std::equal(part.begin(), part.end(), all.begin() + offset),
                                "mapped reader slice differs");
                    }
                mapped(14, nullptr, 0);
                int rejected = 0;
                try {
                    mapped(13, all.data(), 2);
                } catch (const std::out_of_range&) {
                    ++rejected;
                }
                try {
                    mapped(UINT64_MAX, all.data(), 1);
                } catch (const std::out_of_range&) {
                    ++rejected;
                }
                try {
                    mapped(0, nullptr, 1);
                } catch (const std::invalid_argument&) {
                    ++rejected;
                }
                require(rejected == 3, "mapped reader boundary guards failed");
                std::vector<std::future<void>> readers;
                for (int worker = 0; worker < 8; ++worker)
                    readers.push_back(std::async(std::launch::async, [mapped] {
                        for (int i = 0; i < 64; ++i) {
                            std::vector<std::byte> bytes(14);
                            mapped(0, bytes.data(), bytes.size());
                            require_bytes(bytes);
                        }
                    }));
                for (auto& worker : readers)
                    worker.get();
            }
            {
                tyloi::models::MfqSource large(root / "mapped-large.mfq");
                auto ordinary = large.tensor_reader("model.token_embedding.weight");
                const tyloi::ModelSource& generic = large;
                auto mapped = generic.mapped_tensor_reader("model.token_embedding.weight");
                for (std::size_t offset : {0u, 4093u, 65521u, 65536u, 131071u, 262143u}) {
                    const auto count = std::min<std::size_t>(67, 262156 - offset);
                    std::vector<std::byte> expected(count), actual(count);
                    ordinary(offset, expected.data(), count);
                    mapped(offset, actual.data(), count);
                    require(actual == expected, "mapped tensor crossing page/granularity boundary differs");
                }
                require(tyloi::weights::release_mapped_tensor_pages() > 0,
                        "mapped source trim did not retain any live reader");
                std::vector<std::byte> expected(8197), actual(8197);
                ordinary(65521, expected.data(), expected.size());
                mapped(65521, actual.data(), actual.size());
                require(actual == expected, "mapped reader changed after releasing clean source pages");
            }

            {
                auto batch = [&] {
                    tyloi::models::MfqSource temporary(legacy_gguf_path);
                    return temporary.mapped_tensor_batch_reader("model.token_embedding.weight");
                }();
                require(bool(batch), "retained mapped batch reader missing");
                std::vector<std::byte> actual(14);
                {
                    tyloi::weights::MappedPrefetchScope prefetch(true);
                    batch({{8, actual.data() + 8, 6},
                           {0, actual.data(), 5},
                           {5, actual.data() + 5, 3},
                           {14, nullptr, 0}});
                }
                require_bytes(actual);
                batch({});
                for (const auto bad : std::vector<tyloi::encoding::ReadSpan>{
                         {13, actual.data(), 2}, {UINT64_MAX, actual.data(), 0}, {0, nullptr, 1}}) {
                    std::fill(actual.begin(), actual.end(), std::byte{0x7f});
                    bool rejected = false;
                    try {
                        batch({{0, actual.data(), 1}, bad});
                    } catch (const std::exception&) {
                        rejected = true;
                    }
                    require(rejected &&
                                std::all_of(actual.begin(), actual.end(), [](auto x) { return x == std::byte{0x7f}; }),
                            "mapped batch must reject all bad ranges before writing");
                }
                std::vector<std::future<void>> readers;
                for (int worker = 0; worker < 8; ++worker)
                    readers.push_back(std::async(std::launch::async, [batch] {
                        tyloi::weights::MappedPrefetchScope transient(false, true);
                        for (int i = 0; i < 32; ++i) {
                            std::vector<std::byte> bytes(14);
                            batch({{7, bytes.data() + 7, 7}, {0, bytes.data(), 7}});
                            require_bytes(bytes);
                        }
                    }));
                for (auto& worker : readers)
                    worker.get();
                auto large_batch = [&] {
                    tyloi::models::MfqSource temporary(root / "mapped-large.mfq");
                    return temporary.mapped_tensor_batch_reader("model.token_embedding.weight");
                }();
                tyloi::models::MfqSource large(root / "mapped-large.mfq");
                const auto expected = large.read("model.token_embedding.weight");
                constexpr size_t count = 4357, width = 67;
                std::vector<std::byte> received(count * width);
                std::vector<tyloi::encoding::ReadSpan> spans;
                for (size_t i = 0; i < count; ++i)
                    spans.push_back({(i * 4093) % (expected.size() - width + 1), received.data() + i * width, width});
                {
                    tyloi::weights::MappedPrefetchScope transient(true, true);
                    large_batch(spans);
                }
                require(tyloi::weights::release_mapped_tensor_pages() > 0,
                        "mapped batch trim lost its independent owner");
                std::fill(received.begin(), received.end(), std::byte{0});
                large_batch(spans);
                for (const auto& span : spans)
                    require(std::equal(span.destination, span.destination + span.size, expected.begin() + span.offset),
                            "mapped batch across pages/prefetch chunks differs");
                auto sparse = std::vector<tyloi::encoding::ReadSpan>(spans.begin(), spans.begin() + 64);
                std::reverse(sparse.begin(), sparse.end());
                sparse.push_back(sparse.front());
                sparse.push_back({0, nullptr, 0});
                for (int repeat = 0; repeat < 2; ++repeat) {
                    std::fill(received.begin(), received.end(), std::byte{0});
                    tyloi::weights::MappedPrefetchScope transient(false, true);
                    large_batch(sparse);
                    for (const auto& span : sparse)
                        if (span.size)
                            require(std::equal(span.destination, span.destination + span.size,
                                               expected.begin() + span.offset),
                                    "sparse mapped page release changed reread data");
                }
            }

            {
                tyloi::models::MfqSource direct(legacy_gguf_path, tyloi::io::FileReadMode::Direct);
                require(direct.supports_parallel_tensor_reads(), "direct source refused independent reads");
                tyloi::models::MfqSource buffered(legacy_gguf_path, tyloi::io::FileReadMode::Buffered);
                require(!buffered.supports_parallel_tensor_reads(), "seek-based source advertised parallel reads");
                require_bytes(direct.read("model.token_embedding.weight"));
                require(tyloi::models::config_json(direct) == tyloi::models::config_json(legacy_gguf_source),
                        "direct assets differ");
                const auto stats = direct.file_read_stats();
                require(stats.mode == tyloi::io::FileReadMode::Direct && stats.files == 1 && stats.calls > 0 &&
                            stats.staging_bytes == 0 && stats.errors == 0,
                        "direct model source accounting differs");
                auto direct_retained = [&] {
                    tyloi::models::MfqSource temporary(legacy_gguf_path, tyloi::io::FileReadMode::Direct);
                    return temporary.tensor_reader("model.token_embedding.weight");
                }();
                direct_retained(0, retained_bytes.data(), retained_bytes.size());
                require_bytes(retained_bytes);
                range_rejected = false;
                try {
                    direct_retained(13, retained_bytes.data(), 2);
                } catch (const std::out_of_range&) {
                    range_rejected = true;
                }
                require(range_rejected, "direct retained reader accepted out-of-range bytes");
            }

            require(mfq_source.tensors().size() == 1, "MFQ assets leaked into tensor enumeration");
            require(legacy_mfq_source.find_tensor("model.token_embedding.weight") != nullptr &&
                        legacy_mfq_source.find_tensor("model.language_model.embed_tokens.weight") == nullptr,
                    "legacy MFQ tensor name was not canonicalized");
            require_bytes(legacy_mfq_source.read("model.token_embedding.weight"));
            const auto gguf_layout = legacy_gguf_source.tensor_layout();
            require(legacy_gguf_source.find_tensor("model.token_embedding.weight") &&
                        !legacy_gguf_source.find_tensor("token_embd.weight") && gguf_layout.norm_weight_offset == 0.0 &&
                        !gguf_layout.linear_attention_a_is_log && gguf_layout.qwen_gdn_gguf_layout,
                    "legacy MFQ tensor layout was not preserved");
            require_bytes(legacy_gguf_source.read("model.token_embedding.weight"));

            for (const tyloi::ModelSource* source :
                 std::vector<const tyloi::ModelSource*>{opened_mfq.get(), opened_hf.get()}) {
                const auto* tensor = source->find_tensor("model.token_embedding.weight");
                require(tensor != nullptr, "canonical tensor is missing");
                require(tensor->dtype == "BF16" && tensor->nbytes == 14,
                        "canonical tensor metadata differs by source format");
                require_bytes(source->read("model.token_embedding.weight"));
                std::byte ignored{};
                source->read_range_into("model.token_embedding.weight", 2, &ignored, 0);
                require(tyloi::models::graph(*source).backbone == "qwen3_5", "model graph differs by source format");
                require(tyloi::models::config_json(*source) == R"({"model_type":"qwen3_5"})",
                        "model config differs by source format");
            }
            require(!mfq_source.find_tensor("__mfq_asset__/model_graph.json"),
                    "MFQ graph asset is exposed as a tensor");
            require(!mfq_source.has_asset("__mfq_asset__/model_graph.json"),
                    "legacy MFQ unexpectedly has a stored graph");
            require(mfq_source.has_asset("__mfq_asset__/model_config.json"), "MFQ config asset is missing");
            require(hf_source.has_asset("__mfq_asset__/model_graph.json"), "HF graph asset is missing");
            require(hf_source.find_tensor("model.token_embedding.weight")->shape ==
                        std::optional<std::vector<std::int64_t>>({1}),
                    "HF tensor shape was lost");
            const auto dense_cross = hf_source.read("model.token_embedding.weight", 11, 3);
            require(dense_cross.size() == 3 && std::to_integer<unsigned char>(dense_cross[1]) == 0x12 &&
                        std::to_integer<unsigned char>(dense_cross[2]) == 0x34,
                    "dense segmented range read is invalid");
            const auto* mx = hf_source.find_tensor("model.blocks.0.mlp.experts.0.gate.weight");
            require(mx != nullptr && mx->dtype == "MXFP4" && mx->nbytes == 73, "native MX view was not synthesized");
            const auto mx_bytes = hf_source.read(mx->name);
            require(mx_bytes.size() == 73 && std::to_integer<char>(mx_bytes[0]) == 'M' &&
                        std::to_integer<char>(mx_bytes[3]) == '1' &&
                        std::to_integer<unsigned char>(mx_bytes[56]) == 0x45 &&
                        std::to_integer<unsigned char>(mx_bytes.back()) == 0x7f,
                    "native MX payload is invalid");
            const auto mx_cross = hf_source.read(mx->name, 55, 2);
            require(mx_cross.size() == 2 && std::to_integer<unsigned char>(mx_cross[1]) == 0x45,
                    "native MX segmented range read is invalid");
            const auto* mfe = hf_source.find_tensor("model.blocks.0.mlp.experts.gate.weight");
            require(mfe != nullptr && mfe->dtype == "NATIVE-EXPERTS" && mfe->nbytes == 232,
                    "native expert matrix view was not synthesized");
            const auto mfe_bytes = hf_source.read(mfe->name);
            require(mfe_bytes.size() == 232 && std::to_integer<char>(mfe_bytes[0]) == 'M' &&
                        std::to_integer<char>(mfe_bytes[3]) == '1',
                    "virtual MFE payload is invalid");

            tyloi::models::HfSource fp8_128_source(root / "hf-fp8-128");
            const auto* fp8_128 = fp8_128_source.find_tensor("block.weight");
            require(fp8_128 != nullptr && fp8_128->dtype == "FP8-E4M3-BLOCK128" &&
                        fp8_128->stored_dtype == "FP8-E4M3-BLOCK128" && fp8_128->nbytes == 16734,
                    "native block FP8 was not exposed as lossless FP8-E4M3-BLOCK128");
            require(fp8_128_source.find_tensor("block.weight_scale_inv") == nullptr,
                    "consumed block FP8 scale leaked into tensor enumeration");
            const auto fp8_128_bytes = fp8_128_source.read(fp8_128->name);
            const auto fp8_128_layout = tyloi::encoding::fp8sq::parse(
                fp8_128->dtype, reinterpret_cast<const std::uint8_t*>(fp8_128_bytes.data()), fp8_128_bytes.size());
            const auto fp8_128_rows = tyloi::encoding::fp8sq::row_metadata(
                reinterpret_cast<const std::uint8_t*>(fp8_128_bytes.data()), fp8_128_layout);
            require(
                fp8_128_layout.outputs == 128 && fp8_128_layout.width == 128 && fp8_128_layout.block_rows == 128 &&
                    fp8_128_layout.block_columns == 128 &&
                    fp8_128_layout.scale_kind == tyloi::encoding::fp8sq::ScaleKind::Bf16 &&
                    std::all_of(fp8_128_rows.q.begin(), fp8_128_rows.q.end(), [](std::uint8_t q) { return q == 8; }) &&
                    std::to_integer<unsigned char>(fp8_128_bytes[fp8_128_layout.symbols]) == 0x12 &&
                    std::to_integer<unsigned char>(fp8_128_bytes[fp8_128_layout.scales - 1]) == 0x34 &&
                    std::to_integer<unsigned char>(fp8_128_bytes[fp8_128_layout.scales]) == 0x80 &&
                    std::to_integer<unsigned char>(fp8_128_bytes[fp8_128_layout.scales + 1]) == 0x3f,
                "lossless FP8-E4M3-BLOCK128 payload differs from HF source bytes");

            tyloi::models::HfSource fp8_128_explicit_source(root / "hf-fp8-128-explicit");
            const auto* fp8_128_explicit =
                fp8_128_explicit_source.find_tensor("model.block.0.linear_attention.gate.weight");
            require(fp8_128_explicit != nullptr && fp8_128_explicit->dtype == "FP8-E4M3-BLOCK128" &&
                        fp8_128_explicit->stored_dtype == "FP8-E4M3-BLOCK128" && fp8_128_explicit->nbytes == 16734,
                    "explicit HF source map did not bind block FP8 scale");
            require(fp8_128_explicit_source.find_tensor("model.block.0.linear_attention.gate.weight_scale") == nullptr,
                    "explicit block FP8 scale leaked into tensor enumeration");

            tyloi::models::HfSource mxfp8_source(root / "hf-mxfp8");
            for (const auto& [name, nbytes] : std::array<std::pair<const char*, std::uint64_t>, 3>{{
                     {"block128.weight", 16441},
                     {"block32.weight", 2172},
                     {"row32.weight", 254},
                 }}) {
                const auto* tensor = mxfp8_source.find_tensor(name);
                require(tensor != nullptr && tensor->dtype == "MXFP8" && tensor->nbytes == nbytes,
                        "valid native MXFP8 geometry was rejected");
            }

            bool rejected = false;
            try {
                static_cast<void>(hf_source.read("model.token_embedding.weight", 13, 2));
            } catch (const std::out_of_range&) {
                rejected = true;
            }
            require(rejected, "out-of-range tensor read was accepted");
        } // Close all source file handles before Windows fixture cleanup.

        std::filesystem::remove_all(root);
        std::cout << "model source parity passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::filesystem::remove_all(root);
        std::cerr << "model source parity failed: " << error.what() << '\n';
        return 1;
    }
}
