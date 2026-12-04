// ModelCatalog discovery for the file formats TyloInfer actually loads.
#include "models/catalog.h"
#include "engine/weights/encoding/format_features.h"

#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using tyloi::server::ModelCatalog;

namespace {

void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

template <typename T> void write_scalar(std::ofstream& stream, T value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void write_name(std::ofstream& stream, const std::string& value) {
    write_scalar(stream, static_cast<std::uint32_t>(value.size()));
    stream.write(value.data(), static_cast<std::streamsize>(value.size()));
}

// A minimal MFQ1 container; .tq and .mfq share this layout.
void write_container(const fs::path& path, const std::string& dtype = "BF16") {
    const std::string config = R"({"model_type":"qwen3_5","max_position_embeddings":8192})";
    std::ofstream stream(path, std::ios::binary);
    stream.write("MFQ1", 4);
    write_scalar<std::uint32_t>(stream, 2);
    write_name(stream, "qwen3_5");
    write_scalar<std::uint32_t>(stream, 0);
    write_scalar<std::uint32_t>(stream, 2);
    write_name(stream, "model.token_embedding.weight");
    write_name(stream, dtype);
    write_scalar<std::uint64_t>(stream, 14);
    write_name(stream, "__mfq_asset__/model_config.json");
    write_name(stream, "BLOB");
    write_scalar<std::uint64_t>(stream, config.size());
    write_scalar<std::uint32_t>(stream, 1);
    write_scalar<std::int64_t>(stream, 1);
    write_scalar<std::uint16_t>(stream, 0);
    stream << config;
    require(stream.good(), "container fixture write failed");
}

void write_gguf(const fs::path& path, const char* tensor, int split_no = 0, int split_count = 1,
        bool dspark = false) {
    // gguf_add_tensor keeps pointers into the ggml buffer, so both stay alive until the write.
    auto* tensors = ggml_init({1 << 20, nullptr, false});
    require(tensors != nullptr, "ggml init failed");
    auto* gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", dspark ? "dflash" : "qwen35");
    gguf_set_val_u32(gguf, "qwen35.embedding_length", 256);
    gguf_set_val_u32(gguf, "qwen35.feed_forward_length", 512);
    gguf_set_val_u32(gguf, "qwen35.attention.head_count", 2);
    gguf_set_val_u32(gguf, "qwen35.attention.head_count_kv", 1);
    gguf_set_val_u32(gguf, "qwen35.block_count", 1);
    if (split_count > 1) {
        gguf_set_val_u16(gguf, "split.count", std::uint16_t(split_count));
        gguf_set_val_u16(gguf, "split.no", std::uint16_t(split_no));
    }
    auto* norm = ggml_new_tensor_1d(tensors, GGML_TYPE_F32, 256);
    ggml_set_name(norm, tensor);
    std::memset(norm->data, 3, ggml_nbytes(norm));
    gguf_add_tensor(gguf, norm);
    if (dspark) {
        auto* markov = ggml_new_tensor_1d(tensors, GGML_TYPE_F32, 256);
        ggml_set_name(markov, "markov_w1.weight");
        std::memset(markov->data, 0, ggml_nbytes(markov));
        gguf_add_tensor(gguf, markov);
    }
    require(gguf_write_to_file(gguf, path.string().c_str(), false), "GGUF fixture write failed");
    gguf_free(gguf);
    ggml_free(tensors);
}

void write_hf_draft(const fs::path& path, const char* config, const char* tensor) {
    fs::create_directories(path);
    std::ofstream(path / "config.json") << config;
    const auto header = std::string("{\"") + tensor +
        "\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}";
    std::ofstream weights(path / "model.safetensors", std::ios::binary);
    write_scalar(weights, std::uint64_t(header.size()));
    weights << header;
    write_scalar(weights, std::uint16_t{0});
    require(weights.good(), "draft fixture write failed");
}

const ModelCatalog::Artifact* find(const std::vector<ModelCatalog::Artifact>& artifacts, const std::string& name) {
    const auto found = std::find_if(artifacts.begin(), artifacts.end(),
        [&](const auto& item) { return item.name == name; });
    return found == artifacts.end() ? nullptr : &*found;
}

} // namespace

int main() {
    const auto root = fs::temp_directory_path() /
        ("tinfer-catalog-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto models = root / "models";
    fs::create_directories(models);
    int failures = 0;
    try {
        write_container(models / "alpha.tq");
        write_container(models / "unsupported.tq", "TEST_UNSUPPORTED_FORMAT");
        // Format rejection happens while reading the record table, before
        // tensor payload decoding. Exercise an explicitly disabled MFQ dtype.
        write_container(models / "disabled.tq", "NINT");
        write_container(models / "retired.mfq", "NINT");
        std::ofstream(models / "broken.tq", std::ios::binary) << "MFQ1";
        write_gguf(models / "beta.gguf", "output_norm.weight");
        write_gguf(models / "ple-table.gguf", "per_layer_token_embd.weight");
        write_gguf(models / "dspark.gguf", "dspark_fuse.weight", 0, 1, true);
        write_gguf(models / "split-00001-of-00002.gguf", "output_norm.weight", 0, 2);
        write_hf_draft(models / "dfly-weights",
            R"({"model_type":"hy_v4_flash","dfly_num_hidden_layers":1})", "model.dfly_layers.0.input_layernorm.weight");
        write_hf_draft(models / "dflash-weights",
            R"({"model_type":"qwen3_5","dflash_config":{"target_model_name_or_path":"example/target"}})",
            "model.norm.weight");

        ModelCatalog catalog({models});
        auto artifacts = catalog.list(true);
        const auto* alpha = find(artifacts, "alpha");
        require(alpha && alpha->format == "tq" && alpha->complete && alpha->shard_count == 1,
            "TQ artifact discovery failed");
        const auto* unsupported = find(artifacts, "unsupported");
        require(unsupported && !unsupported->complete &&
                unsupported->error == "this build does not support tensor format TEST_UNSUPPORTED_FORMAT",
            "unsupported tensor format was reported as corrupt model metadata");
        {
            const auto* disabled = find(artifacts, "disabled");
            require(disabled && !disabled->complete &&
                    disabled->error == "this build does not support tensor format NINT",
                "disabled MFQ build support was reported as corrupt model metadata");
        }
        require(find(artifacts, "retired") == nullptr,
            "retired MFQ files must not appear as loadable checkpoints");
        const auto* broken = find(artifacts, "broken");
        require(broken && !broken->complete && broken->error == "model metadata is invalid or incomplete",
            "malformed metadata lost its existing error classification");
        const auto* beta = find(artifacts, "beta");
        require(beta && beta->format == "gguf" && beta->complete && beta->architecture == "qwen35",
            "GGUF artifact discovery failed");
        require(find(artifacts, "ple-table") == nullptr,
            "a GGUF that only holds PLE tables is listed as a standalone model");
        const auto* dfly = find(artifacts, "dfly-weights");
        require(dfly && dfly->complete && dfly->asset_kind == "dflash2" && dfly->architecture == "dfly2" &&
            dfly->dflash2_target == "Hy4 Flash", "DFly2 was not discovered as a registered draft");
        const auto* dflash = find(artifacts, "dflash-weights");
        require(dflash && dflash->complete && dflash->asset_kind == "dflash2" && dflash->architecture == "dflash2" &&
            dflash->dflash2_target == "target", "DFlash2 target metadata was not discovered");
        const auto* dspark = find(artifacts, "dspark");
        require(dspark && dspark->complete && dspark->asset_kind == "dflash2" && dspark->architecture == "dspark" &&
            dspark->dflash2_target == "Inkling2 Mini", "Inkling DSpark was not discovered as a registered draft");
        const auto* split = find(artifacts, "split");
        require(split && split->format == "gguf" && !split->complete && split->missing_shards == 1,
            "incomplete GGUF shard set is not reported");

        write_gguf(models / "split-00002-of-00002.gguf", "blk.0.attn_norm.weight", 1, 2);
        artifacts = catalog.list(true);
        split = find(artifacts, "split");
        require(split && split->complete && split->shard_count == 2 && split->missing_shards == 0,
            "complete GGUF shard set is not reported");

        const auto external = root / "downloaded";
        fs::create_directories(external);
        write_container(external / "gamma.tq");
        const auto registered = catalog.register_directory(ModelCatalog::DirectorySource{{}, external});
        require(registered.size() == 1 && registered.front().name == "gamma",
            "directory registration returned the wrong artifacts");
        require(fs::is_regular_file(models / ".tq-files.json"), "registration index was not written");
        // The index keeps an out-of-root artifact visible across later root-only scans.
        artifacts = catalog.list(true);
        const auto* gamma = find(artifacts, "gamma");
        require(gamma && gamma->format == "tq" && gamma->complete, "registered artifact was not kept");
    } catch (const std::exception& error) {
        ++failures;
        std::cerr << "model catalog test failed: " << error.what() << '\n';
    }
    std::error_code ignored;
    fs::remove_all(root, ignored);
    return failures == 0 ? 0 : 1;
}
