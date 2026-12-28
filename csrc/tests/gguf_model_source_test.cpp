#include "gguf_model_source_cases.h"
#include "engine/models/source/gguf_source.h"
#include "engine/io/path.h"
#include "engine/models/source/model_config.h"
#include "engine/tensor/encoding/ggml/include/ggml.h"
#include "engine/tensor/encoding/ggml/include/gguf.h"
#include "engine/weights/source/formats.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <array>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <map>
#include <sstream>

namespace {
std::vector<std::byte> read_tensor(const tyloi::ModelSource& source, std::string_view name) {
    const auto* meta = source.find_tensor(name);
    if (!meta)
        throw std::runtime_error("missing tensor " + std::string(name));
    std::vector<std::byte> bytes(meta->nbytes);
    source.read_range_into(name, 0, bytes.data(), bytes.size());
    return bytes;
}
} // namespace

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
void batched_tensor_reads(const tyloi::ModelSource& source) {
    for (const auto& tensor : source.tensors()) {
        const auto read = source.tensor_batch_reader(tensor.name);
        const auto expected = source.read(tensor.name);
        std::vector<std::byte> actual(expected.size(), std::byte{0x5a});
        const auto half = actual.size() / 2;
        read({{half, actual.empty() ? nullptr : actual.data() + half, actual.size() - half},
              {0, actual.data(), half},
              {tensor.nbytes, nullptr, 0}});
        require(actual == expected, "batched GGUF tensor reads changed bytes");
        read({});
        if (tensor.nbytes >= 32) {
            std::array<std::byte, 32> aliased{}, reference{};
            std::memcpy(reference.data(), expected.data() + 1, 19);
            std::memcpy(reference.data() + 7, expected.data() + 3, 15);
            read({{1, aliased.data(), 19}, {3, aliased.data() + 7, 15}});
            require(aliased == reference, "batched GGUF reads changed overlapping destination order");
        }
        if (!tensor.nbytes)
            continue;
        for (const auto bad : {tyloi::ReadSpan{tensor.nbytes, actual.data(), 1}, tyloi::ReadSpan{0, nullptr, 1}}) {
            std::byte unchanged{0x5a};
            bool rejected = false;
            try {
                read({{0, &unchanged, 1}, bad});
            } catch (const std::exception&) {
                rejected = true;
            }
            require(rejected && unchanged == std::byte{0x5a},
                    "batched GGUF read failed to validate every range before writing");
        }
    }
    bool missing = false;
    try {
        (void)source.tensor_batch_reader("missing-batch-tensor");
    } catch (const std::out_of_range&) {
        missing = true;
    }
    require(missing, "batch reader accepted a missing GGUF tensor");
}

struct MirrorSetting {
    std::string previous;
    bool present = false;
    explicit MirrorSetting(const std::filesystem::path& directory) {
        if (const auto* value = std::getenv("TYLOINFER_MODEL_MIRROR_DIRS")) {
            present = true;
            previous = value;
        }
        set(directory.string().c_str());
    }
    static void set(const char* value) {
#if defined(_WIN32)
        _putenv_s("TYLOINFER_MODEL_MIRROR_DIRS", value ? value : "");
#else
        if (value)
            setenv("TYLOINFER_MODEL_MIRROR_DIRS", value, 1);
        else
            unsetenv("TYLOINFER_MODEL_MIRROR_DIRS");
#endif
    }
    ~MirrorSetting() { set(present ? previous.c_str() : nullptr); }
};

void raw_part_source(const std::filesystem::path& path, const std::vector<std::filesystem::path>& companions = {},
                     std::size_t first_cut = 37, int count = 4, int width = 2) {
    std::ifstream input(path, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    const tyloi::models::GgufSource complete(path, companions);
    batched_tensor_reads(complete);
    std::vector<std::size_t> cuts{0, first_cut, bytes.size() / 2 + 3, bytes.size() - 7, bytes.size()};
    if (count != 4) {
        cuts = {0, first_cut};
        for (int i = 2; i <= count; ++i)
            cuts.push_back(first_cut + (bytes.size() - first_cut) * (i - 1) / (count - 1));
    }
    std::vector<std::filesystem::path> parts;
    for (std::size_t i = 1; i < cuts.size(); ++i) {
        std::ostringstream name;
        name << path.filename().string() << ".part-" << std::setfill('0') << std::setw(width) << i << "-of-"
             << std::setw(width) << count;
        parts.push_back(path.parent_path() / name.str());
        std::ofstream output(parts.back(), std::ios::binary);
        output.write(bytes.data() + cuts[i - 1], cuts[i] - cuts[i - 1]);
    }
    require(!tyloi::is_gguf_file(path.parent_path() / "bad.gguf.part-00-of-04"),
            "invalid raw part number was recognized");
    for (const auto& selected : {parts.front(), parts.back()}) {
        require(tyloi::is_gguf_file(selected), "noninitial raw GGUF part not recognized");
        const std::shared_ptr<const tyloi::ModelSource> source =
            companions.empty() ? tyloi::open_model_source(selected)
                               : std::make_shared<tyloi::models::GgufSource>(selected, companions);
        require(source->architecture() == complete.architecture() && source->metadata() == complete.metadata() &&
                    source->tensors().size() == complete.tensors().size(),
                "raw parts changed model metadata");
        require(source->source_paths().size() == parts.size() + companions.size(), "raw parts source paths missing");
        batched_tensor_reads(*source);
        const auto io = source->file_read_stats();
        require(io.files == source->source_paths().size() && io.logical_bytes > 0,
                "GGUF raw parts are missing from source file telemetry");
        for (const auto& tensor : complete.tensors()) {
            const auto expected = complete.read(tensor.name);
            require(source->read(tensor.name) == expected, "raw part tensor bytes changed");
            const auto original_range = complete.tensor_file_range(tensor.name);
            if (original_range && original_range->path == path)
                require(!source->tensor_file_range(tensor.name),
                        "raw part tensor exposed a false contiguous file range");
            std::vector<std::byte> actual(expected.size()), tail(13);
            source->tensor_batch_reader(tensor.name)({{uint64_t(expected.size() - 13), tail.data(), tail.size()},
                                                      {0, actual.data(), actual.size()},
                                                      {tensor.nbytes, nullptr, 0}});
            require(actual == expected && std::equal(tail.begin(), tail.end(), expected.end() - 13),
                    "raw part batch read changed bytes");
        }
        for (const auto& asset : complete.assets())
            require(source->read_asset(asset) == complete.read_asset(asset), "raw parts changed tokenizer or assets");
    }
    tyloi::ModelSource::TensorReader retained;
    tyloi::ModelSource::TensorBatchReader retained_batch;
    std::vector<std::byte> expected;
    {
        const tyloi::models::GgufSource source(parts.back(), companions);
        const auto name = source.tensors().front().name;
        expected = source.read(name);
        retained = source.tensor_reader(name);
        retained_batch = source.tensor_batch_reader(name);
    }
    std::vector<std::byte> actual(expected.size());
    retained(0, actual.data(), actual.size());
    require(actual == expected, "retained raw part reader expired");
    const auto hidden = parts[1].string() + ".missing";
    std::filesystem::rename(parts[1], hidden);
    retained(0, actual.data(), actual.size());
    require(actual == expected, "retained raw part reader changed after rename");
    std::fill(actual.begin(), actual.end(), std::byte{0});
    retained_batch({{0, actual.data(), actual.size()}});
    require(actual == expected, "batch reader expired or reopened a renamed source");
    bool missing = false;
    try {
        tyloi::models::GgufSource invalid(parts.front(), companions);
    } catch (const std::runtime_error&) {
        missing = true;
    }
    require(missing, "incomplete raw GGUF parts accepted");
    std::filesystem::rename(hidden, parts[1]);
    std::filesystem::resize_file(parts[2], 1);
    bool truncated = false;
    try {
        tyloi::models::GgufSource invalid(parts.front(), companions);
    } catch (const std::runtime_error&) {
        truncated = true;
    }
    require(truncated, "truncated raw GGUF payload accepted");
}

void gyro_layout() {
    static const uint16_t codebook[]{
#include "engine/tensor/encoding/gyro/codebook_f16.inc"
    };
    for (const auto type : {GGML_TYPE_TQ2_T, GGML_TYPE_TQK4, GGML_TYPE_TQK5, GGML_TYPE_TQK6, GGML_TYPE_TQK7,
                            GGML_TYPE_TQP5, GGML_TYPE_TQP6, GGML_TYPE_TQP7}) {
        const int bits = type == GGML_TYPE_TQ2_T                            ? 8
                         : type == GGML_TYPE_TQK4                           ? 4
                         : type == GGML_TYPE_TQK5 || type == GGML_TYPE_TQP5 ? 5
                         : type == GGML_TYPE_TQK6 || type == GGML_TYPE_TQP6 ? 6
                                                                            : 7;
        const int steps = type >= GGML_TYPE_TQP5 && type <= GGML_TYPE_TQP7 ? 64 : 32;
        const int length = steps * bits / 8;
        require(ggml_type_size(type) == std::size_t(length + 2) && ggml_blck_size(type) == 128,
                "Gyro block layout differs from its specification");
        std::vector<uint8_t> bytes((length + 2) * 2);
        std::vector<float> expected(256), actual(256);
        for (int b = 0; b < 2; ++b) {
            const float scale = b ? -2.f : .5f;
            const auto half = ggml_fp32_to_fp16(scale);
            auto* block = bytes.data() + b * (length + 2);
            std::memcpy(block, &half, 2);
            for (int j = 0; j < length; ++j)
                block[2 + j] = uint8_t(j * 37 + b * 19 + 3);
            for (int t = 0; t < steps; ++t) {
                uint32_t state = 0;
                for (int bit = 0; bit < 16; ++bit) {
                    const int at = type == GGML_TYPE_TQ2_T ? ((t * 8 + bit) % (length * 8))
                                                           : (((steps - 1 - t) * bits + bit) % (length * 8));
                    const int index = type == GGML_TYPE_TQ2_T ? (bit < 8 ? 2 + t : 2 + (t + 31) % 32) : 2 + at / 8;
                    state |= uint32_t((block[index] >> (at % 8)) & 1) << bit;
                }
                const uint32_t hash = (state & 32767u) * uint32_t(0x9e3779b1);
                for (int j = 0; j < 128 / steps; ++j) {
                    const auto index = j < 2 ? hash >> 21 : (hash >> 10) & 2047;
                    expected[b * 128 + t * (128 / steps) + j] = scale * ggml_fp16_to_fp32(codebook[index * 2 + j % 2]);
                }
            }
        }
        ggml_get_type_traits(type)->to_float(bytes.data(), actual.data(), actual.size());
        require(actual == expected, "Gyro circular stream or codebook indexing differs");
        require(ggml_validate_row_data(type, bytes.data(), bytes.size()), "valid Gyro payload rejected");
    }
    std::vector<uint8_t> example{0,    0x3c, 7,    0x18, 0x29, 0x3a, 0x4b, 0x5c, 0x6d,
                                 0x7e, 0x8f, 0xa0, 0xb1, 0xc2, 0xd3, 0xe4, 0xf5, 6};
    std::vector<float> decoded(128);
    ggml_get_type_traits(GGML_TYPE_TQK4)->to_float(example.data(), decoded.data(), decoded.size());
    require(decoded[0] == .98681640625f && decoded[1] == .455322265625f && decoded[2] == -.2119140625f &&
                decoded[3] == .65380859375f,
            "Gyro normative TQK4 worked example differs");
}

void ptq1_layout() {
    std::vector<uint8_t> q2(36, 0xe4);
    const auto q2_scale = ggml_fp32_to_fp16(.5f);
    std::memcpy(q2.data(), &q2_scale, 2);
    std::memcpy(q2.data() + 18, &q2_scale, 2);
    require(ggml_validate_row_data(GGML_TYPE_Q2_0, q2.data(), q2.size()), "Q2_0 valid payload rejected");
    require(!ggml_validate_row_data(GGML_TYPE_Q2_0, q2.data(), q2.size() - 1), "Q2_0 partial block accepted");
    const uint16_t nan_scale = 0x7e00;
    std::memcpy(q2.data() + 18, &nan_scale, 2);
    require(!ggml_validate_row_data(GGML_TYPE_Q2_0, q2.data(), q2.size()), "Q2_0 NaN scale accepted");
    constexpr int blocks = 243;
    std::vector<uint8_t> bytes(blocks * 28);
    std::vector<float> expected(blocks * 128), decoded(expected.size());
    for (int b = 0; b < blocks; ++b) {
        const float scale = b % 3 == 0 ? 0.f : b % 3 == 1 ? .5f : -1.5f;
        const auto half = ggml_fp32_to_fp16(scale);
        std::memcpy(bytes.data() + b * 28 + 26, &half, 2);
        for (int byte = 0; byte < 26; ++byte) {
            int code = byte < 24 ? (b + byte * 17) % 243 : ((b + byte * 17) % 81) * 3;
            bytes[b * 28 + byte] = uint8_t((code * 256 + 242) / 243);
            const int width = byte < 16 ? 16 : byte < 24 ? 8 : 2;
            const int base = byte < 16 ? byte : byte < 24 ? 80 + byte - 16 : 120 + byte - 24;
            for (int digit = 4; digit >= 0; --digit) {
                const int trit = code % 3;
                code /= 3;
                if (byte < 24 || digit < 4)
                    expected[b * 128 + base + digit * width] = scale * (trit - 1);
            }
        }
    }
    ggml_get_type_traits(GGML_TYPE_PTQ1_0)->to_float(bytes.data(), decoded.data(), decoded.size());
    require(decoded == expected, "PTQ1_0 ternary packing differs from canonical codes");
    require(ggml_validate_row_data(GGML_TYPE_PTQ1_0, bytes.data(), bytes.size()), "PTQ1_0 valid payload rejected");
    require(!ggml_validate_row_data(GGML_TYPE_PTQ1_0, bytes.data(), bytes.size() - 1), "PTQ1_0 partial block accepted");
    const uint16_t invalid = 0x7c00;
    std::memcpy(bytes.data() + 26, &invalid, 2);
    require(!ggml_validate_row_data(GGML_TYPE_PTQ1_0, bytes.data(), bytes.size()), "PTQ1_0 infinite scale accepted");
    require(!ggml_validate_row_data(static_cast<ggml_type>(142), bytes.data(), 28), "undefined GGUF type accepted");
}

void deepseek_source(const std::filesystem::path& directory) {
    using nlohmann::json;
    auto* tensors = ggml_init({1 << 20, nullptr, false});
    auto* file = gguf_init_empty();
    gguf_set_val_str(file, "general.architecture", "deepseek41");
    const json config{{"model_type", "deepseek_v41"},
                      {"text_config",
                       {{"model_type", "deepseek_v41_text"},
                        {"hidden_size", 256},
                        {"vocab_size", 3},
                        {"num_hidden_layers", 2},
                        {"engram_layer_ids", {1}},
                        {"engram_num_embeddings", {8}},
                        {"engram_max_ngram_size", 2},
                        {"engram_n_heads", 2},
                        {"engram_head_dim", 256},
                        {"engram_compressed_vocab_size", 2},
                        {"engram_pad_token_id", 0}}}};
    gguf_set_val_str(file, "deepseek41.config", config.dump().c_str());
    gguf_set_val_str(file, "deepseek41.engram.encoding", "e4m3_e8m0_32_row264");
    const uint32_t layers[]{1}, rows[]{8}, primes[]{3, 5}, tokens[]{0, 1, 0};
    const uint64_t multipliers[]{3, 5};
    gguf_set_arr_data(file, "deepseek41.engram.layer_ids", GGUF_TYPE_UINT32, layers, 1);
    gguf_set_arr_data(file, "deepseek41.engram.rows", GGUF_TYPE_UINT32, rows, 1);
    gguf_set_arr_data(file, "deepseek41.engram.primes", GGUF_TYPE_UINT32, primes, 2);
    gguf_set_arr_data(file, "deepseek41.engram.token_map", GGUF_TYPE_UINT32, tokens, 3);
    gguf_set_arr_data(file, "deepseek41.engram.multipliers", GGUF_TYPE_UINT64, multipliers, 2);
    gguf_set_val_u32(file, "deepseek41.engram.compressed_vocab_size", 2);
    gguf_set_val_u32(file, "deepseek41.engram.pad_id", 0);
    auto* embedding = ggml_new_tensor_2d(tensors, GGML_TYPE_F16, 256, 3);
    ggml_set_name(embedding, "token_embd.weight");
    std::memset(embedding->data, 0, ggml_nbytes(embedding));
    gguf_add_tensor(file, embedding);
    auto* engram = ggml_new_tensor_2d(tensors, GGML_TYPE_I8, 264, 8);
    ggml_set_name(engram, "blk.1.engram_embd.weight");
    for (std::size_t i = 0; i < ggml_nbytes(engram); ++i)
        static_cast<uint8_t*>(engram->data)[i] = uint8_t(i);
    gguf_add_tensor(file, engram);
    for (const auto& [stored, canonical] :
         std::map<std::string, std::string>{{"hc_attn_fn.weight", "attention.mhc.pre.function"},
                                            {"hc_ffn_base.weight", "mlp.mhc.pre.base"},
                                            {"attn_q_a.weight", "attention.query_a.weight"},
                                            {"attn_kv.weight", "attention.key_value.weight"},
                                            {"attn_compressor_kv.weight", "attention.compressor.key_value.weight"},
                                            {"indexer.attn_q_b.weight", "attention.indexer.query.weight"},
                                            {"indexer.attn_k.weight", "attention.indexer.key.weight"},
                                            {"indexer.proj.weight", "attention.indexer.score.weight"},
                                            {"engram_q_norm.weight", "associative_memory.query.weight"},
                                            {"engram_kv.weight", "associative_memory.projection.weight"},
                                            {"exp_probs_b.bias", "mlp.router.bias"},
                                            {"exp_probs_b_vl.bias", "mlp.router.vision_bias"}}) {
        auto* tensor = ggml_new_tensor_2d(tensors, GGML_TYPE_F32, 32, 2);
        ggml_set_name(tensor, ("blk.1." + stored).c_str());
        std::memset(tensor->data, 0, ggml_nbytes(tensor));
        gguf_add_tensor(file, tensor);
    }
    const auto path = directory / "deepseek.gguf";
    require(gguf_write_to_file(file, path.string().c_str(), false), "DeepSeek fixture write failed");
    const tyloi::models::GgufSource source(path);
    require(json::parse(tyloi::models::config_json(source)) == config, "DeepSeek embedded config changed");
    const auto name = "model.block.1.associative_memory.embedding.weight";
    const auto* table = source.find_tensor(name);
    require(table && table->dtype == "GGUF_ENGRAM_MXFP8" && table->nbytes == 8 * 264 &&
                *table->shape == std::vector<int64_t>({8, 256}),
            "DeepSeek Engram wire layout changed");
    require(source.tensor_file_range(name).has_value() &&
                source.read(name, 263, 3) == std::vector<std::byte>({std::byte{7}, std::byte{8}, std::byte{9}}),
            "DeepSeek Engram row boundary or file mapping changed");
    for (const auto* suffix :
         {"attention.mhc.pre.function", "mlp.mhc.pre.base", "attention.query_a.weight", "attention.key_value.weight",
          "attention.compressor.key_value.weight", "attention.indexer.query.weight", "attention.indexer.key.weight",
          "attention.indexer.score.weight", "associative_memory.query.weight", "associative_memory.projection.weight",
          "mlp.router.bias", "mlp.router.vision_bias"})
        require(source.find_tensor("model.block.1." + std::string(suffix)), "DeepSeek tensor alias missing");
    const auto hash = source.read_asset("__mfq_asset__/deepseek-v41-engram-v1.bin");
    require(hash.size() == 104 && std::memcmp(hash.data(), "MFQENGR1", 8) == 0,
            "DeepSeek Engram hash asset layout differs");
    const auto read_u64 = [&](std::size_t at) {
        uint64_t v;
        std::memcpy(&v, hash.data() + at, 8);
        return v;
    };
    require(read_u64(36) == 8 && read_u64(44) == 3 && read_u64(52) == 5 && read_u64(60) == 0 && read_u64(68) == 3 &&
                read_u64(76) == 3 && read_u64(84) == 5,
            "DeepSeek Engram bucket offsets or multipliers differ");
    const auto rejects = [&] {
        require(gguf_write_to_file(file, path.string().c_str(), false), "invalid DeepSeek fixture write failed");
        bool rejected = false;
        try {
            tyloi::models::GgufSource invalid(path);
        } catch (const std::exception&) {
            rejected = true;
        }
        require(rejected, "invalid DeepSeek GGUF accepted");
    };
    gguf_set_val_u32(file, "deepseek41.engram.pad_id", 1);
    rejects();
    gguf_set_val_u32(file, "deepseek41.engram.pad_id", 0);
    const uint32_t invalid_primes[]{3, 7};
    gguf_set_arr_data(file, "deepseek41.engram.primes", GGUF_TYPE_UINT32, invalid_primes, 2);
    rejects();
    gguf_set_arr_data(file, "deepseek41.engram.primes", GGUF_TYPE_UINT32, primes, 2);
    gguf_set_val_str(file, "deepseek41.engram.encoding", "unknown");
    rejects();
    gguf_set_val_str(file, "deepseek41.engram.encoding", "e4m3_e8m0_32_row264");
    auto invalid_config = config;
    invalid_config["text_config"]["hidden_size"] = 128;
    gguf_set_val_str(file, "deepseek41.config", invalid_config.dump().c_str());
    rejects();
    gguf_free(file);
    ggml_free(tensors);
}

void qwen4_source(const std::filesystem::path& directory) {
    gyro_layout();
    ptq1_layout();
    auto* tensors = ggml_init({2 << 20, nullptr, false});
    auto* main = gguf_init_empty();
    gguf_set_val_str(main, "general.architecture", "qwen4exp");
    gguf_set_val_u32(main, "agention.trellis.state_bits", 15);
    const char* tags[]{"model", "test"};
    gguf_set_arr_str(main, "general.tags", tags, 2);
    for (const auto& pair : std::vector<std::pair<const char*, uint32_t>>{{"embedding_length", 256},
                                                                          {"block_count", 4},
                                                                          {"context_length", 32768},
                                                                          {"attention.head_count", 2},
                                                                          {"attention.head_count_kv", 1},
                                                                          {"attention.key_length", 128},
                                                                          {"rope.dimension_count", 64},
                                                                          {"full_attention_interval", 4},
                                                                          {"ssm.conv_kernel", 4},
                                                                          {"ssm.state_size", 128},
                                                                          {"ssm.group_count", 1},
                                                                          {"ssm.time_step_rank", 2},
                                                                          {"expert_count", 4},
                                                                          {"expert_used_count", 2},
                                                                          {"expert_feed_forward_length", 128},
                                                                          {"expert_shared_feed_forward_length", 128},
                                                                          {"hyper_connection.count", 2},
                                                                          {"hyper_connection.low_rank", 64},
                                                                          {"attention.indexer.head_count", 1},
                                                                          {"attention.indexer.key_length", 128},
                                                                          {"attention.indexer.top_k", 256},
                                                                          {"ple.ngram_size", 2},
                                                                          {"ple.heads_per_ngram", 2},
                                                                          {"ple.conv_kernel", 4},
                                                                          {"ple.eos_token_id", 1}}) {
        const auto name = std::string("qwen4exp.") + pair.first;
        gguf_set_val_u32(main, name.c_str(), pair.second);
    }
    gguf_set_val_f32(main, "qwen4exp.rope.freq_base", 10000.f);
    const int32_t layers[]{0}, ratios[]{0, 0, 0, 4}, sections[]{16, 16, 0, 0};
    const int64_t multipliers[]{3, 5}, offsets[]{0, 2}, vocabs[]{2, 2};
    gguf_set_arr_data(main, "qwen4exp.ple.layers", GGUF_TYPE_INT32, layers, 1);
    gguf_set_arr_data(main, "qwen4exp.attention.compress_ratios", GGUF_TYPE_INT32, ratios, 4);
    gguf_set_arr_data(main, "qwen4exp.rope.dimension_sections", GGUF_TYPE_INT32, sections, 4);
    gguf_set_arr_data(main, "qwen4exp.ple.layer_multipliers", GGUF_TYPE_INT64, multipliers, 2);
    gguf_set_arr_data(main, "qwen4exp.ple.head_offsets", GGUF_TYPE_INT64, offsets, 2);
    gguf_set_arr_data(main, "qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_INT64, vocabs, 2);
    const auto add = [&](const char* name, int elements, float value) {
        auto* t = ggml_new_tensor_1d(tensors, GGML_TYPE_F32, elements);
        ggml_set_name(t, name);
        for (int i = 0; i < elements; ++i)
            static_cast<float*>(t->data)[i] = value;
        gguf_add_tensor(main, t);
    };
    add("output_hc_norm.weight", 512, 1.5f);
    add("blk.0.ssm_norm.weight", 128, 1.5f);
    add("blk.0.ssm_a", 2, -2.f);
    add("blk.0.ffn_gate_inp_shexp.weight", 256, .25f);
    auto* down = ggml_new_tensor_3d(tensors, GGML_TYPE_Q2_0, 64, 3, 2);
    ggml_set_name(down, "blk.0.ffn_down_exps.weight");
    std::memset(down->data, 0xe4, ggml_nbytes(down));
    for (std::size_t offset = 0; offset < ggml_nbytes(down); offset += 18) {
        const auto scale = ggml_fp32_to_fp16(.5f);
        std::memcpy(static_cast<uint8_t*>(down->data) + offset, &scale, 2);
    }
    gguf_add_tensor(main, down);
    auto* gate = ggml_new_tensor_3d(tensors, GGML_TYPE_PTQ1_0, 256, 3, 2);
    ggml_set_name(gate, "blk.0.ffn_gate_exps.weight");
    std::memset(gate->data, 0, ggml_nbytes(gate));
    gguf_add_tensor(main, gate);
    auto* embedding = ggml_new_tensor_2d(tensors, GGML_TYPE_Q4_K, 256, 3);
    ggml_set_name(embedding, "token_embd.weight");
    std::memset(embedding->data, 0, ggml_nbytes(embedding));
    gguf_add_tensor(main, embedding);
    auto* qkv = ggml_new_tensor_2d(tensors, GGML_TYPE_Q8_0, 256, 512);
    ggml_set_name(qkv, "blk.0.attn_qkv.weight");
    std::memset(qkv->data, 0, ggml_nbytes(qkv));
    gguf_add_tensor(main, qkv);
    const std::vector<int32_t> gu_types{143, 42, 143, 11}, down_types{42, 11, 143, 42};
    const std::vector<int32_t> uniform_gu(4, 143);
    std::map<std::string, std::vector<std::byte>> mixed_payloads;
    for (const int layer : {1, 2}) {
        for (const auto* role : {"gate", "up", "down"}) {
            const auto& types = std::string_view(role) == "down" ? down_types : layer == 1 ? gu_types : uniform_gu;
            auto& payload = mixed_payloads[std::to_string(layer) + role];
            for (const auto type : {GGML_TYPE_PTQ1_0, GGML_TYPE_Q2_0, GGML_TYPE_Q3_K}) {
                const auto count = std::count(types.begin(), types.end(), int32_t(type));
                if (!count)
                    continue;
                auto* t = ggml_new_tensor_3d(tensors, type, 256, 3, count);
                auto suffix = std::string(ggml_type_name(type));
                std::transform(suffix.begin(), suffix.end(), suffix.begin(),
                               [](unsigned char c) { return std::tolower(c); });
                const auto name = "blk." + std::to_string(layer) + ".ffn_" + role + "_exps" +
                                  (count == 4 ? std::string{} : "." + suffix) + ".weight";
                ggml_set_name(t, name.c_str());
                int slot = 0;
                const auto bytes = ggml_row_size(type, 256) * 3;
                for (int e = 0; e < 4; ++e)
                    if (types[e] == type)
                        std::memset(static_cast<uint8_t*>(t->data) + slot++ * bytes, e + 17, bytes);
                gguf_add_tensor(main, t);
            }
            for (int e = 0; e < 4; ++e) {
                const auto bytes = ggml_row_size(static_cast<ggml_type>(types[e]), 256) * 3;
                payload.insert(payload.end(), bytes, std::byte(e + 17));
            }
        }
        for (const auto* kind : {"gu", "down"}) {
            if (layer == 2 && std::string_view(kind) == "gu")
                continue;
            auto* t = ggml_new_tensor_1d(tensors, GGML_TYPE_I32, 4);
            const auto name = "blk." + std::to_string(layer) + ".ffn_exps_" + kind + "_type";
            ggml_set_name(t, name.c_str());
            const auto& values = std::string_view(kind) == "gu" ? gu_types : down_types;
            std::memcpy(t->data, values.data(), 16);
            gguf_add_tensor(main, t);
        }
    }
    const auto main_path = directory / "qwen4.gguf";
    require(gguf_write_to_file(main, main_path.string().c_str(), false), "Qwen4 main write failed");
    auto* type_map = ggml_get_tensor(tensors, "blk.1.ffn_exps_gu_type");
    for (const int32_t invalid : {142, 11}) {
        static_cast<int32_t*>(type_map->data)[0] = invalid;
        const auto invalid_path = directory / ("mixed-invalid-" + std::to_string(invalid) + ".gguf");
        require(gguf_write_to_file(main, invalid_path.string().c_str(), false), "invalid mixed fixture write failed");
        bool rejected = false;
        try {
            tyloi::models::GgufSource invalid_source(invalid_path);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "invalid mixed expert type or slot count accepted");
    }
    static_cast<int32_t*>(type_map->data)[0] = gu_types[0];
    auto* companion = gguf_init_empty();
    auto* ple = ggml_new_tensor_2d(tensors, GGML_TYPE_IQ4_NL, 128, 4);
    ggml_set_name(ple, "per_layer_token_embd.weight");
    std::memset(ple->data, 17, ggml_nbytes(ple));
    gguf_add_tensor(companion, ple);
    const auto table_path = directory / "ple.gguf";
    require(gguf_write_to_file(companion, table_path.string().c_str(), false), "Qwen4 PLE write failed");
    const auto qwen4_path = directory / "qwen4-tokenizer.gguf";
    gguf_set_val_str(main, "tokenizer.ggml.pre", "qwen4");
    const char* tokens[]{"a", "<|video_pad|>", "<|image_pad|>"};
    gguf_set_arr_str(main, "tokenizer.ggml.tokens", tokens, 3);
    require(gguf_write_to_file(main, qwen4_path.string().c_str(), false), "Qwen4 tokenizer fixture write failed");
    {
        tyloi::models::GgufSource qwen4_source(qwen4_path, {table_path});
        const auto qwen4_config = nlohmann::json::parse(tyloi::models::config_json(qwen4_source));
        require(qwen4_source.architecture() == "qwen4_moe" && qwen4_config["model_type"] == "qwen4_moe_text",
                "Qwen4 tokenizer was routed into Flash-Next");
        require(!qwen4_config.contains("vision_config"), "text-only GGUF gained vision");
    }
    {
        const auto path = directory / "mmproj.gguf";
        auto* clip = gguf_init_empty();
        gguf_set_val_str(clip, "general.architecture", "clip");
        gguf_set_val_str(clip, "clip.projector_type", "qwen3vl_merger");
        gguf_set_val_bool(clip, "clip.has_vision_encoder", true);
        gguf_set_val_u32(clip, "clip.vision.projection_dim", 256);
        gguf_set_val_u32(clip, "clip.vision.patch_size", 16);
        gguf_set_val_u32(clip, "clip.vision.spatial_merge_size", 2);
        gguf_set_val_u32(clip, "clip.vision.embedding_length", 4);
        gguf_set_val_u32(clip, "clip.vision.feed_forward_length", 8);
        gguf_set_val_u32(clip, "clip.vision.block_count", 1);
        gguf_set_val_u32(clip, "clip.vision.attention.head_count", 1);
        gguf_set_val_f32(clip, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
        const bool deepstack[]{false};
        gguf_set_arr_data(clip, "clip.vision.is_deepstack_layers", GGUF_TYPE_BOOL, deepstack, 1);
        for (int frame = 0; frame < 2; ++frame) {
            auto* patch = ggml_new_tensor_4d(tensors, GGML_TYPE_F32, 16, 16, 3, 4);
            ggml_set_name(patch, frame ? "v.patch_embd.weight.1" : "v.patch_embd.weight");
            for (int i = 0; i < 12; ++i)
                std::memset(static_cast<float*>(patch->data) + 256 * i, 2 * i + frame, 256 * sizeof(float));
            gguf_add_tensor(clip, patch);
        }
        auto* pos = ggml_new_tensor_2d(tensors, GGML_TYPE_F32, 4, 9);
        ggml_set_name(pos, "v.position_embd.weight");
        gguf_add_tensor(clip, pos);
        require(gguf_write_to_file(clip, path.string().c_str(), false), "mmproj write failed");
        gguf_free(clip);
        const tyloi::models::GgufSource multimodal(qwen4_path, {table_path, path});
        const auto cfg = nlohmann::json::parse(tyloi::models::config_json(multimodal));
        require(cfg["video_token_id"] == 1 && cfg["image_token_id"] == 2 &&
                    cfg["vision_config"]["num_position_embeddings"] == 9,
                "mmproj config mismatch");
        const auto data = read_tensor(multimodal, "vision.patch_embedding.weight");
        const auto header = sizeof(uint32_t) + 5 * sizeof(int64_t);
        require(data.size() == header + 24 * 256 * sizeof(float), "mmproj patch extent mismatch");
        for (std::size_t i = header; i < data.size(); ++i)
            require(data[i] == std::byte((i - header) / (256 * sizeof(float))), "mmproj temporal order mismatch");

        const auto dense_path = directory / "qwen35-vision.gguf";
        auto* dense = gguf_init_empty();
        gguf_set_val_str(dense, "general.architecture", "qwen35");
        gguf_set_val_u32(dense, "qwen35.embedding_length", 256);
        gguf_set_val_u32(dense, "qwen35.block_count", 1);
        gguf_set_val_u32(dense, "qwen35.attention.head_count", 4);
        gguf_set_val_f32(dense, "qwen35.rope.freq_base", 10000.f);
        const uint32_t sections[]{12, 10, 10, 0};
        gguf_set_arr_data(dense, "qwen35.rope.dimension_sections", GGUF_TYPE_UINT32, sections, 4);
        gguf_set_arr_str(dense, "tokenizer.ggml.tokens", tokens, 3);
        auto* embedding = ggml_new_tensor_2d(tensors, GGML_TYPE_F16, 256, 3);
        ggml_set_name(embedding, "token_embd.weight");
        gguf_add_tensor(dense, embedding);
        require(gguf_write_to_file(dense, dense_path.string().c_str(), false), "Qwen3.5 fixture write failed");
        gguf_free(dense);
        const tyloi::models::GgufSource dense_video(dense_path, {path});
        const auto dense_cfg = nlohmann::json::parse(tyloi::models::config_json(dense_video));
        require(dense_cfg.at("vision_config") == cfg.at("vision_config") && dense_cfg.at("image_token_id") == 2 &&
                    dense_cfg.at("video_token_id") == 1 &&
                    dense_cfg.at("rope_parameters").at("mrope_section") == nlohmann::json::array({12, 10, 10}) &&
                    read_tensor(dense_video, "vision.patch_embedding.weight") == data,
                "Qwen3.5 mmproj lost grid geometry, token IDs or temporal order");
    }
    gguf_set_val_str(main, "tokenizer.ggml.pre", "qwen35");
    gguf_free(main);
    gguf_free(companion);
    ggml_free(tensors);
    raw_part_source(main_path, {table_path});
    const tyloi::models::GgufSource source(main_path, {table_path});
    {
        const auto found = std::find_if(source.tensors().begin(), source.tensors().end(), [&](const auto& tensor) {
            return tensor.nbytes >= 8 && bool(source.tensor_file_range(tensor.name));
        });
        require(found != source.tensors().end(), "fixture has no contiguous GGUF tensor");
        const auto expected = source.read(found->name);
        const auto read = [&] {
            tyloi::models::GgufSource temporary(main_path, {table_path});
            return temporary.mapped_tensor_batch_reader(found->name);
        }();
        require(bool(read), "GGUF source did not expose its retained mapping");
        std::vector<std::byte> head(8), tail(8);
        read({{0, head.data(), head.size()}, {expected.size() - 8, tail.data(), tail.size()}});
        require(std::equal(head.begin(), head.end(), expected.begin()) &&
                    std::equal(tail.begin(), tail.end(), expected.end() - 8),
                "retained GGUF mapping returned wrong ranges");
        bool invalid = false;
        try {
            read({{expected.size(), head.data(), 1}});
        } catch (const std::out_of_range&) {
            invalid = true;
        }
        require(invalid, "GGUF mapping accepted a read beyond its tensor");
    }

    for (const auto* role : {"gate", "up", "down"}) {
        const auto name = std::string("model.block.1.mlp.experts.") + role + ".weight";
        const auto* tensor = source.find_tensor(name);
        require(tensor && tensor->dtype == "GGUF_MIXED" && *tensor->shape == std::vector<int64_t>({4, 3, 256}),
                "mixed expert bank was not normalized");
        const auto& expected = mixed_payloads.at(std::string("1") + role);
        require(source.read(name) == expected, "mixed expert bank did not preserve expert order");
        require(!source.tensor_file_range(name), "mixed expert bank exposed a false contiguous file range");
        require(!source.mapped_tensor_reader(name) && !source.mapped_tensor_batch_reader(name),
                "mixed expert bank exposed a false contiguous mapping");
        std::vector<std::byte> partial(97), tail(17);
        source.tensor_batch_reader(name)(
            {{499, partial.data(), partial.size()}, {expected.size() - 17, tail.data(), tail.size()}});
        require(std::equal(partial.begin(), partial.end(), expected.begin() + 499) &&
                    std::equal(tail.begin(), tail.end(), expected.end() - 17),
                "mixed expert cross-format range reads differ");
        const auto batch = source.tensor_batch_reader(name);
        std::vector<std::byte> reordered(320), duplicate(111), overlap(100), wanted(100);
        batch({{expected.size() - 83, reordered.data(), 83},
               {0, reordered.data() + 83, 111},
               {91, reordered.data() + 194, 126},
               {0, duplicate.data(), 111},
               {expected.size(), nullptr, 0}});
        require(std::equal(reordered.begin(), reordered.begin() + 83, expected.end() - 83) &&
                    std::equal(reordered.begin() + 83, reordered.begin() + 194, expected.begin()) &&
                    std::equal(reordered.begin() + 194, reordered.end(), expected.begin() + 91) &&
                    std::equal(duplicate.begin(), duplicate.end(), expected.begin()),
                "mixed expert reordered or duplicate reads differ");
        std::copy_n(expected.begin(), wanted.size(), wanted.begin());
        std::copy_n(expected.end() - 40, 40, wanted.begin() + 13);
        batch({{0, overlap.data(), overlap.size()}, {expected.size() - 40, overlap.data() + 13, 40}});
        require(overlap == wanted, "mixed expert overlapping destinations lost caller order");
        std::fill(overlap.begin(), overlap.end(), std::byte{99});
        bool invalid = false;
        try {
            batch({{0, overlap.data(), overlap.size()}, {expected.size(), overlap.data(), 1}});
        } catch (const std::out_of_range&) {
            invalid = true;
        }
        require(invalid && overlap == std::vector<std::byte>(100, std::byte{99}),
                "invalid mixed batch changed a destination");
        invalid = false;
        try {
            source.tensor_reader(name)(0, nullptr, 1);
        } catch (const std::invalid_argument&) {
            invalid = true;
        }
        require(invalid, "mixed scalar reader accepted a null destination");
        tyloi::ModelSource::TensorReader retained;
        tyloi::ModelSource::TensorBatchReader retained_batch;
        {
            const tyloi::models::GgufSource temporary(main_path, {table_path});
            retained = temporary.tensor_reader(name);
            retained_batch = temporary.tensor_batch_reader(name);
        }
        retained(expected.size(), nullptr, 0);
        retained(91, duplicate.data(), duplicate.size());
        retained_batch({{expected.size() - overlap.size(), overlap.data(), overlap.size()}});
        require(std::equal(duplicate.begin(), duplicate.end(), expected.begin() + 91) &&
                    std::equal(overlap.begin(), overlap.end(), expected.end() - overlap.size()),
                "retained mixed reader expired");
        const auto layouts = nlohmann::json::parse(source.metadata().at("gguf_mixed_experts"));
        require(layouts.at(name).size() == 4 && layouts.at(name)[2]["dtype"] == "GGUF_PTQ1_0",
                "mixed expert precision map was lost");
    }
    const auto* only_down = source.find_tensor("model.block.2.mlp.experts.down.weight");
    require(only_down && only_down->dtype == "GGUF_MIXED" && source.read(only_down->name) == mixed_payloads.at("2down"),
            "Down-only mixed expert map was not normalized");
    require(source.find_tensor("model.block.2.mlp.experts.gate.weight")->dtype == "GGUF_PTQ1_0",
            "uniform Gate bank was changed by a mixed Down map");
    const auto* packed_down = source.find_tensor("model.block.0.mlp.experts.down.weight");
    require(packed_down && packed_down->dtype == "GGUF_Q2_0" && packed_down->nbytes == 108 &&
                *packed_down->shape == std::vector<int64_t>({2, 3, 64}),
            "GGUF Q2_0 expert metadata wrong");
    const auto packed_bytes = source.read(packed_down->name);
    std::array<std::byte, 16> ordered{};
    source.tensor_batch_reader(packed_down->name)(
        {{8, ordered.data(), ordered.size()}, {0, ordered.data(), ordered.size()}});
    require(std::equal(ordered.begin(), ordered.end(), packed_bytes.begin()),
            "GGUF expert batch changed caller order for overlapping destinations");
    const auto* packed_gate = source.find_tensor("model.block.0.mlp.experts.gate.weight");
    require(packed_gate && packed_gate->dtype == "GGUF_PTQ1_0" && packed_gate->nbytes == 336 &&
                *packed_gate->shape == std::vector<int64_t>({2, 3, 256}),
            "GGUF PTQ1_0 expert metadata wrong");
    require(source.read(packed_gate->name) == std::vector<std::byte>(336), "GGUF PTQ1_0 payload changed");
    std::vector<float> decoded(384);
    ggml_get_type_traits(GGML_TYPE_Q2_0)->to_float(packed_bytes.data(), decoded.data(), decoded.size());
    for (std::size_t i = 0; i < decoded.size(); ++i)
        require(decoded[i] == .5f * (int(i % 4) - 1), "GGUF Q2_0 code order changed");
    const auto cfg = nlohmann::json::parse(tyloi::models::config_json(source));
    require(cfg["model_type"] == "qwen4_exp_text" && cfg["hc_count"] == 2 && cfg["indexer_compress_ratio"] == 4 &&
                cfg["ple_layer_ids"] == nlohmann::json({1}),
            "Qwen4 config translation differs");
    const auto read_float = [&](const char* name) {
        const auto bytes = read_tensor(source, name);
        float value;
        std::memcpy(&value, bytes.data() + 12, 4);
        return value;
    };
    require(read_float("model.mhc.pre.norm.weight") == .5f, "GGUF GR norm offset was applied twice");
    require(read_float("model.block.0.linear_attention.norm.weight") == 1.5f, "GGUF GDN output norm offset changed");
    require(std::abs(read_float("model.block.0.linear_attention.a") - std::log(2.f)) < 1e-6f,
            "GGUF GDN decay was exponentiated twice");
    require(*source.find_tensor("model.block.0.mlp.shared_expert.router.weight")->shape ==
                std::vector<int64_t>({1, 256}),
            "GGUF shared gate lost its row dimension");
    const auto* table = source.find_tensor("model.block.0.position_embedding.ngram.shard.0.weight");
    require(table && *table->shape == std::vector<int64_t>({4, 128}), "GGUF external PLE missing");
    const auto range = source.tensor_file_range(table->name);
    require(range && range->path == table_path && range->nbytes == 288, "GGUF PLE cannot be mapped without copying");
    const auto bytes = read_tensor(source, "model.block.0.position_embedding.ngram.head_vocab_sizes");
    int64_t vocab = 0;
    std::memcpy(&vocab, bytes.data() + 12, 8);
    require(vocab == 2, "GGUF PLE hash metadata missing");

    auto* predictor_tensors = ggml_init({3 << 20, nullptr, false});
    auto* predictor = gguf_init_empty();
    gguf_set_val_str(predictor, "general.architecture", "qwen4exp-mtp");
    const auto add_predictor = [&](const char* name, ggml_type type, std::vector<int64_t> shape) {
        std::reverse(shape.begin(), shape.end());
        auto* tensor = ggml_new_tensor(predictor_tensors, type, static_cast<int>(shape.size()), shape.data());
        ggml_set_name(tensor, name);
        std::memset(tensor->data, 0, ggml_nbytes(tensor));
        if (type == GGML_TYPE_F32)
            for (int64_t i = 0; i < ggml_nelements(tensor); ++i)
                static_cast<float*>(tensor->data)[i] = .25f;
        gguf_add_tensor(predictor, tensor);
    };
    add_predictor("mtp.pre_fc_norm_embedding.weight", GGML_TYPE_F32, {256});
    add_predictor("mtp.pre_fc_norm_hidden.weight", GGML_TYPE_F32, {512});
    add_predictor("mtp.fc_embedding.weight", GGML_TYPE_BF16, {256, 256});
    add_predictor("mtp.fc_hidden.weight", GGML_TYPE_BF16, {256, 256});
    add_predictor("mtp.layers.0.self_attn.q_proj.weight", GGML_TYPE_BF16, {512, 256});
    add_predictor("mtp.layers.0.mlp.gate.weight", GGML_TYPE_BF16, {4, 256});
    add_predictor("mtp.layers.0.mlp.experts.gate_up_proj", GGML_TYPE_TQK4, {4, 256, 256});
    add_predictor("mtp.layers.0.mlp.experts.down_proj", GGML_TYPE_Q2_0, {4, 256, 128});
    const auto predictor_path = directory / "predictor.gguf";
    require(gguf_write_to_file(predictor, predictor_path.string().c_str(), false), "GGUF predictor write failed");
    const auto with_predictor = tyloi::open_model_source(main_path, {table_path, predictor_path});
    const auto predictor_config = nlohmann::json::parse(tyloi::models::config_json(*with_predictor));
    require(predictor_config["mtp_num_hidden_layers"] == 1, "GGUF companion predictor was not declared");
    require(with_predictor->find_tensor("predictor.block.0.mlp.experts.gate_up.weight") &&
                *with_predictor->find_tensor("predictor.block.0.mlp.experts.gate_up.weight")->shape ==
                    std::vector<int64_t>({4, 256, 256}),
            "GGUF fused predictor experts were not normalized");
    const auto predictor_norm = read_tensor(*with_predictor, "predictor.embedding_norm.weight");
    float original_norm = 0;
    std::memcpy(&original_norm, predictor_norm.data() + 12, 4);
    require(original_norm == .25f, "raw MTP companion norm was converted as a folded main-model norm");
    require(with_predictor->read(packed_down->name) == packed_bytes, "MTP companion changed backbone weights");
    {
        auto* canonical_tensors = ggml_init({3 << 20, nullptr, false});
        auto* canonical = gguf_init_empty();
        gguf_set_val_str(canonical, "general.architecture", "qwen4exp-mtp");
        const auto add = [&](const char* name, ggml_type type, std::vector<int64_t> shape) {
            std::reverse(shape.begin(), shape.end());
            auto* tensor = ggml_new_tensor(canonical_tensors, type, int(shape.size()), shape.data());
            ggml_set_name(tensor, name);
            std::memset(tensor->data, 0, ggml_nbytes(tensor));
            if (type == GGML_TYPE_F32)
                for (int64_t i = 0; i < ggml_nelements(tensor); ++i)
                    static_cast<float*>(tensor->data)[i] = 1.25f;
            gguf_add_tensor(canonical, tensor);
        };
        add("predictor.embedding_norm.weight", GGML_TYPE_F32, {256});
        add("predictor.hidden_norm.weight", GGML_TYPE_F32, {512});
        add("predictor.fusion.embedding.weight", GGML_TYPE_BF16, {256, 256});
        add("predictor.fusion.hidden.weight", GGML_TYPE_BF16, {256, 256});
        add("predictor.block.0.attention.query.weight", GGML_TYPE_BF16, {512, 256});
        add("predictor.block.0.mlp.router.weight", GGML_TYPE_F32, {4, 256});
        add("predictor.block.0.mlp.experts.gate.weight", GGML_TYPE_Q2_0, {4, 128, 256});
        add("predictor.block.0.mlp.experts.up.weight", GGML_TYPE_Q2_0, {4, 128, 256});
        add("predictor.block.0.mlp.experts.down.weight", GGML_TYPE_Q2_0, {4, 256, 128});
        add("predictor.output.weight", GGML_TYPE_Q6_K, {32, 256});
        add("predictor.output.token_ids", GGML_TYPE_I64, {32});
        const auto canonical_path = directory / "canonical-predictor.gguf";
        require(gguf_write_to_file(canonical, canonical_path.string().c_str(), false), "canonical MTP write failed");
        const tyloi::models::GgufSource canonical_source(main_path, {table_path, canonical_path});
        const auto canonical_config = nlohmann::json::parse(tyloi::models::config_json(canonical_source));
        require(canonical_config["mtp_num_hidden_layers"] == 1, "canonical MTP layer count differs");
        require(canonical_source.find_tensor("predictor.block.0.mlp.experts.gate.weight") &&
                    canonical_source.find_tensor("predictor.block.0.mlp.experts.up.weight") &&
                    canonical_source.find_tensor("predictor.output.token_ids"),
                "canonical MTP tensors were discarded");
        const auto norm = canonical_source.read("predictor.embedding_norm.weight");
        float delta = 0;
        std::memcpy(&delta, norm.data() + 12, 4);
        require(delta == .25f, "canonical MTP norm no longer uses the backbone convention");
        gguf_free(canonical);
        ggml_free(canonical_tensors);
    }
    {
        auto* nextn_tensors = ggml_init({3 << 20, nullptr, false});
        auto* nextn = gguf_init_empty();
        auto* backbone = gguf_init_from_file(main_path.string().c_str(), {true, nullptr});
        require(backbone, "NextN backbone header read failed");
        gguf_set_kv(nextn, backbone);
        gguf_free(backbone);
        gguf_set_val_u32(nextn, "qwen4exp.block_count", 5);
        gguf_set_val_u32(nextn, "qwen4exp.nextn_predict_layers", 1);
        const auto add = [&](const char* name, ggml_type type, std::vector<int64_t> shape) {
            std::reverse(shape.begin(), shape.end());
            auto* tensor = ggml_new_tensor(nextn_tensors, type, int(shape.size()), shape.data());
            ggml_set_name(tensor, name);
            std::memset(tensor->data, 0, ggml_nbytes(tensor));
            if (type == GGML_TYPE_F32)
                std::fill_n(static_cast<float*>(tensor->data), ggml_nelements(tensor), 1.25f);
            gguf_add_tensor(nextn, tensor);
            return tensor;
        };
        add("token_embd.weight", GGML_TYPE_Q8_0, {3, 256});
        add("output.weight", GGML_TYPE_Q8_0, {3, 256});
        add("blk.4.nextn.enorm.weight", GGML_TYPE_F32, {256});
        add("blk.4.nextn.hnorm.weight", GGML_TYPE_F32, {512});
        add("blk.4.nextn.hc_head_norm.weight", GGML_TYPE_F32, {512});
        add("blk.4.nextn.hc_head_down.weight", GGML_TYPE_Q8_0, {64, 512});
        add("blk.4.nextn.hc_head_up.weight", GGML_TYPE_Q8_0, {512, 64});
        auto* fusion = add("blk.4.nextn.eh_proj.weight", GGML_TYPE_Q8_0, {256, 512});
        auto* packed = static_cast<std::byte*>(fusion->data);
        for (std::size_t i = 0; i < ggml_nbytes(fusion); ++i)
            packed[i] = std::byte(i % 251);
        add("blk.4.attn_q.weight", GGML_TYPE_Q8_0, {512, 256});
        add("blk.4.ffn_gate_inp.weight", GGML_TYPE_F32, {4, 256});
        add("blk.4.ffn_gate_exps.weight", GGML_TYPE_Q8_0, {4, 128, 256});
        add("blk.4.ffn_up_exps.weight", GGML_TYPE_Q8_0, {4, 128, 256});
        add("blk.4.ffn_down_exps.weight", GGML_TYPE_Q8_0, {4, 256, 128});
        add("blk.4.indexer.q_proj.weight", GGML_TYPE_BF16, {128, 256});
        add("blk.4.indexer.k_proj.weight", GGML_TYPE_BF16, {128, 256});
        const auto nextn_path = directory / "nextn-predictor.gguf";
        require(gguf_write_to_file(nextn, nextn_path.string().c_str(), false), "NextN predictor write failed");
        const tyloi::models::GgufSource composed(main_path, {table_path, nextn_path});
        const auto config = nlohmann::json::parse(tyloi::models::config_json(composed));
        require(config["num_hidden_layers"] == 4 && config["mtp_num_hidden_layers"] == 1,
                "NextN companion changed backbone depth or lost its predictor");
        require(composed.read("model.token_embedding.weight") == source.read("model.token_embedding.weight"),
                "NextN companion replaced backbone embeddings");
        require(!composed.find_tensor("model.block.4.attention.query.weight") &&
                    composed.find_tensor("predictor.block.0.attention.indexer.query_key.weight"),
                "NextN predictor aliases or indexer composition differ");
        require(!composed.find_tensor("blk.4.nextn.eh_proj.weight") && composed.find_tensor("predictor.fusion.weight"),
                "NextN fusion source alias was lost");
        const auto norm = composed.read("predictor.mhc.pre.norm.weight");
        float delta = 0;
        std::memcpy(&delta, norm.data() + 12, 4);
        require(delta == .25f, "NextN head norm did not use the backbone convention");
        const auto row = ggml_row_size(GGML_TYPE_Q8_0, 256);
        for (int part = 0; part < 2; ++part) {
            const auto name = part ? "predictor.fusion.hidden.weight" : "predictor.fusion.embedding.weight";
            const auto* info = composed.find_tensor(name);
            require(info && info->dtype == "GGUF_Q8_0" && *info->shape == std::vector<int64_t>{256, 256},
                    "NextN fusion split changed shape or precision");
            const auto bytes = composed.read(name);
            for (int r = 0; r < 256; ++r)
                require(std::memcmp(bytes.data() + r * row, packed + (2 * r + part) * row, row) == 0,
                        "NextN fusion split changed packed quantization blocks");
        }
        std::map<std::string, std::vector<std::byte>> packed_rows;
        const auto add_packed = [&](const std::string& name, std::vector<int64_t> shape) {
            auto* tensor = add(name.c_str(), GGML_TYPE_Q8_0, std::move(shape));
            auto* bytes = static_cast<std::byte*>(tensor->data);
            for (std::size_t i = 0; i < ggml_nbytes(tensor); ++i)
                bytes[i] = std::byte(i % 251);
            packed_rows[name] = {bytes, bytes + ggml_nbytes(tensor)};
        };
        for (int layer = 0; layer < 3; ++layer) {
            const auto prefix = "blk." + std::to_string(layer) + ".";
            add_packed(prefix + "attn_qkv_gate.weight", {768, 256});
            add_packed(prefix + "ssm_beta_alpha.weight", {4, 256});
        }
        for (int layer : {0, 4})
            for (const char* role : {"attn", "ffn"})
                add_packed("blk." + std::to_string(layer) + ".hc_" + role + "_down_inject.weight", {66, 512});
        const auto standalone_path = directory / "qwen4-packed-nextn.gguf";
        require(gguf_write_to_file(nextn, standalone_path.string().c_str(), false),
                "packed Qwen4 primary write failed");
        const tyloi::models::GgufSource standalone(standalone_path, {table_path});
        const auto standalone_config = nlohmann::json::parse(tyloi::models::config_json(standalone));
        require(standalone_config["num_hidden_layers"] == 4 && standalone_config["mtp_num_hidden_layers"] == 1 &&
                    standalone_config["layer_types"] == nlohmann::json::array({"linear_attention", "linear_attention",
                                                                               "linear_attention", "full_attention"}),
                "packed Qwen4 primary lost its GDN schedule or counted MTP as a backbone layer");
        require(standalone.read("predictor.fusion.embedding.weight") ==
                        composed.read("predictor.fusion.embedding.weight") &&
                    standalone.read("predictor.fusion.hidden.weight") ==
                        composed.read("predictor.fusion.hidden.weight"),
                "embedded and companion NextN fusion have different packed payloads");
        const auto check_slice = [&](const std::string& stored, const std::string& name, int width, int begin,
                                     int count) {
            const auto* info = standalone.find_tensor(name);
            require(info && info->dtype == "GGUF_Q8_0" && *info->shape == std::vector<int64_t>{count, width},
                    "packed Qwen4 row slice changed shape or precision");
            const auto stride = ggml_row_size(GGML_TYPE_Q8_0, width);
            const auto& original = packed_rows.at(stored);
            require(standalone.read(name) == std::vector<std::byte>(original.begin() + begin * stride,
                                                                    original.begin() + (begin + count) * stride),
                    "packed Qwen4 row bytes changed");
            const auto range = standalone.tensor_file_range(name);
            require(range && range->path == standalone_path && range->nbytes == stride * count,
                    "packed Qwen4 row slice lost its retained file range");
            require(!standalone.find_tensor(stored), "packed Qwen4 source alias escaped normalization");
        };
        check_slice("blk.0.attn_qkv_gate.weight", "model.block.0.linear_attention.qkv.weight", 256, 0, 512);
        check_slice("blk.0.attn_qkv_gate.weight", "model.block.0.linear_attention.gate.weight", 256, 512, 256);
        check_slice("blk.0.ssm_beta_alpha.weight", "model.block.0.linear_attention.beta.weight", 256, 0, 2);
        check_slice("blk.0.ssm_beta_alpha.weight", "model.block.0.linear_attention.alpha.weight", 256, 2, 2);
        for (const auto& [layer, root] :
             std::vector<std::pair<int, std::string>>{{0, "model.block.0."}, {4, "predictor.block.0."}})
            for (const auto& [stored_role, role] :
                 std::vector<std::pair<std::string, std::string>>{{"attn", "attention"}, {"ffn", "mlp"}}) {
                const auto stored = "blk." + std::to_string(layer) + ".hc_" + stored_role + "_down_inject.weight";
                check_slice(stored, root + role + ".mhc.pre.down.weight", 512, 0, 64);
                check_slice(stored, root + role + ".mhc.post.inject.weight", 512, 64, 2);
            }
        gguf_set_val_u32(nextn, "qwen4exp.hyper_connection.low_rank", 65);
        require(gguf_write_to_file(nextn, standalone_path.string().c_str(), false), "invalid packed GR write failed");
        bool invalid_packed = false;
        try {
            tyloi::models::GgufSource invalid(standalone_path, {table_path});
        } catch (const std::runtime_error&) {
            invalid_packed = true;
        }
        require(invalid_packed, "packed GR accepted a row count inconsistent with metadata");
        gguf_set_val_u32(nextn, "qwen4exp.hyper_connection.low_rank", 64);
        gguf_set_val_u32(nextn, "qwen4exp.expert_count", 8);
        require(gguf_write_to_file(nextn, nextn_path.string().c_str(), false), "invalid NextN predictor write failed");
        bool rejected = false;
        try {
            tyloi::models::GgufSource invalid(main_path, {table_path, nextn_path});
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "incompatible NextN expert geometry was accepted");
        gguf_free(nextn);
        ggml_free(nextn_tensors);
    }
    add_predictor("mtp.unsupported.weight", GGML_TYPE_F32, {1});
    require(gguf_write_to_file(predictor, predictor_path.string().c_str(), false),
            "GGUF invalid predictor write failed");
    bool unsupported_predictor = false;
    try {
        tyloi::models::GgufSource invalid(main_path, {table_path, predictor_path});
    } catch (const std::runtime_error&) {
        unsupported_predictor = true;
    }
    require(unsupported_predictor, "GGUF predictor silently ignored unsupported tensors");
    gguf_free(predictor);
    ggml_free(predictor_tensors);
    const auto mixed_reader = source.tensor_reader("model.block.1.mlp.experts.gate.weight");
    const auto mixed_batch = source.tensor_batch_reader("model.block.1.mlp.experts.gate.weight");
    std::filesystem::resize_file(main_path, 0);
    std::byte target{};
    bool truncated = false;
    try {
        mixed_reader(0, &target, 1);
    } catch (const std::runtime_error&) {
        truncated = true;
    }
    require(truncated, "mixed scalar reader accepted a truncated backing file");
    truncated = false;
    try {
        mixed_batch({{0, &target, 1}});
    } catch (const std::runtime_error&) {
        truncated = true;
    }
    require(truncated, "mixed batch reader accepted a truncated backing file");
}

namespace {
void compact_formats(const std::filesystem::path& directory) {
    auto* tensors = ggml_init({2 << 20, nullptr, false});
    auto* header = gguf_init_empty();
    gguf_set_val_str(header, "general.architecture", "qwen35");
    gguf_set_val_u32(header, "qwen35.embedding_length", 128);
    gguf_set_val_u32(header, "qwen35.block_count", 1);
    gguf_set_val_u32(header, "qwen35.attention.head_count", 1);
    gguf_set_val_u32(header, "qwen35.attention.head_count_kv", 1);
    gguf_set_val_u32(header, "qwen35.context_length", 32768);
    gguf_set_val_f32(header, "qwen35.rope.freq_base", 10000.f);
    gguf_set_val_u32(header, "agention.trellis.state_bits", 15);
    std::vector<std::vector<std::byte>> payloads;
    for (int type = GGML_TYPE_PTQ1_0; type <= GGML_TYPE_TQK4; ++type) {
        auto* matrix = ggml_new_tensor_2d(tensors, ggml_type(type), 128, 7);
        const auto name = "compact." + std::to_string(type) + ".weight";
        ggml_set_name(matrix, name.c_str());
        auto* bytes = static_cast<std::byte*>(matrix->data);
        for (std::size_t i = 0; i < ggml_nbytes(matrix); ++i)
            bytes[i] = std::byte((i * 37 + type) % 256);
        payloads.emplace_back(bytes, bytes + ggml_nbytes(matrix));
        gguf_add_tensor(header, matrix);
    }
    const auto path = directory / "compact-formats.gguf";
    require(gguf_write_to_file(header, path.string().c_str(), false), "compact GGUF write failed");
    {
        tyloi::models::GgufSource source(path);
        for (int type = GGML_TYPE_PTQ1_0; type <= GGML_TYPE_TQK4; ++type) {
            const auto name = "compact." + std::to_string(type) + ".weight";
            const auto* tensor = source.find_tensor(name);
            auto dtype = std::string("GGUF_") + ggml_type_name(ggml_type(type));
            std::transform(dtype.begin(), dtype.end(), dtype.begin(), [](unsigned char c) { return std::toupper(c); });
            require(tensor && tensor->dtype == dtype && *tensor->shape == std::vector<int64_t>({7, 128}),
                    "compact GGUF type/shape changed");
            require(source.read(name) == payloads[type - GGML_TYPE_PTQ1_0], "compact GGUF changed original bytes");
        }
    }
    gguf_set_val_u32(header, "prism.hadamard.version", 2);
    gguf_set_val_u32(header, "prism.hadamard.block_size", 128);
    gguf_set_val_str(header, "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
    gguf_set_val_str(header, "prism.hadamard.axis", "input-last-dimension");
    gguf_set_val_str(header, "prism.hadamard.sign_mode", "explicit");
    const int64_t widths[]{128};
    std::array<int8_t, 128> signs{};
    for (int i = 0; i < 128; ++i)
        signs[i] = (i * 17 + i / 7) % 3 ? -1 : 1;
    gguf_set_arr_data(header, "prism.hadamard.sign_widths", GGUF_TYPE_INT64, widths, 1);
    gguf_set_arr_data(header, "prism.hadamard.sign_values", GGUF_TYPE_INT8, signs.data(), signs.size());
    std::vector<std::string> names;
    for (int type = GGML_TYPE_PTQ1_0; type <= GGML_TYPE_TQK4; ++type)
        names.push_back("compact." + std::to_string(type) + ".weight");
    std::vector<const char*> name_pointers;
    for (const auto& name : names)
        name_pointers.push_back(name.c_str());
    gguf_set_arr_str(header, "prism.hadamard.weight_names", name_pointers.data(), name_pointers.size());
    const auto rotated = directory / "compact-hadamard.gguf";
    require(gguf_write_to_file(header, rotated.string().c_str(), false), "Hadamard metadata write failed");
    {
        tyloi::models::GgufSource source(rotated);
        const auto transforms = nlohmann::json::parse(source.metadata().at("gguf_hadamard"));
        require(transforms.size() == names.size() && source.metadata().at("gguf_requires_hadamard") == "true",
                "Hadamard metadata/capability requirement missing");
        const auto* parsed = source.hadamard_transforms();
        require(parsed && parsed == source.hadamard_transforms() && parsed->size() == names.size(),
                "Hadamard source did not retain one immutable parsed map");
        for (const auto& name : names)
            require(transforms.at(name).at("block_size") == 128 &&
                        transforms.at(name).at("signs").get<std::vector<int8_t>>() ==
                            std::vector<int8_t>(signs.begin(), signs.end()),
                    "Hadamard signs or block size changed");
        for (const auto& name : names)
            require(parsed->at(name).block_size == 128 &&
                        parsed->at(name).signs == transforms.at(name).at("signs").get<std::vector<int8_t>>(),
                    "Typed Hadamard map differs from normalized metadata");
    }
    signs[3] = 0;
    gguf_set_arr_data(header, "prism.hadamard.sign_values", GGUF_TYPE_INT8, signs.data(), signs.size());
    const auto bad_sign = directory / "compact-invalid-sign.gguf";
    require(gguf_write_to_file(header, bad_sign.string().c_str(), false), "invalid-sign fixture write failed");
    bool sign_rejected = false;
    try {
        tyloi::models::GgufSource source(bad_sign);
    } catch (const std::runtime_error& error) {
        sign_rejected = std::string(error.what()).find("sign value") != std::string::npos;
    }
    require(sign_rejected, "Hadamard accepted a non-sign value");
    gguf_set_val_u32(header, "prism.hadamard.version", 1);
    gguf_set_val_str(header, "prism.hadamard.sign_mode", "identity");
    const auto identity = directory / "compact-hadamard-identity.gguf";
    require(gguf_write_to_file(header, identity.string().c_str(), false), "identity-Hadamard fixture write failed");
    {
        tyloi::models::GgufSource source(identity);
        const auto transforms = nlohmann::json::parse(source.metadata().at("gguf_hadamard"));
        for (const auto& name : names)
            require(transforms.at(name).at("signs").empty(), "Identity Hadamard acquired signs");
        for (const auto& name : names)
            require(source.hadamard_transforms()->at(name).signs.empty(), "Typed identity Hadamard acquired signs");
    }
    gguf_set_val_u32(header, "agention.trellis.state_bits", 14);
    const auto invalid = directory / "compact-invalid-state.gguf";
    require(gguf_write_to_file(header, invalid.string().c_str(), false), "invalid-state fixture write failed");
    bool rejected = false;
    try {
        tyloi::models::GgufSource source(invalid);
    } catch (const std::runtime_error& error) {
        rejected = std::string(error.what()).find("state_bits=15") != std::string::npos;
    }
    require(rejected, "unsupported Gyro state width accepted");
    gguf_free(header);
    ggml_free(tensors);
}
} // namespace

namespace {
void qwen35_nextn_source(const std::filesystem::path& directory) {
    auto* tensors = ggml_init({1 << 20, nullptr, false});
    auto* header = gguf_init_empty();
    gguf_set_val_str(header, "general.architecture", "qwen35");
    gguf_set_val_u32(header, "qwen35.embedding_length", 128);
    gguf_set_val_u32(header, "qwen35.block_count", 3);
    gguf_set_val_u32(header, "qwen35.attention.head_count", 1);
    for (const auto* name : {"blk.0.attn_qkv.weight", "blk.1.attn_q.weight", "blk.2.attn_q.weight"}) {
        auto* tensor = ggml_new_tensor_2d(tensors, GGML_TYPE_F16, 128, 128);
        ggml_set_name(tensor, name);
        std::memset(tensor->data, 0, ggml_nbytes(tensor));
        gguf_add_tensor(header, tensor);
    }
    const auto path = directory / "qwen35-nextn.gguf";
    for (const int predictors : {0, 1, 2}) {
        gguf_set_val_u32(header, "qwen35.nextn_predict_layers", predictors);
        require(gguf_write_to_file(header, path.string().c_str(), false), "NextN fixture write failed");
        tyloi::models::GgufSource source(path);
        const auto config = nlohmann::json::parse(tyloi::models::config_json(source));
        require(config.at("num_hidden_layers") == 3 - predictors && config.at("layer_types").size() == 3 - predictors,
                "GGUF NextN blocks leaked into the ordinary backbone");
        require(config.at("layer_types").at(0) == "linear_attention", "NextN changed the backbone attention types");
        const auto nextn_query = predictors > 0
                                     ? "predictor.block." + std::to_string(predictors - 1) + ".attention.query.weight"
                                     : "model.block.2.attention.query.weight";
        require(source.find_tensor(nextn_query), "NextN tensor record was discarded");
        require(config.at("mtp_num_hidden_layers") == 0, "partial NextN fixture advertised a complete MTP head");
    }
    for (int invalid = 0; invalid < 4; ++invalid) {
        if (invalid == 0)
            gguf_set_val_u32(header, "qwen35.nextn_predict_layers", 3);
        else if (invalid == 1)
            gguf_set_val_u32(header, "qwen35.nextn_predict_layers", 4);
        else if (invalid == 2)
            gguf_set_val_i32(header, "qwen35.nextn_predict_layers", -1);
        else
            gguf_set_val_f32(header, "qwen35.nextn_predict_layers", .5f);
        require(gguf_write_to_file(header, path.string().c_str(), false), "invalid NextN fixture write failed");
        bool rejected = false;
        try {
            tyloi::models::GgufSource source(path);
        } catch (const std::runtime_error& error) {
            rejected = std::string(error.what()).find("NextN layer count") != std::string::npos;
        }
        require(rejected, "invalid GGUF NextN layer count accepted");
    }
    gguf_set_val_u32(header, "qwen35.nextn_predict_layers", 1);
    for (const auto* suffix : {"enorm", "hnorm", "shared_head_norm"}) {
        auto* tensor = ggml_new_tensor_1d(tensors, GGML_TYPE_F32, 128);
        ggml_set_name(tensor, (std::string("blk.2.nextn.") + suffix + ".weight").c_str());
        std::fill_n(static_cast<float*>(tensor->data), 128, .5f);
        gguf_add_tensor(header, tensor);
    }
    auto* fusion = ggml_new_tensor_2d(tensors, GGML_TYPE_F16, 256, 128);
    ggml_set_name(fusion, "blk.2.nextn.eh_proj.weight");
    std::memset(fusion->data, 0, ggml_nbytes(fusion));
    gguf_add_tensor(header, fusion);
    require(gguf_write_to_file(header, path.string().c_str(), false), "MTP fixture write failed");
    {
        tyloi::models::GgufSource source(path);
        const auto config = nlohmann::json::parse(tyloi::models::config_json(source));
        require(config.at("num_hidden_layers") == 2 && config.at("mtp_num_hidden_layers") == 1,
                "GGUF NextN MTP geometry lost");
        require(config.at("mtp_use_dedicated_embeddings") == false, "shared MTP embeddings became dedicated");
        const auto* record = source.find_tensor("predictor.fusion.weight");
        require(record && record->shape == std::vector<int64_t>{128, 256}, "GGUF NextN fusion layout differs");
        for (const auto* name :
             {"predictor.embedding_norm.weight", "predictor.hidden_norm.weight", "predictor.output_norm.weight"})
            require(source.find_tensor(name), "GGUF NextN normalization alias missing");
        const auto norm = source.read("predictor.embedding_norm.weight");
        float norm_value = 0;
        std::memcpy(&norm_value, norm.data() + 12, sizeof(norm_value));
        require(norm_value == .5f, "GGUF NextN changed the absolute normalization weights");
        require(!source.find_tensor("model.block.2.attention.query.weight"),
                "MTP block remained in the backbone namespace");
    }
    gguf_free(header);
    ggml_free(tensors);
}
} // namespace

void d1_source(const std::filesystem::path& directory) {
    const auto root = directory / "d1";
    std::filesystem::create_directories(root);
    const auto path = root / "model.gguf";
    auto file = std::unique_ptr<gguf_context, decltype(&gguf_free)>(gguf_init_empty(), gguf_free);
    auto tensors = std::unique_ptr<ggml_context, decltype(&ggml_free)>(ggml_init({4096, nullptr, false}), ggml_free);
    gguf_set_val_str(file.get(), "general.architecture", "lfm3");
    gguf_set_val_str(file.get(), "lfm3.decision.type", "lfm3-d1");
    for (const auto* name : {"blk.0.attn_norm.weight", "blk.0.post_attention_norm.weight", "blk.0.ffn_norm.weight",
                             "blk.0.post_ffw_norm.weight", "blk.0.attn_gate.weight"}) {
        auto* tensor = ggml_new_tensor_1d(tensors.get(), GGML_TYPE_F32, 2);
        ggml_set_name(tensor, name);
        std::memset(tensor->data, 0, ggml_nbytes(tensor));
        gguf_add_tensor(file.get(), tensor);
    }
    require(gguf_write_to_file(file.get(), path.string().c_str(), false), "D1 GGUF fixture write failed");
    const nlohmann::json config = {
        {"architectures", {"D1Model"}}, {"model_type", "lfm3_vl"}, {"text_config", {{"model_type", "lfm3"}}}};
    std::ofstream(root / "config.json") << config;
    const tyloi::models::GgufSource model(path);
    require(nlohmann::json::parse(tyloi::models::config_json(model)) == config, "D1 config sidecar lost");
    for (const auto* name : {"model.block.0.attention.norm.weight", "model.block.0.attention.output_norm.weight",
                             "model.block.0.mlp.norm.weight", "model.block.0.mlp.output_norm.weight",
                             "model.block.0.attention.gate.weight"})
        require(model.find_tensor(name) != nullptr, "D1 GGUF parameter was assigned to the wrong operation");
    std::ofstream(root / "config.json") << "{}";
    bool rejected = false;
    try {
        const tyloi::models::GgufSource invalid(path);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "D1 accepted an unrelated config sidecar");
}

void hy4_engram_source(const std::filesystem::path& directory) {
    auto main = std::unique_ptr<gguf_context, decltype(&gguf_free)>(gguf_init_empty(), gguf_free);
    auto table = std::unique_ptr<gguf_context, decltype(&gguf_free)>(gguf_init_empty(), gguf_free);
    auto tensors = std::unique_ptr<ggml_context, decltype(&ggml_free)>(ggml_init({4096, nullptr, false}), ggml_free);
    gguf_set_val_str(main.get(), "general.architecture", "hy_v4_flash");
    gguf_set_val_u32(main.get(), "hy_v4_flash.embedding_length_per_layer_input", 4);
    gguf_set_val_u32(main.get(), "hy_v4_flash.block_count", 3);
    gguf_set_val_u32(main.get(), "hy_v4_flash.nextn_predict_layers", 1);
    gguf_set_val_u32(main.get(), "hy_v4_flash.attention.sliding_window", 32);
    gguf_set_val_u32(main.get(), "hy_v4_flash.attention.indexer.top_k", 16);
    gguf_set_val_u32(main.get(), "hy_v4_flash.attention.indexer.kpool", 4);
    gguf_set_val_bool(main.get(), "hy_v4_flash.attention.indexer.kpool_select_tail", true);
    gguf_set_val_u32(main.get(), "hy_v4_flash.attention.indexer.head_count", 2);
    gguf_set_val_u32(main.get(), "hy_v4_flash.attention.indexer.key_length", 8);
    gguf_set_val_u32(main.get(), "hy_v4_flash.rope.dimension_count", 4);
    const std::array<bool, 3> sliding{false, true, false};
    const std::array<bool, 2> sparse{true, false};
    gguf_set_arr_data(main.get(), "hy_v4_flash.attention.sliding_window_pattern", GGUF_TYPE_BOOL, sliding.data(),
                      sliding.size());
    gguf_set_arr_data(main.get(), "hy_v4_flash.attention.indexer.types", GGUF_TYPE_BOOL, sparse.data(), sparse.size());
    gguf_set_val_u16(main.get(), "split.no", 0);
    gguf_set_val_u16(main.get(), "split.count", 2);
    gguf_set_val_u16(table.get(), "split.no", 1);
    gguf_set_val_u16(table.get(), "split.count", 2);
    auto* weight = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_F32, 2, 2);
    ggml_set_name(weight, "token_embd.weight");
    std::memset(weight->data, 0, ggml_nbytes(weight));
    gguf_add_tensor(main.get(), weight);
    for (const auto* role : {"blk.0.ffn_norm.weight", "blk.0.post_attention_norm.weight", "blk.0.post_ffw_norm.weight",
                             "blk.0.ffn_routed_down.weight", "blk.0.indexer_compressor_ape.weight",
                             "blk.2.attn_kv_a_mqa.weight", "blk.2.nextn.eh_proj.weight"}) {
        auto* tensor = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_F32, 2, 2);
        ggml_set_name(tensor, role);
        std::memset(tensor->data, 0, ggml_nbytes(tensor));
        gguf_add_tensor(main.get(), tensor);
    }
    auto* rows = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_F8_E4M3, 4, 3);
    ggml_set_name(rows, "per_layer_token_embd.weight");
    const std::array<uint8_t, 12> bytes{0x00, 0x38, 0x40, 0xb8, 0x3c, 0x00, 0x02, 0x18, 0x01, 0x76, 0x00, 0x7e};
    std::memcpy(rows->data, bytes.data(), bytes.size());
    gguf_add_tensor(table.get(), rows);
    const auto primary = directory / "hy4-00001-of-00002.gguf";
    const auto secondary = directory / "hy4-00002-of-00002.gguf";
    require(gguf_write_to_file(main.get(), primary.string().c_str(), false) &&
                gguf_write_to_file(table.get(), secondary.string().c_str(), false),
            "Hy4 GGUF fixture write failed");
    const tyloi::models::GgufSource model(primary);
    const auto config = nlohmann::json::parse(tyloi::models::config_json(model));
    require(config.at("num_hidden_layers") == 2 && config.at("mtp_num_hidden_layers") == 1 &&
                config.at("layer_types") == nlohmann::json::array({"index_pool_attention", "sliding_attention"}) &&
                config.at("index_pool").at("group_size") == 4 && config.at("index_pool").at("select_tail") == true,
            "Hy4 GGUF IndexPool geometry differs");
    for (const auto* role : {"model.block.0.mlp.norm.weight", "model.block.0.attention.output_norm.weight",
                             "model.block.0.mlp.output_norm.weight", "model.block.0.mlp.latent.down.weight",
                             "model.block.0.attention.indexer.pool.position_bias",
                             "predictor.block.0.attention.key_value_a.weight", "predictor.fusion.weight"})
        require(model.find_tensor(role) != nullptr, "Hy4 GGUF parameter was assigned to the wrong operation");
    const std::string name = "model.associative_memory.embedding.weight";
    const auto* meta = model.find_tensor(name);
    require(meta && meta->dtype == "F8_E4M3" && meta->nbytes == bytes.size() &&
                meta->shape == std::vector<int64_t>({3, 4}),
            "Hy4 Engram FP8 row geometry differs");
    const auto range = model.tensor_file_range(name);
    require(range && range->path == secondary, "Hy4 Engram was not retained as an SSD-backed range");
    const auto row = model.read(name, 4, 4);
    require(row.size() == 4 && std::memcmp(row.data(), bytes.data() + 4, 4) == 0,
            "Hy4 Engram row read changed the FP8 payload");
}

int main(int argc, char** argv) {
    const bool companion_only = argc == 2 && std::string_view(argv[1]) == "--qwen35-nextn-companion";
    if (argc != 1 && !companion_only)
        return 2;
    const auto directory =
        std::filesystem::temp_directory_path() /
        ("tinfer-gguf-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directory(directory);
    try {
        if (companion_only) {
            qwen35_nextn_companion_source(directory);
            std::filesystem::remove_all(tyloi::native_path(directory));
            return 0;
        }
        auto* tensors = ggml_init({1 << 20, nullptr, false});
        auto* gguf = gguf_init_empty();
        gguf_set_val_str(gguf, "general.architecture", "qwen35");
        gguf_set_val_u32(gguf, "qwen35.embedding_length", 256);
        gguf_set_val_u32(gguf, "qwen35.feed_forward_length", 512);
        gguf_set_val_u32(gguf, "qwen35.attention.head_count", 2);
        gguf_set_val_u32(gguf, "qwen35.attention.head_count_kv", 1);
        gguf_set_val_u32(gguf, "qwen35.block_count", 1);
        gguf_set_val_u32(gguf, "qwen35.context_length", 32768);
        gguf_set_val_str(gguf, "tokenizer.ggml.model", "gpt2");
        const char* tokens[]{"a", "b", "c"};
        gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens, 3);
        auto* embedding = ggml_new_tensor_2d(tensors, GGML_TYPE_Q4_K, 256, 3);
        ggml_set_name(embedding, "token_embd.weight");
        std::memset(embedding->data, 17, ggml_nbytes(embedding));
        gguf_add_tensor(gguf, embedding);
        auto* norm = ggml_new_tensor_1d(tensors, GGML_TYPE_F32, 256);
        ggml_set_name(norm, "output_norm.weight");
        for (int i = 0; i < 256; ++i)
            static_cast<float*>(norm->data)[i] = float(i);
        gguf_add_tensor(gguf, norm);
        const auto path = directory / "model.gguf";
        require(gguf_write_to_file(gguf, path.string().c_str(), false), "GGUF write failed");
        raw_part_source(path);
        raw_part_source(path, {}, 2);
        raw_part_source(path, {}, 2, 16, 0);
        raw_part_source(path, {}, 2, 16, 2);
        gguf_set_val_u16(gguf, "split.count", 2);
        gguf_set_val_u16(gguf, "split.no", 0);
        gguf_set_val_i32(gguf, "split.tensors.count", 3);
        const auto split_path = directory / "model-00001-of-00002.gguf";
        require(gguf_write_to_file(gguf, split_path.string().c_str(), false), "GGUF shard write failed");
        bool missing = false;
        try {
            tyloi::models::GgufSource invalid(split_path);
        } catch (const std::runtime_error&) {
            missing = true;
        }
        require(missing, "incomplete GGUF shard set accepted");
        auto* second = gguf_init_empty();
        gguf_set_val_u16(second, "split.count", 2);
        gguf_set_val_u16(second, "split.no", 1);
        auto* extra = ggml_new_tensor_1d(tensors, GGML_TYPE_F32, 256);
        ggml_set_name(extra, "blk.0.attn_norm.weight");
        std::memset(extra->data, 0, ggml_nbytes(extra));
        gguf_add_tensor(second, extra);
        const auto second_path = directory / "model-00002-of-00002.gguf";
        require(gguf_write_to_file(second, second_path.string().c_str(), false), "GGUF second shard write failed");
        const tyloi::models::GgufSource split(second_path);
        require(split.source_paths().size() == 2 && split.tensors().size() == 3 &&
                    split.find_tensor("model.block.0.attention.norm.weight"),
                "GGUF shard discovery failed");
        {
            const auto folder = directory / std::string(92, 'a') / std::string(92, 'b') / std::string(76, 'c');
            std::filesystem::create_directories(tyloi::native_path(folder));
            const auto first = folder / u8"\u03b4-\U0001F9F0-00001-of-00002.gguf";
            const auto last = folder / u8"\u03b4-\U0001F9F0-00002-of-00002.gguf";
            std::filesystem::copy_file(split_path, tyloi::native_path(first));
            std::filesystem::copy_file(second_path, tyloi::native_path(last));
            const auto model = tyloi::open_model_source(last);
            require(model->source_paths().size() == 2 && model->tensors().size() == 3 &&
                        model->find_tensor("model.block.0.attention.norm.weight"),
                    "nested Unicode GGUF shard discovery failed");
        }
        gguf_set_val_u16(second, "split.no", 0);
        require(gguf_write_to_file(second, second_path.string().c_str(), false), "GGUF invalid shard write failed");
        bool mismatched = false;
        try {
            tyloi::models::GgufSource invalid(split_path);
        } catch (const std::runtime_error&) {
            mismatched = true;
        }
        require(mismatched, "GGUF shard number mismatch accepted");
        gguf_free(second);
        gguf_free(gguf);
        ggml_free(tensors);
        auto source = tyloi::open_model_source(path);
        require(source->architecture() == "qwen35", "architecture lost");
        const auto layout = source->tensor_layout();
        require(layout.norm_weight_offset == 0.0 && !layout.linear_attention_a_is_log && layout.qwen_gdn_gguf_layout,
                "canonical Qwen GGUF tensor conventions lost");
        require(!source->find_tensor("token_embd.weight") && !source->find_tensor("output_norm.weight"),
                "canonical GGUF source exposed stored tensor names");
        const auto* table = source->find_tensor("model.token_embedding.weight");
        require(table && table->dtype == "GGUF_Q4_K" && *table->shape == std::vector<int64_t>({3, 256}),
                "GGUF quantized metadata wrong");
        const auto data = read_tensor(*source, table->name);
        require(data.size() == 3 * 144 && data.front() == std::byte{17}, "packed GGUF data changed");
        {
            const auto mirror = directory / "mirror";
            std::filesystem::create_directory(mirror);
            std::filesystem::copy_file(path, mirror / path.filename());
            MirrorSetting setting(mirror);
            tyloi::models::GgufSource mirrored(path);
            const auto read = mirrored.tensor_reader(table->name);
            const auto batch = mirrored.tensor_batch_reader(table->name);
            std::array<std::byte, 19> first{}, last{};
            read(0, first.data(), first.size());
            batch({{13, last.data(), last.size()}});
            require(std::equal(first.begin(), first.end(), data.begin()) &&
                        std::equal(last.begin(), last.end(), data.begin() + 13),
                    "GGUF mirror integration changed original quantized bytes");
        }
        const auto dense = source->read("model.output_norm.weight");
        require(dense.size() == 12 + 256 * 4 && dense[0] == std::byte{1}, "dense prefix missing");
        float end = 0;
        std::memcpy(&end, dense.data() + dense.size() - 4, 4);
        require(end == 255, "dense GGUF data changed");
        const auto config = nlohmann::json::parse(tyloi::models::config_json(*source));
        require(config["vocab_size"] == 3 && config["tie_word_embeddings"] == true, "GGUF config translation wrong");
        auto tokenizer = source->read_asset(tyloi::kTokenizerGgufAsset);
        auto* tok = gguf_init_from_buffer(tokenizer.data(), tokenizer.size(), {true, nullptr});
        require(tok && gguf_get_n_tensors(tok) == 0 && gguf_find_key(tok, "tokenizer.ggml.tokens") >= 0,
                "GGUF tokenizer extraction wrong");
        gguf_free(tok);
        bool bounded = false;
        try {
            source->read_range_into(table->name, 1, nullptr, table->nbytes);
        } catch (const std::out_of_range&) {
            bounded = true;
        }
        require(bounded, "out-of-range GGUF read accepted");
        const auto reader = source->tensor_reader(table->name);
        const auto io_before = source->file_read_stats();
        std::byte probe{};
        reader(0, &probe, 1);
        const auto io_after = source->file_read_stats();
        require(probe == data.front() && io_after.files == 1 && io_after.calls > io_before.calls &&
                    io_after.logical_bytes == io_before.logical_bytes + 1,
                "GGUF reads are missing from source file telemetry");
        source.reset();
        std::byte value{};
        reader(0, &value, 1);
        require(value == std::byte{17}, "retained GGUF reader expired");
        std::filesystem::resize_file(path, 80);
        bool truncated = false;
        try {
            tyloi::models::GgufSource invalid(path);
        } catch (const std::runtime_error&) {
            truncated = true;
        }
        require(truncated, "truncated GGUF accepted");
        qwen35_nextn_source(directory);
        qwen4_source(directory);
        qwen35_nextn_companion_source(directory);
        compact_formats(directory);
        deepseek_source(directory);
        d1_source(directory);
        hy4_engram_source(directory);
        std::filesystem::remove_all(tyloi::native_path(directory));
        return 0;
    } catch (const std::exception& error) {
        std::filesystem::remove_all(tyloi::native_path(directory));
        std::cerr << error.what() << '\n';
        return 1;
    }
}
