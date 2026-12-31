#include "engine/plan.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using tyloi::planning::Model;
using tyloi::planning::Tensor;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

Model model(std::string config) {
    Model result;
    result.config_json = std::move(config);
    return result;
}

void check_qsa_profiles() {
    const auto config = R"json({
        "model_type":"qwen4_moe","num_hidden_layers":4,"max_position_embeddings":4096,
        "num_key_value_heads":2,"head_dim":64,"linear_num_key_heads":2,
        "linear_num_value_heads":4,"linear_key_head_dim":32,"linear_value_head_dim":32,
        "linear_conv_kernel_dim":4,"mtp_num_hidden_layers":2,"indexer_head_dim":32,
        "indexer_compress_ratio":4,"indexer_budget":128
    })json";
    const auto metal = tyloi::planning::cache_profile(model(config), false);
    const auto cuda = tyloi::planning::cache_profile(model(config), true);
    require(metal && cuda, "QSA profile was not derived");
    require(metal->fixed_bytes == 58'946 && cuda->fixed_bytes == 58'368, "QSA fixed bytes changed");
    require(metal->components.size() == 2 && cuda->components.size() == 3, "QSA component count changed");
    require(metal->components[0].bytes_per_row == 512 && metal->components[1].bytes_per_row == 128,
            "Metal QSA rows changed");
    require(cuda->components[0].bytes_per_row == 512 && cuda->components[1].bytes_per_row == 68 &&
                cuda->components[2].bytes_per_row == 68 && cuda->components[0].max_read_rows_per_token == 128,
            "CUDA QSA rows changed");
    require(metal->components[1].row_rounding == "floor" && cuda->components[2].row_rounding == "ceil",
            "QSA row rounding changed");
}

void check_attention_variants() {
    const auto base = R"json({
        "model_type":"qwen3_5_text","num_hidden_layers":4,"max_position_embeddings":4096,
        "num_key_value_heads":2,"head_dim":64,"linear_num_key_heads":2,
        "linear_num_value_heads":4,"linear_key_head_dim":32,"linear_value_head_dim":32,
        "linear_conv_kernel_dim":4,"mtp_num_hidden_layers":2
    })json";
    auto loop = model(R"json({
        "model_type":"sensenova_loop","num_hidden_layers":4,"max_position_embeddings":4096,
        "num_key_value_heads":2,"head_dim":64,"linear_num_key_heads":2,
        "linear_num_value_heads":4,"linear_key_head_dim":32,"linear_value_head_dim":32,
        "linear_conv_kernel_dim":4,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"]
    })json");
    const auto expected = tyloi::planning::cache_profile(model(base), true);
    const auto actual = tyloi::planning::cache_profile(loop, true);
    require(expected && actual && actual->fixed_bytes == expected->fixed_bytes &&
                actual->components[0].bytes_per_row == expected->components[0].bytes_per_row,
            "native loop layer schedule changed");
    loop.config_json = R"json({
        "model_type":"sensenova_loop","num_hidden_layers":4,"max_position_embeddings":4096,
        "num_key_value_heads":2,"head_dim":64,"linear_num_key_heads":2,
        "linear_num_value_heads":4,"linear_key_head_dim":32,"linear_value_head_dim":32,
        "linear_conv_kernel_dim":4,"recurrent_layer_pattern":[true,true,true,false]
    })json";
    require(tyloi::planning::cache_profile(loop, true).has_value(), "legacy loop pattern was rejected");
    loop.config_json =
        R"json({"model_type":"sensenova_loop","num_hidden_layers":4,"max_position_embeddings":4096})json";
    require(!tyloi::planning::cache_profile(loop, true), "incomplete loop geometry was accepted");

    auto deepseek = model(R"json({
        "model_type":"deepseek_v4","num_hidden_layers":4,"max_position_embeddings":4096,
        "num_key_value_heads":2,"head_dim":64,"index_head_dim":32,
        "sliding_window":64,"compress_ratios":[0,4,4,128]
    })json");
    const auto profile = tyloi::planning::cache_profile(deepseek, false);
    require(profile && profile->fixed_bytes == 74'752 && profile->components.size() == 3,
            "compressed attention profile changed");
    require(profile->components[0].tokens_per_row == 4 && profile->components[0].bytes_per_row == 256 &&
                profile->components[2].tokens_per_row == 128 && profile->components[2].bytes_per_row == 128,
            "compressed attention rows changed");
}

void check_ordinary_profile_and_safety() {
    auto qwen = model(R"json({
        "model_type":"qwen3","num_attention_heads":4,"num_key_value_heads":2,
        "head_dim":64,"hidden_size":256,"num_hidden_layers":2,"max_position_embeddings":4096
    })json");
    const auto profile = tyloi::planning::cache_profile(qwen, true);
    require(profile && profile->max_context == 4096 && profile->components.size() == 1 &&
                profile->components[0].bytes_per_row == 1'024,
            "ordinary cache profile changed");

    qwen.config_json = "{";
    require(!tyloi::planning::cache_profile(qwen, true) && !tyloi::planning::yarn_limits(qwen).supported,
            "malformed config was not handled safely");
    qwen.config_json = R"json({"model_type":"unknown","num_hidden_layers":2,"max_position_embeddings":4096})json";
    require(!tyloi::planning::cache_profile(qwen, true), "unknown model was accepted");
    qwen.config_json = R"json({"model_type":"qwen3","num_attention_heads":4,"num_key_value_heads":2,
        "hidden_size":256,"num_hidden_layers":2,"max_position_embeddings":9007199254740992})json";
    require(!tyloi::planning::cache_profile(qwen, true), "overflowing geometry was accepted");
}

void check_decision_weight_memory() {
    auto decision = model(R"json({
        "model_type":"qwen3","num_attention_heads":4,"num_key_value_heads":2,
        "head_dim":64,"hidden_size":256,"num_hidden_layers":2,"max_position_embeddings":65536
    })json");
    decision.structured_decisions = true;
    decision.tensors = {
        {"model.block.0.mlp.up.weight", 4096, "F8_E4M3", {}},
        {"model.block.1.mlp.up.weight", 8192, "F8_E4M3", {}},
        {"model.token_embedding.weight", 16384, "Q4_K", {}},
        {"model.output_norm.weight", 512, "F16", {256}},
        {"vision.block.0.attn.qkv.weight", 1024, "BF16", {16, 32}},
    };
    const auto memory = tyloi::planning::decision_weight_memory(decision);
    require(memory && memory->stream_vram_bytes == 278'528 && memory->stream_ram_bytes == 28'672 &&
                memory->resident_vram_bytes == 290'816,
            "decision memory estimate changed");
    const auto profile = tyloi::planning::cache_profile(decision, true);
    require(profile && profile->weight_memory && profile->weight_memory->stream_vram_bytes == 278'528,
            "decision memory was not attached to the profile");

    decision.vision_resident = true;
    const auto resident = tyloi::planning::decision_weight_memory(decision);
    require(resident && resident->resident_vram_bytes == 291'840, "resident vision estimate changed");

    decision.vision_resident = false;
    decision.decision_vocabulary_readout = true;
    const auto vocabulary = tyloi::planning::decision_weight_memory(decision);
    require(vocabulary && vocabulary->stream_vram_bytes == 17'408 && vocabulary->stream_ram_bytes == 28'672 &&
                vocabulary->resident_vram_bytes == 29'696,
            "vocabulary readout estimate changed");

    auto d1 = model(R"json({"architectures":["D1Model"],"text_config":{"hidden_size":256}})json");
    d1.decision_vocabulary_readout = true;
    d1.tensors = {
        {"model.language_model.layers.0.up.weight", 16, "F32", {4}},
        {"blk.0.down.weight", 16, "F16", {8}},
        {"token_embd.weight", 1024, "Q4_K", {}},
        {"embedding_norm.weight", 1024, "F32", {256}},
    };
    const auto d1_memory = tyloi::planning::decision_weight_memory(d1);
    require(d1_memory && d1_memory->stream_vram_bytes == 1'056 && d1_memory->stream_ram_bytes == 1'296 &&
                d1_memory->resident_vram_bytes == 1'808,
            "D1 decision memory estimate changed");
}

void check_yarn_limits() {
    auto model_config = model(R"json({"model_type":"qwen4","max_position_embeddings":2147483647})json");
    auto limits = tyloi::planning::yarn_limits(model_config);
    require(!limits.supported && limits.native == 2'147'483'647 && limits.maximum == limits.native &&
                limits.factor == 1,
            "YARN context limit changed");

    model_config.config_json = R"json({
        "model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text",
        "max_position_embeddings":32768,"rope_parameters":{"full_attention":{
        "rope_type":"yarn","factor":4,"original_max_position_embeddings":4096}}}
    })json";
    limits = tyloi::planning::yarn_limits(model_config);
    require(limits.supported && limits.native == 4096 && limits.maximum == 16384 && limits.factor == 4,
            "YARN limits changed");

    model_config.architecture = "llama";
    model_config.config_json = R"json({"max_position_embeddings":4096})json";
    limits = tyloi::planning::yarn_limits(model_config);
    require(!limits.supported && limits.native == 4096 && limits.maximum == 4096,
            "unsupported YARN architecture changed");
}

} // namespace

int main() {
    try {
        check_qsa_profiles();
        check_attention_variants();
        check_ordinary_profile_and_safety();
        check_decision_weight_memory();
        check_yarn_limits();
        std::cout << "cache_profile_tests=5 passed=5\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "cache_profile_test failure=" << error.what() << '\n';
        return 1;
    }
}
