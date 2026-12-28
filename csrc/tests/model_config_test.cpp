#include "models/deepseek_v4/config.h"
#include "models/glm5_next/config.h"
#include "models/qwen4_exp/config.h"
#include "models/qwen4/config.h"
#include "models/qwen4/runtime_family.h"
#include "models/qwen4_exp/runtime_family.h"
#include "models/gemma4/config.h"
#include "models/glm_dsa/config.h"
#include "models/nemotron_h/config.h"
#include "models/minicpmo45/config.h"
#include "models/qwen35/config.h"
#include "engine/models/source/model_config.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr bool check_target_taps() {
    struct Taps {
        int saved = 0;
        constexpr bool contains(std::int64_t i,
                                tyloi::models::TargetTapSource = tyloi::models::TargetTapSource::layer_output) const {
            return i == 1;
        }
        constexpr void capture(std::int64_t i, int value) {
            if (contains(i))
                saved = value;
        }
    } taps;
    const auto input = tyloi::models::qwen4::target_tap_plan;
    const auto output = tyloi::models::qwen4_exp::target_tap_plan;
    if (input.available_layers(4) != 3 || output.available_layers(4) != 4 || input.available_layers(0) != 0 ||
        input.feature_key != "\nattention-input" || !output.feature_key.empty())
        return false;
    int value = 8;
    if (input.streams(4).count != 1 || output.streams(4).count != 4 || input.input_slot(taps, 0, value) ||
        input.input_slot(taps, 2, value) != &value || output.input_slot(taps, 2, value) ||
        input.needs_output(taps, 1) || !output.needs_output(taps, 1))
        return false;
    input.capture(taps, 1, 3, 4);
    if (taps.saved)
        return false;
    input.capture(taps, 2, 5, 6);
    if (taps.saved != 5)
        return false;
    output.capture(taps, 1, 7, 8);
    return taps.saved == 8;
}
static_assert(check_target_taps());

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

} // namespace

int main() {
    try {
        const auto deepseek = tyloi::models::deepseek_v4::Config::from_json(R"({
            "model_type":"deepseek_v4","vocab_size":128,"hidden_size":64,
            "num_hidden_layers":2,"num_attention_heads":4,
            "num_key_value_heads":1,"max_position_embeddings":4096,
            "head_dim":16,"compress_ratios":[2,4,8],"num_hash_layers":1,
            "compress_rope_theta":160000,
            "rope_scaling":{"original_max_position_embeddings":4096,
            "factor":2,"beta_fast":16,"beta_slow":2}})");
        require(deepseek.compress_ratios == std::vector<std::int64_t>({2, 4}) && deepseek.hash_layer_count == 1 &&
                    deepseek.compress_rope_base == 160000.0 && deepseek.rope_original_positions == 4096 &&
                    deepseek.rope_factor == 2.0 && deepseek.rope_beta_fast == 16.0 && deepseek.rope_beta_slow == 2.0,
                "DeepSeek V4 config was not normalized");

        const auto gemma = tyloi::models::gemma4::Config::from_json(R"({
            "model_type":"gemma4","vocab_size":128,"hidden_size":64,
            "intermediate_size":192,"num_hidden_layers":2,
            "num_attention_heads":4,"num_key_value_heads":2,
            "max_position_embeddings":4096,"head_dim":16,
            "global_head_dim":32,"num_global_key_value_heads":4,
            "sliding_window":1024,"attention_k_eq_v":true,
            "num_experts":8,"num_experts_per_tok":2,
            "moe_intermediate_size":48,
            "full_attention":{"rope_theta":20000,
            "partial_rotary_factor":0.5},
            "sliding_attention":{"rope_theta":5000}})");
        require(gemma.global_head_dim == 32 && gemma.num_global_key_value_heads == 4 && gemma.sliding_window == 1024 &&
                    gemma.rope_base == 20000.0 && gemma.rotary_dim == 8 && gemma.sliding_rope_base == 5000.0 &&
                    gemma.attention_key_equals_value && gemma.num_experts == 8 && gemma.num_experts_per_tok == 2 &&
                    gemma.moe_intermediate_size == 48,
                "Gemma4 config was not normalized");

        const auto glm = tyloi::models::glm_dsa::Config::from_json(R"({
            "model_type":"glm_dsa","vocab_size":128,"hidden_size":64,
            "intermediate_size":192,"num_hidden_layers":3,
            "num_attention_heads":4,"num_key_value_heads":4,
            "max_position_embeddings":4096,"head_dim":16,
            "indexer_types":["full","shared","full"],
            "mlp_layer_types":["dense","sparse","dense"]})");
        require(glm.indexer_types.size() == 3 && glm.indexer_types[1] == "shared" && glm.mlp_layer_types[1] == "sparse",
                "GLM DSA config was not normalized");

        bool rejected = false;
        try {
            static_cast<void>(tyloi::models::glm_dsa::Config::from_json(R"({
                "model_type":"glm_dsa","vocab_size":128,"hidden_size":64,
                "intermediate_size":192,"num_hidden_layers":3,
                "num_attention_heads":4,"num_key_value_heads":4,
                "max_position_embeddings":4096,"head_dim":16,
                "indexer_types":["shared","full","full"],
                "mlp_layer_types":["dense","dense","dense"]})"));
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "invalid GLM DSA schedule was accepted");

        tyloi::ModelGraph graph;
        graph.backbone = "qwen3_5";
        const auto qwen = tyloi::models::qwen35::Config::from_json(R"({
            "model_type":"qwen3_5","text_config":{
            "model_type":"qwen3_5_text","vocab_size":128,
            "hidden_size":64,"intermediate_size":192,
            "num_hidden_layers":2,"num_attention_heads":4,
            "num_key_value_heads":2,"max_position_embeddings":4096,
            "head_dim":16,"attn_output_gate":true,
            "layer_types":["full_attention","linear_attention"],
            "rope_parameters":{"full_attention":{"rope_theta":10000.0,
            "partial_rotary_factor":0.5}}}})",
                                                                   graph);
        require(qwen.model_type == "qwen3_5" && qwen.hidden_size == 64 && qwen.head_dim == 16 &&
                    qwen.layer_types.size() == 2 && qwen.layer_types[1] == "linear_attention" &&
                    qwen.attention_output_gate && qwen.rope_base == 10000.0 && qwen.rotary_dim == 8 &&
                    qwen.linear_k_size() == 256 && qwen.linear_v_size() == 512 && !qwen.grid_vision,
                "Qwen3.5 config was not normalized");

        const auto qwen_moe = tyloi::models::qwen35::Config::from_json(R"({
            "model_type":"qwen3_5_moe","text_config":{
            "model_type":"qwen3_5_moe_text","vocab_size":128,
            "hidden_size":64,"num_hidden_layers":2,
            "num_attention_heads":4,"num_key_value_heads":2,
            "max_position_embeddings":4096,"head_dim":16,
            "num_experts":8,"num_experts_per_tok":2,
            "moe_intermediate_size":48,
            "shared_expert_intermediate_size":96,
            "layer_types":["full_attention","linear_attention"]}})",
                                                                       graph);
        require(qwen_moe.intermediate_size == 0 && qwen_moe.num_experts == 8 && qwen_moe.num_experts_per_tok == 2 &&
                    qwen_moe.moe_intermediate_size == 48 && qwen_moe.shared_expert_intermediate_size == 96,
                "Qwen3.5 MoE config was not normalized without intermediate_size");

        const auto minicpm = tyloi::models::minicpmo45::Config::from_json(R"({
            "version":"4.5","model_type":"minicpmo45","vocab_size":128,
            "hidden_size":4096,"intermediate_size":12288,
            "num_hidden_layers":36,"num_attention_heads":32,
            "num_key_value_heads":8,"max_position_embeddings":4096,
            "head_dim":128,"hidden_act":"silu","attention_bias":false,
            "use_sliding_window":false})");
        require(minicpm.version == "4.5" && !minicpm.attention_bias && !minicpm.use_sliding_window,
                "MiniCPM-o config was not normalized");

        const auto nope = tyloi::models::ModelConfig::from_json(R"({
            "model_type":"nemotron_h","vocab_size":128,"hidden_size":64,
            "num_hidden_layers":2,"num_attention_heads":4,
            "num_key_value_heads":2,"max_position_embeddings":4096,
            "head_dim":16,"positional_encoding":"none"})");
        require(nope.positional_encoding == tyloi::models::PositionalEncoding::none && nope.rotary_dim == 0,
                "NoPE model config retained a rotary dimension");
        rejected = false;
        try {
            static_cast<void>(tyloi::models::ModelConfig::from_json(R"({
                "model_type":"nemotron_h","vocab_size":128,"hidden_size":64,
                "num_hidden_layers":2,"num_attention_heads":4,
                "num_key_value_heads":2,"max_position_embeddings":4096,
                "head_dim":16,"positional_encoding":"absolute"})"));
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "unknown positional_encoding was accepted");

        auto released = nlohmann::json::parse(R"({
            "model_type":"nemotron_h_omni","tie_word_embeddings":false,
            "llm_config":{"model_type":"nemotron_h","vocab_size":128,
            "hidden_size":64,"intermediate_size":128,"num_attention_heads":4,
            "num_key_value_heads":2,"head_dim":16,"max_position_embeddings":4096,
            "layer_norm_epsilon":1e-5,"layers_block_type":["mamba","moe","attention"],
            "mamba_num_heads":4,"mamba_head_dim":8,"ssm_state_size":32,
            "n_groups":2,"conv_kernel":4,"use_conv_bias":true,
            "mamba_hidden_act":"silu","mamba_ssm_cache_dtype":"float32",
            "time_step_limit":[0.001,0.1],"n_routed_experts":4,
            "num_experts_per_tok":2,"moe_intermediate_size":8,"moe_latent_size":16,
            "moe_shared_expert_intermediate_size":12,"mlp_hidden_act":"relu2",
            "norm_topk_prob":true,"routed_scaling_factor":5.0,"n_shared_experts":1,
            "n_group":1,"topk_group":1,"num_nextn_predict_layers":1,
            "mtp_layers_block_type":["attention","moe"]}})");
        const auto predictor = tyloi::models::nemotron_h::Config::from_json(released.dump(), tyloi::ModelGraph{});
        require(predictor.num_nextn_predict_layers == 1 && predictor.mtp_mixers ==
                                                               std::vector<tyloi::models::nemotron_h::MixerKind>{
                                                                   tyloi::models::nemotron_h::MixerKind::full_attention,
                                                                   tyloi::models::nemotron_h::MixerKind::moe},
                "Nemotron-H MTP schedule was not normalized");
        // The predictor stage owns attention history only; a mamba sub-block
        // and a second stage have no runtime representation.
        for (const auto& [field, value] : std::vector<std::pair<std::string, nlohmann::json>>{
                 {"mtp_layers_block_type", nlohmann::json::array({"mamba", "moe"})}, {"num_nextn_predict_layers", 2}}) {
            auto broken = released;
            broken["llm_config"][field] = value;
            rejected = false;
            try {
                static_cast<void>(tyloi::models::nemotron_h::Config::from_json(broken.dump(), tyloi::ModelGraph{}));
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            require(rejected, "invalid Nemotron-H MTP schedule was accepted");
        }
        auto orphaned = released;
        orphaned["llm_config"].erase("num_nextn_predict_layers");
        rejected = false;
        try {
            static_cast<void>(tyloi::models::nemotron_h::Config::from_json(orphaned.dump(), tyloi::ModelGraph{}));
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "orphaned Nemotron-H MTP schedule was accepted");

        auto flash = nlohmann::json::parse(R"({
            "model_type":"qwen4_exp_text","vocab_size":128,"hidden_size":32,
            "num_hidden_layers":2,"max_position_embeddings":512,
            "num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,
            "full_attention_interval":2,"hc_count":4,"hc_lowrank":8,
            "layer_types":["linear_attention","full_attention"],
            "linear_num_key_heads":2,"linear_num_value_heads":4,
            "linear_key_head_dim":4,"linear_value_head_dim":4,"linear_conv_kernel_dim":4,
            "num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":16,
            "shared_expert_intermediate_size":16,"indexer_n_heads":2,
            "indexer_head_dim":8,"indexer_kv_heads":1,"indexer_compress_ratio":2,
            "indexer_budget":8,"ple_conv_kernel_size":4,"ngram_size":2,
            "heads_per_ngram":4,"split_ngram_parts":2,"ngram_vocab_size_base":16,
            "ple_embed_dim":32,"mtp_num_hidden_layers":0,"mtp":{"num_hidden_layers":1}})");
        require(tyloi::models::qwen4_exp::Config::from_json(flash.dump()).predictor_layers == 0,
                "disabled predictor retained in source config must not activate MTP");
        flash["mtp_num_hidden_layers"] = 1;
        require(tyloi::models::qwen4_exp::Config::from_json(flash.dump()).predictor_layers == 1,
                "matching active predictor configuration was rejected");
        auto qwen4_moe = flash;
        qwen4_moe.update({{"model_type", "qwen4_moe_text"},
                          {"vocab_size", 248320},
                          {"hidden_size", 2048},
                          {"num_hidden_layers", 40},
                          {"max_position_embeddings", 1048576},
                          {"num_attention_heads", 16},
                          {"num_key_value_heads", 2},
                          {"head_dim", 256},
                          {"full_attention_interval", 4},
                          {"hc_count", 4},
                          {"hc_lowrank", 256},
                          {"linear_num_key_heads", 16},
                          {"linear_num_value_heads", 32},
                          {"linear_key_head_dim", 128},
                          {"linear_value_head_dim", 128},
                          {"num_experts", 256},
                          {"num_experts_per_tok", 8},
                          {"moe_intermediate_size", 512},
                          {"shared_expert_intermediate_size", 512},
                          {"indexer_n_heads", 4},
                          {"indexer_head_dim", 128},
                          {"indexer_compress_ratio", 4},
                          {"indexer_budget", 2048},
                          {"ngram_size", 3},
                          {"heads_per_ngram", 8},
                          {"split_ngram_parts", 128},
                          {"ngram_vocab_size_base", 10000000},
                          {"ple_embed_dim", 2048},
                          {"ple_layer_ids", {2}},
                          {"eos_token_id", 248044},
                          {"output_gate_type", "sigmoid"},
                          {"partial_rotary_factor", 0.25},
                          {"rope_parameters",
                           {{"rope_theta", 10000000}, {"mrope_interleaved", true}, {"mrope_section", {11, 11, 10}}}}});
        qwen4_moe["layer_types"] = nlohmann::json::array();
        for (int layer = 0; layer < 40; ++layer)
            qwen4_moe["layer_types"].push_back((layer + 1) % 4 ? "linear_attention" : "full_attention");
        const auto official_moe = tyloi::models::qwen4::Config::from_json(
            nlohmann::json{{"model_type", "qwen4_moe"}, {"text_config", qwen4_moe}}.dump());
        require(official_moe.layers == 40 && official_moe.hidden == 2048 && official_moe.experts == 256 &&
                    official_moe.topk == 8 && official_moe.moe_width == 512 && official_moe.rank == 256 &&
                    official_moe.rotary == 64 && official_moe.predictor_layers == 1 && !official_moe.silu_gate &&
                    official_moe.position_embedding_layer(1) && official_moe.routing().normalize,
                "Qwen4-35B-A3B config did not reach the shared QSA/MoE contract");
        rejected = false;
        try {
            (void)tyloi::models::qwen4_exp::Config::from_json(qwen4_moe.dump());
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "Flash-Next accepted a Qwen4 config");
        rejected = false;
        try {
            (void)tyloi::models::qwen4::Config::from_json(flash.dump());
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "Qwen4 accepted a Flash-Next config");
        qwen4_moe.erase("mtp_num_hidden_layers");
        qwen4_moe["num_mtp_layers"] = 1;
        for (auto& type : qwen4_moe["layer_types"])
            if (type == "full_attention")
                type = "indexed_attention";
        require(tyloi::models::qwen4::Config::from_json(qwen4_moe.dump()).predictor_layers == 1 &&
                    !tyloi::models::qwen4::Config::from_json(qwen4_moe.dump()).linear_layer(3),
                "normalized Qwen4 MoE attention or MTP aliases were not accepted");
        qwen4_moe["model_type"] = "qwen4_text";
        rejected = false;
        try {
            static_cast<void>(tyloi::models::qwen4::Config::from_json(qwen4_moe.dump()));
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "Qwen4 dense config silently accepted routed experts");
        for (auto count : {-1, 2}) {
            flash["mtp_num_hidden_layers"] = count;
            rejected = false;
            try {
                static_cast<void>(tyloi::models::qwen4_exp::Config::from_json(flash.dump()));
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            require(rejected, "invalid active predictor configuration was accepted");
        }

        auto dense_qsa = flash;
        dense_qsa["model_type"] = "qwen4_text";
        dense_qsa["num_experts"] = 0;
        dense_qsa["intermediate_size"] = 48;
        dense_qsa["hc_count"] = 1;
        dense_qsa["mtp_num_hidden_layers"] = 0;
        const auto dense_config = tyloi::models::qwen4::Config::from_json(dense_qsa.dump());
        require(dense_config.experts == 0 && dense_config.topk == 0 && dense_config.shared_width == 0 &&
                    dense_config.moe_width == 48 && dense_config.streams == 1,
                "Dense QSA retained routed or GR geometry");
        dense_qsa["num_experts"] = 8;
        rejected = false;
        try {
            tyloi::models::qwen4::Config::from_json(dense_qsa.dump());
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "Dense Qwen4 accepted routed expert configuration");
        std::cout << "model config tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "model config tests failed: " << error.what() << '\n';
        return 1;
    }
}
