#include "engine/models/source/model_graph.h"
#include "engine/models/source/model_config.h"
#include "engine/models/source/legacy_names.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace {

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <typename Callable> void require_invalid(Callable&& callable, const char* message) {
    try {
        callable();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

} // namespace

int main() {
    try {
        using tyloi::models::context_defaults;
        require(context_defaults(R"({"max_position_embeddings":1048576})").context_size == 32768,
                "dense context default");
        require(
            context_defaults(
                R"({"text_config":{"indexer_head_dim":128,"indexer_compress_ratio":4,"max_position_embeddings":1048576}})")
                    .context_size == 262144,
            "pooled sparse context default");
        require(context_defaults(R"({"index_head_dim":128,"max_position_embeddings":1048576})").context_size == 262144,
                "sparse indexer context default");
        require(context_defaults(R"({"index_head_dim":128,"max_position_embeddings":131072})").context_size == 131072,
                "default respects model capacity");
        require(!context_defaults(R"({"index_head_dim":0})").sparse_attention, "disabled indexer is not sparse");
        require(context_defaults(R"({"index_pool":{"key_head_dim":128,"group_size":4,"token_budget":2048}})")
                        .context_size == 262144,
                "indexed pool context default");
        require(context_defaults(R"({"max_seq_length":8192,"language_config":{"index_head_dim":128}})").context_size ==
                    8192,
                "outer capacity limits nested sparse default");
        const auto graph = tyloi::ModelGraph::from_json(R"json({
          "schema_version": 1,
          "architecture": "qwen3_5",
          "canonical_naming": {"namespace": "mfq.tensor", "version": 1, "component_roots": ["model", "vision", "predictor"]},
          "topology": {"text_layers": 64, "vision_layers": 27, "predictor_layers": 1},
          "graph": {"kind": "causal_lm", "backbone": "qwen3_5"},
          "components": [
            {"kind": "text", "tensor_root": "model", "implementation": "qwen3_5", "policy": "decoder"},
            {"kind": "vision", "tensor_root": "vision", "implementation": "grid_vit", "policy": "optional", "input_contract": "grid_vision.v1", "position_policy": "grid_mrope"},
            {"kind": "predictor", "tensor_root": "predictor", "implementation": "next_token_prediction", "policy": "optional"}
          ],
          "capabilities": ["text", "vision", "speculative_prediction"]
        })json");
        require(graph.graph_kind == "causal_lm", "graph kind mismatch");
        require(graph.backbone == "qwen3_5", "backbone mismatch");
        require(graph.tensor_namespace == "mfq.tensor", "namespace mismatch");
        require(graph.topology.text_layers == 64, "text topology mismatch");
        require(graph.has_component("vision"), "Vision component was lost");
        require(graph.component("vision")->implementation == "grid_vit", "Vision implementation mismatch");
        require(graph.component("vision")->input_contract == "grid_vision",
                "legacy vision contract was not normalized");
        require(graph.component("vision")->position_policy == "grid_mrope", "position policy mismatch");
        require(graph.has_component("predictor"), "predictor component was lost");
        require(graph.has_capability("speculative_prediction"), "predictor capability was lost");

        require_invalid(
            [] {
                (void)tyloi::ModelGraph::from_json(R"json({
                  "schema_version": 1,
                  "architecture": "qwen3_5",
                  "canonical_naming": {"namespace": "hf.tensor", "version": 1, "component_roots": ["model"]},
                  "graph": {"kind": "causal_lm", "backbone": "qwen3_5"},
                  "topology": {"text_layers": 1},
                  "components": [{"kind": "text", "tensor_root": "model", "implementation": "qwen3_5"}]
                })json");
            },
            "foreign tensor namespace was accepted");
        require_invalid(
            [] {
                (void)tyloi::ModelGraph::from_json(R"json({
                  "schema_version": 1,
                  "architecture": "qwen3_5",
                  "canonical_naming": {"namespace": "mfq.tensor", "version": 1, "component_roots": ["model"]},
                  "graph": {"kind": "causal_lm", "backbone": "qwen3_5"},
                  "topology": {"text_layers": 1, "vision_layers": 1},
                  "components": [{"kind": "text", "tensor_root": "model", "implementation": "qwen3_5"}]
                })json");
            },
            "missing Vision component was accepted");
        require_invalid(
            [] {
                (void)tyloi::ModelGraph::from_json(R"json({
                  "schema_version": 1,
                  "architecture": "qwen3_5",
                  "canonical_naming": {"namespace": "mfq.tensor", "version": 1, "component_roots": ["model"]},
                  "graph": {"kind": "causal_lm", "backbone": "qwen3_5"},
                  "topology": {"text_layers": 1},
                  "components": [
                    {"kind": "text", "tensor_root": "model", "implementation": "qwen3_5"},
                    {"kind": "text", "tensor_root": "model", "implementation": "qwen3_5"}
                  ]
                })json");
            },
            "duplicate text component was accepted");

        const std::unordered_set<std::string> inferred_qwen_tensors{
            "model.visual.patch_embed.proj.weight",
            "mtp.fc.weight",
        };
        const auto inferred_qwen = tyloi::ModelGraph::infer(
            "qwen3_8",
            R"json({
              "model_type":"qwen3_5",
              "num_hidden_layers":64,
              "mtp_num_hidden_layers":1,
              "vision_config":{"depth":27}
            })json",
            [&](std::string_view name) { return inferred_qwen_tensors.count(std::string(name)) != 0; });
        require(inferred_qwen.architecture == "qwen3_5" && inferred_qwen.backbone == "qwen3_5",
                "inferred Qwen identity was not normalized");
        require(inferred_qwen.has_component("vision") && inferred_qwen.has_component("predictor"),
                "inferred Qwen component inventory was not recovered");
        require(inferred_qwen.topology.text_layers == 64 && inferred_qwen.topology.vision_layers == 27 &&
                    inferred_qwen.topology.predictor_layers == 1,
                "inferred Qwen topology was not recovered");

        const auto inferred_qwen4 = tyloi::ModelGraph::infer(
            "qwen4_exp-hf-full-mfq",
            R"json({"model_type":"qwen4_exp","text_config":{"model_type":"qwen4_exp_text","num_hidden_layers":2,"mtp_num_hidden_layers":1}})json",
            [](std::string_view name) { return name == "predictor.fusion.hidden.weight"; });
        require(inferred_qwen4.has_component("predictor") && inferred_qwen4.topology.predictor_layers == 1,
                "inferred Qwen4 split predictor fusion was not recovered");

        const auto qwen4_moe = tyloi::ModelGraph::infer(
            "qwen4_moe",
            R"json({"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","num_hidden_layers":40,"mtp_num_hidden_layers":1},"vision_config":{"depth":27}})json",
            [](std::string_view name) {
                return name == "mtp.fc_hidden.weight" || name == "model.visual.patch_embed.proj.weight";
            });
        require(qwen4_moe.architecture == "qwen4_moe" && qwen4_moe.backbone == "qwen4_moe" &&
                    qwen4_moe.has_component("predictor") && qwen4_moe.has_component("vision") &&
                    qwen4_moe.topology.text_layers == 40 && qwen4_moe.topology.predictor_layers == 1 &&
                    qwen4_moe.topology.vision_layers == 27,
                "Qwen4 MoE did not retain its own backbone and optional components");
        const auto qwen4_moe_names = tyloi::models::legacy_names(
            "qwen4_moe",
            R"json({"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","num_hidden_layers":40,"mtp_num_hidden_layers":1}})json",
            {"model.language_model.layers.0.mlp.experts.gate_up_proj",
             "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
             "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight",
             "mtp.layers.0.mlp.experts.down_proj"});
        require(qwen4_moe_names.canonical_to_stored.at("model.block.0.mlp.experts.gate_up.weight") ==
                        "model.language_model.layers.0.mlp.experts.gate_up_proj" &&
                    qwen4_moe_names.canonical_to_stored.at("model.block.3.attention.indexer.query_key.weight") ==
                        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight" &&
                    qwen4_moe_names.canonical_to_stored.at("model.block.1.position_embedding.ngram.shard.127.weight") ==
                        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight" &&
                    qwen4_moe_names.canonical_to_stored.at("predictor.block.0.mlp.experts.down.weight") ==
                        "mtp.layers.0.mlp.experts.down_proj",
                "Qwen4 MoE source tensors were not mapped to shared operators");

        const std::unordered_set<std::string> inferred_v41_tensors{
            "vision.patch_embedding.weight",
            "predictor.stage.0.main_projection.weight",
        };
        const auto inferred_v41 = tyloi::ModelGraph::infer(
            "deepseek_v41",
            R"json({
              "model_type":"deepseek_v41",
              "text_config":{
                "model_type":"deepseek_v41_text",
                "num_hidden_layers":40,
                "num_nextn_predict_layers":3
              },
              "vision_config":{"num_hidden_layers":32}
            })json",
            [&](std::string_view name) { return inferred_v41_tensors.count(std::string(name)) != 0; });
        require(inferred_v41.architecture == "deepseek_v41" && inferred_v41.backbone == "deepseek_v41",
                "inferred DeepSeek-V4.1 was folded into the V4 runtime");
        require(inferred_v41.component("vision") != nullptr &&
                    inferred_v41.component("vision")->implementation == "deepseek_v41_vision" &&
                    inferred_v41.component("predictor") != nullptr &&
                    inferred_v41.component("predictor")->implementation == "deepseek_v41_dspark",
                "inferred DeepSeek-V4.1 components were not recovered");

        const auto generic =
            tyloi::ModelGraph::infer("qwen2_legacy", R"json({"model_type":"qwen2","num_hidden_layers":32})json",
                                     [](std::string_view) { return false; });
        require(generic.architecture == "qwen2" && generic.backbone == "generic_qwen" && generic.components.size() == 1,
                "legacy generic decoder compatibility escaped normalization");

        const auto aliases =
            tyloi::models::legacy_names("qwen3_8-hf-mfq", R"json({"model_type":"qwen3_5","num_hidden_layers":1})json",
                                        {
                                            "model.language_model.embed_tokens.weight",
                                            "model.language_model.layers.0.self_attn.q_proj.weight",
                                            "model.language_model.layers.0.mlp.down_proj.weight",
                                            "model.language_model.layers.0.mlp.down_proj.weight.in_high",
                                        });
        require(aliases.canonical_to_stored.at("model.token_embedding.weight") ==
                    "model.language_model.embed_tokens.weight",
                "legacy root tensor alias was not canonicalized");
        require(aliases.canonical_to_stored.at("model.block.0.attention.query.weight") ==
                    "model.language_model.layers.0.self_attn.q_proj.weight",
                "legacy block tensor alias was not canonicalized");
        require(aliases.canonical_to_stored.at("model.block.0.mlp.down.weight.in_high") ==
                    "model.language_model.layers.0.mlp.down_proj.weight.in_high",
                "derived legacy tensor alias was not canonicalized");

        const auto qwen4_source = tyloi::models::legacy_names(
            "qwen4_exp-hf-full-mfq",
            R"json({"model_type":"qwen4_exp","text_config":{"model_type":"qwen4_exp_text","num_hidden_layers":2,"mtp_num_hidden_layers":1}})json",
            {
                "model.language_model.embed_tokens.weight",
                "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
                "model.language_model.layers.0.mlp.experts.3.gate_proj.weight",
                "model.language_model.layers.2.self_attn.q_proj.weight",
                "mtp.fc_hidden.weight",
            });
        require(qwen4_source.canonical_to_stored.at("model.token_embedding.weight") ==
                        "model.language_model.embed_tokens.weight" &&
                    qwen4_source.canonical_to_stored.at("model.block.0.attention.mhc.pre.norm.weight") ==
                        "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight" &&
                    qwen4_source.canonical_to_stored.at("model.block.0.mlp.experts.3.gate.weight") ==
                        "model.language_model.layers.0.mlp.experts.3.gate_proj.weight" &&
                    qwen4_source.canonical_to_stored.at("predictor.block.0.attention.query.weight") ==
                        "model.language_model.layers.2.self_attn.q_proj.weight" &&
                    qwen4_source.canonical_to_stored.at("predictor.fusion.hidden.weight") == "mtp.fc_hidden.weight",
                "registered Qwen4 HF source was not canonicalized");

        const auto glm5_source = tyloi::models::legacy_names(
            "glm5_next-hf-full-mfq",
            R"json({"model_type":"glm5_next","text_config":{"model_type":"glm5_next_text","num_hidden_layers":2,"layer_types":["linear_attention","full_attention"]}})json",
            {
                "model.language_model.embed_tokens.weight",
                "model.language_model.layers.0.self_attn.o_proj.weight",
                "model.language_model.layers.1.mlp.experts.7.down_proj.weight",
                "model.language_model.layers.2.eh_proj.weight",
                "model.visual.blocks.0.attn.qkv.weight",
            });
        require(glm5_source.canonical_to_stored.at("model.token_embedding.weight") ==
                        "model.language_model.embed_tokens.weight" &&
                    glm5_source.canonical_to_stored.at("model.block.0.linear_attention.output.weight") ==
                        "model.language_model.layers.0.self_attn.o_proj.weight" &&
                    glm5_source.canonical_to_stored.at("model.block.1.mlp.experts.7.down.weight") ==
                        "model.language_model.layers.1.mlp.experts.7.down_proj.weight" &&
                    glm5_source.canonical_to_stored.at("predictor.fusion.weight") ==
                        "model.language_model.layers.2.eh_proj.weight" &&
                    glm5_source.canonical_to_stored.at("vision.block.0.attention.qkv.weight") ==
                        "model.visual.blocks.0.attn.qkv.weight",
                "registered GLM5 HF source was not canonicalized");

        const auto minicpmo_aliases =
            tyloi::models::legacy_names("minicpmo45", R"json({"model_type":"minicpmo","num_hidden_layers":1})json",
                                        {
                                            "llm.model.layers.0.self_attn.q_proj.weight",
                                            "vpm.encoder.layers.0.mlp.fc2.weight",
                                            "apm.layers.0.self_attn.out_proj.weight",
                                            "tts.model.layers.0.mlp.gate_proj.weight",
                                            "tts.head_code.0.parametrizations.weight.original0",
                                        });
        require(minicpmo_aliases.canonical_to_stored.at("model.block.0.attention.query.weight") ==
                        "llm.model.layers.0.self_attn.q_proj.weight" &&
                    minicpmo_aliases.canonical_to_stored.at("vision.block.0.mlp.down.weight") ==
                        "vpm.encoder.layers.0.mlp.fc2.weight" &&
                    minicpmo_aliases.canonical_to_stored.at("audio.block.0.attention.output.weight") ==
                        "apm.layers.0.self_attn.out_proj.weight" &&
                    minicpmo_aliases.canonical_to_stored.at("tts.block.0.mlp.gate.weight") ==
                        "tts.model.layers.0.mlp.gate_proj.weight" &&
                    minicpmo_aliases.canonical_to_stored.at("tts.code_output.0.weight_norm.magnitude") ==
                        "tts.head_code.0.parametrizations.weight.original0",
                "legacy MiniCPM-o component aliases were not canonicalized");

        const auto glm_aliases =
            tyloi::models::legacy_names("glm_moe_dsa", R"json({"model_type":"glm_moe_dsa","num_hidden_layers":1})json",
                                        {
                                            "model.layers.0.self_attn.q_a_proj.weight",
                                            "model.layers.0.self_attn.indexer.weights_proj.weight",
                                            "model.layers.0.mlp.shared_experts.down_proj.weight",
                                        });
        require(glm_aliases.canonical_to_stored.at("model.block.0.attention.query_a.weight") ==
                        "model.layers.0.self_attn.q_a_proj.weight" &&
                    glm_aliases.canonical_to_stored.at("model.block.0.attention.indexer.score.weight") ==
                        "model.layers.0.self_attn.indexer.weights_proj.weight" &&
                    glm_aliases.canonical_to_stored.at("model.block.0.mlp.shared_expert.down.weight") ==
                        "model.layers.0.mlp.shared_experts.down_proj.weight",
                "legacy GLM DSA aliases were not canonicalized");

        const auto deepseek_aliases =
            tyloi::models::legacy_names("deepseek_v4", R"json({"model_type":"deepseek_v4"})json",
                                        {
                                            "layers.0.attn.wq_a.weight",
                                            "vision.blocks.0.attn.wqkv.weight",
                                            "mtp.0.main_proj.weight",
                                            "mtp.0.norm.weight",
                                            "mtp.0.markov_head.markov_w1.weight",
                                            "mtp.2.norm.weight",
                                            "layers.0.ffn.gate.bias_vl",
                                            "mtp.0.ffn.gate.bias_vl",
                                        });
        require(deepseek_aliases.canonical_to_stored.at("model.block.0.attention.query_a.weight") ==
                        "layers.0.attn.wq_a.weight" &&
                    deepseek_aliases.canonical_to_stored.at("vision.block.0.attention.qkv.weight") ==
                        "vision.blocks.0.attn.wqkv.weight" &&
                    deepseek_aliases.canonical_to_stored.at("predictor.stage.0.main_projection.weight") ==
                        "mtp.0.main_proj.weight" &&
                    deepseek_aliases.canonical_to_stored.at("predictor.stage.0.output_norm.weight") ==
                        "mtp.0.norm.weight" &&
                    deepseek_aliases.canonical_to_stored.at("predictor.stage.0.markov.input.weight") ==
                        "mtp.0.markov_head.markov_w1.weight" &&
                    deepseek_aliases.canonical_to_stored.at("predictor.stage.2.output_norm.weight") ==
                        "mtp.2.norm.weight" &&
                    deepseek_aliases.canonical_to_stored.at("model.block.0.mlp.router.vision_bias") ==
                        "layers.0.ffn.gate.bias_vl" &&
                    deepseek_aliases.canonical_to_stored.at("predictor.stage.0.mlp.router.vision_bias") ==
                        "mtp.0.ffn.gate.bias_vl",
                "legacy DeepSeek-V4 aliases were not canonicalized");

        const auto v41_aliases = tyloi::models::legacy_names("deepseek_v41", R"json({"model_type":"deepseek_v41"})json",
                                                             {
                                                                 "layers.0.attn.wq_a.weight",
                                                                 "layers.0.ffn.experts.3.w1.weight",
                                                                 "layers.0.ffn.experts.3.w1.scale",
                                                                 "mtp.0.markov_head.embed.weight",
                                                             });
        require(v41_aliases.canonical_to_stored.at("model.block.0.attention.query_a.weight") ==
                        "layers.0.attn.wq_a.weight" &&
                    v41_aliases.canonical_to_stored.at("model.block.0.mlp.experts.3.gate.weight") ==
                        "layers.0.ffn.experts.3.w1.weight" &&
                    v41_aliases.canonical_to_stored.at("model.block.0.mlp.experts.3.gate.weight_scale") ==
                        "layers.0.ffn.experts.3.w1.scale" &&
                    v41_aliases.canonical_to_stored.at("predictor.stage.0.markov.embedding.weight") ==
                        "mtp.0.markov_head.embed.weight",
                "inferred DeepSeek-V4.1 aliases were not canonicalized");

        const auto gemma_aliases =
            tyloi::models::legacy_names("gemma4", R"json({"model_type":"gemma4","num_hidden_layers":1})json",
                                        {
                                            "model.language_model.layers.0.self_attn.q_proj.weight",
                                            "model.language_model.layers.0.router.per_expert_scale",
                                        });
        require(gemma_aliases.canonical_to_stored.at("model.block.0.attention.query.weight") ==
                        "model.language_model.layers.0.self_attn.q_proj.weight" &&
                    gemma_aliases.canonical_to_stored.at("model.block.0.mlp.router.expert_scale") ==
                        "model.language_model.layers.0.router.per_expert_scale",
                "legacy Gemma4 aliases were not canonicalized");

        const auto canonical_wins =
            tyloi::models::legacy_names("qwen3_8-hf-mfq", R"json({"model_type":"qwen3_5","num_hidden_layers":1})json",
                                        {
                                            "model.block.0.attention.query.weight",
                                            "model.language_model.layers.0.self_attn.q_proj.weight",
                                        });
        require(canonical_wins.canonical_to_stored.count("model.block.0.attention.query.weight") == 0,
                "legacy alias shadowed a canonical tensor record");

        std::cout << "MFQ model graph tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "MFQ model graph test failed: " << error.what() << '\n';
        return 1;
    }
}
