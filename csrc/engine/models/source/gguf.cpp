#include "gguf.h"
#include "engine/models/common/loop.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::models {

std::string gguf_name(const std::string& name, std::string_view arch) {
    const bool hy4 = arch == "hy_v4_flash", inkling = arch == "inkling2_loop";
    if (name == "token_embd.weight")
        return "model.token_embedding.weight";
    if (name == "output.weight")
        return "model.output.weight";
    if (name == "output_norm.weight")
        return "model.output_norm.weight";
    if (name == "output_hc_norm.weight")
        return "model.mhc.pre.norm.weight";
    if (name == "output_hc_down.weight")
        return "model.mhc.pre.down.weight";
    if (name == "output_hc_up.weight")
        return "model.mhc.pre.up.weight";
    if (inkling) {
        if (name == "token_embd_norm.weight")
            return "model.token_embedding_norm.weight";
        if (name == "output_res_query.weight")
            return "model.residual.output_query.weight";
    }
    if (hy4) {
        if (name == "output_hc_fn.weight")
            return "model.mhc.pre.function";
        if (name == "output_hc_base.weight")
            return "model.mhc.pre.base";
        if (name == "output_hc_scale.weight")
            return "model.mhc.pre.scale";
    }
    if (name.rfind("blk.", 0) != 0)
        return name;
    const auto dot = name.find('.', 4);
    if (dot == std::string::npos)
        return name;
    if (inkling) {
        static const std::map<std::string, std::string> roles{
            {"attn_gate.weight", "attention.gate.weight"},
            {"attn_q_clip.weight", "attention.query_clip.weight"},
            {"attn_q_inp_norm.weight", "attention.query_input_norm.weight"},
            {"attn_k_inp_norm.weight", "attention.key_input_norm.weight"},
            {"attn_v_inp_norm.weight", "attention.value_input_norm.weight"},
            {"attn_rel.weight", "attention.relative.query.weight"},
            {"attn_rel_bias.weight", "attention.relative.bias.weight"},
            {"attn_rel_clip.weight", "attention.relative.clip.weight"},
            {"attn_sink_proj.weight", "attention.sink_projection.weight"},
            {"attn_res_query.weight", "attention.residual_query.weight"},
            {"ffn_res_query.weight", "mlp.residual_query.weight"},
            {"attn_k_conv.weight", "attention.key_conv.weight"},
            {"attn_v_conv.weight", "attention.value_conv.weight"},
            {"attn_k_conv_proj.weight", "attention.key_conv_projection.weight"},
            {"attn_v_conv_proj.weight", "attention.value_conv_projection.weight"},
            {"attn_post_conv.weight", "attention.output_conv.weight"},
            {"ffn_post_conv.weight", "mlp.output_conv.weight"},
            {"exp_probs_b.bias", "mlp.router.bias"},
            {"ffn_gate_up_exps.weight", "mlp.experts.gate_up.weight"},
        };
        const auto local = name.substr(dot + 1);
        const auto prefix = "model.block." + name.substr(4, dot - 4) + ".";
        if (const auto found = roles.find(local); found != roles.end())
            return prefix + found->second;
        if (local.rfind("loop_", 0) == 0)
            return prefix + local;
    }
    if (hy4 || arch == "lfm3") {
        // Sandwich normalization has distinct output and next-input weights.
        const auto role = name.substr(dot + 1);
        const auto prefix = "model.block." + name.substr(4, dot - 4) + ".";
        if (role == "attn_gate.weight")
            return prefix + "attention.gate.weight";
        if (role == "post_attention_norm.weight")
            return prefix + "attention.output_norm.weight";
        if (role == "post_ffw_norm.weight")
            return prefix + "mlp.output_norm.weight";
    }
    if (hy4) {
        static const std::map<std::string, std::string> roles{
            {"attn_kv_a_mqa.weight", "attention.key_value_a.weight"},
            {"attn_k_b.weight", "attention.key_b.weight"},
            {"attn_v_b.weight", "attention.value_b.weight"},
            {"ffn_routed_down.weight", "mlp.latent.down.weight"},
            {"ffn_routed_up.weight", "mlp.latent.up.weight"},
            {"indexer_compressor_ape.weight", "attention.indexer.pool.position_bias"},
            {"indexer_compressor_gate.weight", "attention.indexer.pool.gate.weight"},
            {"indexer_compressor_value.weight", "attention.indexer.pool.value.weight"},
            {"indexer_compressor_norm.weight", "attention.indexer.pool.norm.weight"},
            {"engram_gate.weight", "associative_memory.gate.weight"},
            {"engram_hc_scale.weight", "associative_memory.hc_scale.weight"},
            {"engram_lookup_norm.weight", "associative_memory.lookup_norm.weight"},
            {"engram_kv_b.weight", "associative_memory.projection.bias"},
            {"engram_pre_gamma.weight", "associative_memory.output_norm.weight"},
        };
        const auto found = roles.find(name.substr(dot + 1));
        if (found != roles.end())
            return "model.block." + name.substr(4, dot - 4) + "." + found->second;
    }
    static const std::map<std::string, std::string> names{
        {"attn_norm.weight", "attention.norm.weight"},
        {"attn_q.weight", "attention.query.weight"},
        {"attn_k.weight", "attention.key.weight"},
        {"attn_v.weight", "attention.value.weight"},
        {"attn_q_a.weight", "attention.query_a.weight"},
        {"attn_q_a_norm.weight", "attention.query_a_norm.weight"},
        {"attn_q_b.weight", "attention.query_b.weight"},
        {"attn_kv_a_norm.weight", "attention.key_value_norm.weight"},
        {"attn_sinks.weight", "attention.sink"},
        {"attn_output.weight", "attention.output.weight"},
        {"attn_q_norm.weight", "attention.query_norm.weight"},
        {"attn_k_norm.weight", "attention.key_norm.weight"},
        {"post_attention_norm.weight", "mlp.norm.weight"},
        {"ffn_norm.weight", "mlp.norm.weight"},
        {"ffn_gate.weight", "mlp.gate.weight"},
        {"ffn_up.weight", "mlp.up.weight"},
        {"ffn_down.weight", "mlp.down.weight"},
        {"attn_qkv.weight", "linear_attention.qkv.weight"},
        {"attn_qkv_gate.weight", "linear_attention.qkv_gate.weight"},
        {"attn_gate.weight", "linear_attention.gate.weight"},
        {"ssm_beta_alpha.weight", "linear_attention.beta_alpha.weight"},
        {"ssm_alpha.weight", "linear_attention.alpha.weight"},
        {"ssm_beta.weight", "linear_attention.beta.weight"},
        {"ssm_conv1d.weight", "linear_attention.conv.weight"},
        {"ssm_dt.bias", "linear_attention.dt_bias"},
        {"ssm_a", "linear_attention.a"},
        {"ssm_norm.weight", "linear_attention.norm.weight"},
        {"ssm_out.weight", "linear_attention.output.weight"},
        {"ffn_gate_inp.weight", "mlp.router.weight"},
        {"exp_probs_b.bias", "mlp.router.bias"},
        {"ffn_gate_exps.weight", "mlp.experts.gate.weight"},
        {"ffn_up_exps.weight", "mlp.experts.up.weight"},
        {"ffn_down_exps.weight", "mlp.experts.down.weight"},
        {"ffn_gate_shexp.weight", "mlp.shared_expert.gate.weight"},
        {"ffn_up_shexp.weight", "mlp.shared_expert.up.weight"},
        {"ffn_down_shexp.weight", "mlp.shared_expert.down.weight"},
        {"ffn_gate_inp_shexp.weight", "mlp.shared_expert.router.weight"},
        {"hc_attn_fn.weight", "attention.mhc.pre.function"},
        {"hc_attn_fn.bias", "attention.mhc.pre.bias"},
        {"hc_attn_base.weight", "attention.mhc.pre.base"},
        {"hc_attn_scale.weight", "attention.mhc.pre.scale"},
        {"hc_ffn_fn.weight", "mlp.mhc.pre.function"},
        {"hc_ffn_fn.bias", "mlp.mhc.pre.bias"},
        {"hc_ffn_base.weight", "mlp.mhc.pre.base"},
        {"hc_ffn_scale.weight", "mlp.mhc.pre.scale"},
        {"hc_attn_norm.weight", "attention.mhc.pre.norm.weight"},
        {"hc_attn_down.weight", "attention.mhc.pre.down.weight"},
        {"hc_attn_down_inject.weight", "attention.mhc.down_inject.weight"},
        {"hc_attn_up.weight", "attention.mhc.pre.up.weight"},
        {"hc_attn_inject.weight", "attention.mhc.post.inject.weight"},
        {"hc_ffn_norm.weight", "mlp.mhc.pre.norm.weight"},
        {"hc_ffn_down.weight", "mlp.mhc.pre.down.weight"},
        {"hc_ffn_down_inject.weight", "mlp.mhc.down_inject.weight"},
        {"hc_ffn_up.weight", "mlp.mhc.pre.up.weight"},
        {"hc_ffn_inject.weight", "mlp.mhc.post.inject.weight"},
        {"indexer.q_proj.weight", "attention.indexer.query.weight"},
        {"indexer.k_proj.weight", "attention.indexer.key.weight"},
        {"indexer.q_norm.weight", "attention.indexer.query_norm.weight"},
        {"indexer.k_norm.weight", "attention.indexer.key_norm.weight"},
        {"indexer.attn_q_b.weight", "attention.indexer.query.weight"},
        {"indexer.attn_k.weight", "attention.indexer.key.weight"},
        {"indexer.proj.weight", "attention.indexer.score.weight"},
        {"attn_kv.weight", "attention.key_value.weight"},
        {"attn_compressor_kv.weight", "attention.compressor.key_value.weight"},
        {"engram_embd.weight", "associative_memory.embedding.weight"},
        {"engram_q_norm.weight", "associative_memory.query.weight"},
        {"engram_kv.weight", "associative_memory.projection.weight"},
        {"exp_probs_b_vl.bias", "mlp.router.vision_bias"},
        {"ple_key.weight", "position_embedding.key.weight"},
        {"ple_value.weight", "position_embedding.value.weight"},
        {"ple_norm_key.weight", "position_embedding.key_norm.weight"},
        {"ple_norm_query.weight", "position_embedding.query_norm.weight"},
        {"ple_norm_conv.weight", "position_embedding.conv_norm.weight"},
        {"ple_conv1d.weight", "position_embedding.conv.weight"},
    };
    const auto found = names.find(name.substr(dot + 1));
    return found == names.end() ? name : "model.block." + name.substr(4, dot - 4) + "." + found->second;
}

static weights::Metadata gguf_config_metadata(const weights::Metadata& meta, const weights::Metadata& shapes,
                                              const std::string& arch) {
    if (arch == "deepseek41") {
        const auto& embedded = meta.at("deepseek41.config");
        if (!embedded.is_string())
            throw std::runtime_error("DeepSeek GGUF config must be a JSON string");
        auto config = weights::Metadata::parse(embedded.get<std::string>());
        if (!config.is_object() || config.value("model_type", std::string{}) != "deepseek_v41" ||
            !config.contains("text_config") || !config.at("text_config").is_object() ||
            config.at("text_config").value("model_type", std::string{}) != "deepseek_v41_text")
            throw std::runtime_error("DeepSeek GGUF embedded architecture is inconsistent");
        const auto& text = config.at("text_config");
        if (text.value("hidden_size", std::int64_t{0}) <= 0 || text.value("vocab_size", std::int64_t{0}) <= 0 ||
            text.value("num_hidden_layers", std::int64_t{0}) <= 0)
            throw std::runtime_error("DeepSeek GGUF embedded dimensions are invalid");
        if (shapes.contains("model.token_embedding.weight")) {
            const auto expected =
                weights::Metadata(weights::Metadata::Array{text.at("vocab_size"), text.at("hidden_size")});
            if (shapes.at("model.token_embedding.weight") != expected)
                throw std::runtime_error("DeepSeek GGUF embedding geometry disagrees with config");
        }
        return config;
    }
    const auto key = [&](const char* suffix) { return arch + "." + suffix; };
    const auto number = [&](const char* suffix, weights::Metadata fallback = {}) -> weights::Metadata {
        const auto* value = meta.find(key(suffix));
        return value == nullptr ? std::move(fallback) : *value;
    };
    const auto integer = [&](const char* name) {
        const auto value = number(name);
        if (!value.is_number_integer())
            throw std::runtime_error("invalid GGUF integer: " + key(name));
        return value.get<std::int64_t>();
    };
    const auto pattern = [&](const char* name, std::int64_t count) {
        auto value = number(name);
        if (count < 0 || !value.is_array() || value.elements().size() != std::size_t(count) ||
            !std::all_of(
                value.elements().begin(), value.elements().end(), [](const auto& entry) { return entry.is_boolean(); }))
            throw std::runtime_error("invalid GGUF layer pattern: " + key(name));
        return value;
    };
    weights::Metadata config = weights::Metadata::object();
    config["model_type"] = arch == "qwen35" ? "qwen3_5_text" : arch;
    for (const auto& [dst, src] :
         std::map<std::string, std::string>{{"hidden_size", "embedding_length"},
                                            {"intermediate_size", "feed_forward_length"},
                                            {"num_hidden_layers", "block_count"},
                                            {"num_attention_heads", "attention.head_count"},
                                            {"num_key_value_heads", "attention.head_count_kv"},
                                            {"max_position_embeddings", "context_length"},
                                            {"rms_norm_eps", "attention.layer_norm_rms_epsilon"},
                                            {"rope_theta", "rope.freq_base"}}) {
        if (meta.contains(key(src.c_str())))
            config[dst] = meta[key(src.c_str())];
    }
    if (shapes.contains("model.token_embedding.weight"))
        config["vocab_size"] = shapes.at("model.token_embedding.weight").at(0);
    config["tie_word_embeddings"] = !shapes.contains("model.output.weight");
    if (arch == "inkling2_loop") {
        const auto blocks = integer("block_count");
        const auto first = integer("loop.start");
        const auto end = integer("loop.end");
        const auto passes = integer("loop.count");
        const LoopLayerPlan plan(blocks, first, end, passes, LoopLayerNumbering::physical);
        const auto attention_pattern = pattern("attention.sliding_window_pattern", blocks);
        config["num_hidden_layers"] = plan.execution_layers();
        config["num_weight_layers"] = plan.weight_layers();
        config["loop"] = weights::Metadata{{"start", first},
                                           {"end", end},
                                           {"count", passes},
                                           {"block_numbering", "physical"},
                                           {"varying", number("loop.varying", false)}};
        config["sliding_window"] = integer("attention.sliding_window");
        config["loop"]["gate_rank"] = integer("loop.gate_rank");
        const auto residual_block_size = integer("attn_res.block_size");
        if (config["sliding_window"].get<int64_t>() <= 0 || config["loop"]["gate_rank"].get<int64_t>() <= 0 ||
            residual_block_size <= 0 || first <= 0 || first % residual_block_size || end % residual_block_size ||
            !config["loop"]["varying"].is_boolean() || (!config["loop"]["varying"].get<bool>() && passes < 2))
            throw std::runtime_error("invalid Inkling GGUF loop or sliding-window geometry");
        weights::Metadata::Array layers;
        for (int64_t visit = 0; visit < plan.execution_layers(); ++visit)
            layers.push_back(attention_pattern.at(plan.source_layer(visit)).get<bool>() ? "sliding_attention"
                                                                                        : "full_attention");
        config["layer_types"] = weights::Metadata(std::move(layers));
        config["rotary_dim"] = 0;
        config["loop"]["residual_block_size"] = residual_block_size;
        config["visible_vocab_size"] = number("vocab_size_unpadded", config.value("vocab_size", int64_t{0}));
        config["head_dim"] = integer("attention.key_length");
        config["relative_attention"] = weights::Metadata{{"key_dim", integer("attention.relative_length")},
                                                         {"extent", integer("attention.relative_extent")},
                                                         {"clip", number("attention.relative_clip")},
                                                         {"query_key_clip", number("attention.qk_clip")},
                                                         {"log_scale_floor", integer("attention.log_scale_floor")},
                                                         {"log_scale_alpha", number("attention.log_scale_alpha")}};
        config["short_convolution_width"] = integer("shortconv.l_cache");
        config["num_experts"] = integer("expert_count");
        config["num_experts_per_tok"] = number("expert_used_count");
        config["moe_intermediate_size"] = number("expert_feed_forward_length");
        config["routed_scaling_factor"] = number("expert_weights_scale");
        config["situ_beta"] = number("activation.situ_beta");
        config["situ_linear_beta"] = number("activation.situ_linear_beta");
        config["final_logit_softcapping"] = number("final_logit_softcapping", 0.0);
        for (const auto* name : {"num_attention_heads", "num_key_value_heads"}) {
            const auto heads = config.value(name, weights::Metadata{});
            if (heads.is_array() && !heads.elements().empty() &&
                std::all_of(heads.elements().begin(), heads.elements().end(),
                            [&](const weights::Metadata& value) { return value == heads.at(0); }))
                config[name] = heads.at(0);
        }
        int64_t convolution_elements = 0;
        for (int64_t visit = 0; visit < plan.execution_layers(); ++visit) {
            const auto prefix = "model.block." + std::to_string(plan.source_layer(visit)) + ".";
            for (const auto* name : {"attention.key_conv.weight", "attention.value_conv.weight",
                                     "attention.output_conv.weight", "mlp.output_conv.weight"}) {
                const auto* weight = shapes.find(prefix + name);
                if (weight != nullptr && weight->is_array() && weight->elements().size() == 2)
                    convolution_elements += weight->at(0).get<int64_t>() * (weight->at(1).get<int64_t>() - 1);
            }
        }
        config["shortconv_state_elements"] = convolution_elements;
    }
    if (arch == "hy_v4_flash") {
        const auto blocks = integer("block_count");
        const auto predictors = number("nextn_predict_layers", 0);
        if (!predictors.is_number_integer() || predictors.get<int64_t>() < 0 || predictors.get<int64_t>() >= blocks)
            throw std::runtime_error("invalid Hy4 GGUF predictor count");
        const auto backbone = blocks - predictors.get<int64_t>();
        const auto& window = pattern("attention.sliding_window_pattern", blocks);
        const auto& sparse = pattern("attention.indexer.types", backbone);
        const auto top_k = integer("attention.indexer.top_k");
        const auto pool_size = integer("attention.indexer.kpool");
        const auto keep_tail = number("attention.indexer.kpool_select_tail", false);
        const auto index_width = integer("attention.indexer.key_length");
        const auto rotary_width = integer("rope.dimension_count");
        const auto sliding_window = integer("attention.sliding_window");
        if (pool_size < 2 || top_k < pool_size || top_k % pool_size || !keep_tail.is_boolean() ||
            (keep_tail.get<bool>() && top_k / pool_size < 2) || rotary_width < 0 || index_width <= rotary_width ||
            sliding_window <= 0)
            throw std::runtime_error("invalid Hy4 GGUF sliding window or IndexPool geometry");
        weights::Metadata::Array layers;
        for (int64_t layer = 0; layer < backbone; ++layer) {
            if (window.at(layer).get<bool>() && sparse.at(layer).get<bool>())
                throw std::runtime_error("Hy4 GGUF sliding-window layer cannot own an indexer");
            layers.push_back(window.at(layer).get<bool>()   ? "sliding_attention"
                             : sparse.at(layer).get<bool>() ? "index_pool_attention"
                                                            : "full_attention");
        }
        config["num_hidden_layers"] = backbone;
        config["mtp_num_hidden_layers"] = predictors;
        config["layer_types"] = weights::Metadata(std::move(layers));
        config["sliding_window"] = sliding_window;
        const auto copy_if_present = [&](const char* target, const char* field) {
            if (meta.contains(key(field)))
                config[target] = number(field);
        };
        copy_if_present("q_lora_rank", "attention.q_lora_rank");
        copy_if_present("kv_lora_rank", "attention.kv_lora_rank");
        copy_if_present("head_dim", "attention.key_length_mla");
        copy_if_present("value_head_dim", "attention.value_length_mla");
        config["rotary_dim"] = rotary_width;
        config["sliding_rope_theta"] = number("rope.freq_base_swa");
        copy_if_present("num_experts", "expert_count");
        config["num_experts_per_tok"] = number("expert_used_count");
        config["moe_intermediate_size"] = number("expert_feed_forward_length");
        config["routed_latent_size"] = number("expert_latent_length", 0);
        config["dense_layers"] = number("leading_dense_block_count", 0);
        config["routed_scaling_factor"] = number("expert_weights_scale", 1.0);
        config["routed_weight_normalization"] = number("expert_weights_norm", false);
        config["router_activation"] = number("expert_gating_func");
        config["swiglu_clamp_exp"] = number("swiglu_clamp_exp", 0.0);
        if (meta.contains(key("hyper_connection.count")))
            config["hyper_connection"] = weights::Metadata{{"streams", integer("hyper_connection.count")},
                                                           {"epsilon", number("hyper_connection.epsilon")},
                                                           {"magnitude", number("hyper_connection.magnitude")}};
        if (meta.contains(key("ple.layers"))) {
            config["engram"] = weights::Metadata{{"layers", number("ple.layers")},
                                                 {"ngram_size", integer("ple.ngram_size")},
                                                 {"heads_per_ngram", integer("ple.heads_per_ngram")},
                                                 {"row_width", integer("embedding_length_per_layer_input")},
                                                 {"multipliers", number("ple.layer_multipliers")},
                                                 {"head_offsets", number("ple.head_offsets")},
                                                 {"head_vocab_sizes", number("ple.head_vocab_sizes")},
                                                 {"pad_token", integer("engram.pad_token_id")},
                                                 {"token_map", number("engram.token_map")}};
        }
        config["index_pool"] = weights::Metadata{{"group_size", pool_size},
                                                 {"token_budget", top_k},
                                                 {"select_tail", keep_tail},
                                                 {"key_head_dim", index_width},
                                                 {"num_heads", integer("attention.indexer.head_count")}};
        if (config["index_pool"]["num_heads"].get<int64_t>() <= 0)
            throw std::runtime_error("invalid Hy4 GGUF indexer head count");
    }
    const bool loop = arch == "sensenova_loop";
    if (loop) {
        const auto blocks = config.at("num_hidden_layers").get<std::int64_t>();
        const auto predictors = number("nextn_predict_layers", 0).get<std::int64_t>();
        const auto first = number("loop.start").get<std::int64_t>();
        const auto end = number("loop.end").get<std::int64_t>();
        const auto passes = number("loop.count").get<std::int64_t>();
        if (predictors < 0 || predictors >= blocks)
            throw std::runtime_error("invalid SenseNova GGUF predictor count");
        const LoopLayerPlan plan(blocks - predictors, first, end, passes, LoopLayerNumbering::execution);
        const auto pattern = number("attention.recurrent_layers");
        if (!pattern.is_array() || pattern.elements().size() != std::size_t(blocks) ||
            !std::all_of(pattern.elements().begin(), pattern.elements().end(),
                         [](const auto& value) { return value.is_boolean(); }))
            throw std::runtime_error("invalid SenseNova GGUF recurrent-layer pattern");
        for (std::int64_t visit = 0; visit < plan.execution_layers(); ++visit)
            if (pattern.at(visit).get<bool>() != pattern.at(plan.source_layer(visit)).get<bool>())
                throw std::runtime_error("SenseNova loop visits must share the attention type of their weight layer");
        const auto start = number("mhc.start").get<std::int64_t>();
        const auto stop = number("mhc.end").get<std::int64_t>();
        const auto streams = number("mhc.streams").get<std::int64_t>();
        const auto iterations = number("mhc.iterations").get<std::int64_t>();
        const auto scale = number("mhc.pre_scale", 1.0).get<double>();
        const auto identity = number("mhc.fixed_identity", false);
        const bool one_section = stop <= first || (start >= first && stop <= end) || start >= end;
        if (start < 0 || stop <= start || stop > plan.weight_layers() || !one_section || streams != 2 ||
            iterations <= 0 || iterations > 20 || !std::isfinite(scale) || scale <= 0 || !identity.is_boolean() ||
            (predictors && pattern.at(plan.execution_layers()).get<bool>()))
            throw std::runtime_error("invalid SenseNova GGUF mHC layout");
        config["num_hidden_layers"] = plan.execution_layers();
        config["mtp_num_hidden_layers"] = predictors;
        config["mtp_use_dedicated_embeddings"] = shapes.contains("predictor.token_embedding.weight");
        config["loop"] = weights::Metadata{{"start", first},
                                           {"end", end},
                                           {"count", passes},
                                           {"mhc", weights::Metadata{{"start", start},
                                                                     {"end", stop},
                                                                     {"streams", streams},
                                                                     {"iterations", iterations},
                                                                     {"pre_scale", scale},
                                                                     {"fixed_identity", identity}}}};
        config["layer_types"] = weights::Metadata::Array{};
        auto& layer_types = config["layer_types"].elements();
        for (std::int64_t visit = 0; visit < plan.execution_layers(); ++visit)
            layer_types.push_back(pattern.at(visit).get<bool>() ? "linear_attention" : "full_attention");
        config["rope_parameters"] =
            weights::Metadata{{"rope_type", number("rope.scaling.type", "default")},
                              {"factor", number("rope.scaling.factor", 1.0)},
                              {"original_max_position_embeddings", number("rope.scaling.original_context_length",
                                                                          config.value("max_position_embeddings", 0))}};
    }
    if (arch == "qwen35" || arch == "qwen4exp" || loop) {
        const auto heads = config.value("num_attention_heads", int64_t{0});
        const auto hidden = config.value("hidden_size", int64_t{0});
        if (heads <= 0 || hidden <= 0)
            throw std::runtime_error("GGUF is missing attention geometry");
        const auto dim = number("attention.key_length", hidden / heads).get<int64_t>();
        if (dim <= 0 || dim > std::numeric_limits<int32_t>::max())
            throw std::runtime_error("invalid GGUF attention head dimension");
        config["head_dim"] = dim;
        config["partial_rotary_factor"] = number("rope.dimension_count", dim).get<double>() / dim;
        config["norm_weight_offset"] = 0.0;
        config["linear_a_is_log"] = false;
        config["attn_output_gate"] = true;
        config["full_attention_interval"] = number("full_attention_interval", 4);
        config["linear_conv_kernel_dim"] = number("ssm.conv_kernel", 4);
        config["linear_key_head_dim"] = number("ssm.state_size", 128);
        config["linear_value_head_dim"] = number("ssm.state_size", 128);
        config["linear_num_key_heads"] = number("ssm.group_count", 0);
        config["linear_num_value_heads"] = number("ssm.time_step_rank", 0);
        weights::Metadata::Array layers;
        const auto count = config.value("num_hidden_layers", int64_t{0});
        for (int64_t i = 0; i < count; ++i) {
            const auto prefix = "model.block." + std::to_string(i) + ".";
            layers.push_back(shapes.contains(prefix + "linear_attention.qkv.weight") ? "linear_attention"
                                                                                     : "full_attention");
        }
        if (!loop)
            config["layer_types"] = std::move(layers);
        if (arch == "qwen4exp" || (arch == "qwen35" && shapes.contains("vision.patch_embedding.weight"))) {
            config["rope_parameters"] = weights::Metadata{
                {"rope_theta", config.at("rope_theta")}, {"partial_rotary_factor", config.at("partial_rotary_factor")}};
            if (const auto sections = number("rope.dimension_sections"); !sections.is_null()) {
                auto dimensions = sections.get<std::vector<int64_t>>();
                if (dimensions.size() == 4 && dimensions.back() == 0)
                    dimensions.pop_back();
                config["rope_parameters"]["mrope_section"] = dimensions;
                config["rope_parameters"]["mrope_interleaved"] = true;
            }
        }
        if (arch == "qwen35") {
            const auto predictors = number("nextn_predict_layers", 0).get<std::int64_t>();
            if (predictors < 0 || (predictors && predictors >= count))
                throw std::runtime_error("invalid GGUF Qwen35 predictor layer count");
            if (predictors) {
                config["num_hidden_layers"] = count - predictors;
                auto& types = config["layer_types"].elements();
                types.erase(types.begin() + (count - predictors), types.end());
            }
            config["mtp_num_hidden_layers"] = 0;
            config["mtp_use_dedicated_embeddings"] = shapes.contains("predictor.token_embedding.weight");
            const bool has_head =
                shapes.contains("predictor.fusion.weight") || shapes.contains("predictor.embedding_norm.weight") ||
                shapes.contains("predictor.hidden_norm.weight") || shapes.contains("predictor.output_norm.weight");
            if (has_head) {
                std::int64_t available = 0;
                while (shapes.contains("predictor.block." + std::to_string(available) + ".attention.query.weight"))
                    ++available;
                const auto matches = [&](const char* name, const std::vector<std::int64_t>& shape) {
                    return shapes.contains(name) && shapes.at(name).get<std::vector<std::int64_t>>() == shape;
                };
                if (available <= 0 || (predictors && available != predictors) ||
                    !matches("predictor.fusion.weight", {hidden, 2 * hidden}) ||
                    !matches("predictor.embedding_norm.weight", {hidden}) ||
                    !matches("predictor.hidden_norm.weight", {hidden}) ||
                    !matches("predictor.output_norm.weight", {hidden}))
                    throw std::runtime_error("Qwen GGUF predictor geometry is incomplete or differs from the backbone");
                config["mtp_num_hidden_layers"] = available;
            }
        }
        if (arch == "qwen4exp") {
            const auto predictors = number("nextn_predict_layers", 0).get<std::int64_t>();
            if (predictors < 0 || (predictors && predictors >= count))
                throw std::runtime_error("invalid GGUF Qwen4 predictor layer count");
            if (predictors) {
                config["num_hidden_layers"] = count - predictors;
                auto& types = config["layer_types"].elements();
                types.erase(types.begin() + (count - predictors), types.end());
            }
            const bool qwen4 = meta.value("tokenizer.ggml.pre", std::string{}) == "qwen4";
            config["model_type"] = qwen4 ? "qwen4_moe_text" : "qwen4_exp_text";
            config["linear_tiled_heads"] = true;
            for (const auto& [dst, src] : std::map<std::string, std::string>{
                     {"num_experts", "expert_count"},
                     {"num_experts_per_tok", "expert_used_count"},
                     {"moe_intermediate_size", "expert_feed_forward_length"},
                     {"shared_expert_intermediate_size", "expert_shared_feed_forward_length"},
                     {"hc_count", "hyper_connection.count"},
                     {"hc_lowrank", "hyper_connection.low_rank"},
                     {"indexer_n_heads", "attention.indexer.head_count"},
                     {"indexer_head_dim", "attention.indexer.key_length"},
                     {"indexer_budget", "attention.indexer.top_k"},
                     {"ngram_size", "ple.ngram_size"},
                     {"heads_per_ngram", "ple.heads_per_ngram"},
                     {"ple_conv_kernel_size", "ple.conv_kernel"},
                     {"eos_token_id", "ple.eos_token_id"}}) {
                if (!meta.contains(key(src.c_str())))
                    throw std::runtime_error("missing GGUF metadata: " + key(src.c_str()));
                config[dst] = meta[key(src.c_str())];
            }
            int64_t ratio = 0;
            const auto ratios = number("attention.compress_ratios", weights::Metadata::Array{});
            for (const auto& value : ratios.elements()) {
                const auto current = value.get<int64_t>();
                if (current <= 0)
                    continue;
                if (ratio && ratio != current)
                    throw std::runtime_error("mixed GGUF QSA compression ratios are unsupported");
                ratio = current;
            }
            if (!ratio)
                throw std::runtime_error("GGUF QSA compression ratio is missing");
            config["indexer_compress_ratio"] = ratio;
            config["indexer_kv_heads"] = 1;
            config["ple_embed_dim"] = hidden;
            config["split_ngram_parts"] = 1;
            config["ple_layer_ids"] = weights::Metadata::Array{};
            const auto ple_layers = number("ple.layers", weights::Metadata::Array{});
            for (const auto& layer : ple_layers.elements())
                config["ple_layer_ids"].elements().push_back(layer.get<int64_t>() + 1);
            const auto vocab = number("ple.head_vocab_sizes");
            if (!vocab.is_array() || vocab.elements().empty())
                throw std::runtime_error("GGUF PLE vocabulary sizes are missing");
            auto vocabulary_size = vocab.at(0).get<std::int64_t>();
            for (const auto& value : vocab.elements())
                vocabulary_size = std::min(vocabulary_size, value.get<std::int64_t>());
            config["ngram_vocab_size_base"] = vocabulary_size;
            config["hidden_act"] = "silu";
            config["output_gate_type"] = "sigmoid";
            config["norm_topk_prob"] = true;
            const auto* predictor = shapes.find("predictor.embedding_norm.weight");
            bool has_predictor = false;
            for (const auto& [name, unused] : shapes.fields()) {
                static_cast<void>(unused);
                has_predictor = has_predictor || name.rfind("predictor.", 0) == 0;
            }
            if (has_predictor) {
                const auto matches = [&](const std::string& name, const std::vector<int64_t>& shape) {
                    return shapes.contains(name) && shapes.at(name).get<std::vector<std::int64_t>>() == shape;
                };
                if (predictor == nullptr || !matches("predictor.embedding_norm.weight", {hidden}) ||
                    !matches("predictor.hidden_norm.weight", {hidden * config.at("hc_count").get<int64_t>()}) ||
                    !matches("predictor.fusion.embedding.weight", {hidden, hidden}) ||
                    !matches("predictor.fusion.hidden.weight", {hidden, hidden}))
                    throw std::runtime_error("GGUF predictor input geometry differs from the backbone");
                int64_t layers = 0;
                while (shapes.contains("predictor.block." + std::to_string(layers) + ".attention.query.weight")) {
                    const auto root = "predictor.block." + std::to_string(layers) + ".mlp.";
                    const auto experts = config.at("num_experts").get<int64_t>();
                    const auto width = config.at("moe_intermediate_size").get<int64_t>();
                    const bool joined = matches(root + "experts.gate_up.weight", {experts, 2 * width, hidden});
                    const bool separate = matches(root + "experts.gate.weight", {experts, width, hidden}) &&
                                          matches(root + "experts.up.weight", {experts, width, hidden});
                    if (!matches(root + "router.weight", {experts, hidden}) || (!joined && !separate) ||
                        !matches(root + "experts.down.weight", {experts, hidden, width}))
                        throw std::runtime_error("GGUF predictor expert geometry differs from the backbone");
                    ++layers;
                }
                if (!layers)
                    throw std::runtime_error("GGUF predictor has no attention layers");
                if (predictors && layers != predictors)
                    throw std::runtime_error("GGUF predictor layer count differs from metadata");
                config["mtp_num_hidden_layers"] = layers;
                config["mtp_use_dedicated_embeddings"] = false;
            }
        }
    }
    return config;
}

weights::Metadata gguf_config(const weights::Metadata& meta, const weights::Metadata& shapes, const std::string& arch) {
    return gguf_config_metadata(meta, shapes, arch);
}

} // namespace tyloi::models
