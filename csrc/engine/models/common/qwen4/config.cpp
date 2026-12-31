#include "config.h"

#include "engine/ops/ops.h"
#include "engine/weights/source/meta.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace tyloi::models::common {

ops::MoeRouting Qwen4Config::routing() const {
    return {tyloi::ops::RouterActivation::softmax, normalize_routes, false, 1.0};
}

namespace {
using Metadata = tyloi::weights::Metadata;

bool dense_family(const weights::Metadata& outer, const weights::Metadata& text, Qwen4Family family) {
    const auto outer_type = outer.value("model_type", std::string{});
    if (family == Qwen4Family::qwen4) {
        const bool dense = outer_type == "qwen4" || outer_type == "qwen4_text";
        const bool moe = outer_type == "qwen4_moe" || outer_type == "qwen4_moe_text";
        const auto text_type = dense ? "qwen4_text" : "qwen4_moe_text";
        if ((!dense && !moe) || text.value("model_type", outer_type) != text_type)
            throw std::runtime_error("expected a Qwen4 text config");
        return dense;
    }
    if ((outer_type != "qwen4_exp" && outer_type != "qwen4_exp_text") ||
        text.value("model_type", outer_type) != "qwen4_exp_text")
        throw std::runtime_error("expected a Flash-Next text config");
    return false;
}

} // namespace

Qwen4Config parse_qwen4_config(std::string_view payload, Qwen4Family family) {
    const auto outer = weights::Metadata::parse(payload);
    const auto& text = outer.contains("text_config") ? outer.at("text_config") : outer;
    const bool dense = dense_family(outer, text, family);
    const auto positive = [&](const char* key) {
        const auto& value = text.at(key);
        if (!value.is_number_integer() || value.get<std::int64_t>() <= 0)
            throw std::runtime_error(std::string("invalid Qwen4 positive integer: ") + key);
        return value.get<std::int64_t>();
    };
    Qwen4Config c{};
    c.vocab = positive("vocab_size");
    c.hidden = positive("hidden_size");
    c.layers = positive("num_hidden_layers");
    c.maximum = positive("max_position_embeddings");
    c.heads = positive("num_attention_heads");
    c.kv_heads = positive("num_key_value_heads");
    c.width = positive("head_dim");
    c.interval = positive("full_attention_interval");
    c.streams = positive("hc_count");
    c.rank = positive("hc_lowrank");
    if (c.streams > std::numeric_limits<std::int64_t>::max() / c.hidden)
        throw std::runtime_error("Qwen4 residual stream width overflows");
    c.layer_types = text.at("layer_types").get<std::vector<std::string>>();
    for (auto& type : c.layer_types)
        if (type == "indexed_attention")
            type = "full_attention";
    if (c.layer_types.size() != static_cast<std::size_t>(c.layers))
        throw std::runtime_error("Qwen4 layer schedule must describe every layer");
    for (std::int64_t i = 0; i < c.layers; ++i)
        if (c.layer_types[i] != ((i + 1) % c.interval == 0 ? "full_attention" : "linear_attention"))
            throw std::runtime_error("Qwen4 attention schedule disagrees with interval");
    auto rope = text.value("rope_parameters", weights::Metadata::object());
    const auto partial = text.value("partial_rotary_factor", rope.value("partial_rotary_factor", 1.0));
    if (!std::isfinite(partial) || partial <= 0 || partial > 1)
        throw std::runtime_error("invalid Qwen4 rotary fraction");
    const auto rotation = c.width * partial;
    const auto lower = std::floor(rotation);
    c.rotary = std::int64_t(lower) + (rotation - lower > .5 || (rotation - lower == .5 && std::int64_t(lower) % 2));
    c.sections = rope.value("mrope_section", std::vector<std::int64_t>{});
    c.rope_base = rope.value("rope_theta", 1e7);
    c.interleaved = rope.value("mrope_interleaved", false);
    std::int64_t section_sum = 0;
    for (const auto section : c.sections) {
        if (section < 0)
            throw std::runtime_error("negative Qwen4 rotary section");
        section_sum += section;
    }
    if (c.rotary <= 0 || c.rotary % 2 ||
        (!c.sections.empty() && (c.sections.size() != 3 || section_sum * 2 != c.rotary)) ||
        (c.interleaved && c.sections.empty()) || !std::isfinite(c.rope_base) || c.rope_base <= 0)
        throw std::runtime_error("Qwen4 rotary geometry mismatch");
    c.key_heads = positive("linear_num_key_heads");
    c.linear_tiled_heads = text.value("linear_tiled_heads", false);
    c.value_heads = positive("linear_num_value_heads");
    c.linear_width = positive("linear_key_head_dim");
    c.kernel = positive("linear_conv_kernel_dim");
    if (dense) {
        const auto* experts = text.find("num_experts");
        if (experts != nullptr && (!experts->is_number_integer() || experts->get<std::int64_t>() != 0))
            throw std::runtime_error("dense Qwen4 cannot declare routed experts");
        c.moe_width = positive("intermediate_size");
    } else {
        c.experts = positive("num_experts");
        c.topk = positive("num_experts_per_tok");
        c.moe_width = positive("moe_intermediate_size");
        c.shared_width = positive("shared_expert_intermediate_size");
    }
    c.index_heads = positive("indexer_n_heads");
    c.index_width = positive("indexer_head_dim");
    c.pool = positive("indexer_compress_ratio");
    c.budget = positive("indexer_budget");
    c.ple_kernel = positive("ple_conv_kernel_size");
    c.ngram = positive("ngram_size");
    c.ngram_heads = positive("heads_per_ngram");
    c.shards = positive("split_ngram_parts");
    positive("ngram_vocab_size_base");
    if (c.heads % c.kv_heads || c.value_heads % c.key_heads || c.linear_width != positive("linear_value_head_dim") ||
        c.kernel < 2 || (!dense && c.streams < 2) || positive("ple_embed_dim") != c.hidden || c.ngram < 2 ||
        c.hidden % ((c.ngram - 1) * c.ngram_heads) || positive("indexer_kv_heads") != 1 || c.budget % c.pool ||
        c.topk > std::min<std::int64_t>(16, c.experts) || c.experts > 4096 || c.index_width < c.rotary)
        throw std::runtime_error("Qwen4 attention/GR/PLE/routing geometry mismatch");
    c.ple_layers = text.value("ple_layer_ids", std::vector<std::int64_t>{});
    for (const auto layer : c.ple_layers)
        if (layer < 1 || layer > c.layers || c.layer_types[layer - 1] != "linear_attention")
            throw std::runtime_error("Qwen4 PLE requires one-indexed linear-attention layers");
    auto gate = text.value("output_gate_type", std::string{});
    if (gate.empty())
        gate = text.value("hidden_act", std::string("silu"));
    if ((gate != "silu" && gate != "sigmoid") || text.value("hidden_act", std::string("silu")) != "silu" ||
        text.value("attention_bias", false))
        throw std::runtime_error("unsupported Qwen4 activation/attention semantics");
    c.silu_gate = gate == "silu";
    c.eps = text.value("rms_norm_eps", 1e-6);
    if (!std::isfinite(c.eps) || c.eps <= 0)
        throw std::runtime_error("invalid Qwen4 norm epsilon");
    c.normalize_routes = text.value("norm_topk_prob", true);
    c.tied_embeddings = text.value("tie_word_embeddings", false);
    c.predictor_layers = text.value("mtp_num_hidden_layers", text.value("num_mtp_layers", std::int64_t(0)));
    if (c.predictor_layers < 0 || (c.predictor_layers > 0 && text.contains("mtp") && text.at("mtp").is_object() &&
                                   text.at("mtp").value("num_hidden_layers", c.predictor_layers) != c.predictor_layers))
        throw std::runtime_error("Qwen4 predictor layer counts disagree");
    c.dedicated_predictor_embeddings = text.value("mtp_use_dedicated_embeddings", false);
    const auto eos = text.value("eos_token_id", outer.value("eos_token_id", weights::Metadata{}));
    if (!c.ple_layers.empty() && (eos.is_null() || (eos.is_array() && eos.elements().empty())))
        throw std::runtime_error("Qwen4 PLE requires the configured EOS token ID");
    c.eos = eos.is_array()  ? (eos.elements().empty() ? 0 : eos.at(0).get<std::int64_t>())
            : eos.is_null() ? 0
                            : eos.get<std::int64_t>();
    return c;
}

} // namespace tyloi::models::common
