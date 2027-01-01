#pragma once

#include "engine/requests/chat.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tyloi::models {

struct ModelCapabilities {
    std::string family = "unknown";
    bool text = true;
    bool image_input = false;
    bool video_input = false;
    bool audio_input = false;
    bool audio_output = false;
    bool full_duplex = false;
    bool mtp = false;
    std::string source;
    bool interleaved_vision = false;
    std::string media_processor;
};

// The closed model-family table is the sole source of chat thinking behavior.
inline engine::ChatTemplateCapabilities thinking_capabilities(std::string_view backbone) {
    if (backbone == "qwen4" || backbone == "qwen4_moe")
        return {{"none", "low", "high", "xhigh"}, "high", {}, "off"};
    if (backbone == "qwen4_exp")
        return {{"none", "low", "medium", "xhigh"}, "xhigh", {}, "off"};
    if (backbone == "inkling2_loop")
        return {{"none", "minimal", "low", "medium", "high", "xhigh", "max"}, "high"};
    if (backbone == "hy_v4_flash")
        return {{"none", "on"}, "on", "high", "no_think"};
    if (backbone == "minicpmo45")
        return {{"none", "on"}, "on", {}, {}, true};
    if (backbone == "qwen3_5" || backbone == "deepseek_v4" || backbone == "deepseek_v41" || backbone == "glm5_next" ||
        backbone == "glm_dsa" || backbone == "nemotron_h")
        return {{"none", "on"}, "on"};
    if (backbone == "gemma4")
        return {{"none", "on"}, "none"};
    return {};
}

} // namespace tyloi::models

namespace tyloi::media {
inline models::ModelCapabilities available_inputs(models::ModelCapabilities loaded, bool multimodal) {
    loaded.image_input &= multimodal && !loaded.media_processor.empty();
    loaded.video_input &= multimodal && !loaded.media_processor.empty();
    loaded.interleaved_vision &= loaded.image_input && loaded.video_input;
    if (!loaded.image_input && !loaded.video_input && !loaded.audio_input)
        loaded.media_processor.clear();
    return loaded;
}
} // namespace tyloi::media

namespace tyloi::models {

enum class GraphWeights { native, resident };
enum class GraphOwner { executor, model };

struct Info {
    std::int64_t vocab_size;
    std::int64_t max_context;
    std::string model_type;
    std::size_t prefill_row_bytes;
    bool decode_graph;
    bool double_warmup;
    bool separate_projections = false;
    GraphWeights graph_weights = GraphWeights::resident;
    bool streamed_kv = false;
    GraphOwner graph = GraphOwner::executor;
    std::size_t raw_row_bytes = 0;
    bool decision_readout = false, streamed_weights = false;
    bool predictor_graph = false;
    GraphWeights batch_graph_weights = GraphWeights::resident;
    bool batch_decode_graph = false;
};

struct CausalLmMetadata {
    int64_t vocab_size = 0;
    int64_t hidden_size = 0;
    int64_t num_hidden_layers = 0;
    int64_t num_attention_heads = 0;
    int64_t num_key_value_heads = 0;
    int64_t head_dim = 0;
    int64_t max_position_embeddings = 0;
    int64_t rotary_dim = 0;
    int64_t num_experts = 0;
    int64_t hc_mult = 1;
    double rope_base = 0.0;
    double rms_norm_eps = 1e-6;
    double norm_weight_offset = 0.0;
    double hc_eps = 1e-6;
    double final_logit_softcapping = 0.0;
    double embedding_scale = 1.0;
    bool tie_word_embeddings = false;
    bool rope_interleaved = false;
    // NoPE models have no rotary table; adapters leave rotary_dim at zero.
    bool no_rope = false;
    bool multi_axis_positions = false;
    bool separate_projections = true;
    bool gemma4 = false;
    bool decode_graph_double_warmup = false;
    std::string model_type;
    std::vector<std::string> layer_types;
};

inline Info model_info(const CausalLmMetadata& metadata) {
    return {metadata.vocab_size,           metadata.max_position_embeddings,
            metadata.model_type,           std::size_t(metadata.hidden_size) * metadata.hc_mult * sizeof(float) * 8,
            metadata.separate_projections, metadata.decode_graph_double_warmup};
}

} // namespace tyloi::models
