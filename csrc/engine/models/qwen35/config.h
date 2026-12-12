#pragma once

#include "engine/models/common/loop.h"
#include "engine/models/common/vision/grid_vision.h"
#include "engine/models/source/legacy_names.h"
#include "engine/models/source/model_graph.h"
#include "engine/models/source/model_config.h"
#include "engine/ops/ops.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tyloi::models::qwen35 {

struct LoopConfig {
    LoopLayerPlan layers;
    std::int64_t mhc_start, mhc_end;
    int iterations;
    float pre_scale;
    bool fixed_identity;
};

struct Config : ModelConfig {
    std::optional<LoopConfig> loop;
    TensorLayout legacy_tensor_layout;
    std::string text_model_type;
    tyloi::ops::YarnScaling yarn;
    double yarn_max_factor = 4.0;
    bool attention_output_gate = false;
    std::int64_t num_experts = 0;
    std::int64_t num_experts_per_tok = 0;
    std::int64_t moe_intermediate_size = 0;
    std::int64_t shared_expert_intermediate_size = 0;
    double routed_scaling_factor = 1.0;
    bool norm_topk_prob = false;
    std::string expert_gating_func = "softmax";
    std::int64_t mtp_num_hidden_layers = 0;
    bool mtp_use_dedicated_embeddings = false;
    std::int64_t linear_conv_kernel_dim = 4;
    std::int64_t linear_key_head_dim = 128;
    std::int64_t linear_value_head_dim = 128;
    std::int64_t linear_num_key_heads = 0;
    std::int64_t linear_num_value_heads = 0;
    std::vector<std::int64_t> mrope_sections;
    bool mrope_interleaved = false;
    std::optional<GridVisionConfig> grid_vision;
    std::optional<std::int64_t> image_token_id;
    std::optional<std::int64_t> video_token_id;
    std::optional<std::int64_t> vision_start_token_id;
    std::optional<std::int64_t> vision_end_token_id;

    enum class AttentionKind { full, linear };
    static AttentionKind attention_kind(std::string_view type) {
        if (type == "full_attention")
            return AttentionKind::full;
        if (type == "linear_attention")
            return AttentionKind::linear;
        throw std::runtime_error("unsupported Qwen attention type: " + std::string(type));
    }
    tyloi::ops::MoeRouting routing() const {
        if (expert_gating_func == "sqrtsoftplus")
            return {tyloi::ops::RouterActivation::sqrt_softplus, norm_topk_prob, false, routed_scaling_factor};
        // Full softmax -> top-k -> renormalize equals softmax on selected logits.
        return {tyloi::ops::RouterActivation::softmax, false, true, 1.0};
    }
    static bool valid_positions(int64_t rank, int64_t rows, int64_t columns, int64_t batch,
                                int64_t tokens, bool mrope) {
        return (rank == 1 && columns == tokens) ||
               (rank == 2 && columns == tokens && (rows == batch || (mrope && rows == 3)));
    }

    std::int64_t linear_k_size() const noexcept {
        return linear_key_heads() * linear_key_head_dim;
    }
    std::int64_t linear_v_size() const noexcept {
        return linear_value_heads() * linear_value_head_dim;
    }

    std::int64_t attention_size() const noexcept { return num_attention_heads * head_dim; }
    std::int64_t kv_size() const noexcept { return num_key_value_heads * head_dim; }
    std::int64_t query_projection_size() const noexcept { return attention_size() * (attention_output_gate ? 2 : 1); }
    std::int64_t linear_key_heads() const noexcept { return linear_num_key_heads > 0 ? linear_num_key_heads : num_key_value_heads; }
    std::int64_t linear_value_heads() const noexcept { return linear_num_value_heads > 0 ? linear_num_value_heads : num_attention_heads; }
    std::int64_t linear_qkv_size() const noexcept { return 2 * linear_k_size() + linear_v_size(); }
    bool has_vision() const noexcept { return grid_vision.has_value(); }

    Config context(std::int64_t requested) const;
    static Config from_json(std::string_view payload, const ModelGraph &graph);

};

} // namespace tyloi::models::qwen35
