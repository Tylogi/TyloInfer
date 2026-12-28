#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tyloi::ops {
struct MoeRouting;
}

namespace tyloi::models::glm5_next {

struct Config {
    int64_t vocab, hidden, intermediate, layers, maximum;
    int64_t streams, sinkhorn, kda_heads, kda_width, kda_kernel;
    int64_t query_rank, latent, heads, nope, value_width;
    int64_t index_heads, index_width, budget, pool;
    int64_t experts, topk, moe_intermediate, shared_experts, predictor_layers;
    double eps, hc_eps, lower_bound, router_scale, swiglu_limit;
    bool tail, normalize_routes, tied_embeddings;
    std::vector<std::string> layer_types, mlp_types;

    bool linear_layer(int64_t layer, bool predictor = false) const {
        return !predictor && layer_types.at(layer) == "linear_attention";
    }
    bool dense_layer(int64_t layer, bool predictor = false) const {
        return !predictor && mlp_types.at(layer) == "dense";
    }
    tyloi::ops::MoeRouting routing() const;
    static Config from_json(std::string_view payload);
};

} // namespace tyloi::models::glm5_next
