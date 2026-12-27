#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tyloi::ops {
struct MoeRouting;
}

namespace tyloi::models::common {

struct Qwen4Config {
    int64_t vocab, hidden, layers, maximum, heads, kv_heads, width, rotary, interval, streams, rank;
    int64_t key_heads, value_heads, linear_width, kernel, experts, topk, moe_width, shared_width;
    int64_t index_heads, index_width, pool, budget, ple_kernel, ngram, ngram_heads, shards, predictor_layers, eos;
    double eps, rope_base;
    double norm_weight_offset = 1.0;
    bool interleaved, normalize_routes, silu_gate, tied_embeddings, dedicated_predictor_embeddings;
    bool linear_tiled_heads = false;
    std::vector<int64_t> sections, ple_layers;
    std::vector<std::string> layer_types;
    bool linear_layer(int64_t layer, bool predictor = false) const {
        return !predictor && layer_types.at(layer) == "linear_attention";
    }
    bool position_embedding_layer(int64_t layer, bool predictor = false) const {
        return !predictor && std::find(ple_layers.begin(), ple_layers.end(), layer + 1) != ple_layers.end();
    }
    tyloi::ops::MoeRouting routing() const;
};

enum class Qwen4Family { qwen4, qwen4_exp };
Qwen4Config parse_qwen4_config(std::string_view payload, Qwen4Family family);

} // namespace tyloi::models::common
