#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
#include <utility>

namespace tyloi::models::lfm3 {

struct Config {
    int hidden = 0, intermediate = 0, heads = 0, kv_heads = 0, head_dim = 0;
    int vocabulary = 0, context = 0, convolution = 0, window = 0, set_size = 0;
    float epsilon = 0;
    double full_theta = 0, sliding_theta = 0, full_factor = 1, sliding_factor = 1;
    bool sandwich = true;
    std::vector<std::string> layers;
    struct Vision {
        int hidden = 0, intermediate = 0, heads = 0, kv_heads = 0, head_dim = 0;
        int patch = 0, temporal_patch = 0, merge = 0, kernel = 0;
        float epsilon = 0;
        double theta = 0;
        std::vector<std::string> layers;
    } vision;
    int projector_hidden = 0, projector_merge = 0;
    float projector_epsilon = 0;
    int image_token = -1, video_token = -1;

    static Config from_json(std::string_view payload);
};

// The model owns the residual/norm order; the backend supplies numerical ops.
template <class Ops, class Tensor> Tensor forward(const Config& config, Ops& ops, Tensor input) {
    auto x = std::move(input);
    for (std::size_t layer = 0; layer < config.layers.size(); ++layer) {
        auto lease = ops.enter_layer(layer);
        auto normalized = ops.normalize(x, layer, "operator_norm");
        auto mixed = config.layers[layer] == "conv" ? ops.convolve(normalized, layer) : ops.attend(normalized, layer);
        if (config.sandwich)
            mixed = ops.normalize(mixed, layer, "post_operator_norm");
        x = ops.add(x, mixed);
        auto ffn = ops.feed_forward(ops.normalize(x, layer, "ffn_norm"), layer);
        if (config.sandwich)
            ffn = ops.normalize(ffn, layer, "post_ffn_norm");
        x = ops.add(x, ffn);
        ops.finish_layer(x);
    }
    return ops.finalize(x);
}

} // namespace tyloi::models::lfm3
