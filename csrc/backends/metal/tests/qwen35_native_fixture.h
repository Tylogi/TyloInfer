#pragma once

#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/models/qwen35/model.h"

#include <mlx/mlx.h>
#include <cmath>
#include <memory>
#include <numeric>
#include <vector>

namespace tyloi::metal::test {

// Small immutable weights for the production Model/Batch interfaces. Every
// request owns its full-attention KV and recurrent convolution/GDN state.
inline std::unique_ptr<models::qwen35::Model> qwen35_model(int hidden = 32, int vocabulary = 19) {
    namespace mx = mlx::core;
    namespace qwen = models::qwen35;
    constexpr int maximum = 128;
    const int channels = 3 * hidden;
    const tensor::Device device{tensor::DeviceType::metal, 0};
    const auto weights = [](mx::Shape shape, float phase, float scale = .04f) {
        const auto size = std::accumulate(shape.begin(), shape.end(), std::size_t{1},
                                          [](auto count, int width) { return count * std::size_t(width); });
        std::vector<float> values(size);
        for (std::size_t i = 0; i < size; ++i)
            values[i] = scale * std::sin(float(i) * .071f + phase);
        return tensor(mx::astype(mx::array(values.data(), shape), mx::float16));
    };
    const auto norm = [](int width) { return tensor(mx::ones({width}, mx::float32)); };
    const auto mlp = [&](float phase) {
        models::Mlp result;
        result.gate_up() = {weights({48, hidden}, phase), weights({48, hidden}, phase + .7f)};
        result.down() = weights({hidden, 48}, phase + 1.3f);
        return result;
    };

    auto model = std::make_unique<qwen::Model>();
    model->device = device;
    model->config.model_type = "qwen3_5_text";
    model->config.hidden_size = hidden;
    model->config.intermediate_size = 48;
    model->config.vocab_size = vocabulary;
    model->config.num_hidden_layers = 2;
    model->config.num_attention_heads = model->config.num_key_value_heads = 1;
    model->config.head_dim = model->config.rotary_dim = hidden;
    model->config.max_position_embeddings = maximum;
    model->config.layer_types = {"full_attention", "linear_attention"};
    model->metadata.model_type = "qwen3_5_text";
    model->metadata.hidden_size = hidden;
    model->metadata.vocab_size = vocabulary;
    model->metadata.num_hidden_layers = 2;
    model->metadata.num_attention_heads = model->metadata.num_key_value_heads = 1;
    model->metadata.head_dim = model->metadata.rotary_dim = hidden;
    model->metadata.max_position_embeddings = maximum;
    model->metadata.norm_weight_offset = 0;
    model->metadata.layer_types = model->config.layer_types;
    model->rope = ::tyloi::ops::rope_table(maximum, hidden, 10000., device);
    model->embed = weights({vocabulary, hidden}, .3f, .4f);
    model->lm_head = weights({vocabulary, hidden}, .9f, .2f);
    model->output_norm = norm(hidden);

    qwen::Full full;
    full.attention.layer = 0;
    full.attention.attention_heads = full.attention.kv_heads = 1;
    full.attention.attention_head_dim = full.attention.attention_rotary_dim = hidden;
    full.attention.max_position_embeddings = maximum;
    full.attention.attention_scale = 1. / std::sqrt(double(hidden));
    full.attention.norm_weight_offset = 0;
    full.attention.attn_norm = norm(hidden);
    full.attention.q_norm = full.attention.k_norm = norm(hidden);
    full.attention.qkv = {weights({hidden, hidden}, 1.1f), weights({hidden, hidden}, 1.7f),
                          weights({hidden, hidden}, 2.3f)};
    full.attention.o = weights({hidden, hidden}, 2.9f);
    full.ffn_norm = norm(hidden);
    full.ffn = mlp(3.1f);
    model->layers.push_back({std::move(full), device, {}});

    qwen::Linear linear;
    linear.attention.key_heads = linear.attention.value_heads = 1;
    linear.attention.key_dim = linear.attention.value_dim = hidden;
    linear.attention.conv_kernel = 4;
    linear.attention.norm_weight_offset = 0;
    linear.attention.attn_norm = norm(hidden);
    linear.attention.linear_norm = norm(hidden);
    linear.attention.in_proj = {weights({channels, hidden}, 3.7f), weights({hidden, hidden}, 4.1f),
                                weights({1, hidden}, 4.7f), weights({1, hidden}, 5.3f)};
    std::vector<float> convolution(channels * 4);
    for (int channel = 0; channel < channels; ++channel) {
        convolution[channel * 4] = .04f;
        convolution[channel * 4 + 1] = -.08f;
        convolution[channel * 4 + 2] = .16f;
        convolution[channel * 4 + 3] = .88f;
    }
    linear.attention.conv_weight = tensor(mx::array(convolution.data(), {channels, 4}));
    linear.attention.dt_bias = tensor(mx::full({1}, -.3f, mx::float32));
    linear.attention.a_log = tensor(mx::full({1}, std::log(.65f), mx::float32));
    linear.attention.out_proj = weights({hidden, hidden}, 5.9f);
    linear.ffn_norm = norm(hidden);
    linear.ffn = mlp(6.1f);
    model->layers.push_back({std::move(linear), device, {}});
    return model;
}

} // namespace tyloi::metal::test
