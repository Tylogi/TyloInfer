// Native checks for two shared capabilities:
// NoPE GQA through FullAttention and a latent MoE with non-gated relu-squared
// experts. All references are double-precision CPU implementations.

#include "execution_fixture.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"
#include "engine/backends/cuda/ops/rope/rope.h"
#include "engine/models/common/attention.h"
#include "engine/models/common/ffn.h"
#include "engine/state/kv/view.h"
#include "engine/ops/latent.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace tb = tyloi::cuda;
using DenseTensor = tyloi::tensor::DenseTensor;
using tyloi::tensor::DenseTensor;

void require(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error(message);
}

tyloi::tensor::DenseTensor upload(const std::vector<float>& values, std::initializer_list<std::int64_t> shape,
                                  tyloi::tensor::ScalarType dtype) {
    return tb::tensor(values).reshape(shape).to(dtype).to(tyloi::tensor::kCUDA).contiguous();
}

std::vector<float> host_values(const tyloi::tensor::DenseTensor& value) {
    auto host = value.contiguous().to(tyloi::tensor::kCPU).to(tyloi::tensor::kFloat32);
    return std::vector<float>(host.data_ptr<float>(), host.data_ptr<float>() + host.numel());
}

// Create a tensor on the device and return the exact values the kernel reads.
tyloi::tensor::DenseTensor make_tensor(const std::vector<float>& values, std::initializer_list<std::int64_t> shape,
                                       tyloi::tensor::ScalarType dtype, std::vector<double>* stored = nullptr) {
    auto cpu = tb::tensor(values).reshape(shape).to(dtype).contiguous();
    if (stored) {
        const auto exact = host_values(cpu);
        stored->assign(exact.begin(), exact.end());
    }
    return cpu.to(tyloi::tensor::kCUDA).contiguous();
}

std::vector<float> pattern(std::size_t count, float amplitude, float salt) {
    std::vector<float> values(count);
    for (std::size_t i = 0; i < count; ++i)
        values[i] =
            amplitude * std::sin(float(i) * 0.137f + salt) + 0.2f * amplitude * std::cos(float(i) * 0.051f - salt);
    return values;
}

double rms_norm_value(const std::vector<double>& row, std::size_t column, double eps) {
    double square = 0.0;
    for (double value : row)
        square += value * value;
    return row[column] / std::sqrt(square / double(row.size()) + eps);
}

struct AttentionGeometry {
    int hidden = 16;
    int heads = 4;
    int kv_heads = 2;
    int head_dim = 4;
    double eps = 1e-6;
};

struct AttentionWeights {
    std::vector<double> q, k, v, o;
};

// No-RoPE (or rotate-half RoPE) causal GQA reference over one cached prefix.
std::vector<double> reference_attention(const std::vector<double>& input, const AttentionGeometry& g,
                                        const AttentionWeights& w, const std::vector<int64_t>& positions, bool rope,
                                        double base) {
    const int tokens = static_cast<int>(positions.size());
    const int width = g.heads * g.head_dim;
    const int kv_width = g.kv_heads * g.head_dim;
    const int half = g.head_dim / 2;
    std::vector<double> normalized(static_cast<std::size_t>(tokens) * g.hidden);
    for (int t = 0; t < tokens; ++t) {
        std::vector<double> row(input.begin() + t * g.hidden, input.begin() + (t + 1) * g.hidden);
        for (int i = 0; i < g.hidden; ++i)
            normalized[t * g.hidden + i] = rms_norm_value(row, i, g.eps);
    }
    auto project = [&](const std::vector<double>& weight, int output) {
        std::vector<double> result(static_cast<std::size_t>(tokens) * output);
        for (int t = 0; t < tokens; ++t)
            for (int o = 0; o < output; ++o) {
                double value = 0.0;
                for (int i = 0; i < g.hidden; ++i)
                    value += weight[o * g.hidden + i] * normalized[t * g.hidden + i];
                result[t * output + o] = value;
            }
        return result;
    };
    auto q = project(w.q, width);
    auto k = project(w.k, kv_width);
    auto v = project(w.v, kv_width);
    auto rotate = [&](std::vector<double>& value, int heads, int token, int head) {
        if (!rope)
            return;
        const double position = double(positions[token]);
        for (int pair = 0; pair < half; ++pair) {
            const double frequency = std::pow(base, -2.0 * pair / double(g.head_dim));
            const double angle = position * frequency;
            const int first = (token * heads + head) * g.head_dim + pair;
            const int second = first + half;
            const double x0 = value[first], x1 = value[second];
            value[first] = x0 * std::cos(angle) - x1 * std::sin(angle);
            value[second] = x1 * std::cos(angle) + x0 * std::sin(angle);
        }
    };
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < g.heads; ++h)
            rotate(q, g.heads, t, h);
        for (int h = 0; h < g.kv_heads; ++h)
            rotate(k, g.kv_heads, t, h);
    }
    const double scale = 1.0 / std::sqrt(double(g.head_dim));
    std::vector<double> attended(static_cast<std::size_t>(tokens) * width);
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < g.heads; ++h) {
            const int kv_head = h / (g.heads / g.kv_heads);
            std::vector<double> scores(static_cast<std::size_t>(t + 1));
            double maximum = -std::numeric_limits<double>::infinity();
            for (int s = 0; s <= t; ++s) {
                double dot = 0.0;
                for (int d = 0; d < g.head_dim; ++d)
                    dot += q[(t * g.heads + h) * g.head_dim + d] * k[(s * g.kv_heads + kv_head) * g.head_dim + d];
                scores[s] = dot * scale;
                maximum = std::max(maximum, scores[s]);
            }
            double sum = 0.0;
            for (double& score : scores) {
                score = std::exp(score - maximum);
                sum += score;
            }
            for (int d = 0; d < g.head_dim; ++d) {
                double value = 0.0;
                for (int s = 0; s <= t; ++s)
                    value += scores[s] / sum * v[(s * g.kv_heads + kv_head) * g.head_dim + d];
                attended[(t * g.heads + h) * g.head_dim + d] = value;
            }
        }
    }
    std::vector<double> output(static_cast<std::size_t>(tokens) * g.hidden);
    for (int t = 0; t < tokens; ++t)
        for (int o = 0; o < g.hidden; ++o) {
            double value = input[t * g.hidden + o];
            for (int i = 0; i < width; ++i)
                value += w.o[o * width + i] * attended[t * width + i];
            output[t * g.hidden + o] = value;
        }
    return output;
}

struct AttentionFixture {
    tyloi::models::FullAttention block;
    tyloi::models::Mlp ffn;
    tyloi::state::KvView cache;
    std::vector<double> q, k, v, o;
    std::vector<double> norm;
};

std::unique_ptr<AttentionFixture> make_attention_fixture(const AttentionGeometry& g, bool no_rope,
                                                         tyloi::tensor::ScalarType dtype) {
    auto holder = std::make_unique<AttentionFixture>();
    AttentionFixture& f = *holder;
    const int width = g.heads * g.head_dim;
    const int kv_width = g.kv_heads * g.head_dim;
    auto q_values = pattern(static_cast<std::size_t>(width) * g.hidden, 0.061f, 1.0f);
    auto k_values = pattern(static_cast<std::size_t>(kv_width) * g.hidden, 0.071f, 2.0f);
    auto v_values = pattern(static_cast<std::size_t>(kv_width) * g.hidden, 0.053f, 3.0f);
    auto o_values = pattern(static_cast<std::size_t>(g.hidden) * width, 0.067f, 4.0f);
    f.block.qkv = {
        make_tensor(q_values, {width, g.hidden}, dtype, &f.q),
        make_tensor(k_values, {kv_width, g.hidden}, dtype, &f.k),
        make_tensor(v_values, {kv_width, g.hidden}, dtype, &f.v),
    };
    f.block.o = make_tensor(o_values, {g.hidden, width}, dtype, &f.o);
    auto norm_values = std::vector<float>(g.hidden, 1.0f);
    f.block.attn_norm = make_tensor(norm_values, {g.hidden}, tyloi::tensor::kFloat32, &f.norm);
    f.block.layer = 0;
    f.block.attention_heads = g.heads;
    f.block.kv_heads = g.kv_heads;
    f.block.attention_head_dim = g.head_dim;
    f.block.max_position_embeddings = 32;
    f.block.rms_norm_eps = g.eps;
    f.block.norm_weight_offset = 0.0;
    f.block.attention_scale = 0.0;
    f.block.no_rope = no_rope;
    f.cache = tyloi::state::allocate_kv(1, g.kv_heads, f.block.max_position_embeddings, g.head_dim, false,
                                        tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device()),
                                        tyloi::tensor::kFloat16);

    const int intermediate = g.hidden;
    f.ffn.gate_up() = {
        make_tensor(std::vector<float>(g.hidden * intermediate, 0.0f), {intermediate, g.hidden}, dtype),
        make_tensor(std::vector<float>(g.hidden * intermediate, 0.0f), {intermediate, g.hidden}, dtype),
    };
    f.ffn.down() =
        make_tensor(std::vector<float>(std::size_t(g.hidden) * intermediate, 0.0f), {g.hidden, intermediate}, dtype);
    return holder;
}

void check_attention_case(bool no_rope, tyloi::tensor::ScalarType dtype, float tolerance) {
    TestExecution execution;
    const AttentionGeometry g;
    auto fixture = make_attention_fixture(g, no_rope, dtype);
    const int tokens = 5;
    auto input_values = pattern(static_cast<std::size_t>(tokens) * g.hidden, 0.4f, 7.0f);
    std::vector<double> input;
    auto input_tensor = make_tensor(input_values, {1, tokens, g.hidden}, tyloi::tensor::kFloat16, &input);
    auto positions =
        tb::arange(tokens, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kInt64));
    RopeCache rope(fixture->block.max_position_embeddings, g.head_dim, 10000.0);
    const auto forward = [&](const tyloi::tensor::DenseTensor& input, const tyloi::tensor::DenseTensor& positions,
                             std::int64_t offset) {
        tyloi::models::AttentionStep step;
        step.positions = positions;
        step.cache_position = offset;
        step.planned_kv_length = offset + input.size(1);
        const auto attention = fixture->block.forward(input, step, fixture->cache, rope.view());
        return tyloi::models::full_ffn(fixture->ffn, fixture->block.attn_norm, attention[0], attention[1], g.eps, 0.0,
                                       false, false)
            .dense();
    };
    auto actual = forward(input_tensor, positions, 0);
    auto actual_values = host_values(actual);

    AttentionWeights weights{fixture->q, fixture->k, fixture->v, fixture->o};
    std::vector<int64_t> position_values(tokens);
    std::iota(position_values.begin(), position_values.end(), 0);
    auto expected = reference_attention(input, g, weights, position_values, !no_rope, 10000.0);
    require(actual_values.size() == expected.size(), "NoPE/RoPE prefill output size");
    for (std::size_t i = 0; i < actual_values.size(); ++i)
        require(std::isfinite(actual_values[i]) &&
                    std::abs(actual_values[i] - expected[i]) <= tolerance + 5e-3 * std::abs(expected[i]),
                "NoPE/RoPE prefill output differs at " + std::to_string(i));

    // Decode one token through the populated KV cache. If rotary were still
    // applied in the none case, the query/key would rotate at position 5.
    auto next_values = pattern(static_cast<std::size_t>(g.hidden), 0.3f, 11.0f);
    std::vector<double> next;
    auto next_tensor = make_tensor(next_values, {1, 1, g.hidden}, tyloi::tensor::kFloat16, &next);
    input.insert(input.end(), next.begin(), next.end());
    auto next_positions = tb::tensor(std::vector<int64_t>{tokens}).to(tyloi::tensor::kCUDA).to(tyloi::tensor::kInt64);
    auto decode = forward(next_tensor, next_positions, tokens);
    auto decode_values = host_values(decode);
    position_values.push_back(tokens);
    auto expected_decode = reference_attention(input, g, weights, position_values, !no_rope, 10000.0);
    const std::size_t offset = static_cast<std::size_t>(tokens) * g.hidden;
    for (int i = 0; i < g.hidden; ++i)
        require(std::isfinite(decode_values[static_cast<std::size_t>(i)]) &&
                    std::abs(decode_values[static_cast<std::size_t>(i)] - expected_decode[offset + i]) <=
                        tolerance + 5e-3 * std::abs(expected_decode[offset + i]),
                "NoPE/RoPE decode output differs at " + std::to_string(i));
}

struct MoeGeometry {
    int hidden = 64;
    int latent = 16;
    int experts = 8;
    int top_k = 3;
    int expert_width = 32;
    int shared_width = 48;
};

struct MoeWeights {
    std::vector<double> router, router_bias, latent_down, latent_up;
    std::vector<double> up, down, shared_up, shared_down;
};

struct MoeTensors {
    std::vector<float> router, router_bias, latent_down, latent_up;
    std::vector<float> up, down, shared_up, shared_down;
};

MoeTensors make_moe_tensors(const MoeGeometry& g, tyloi::tensor::ScalarType dtype, MoeWeights& w) {
    MoeTensors t;
    t.router = pattern(static_cast<std::size_t>(g.experts) * g.hidden, 0.09f, 21.0f);
    t.router_bias = pattern(static_cast<std::size_t>(g.experts), 0.05f, 22.0f);
    t.latent_down = pattern(static_cast<std::size_t>(g.latent) * g.hidden, 0.08f, 23.0f);
    t.latent_up = pattern(static_cast<std::size_t>(g.hidden) * g.latent, 0.08f, 24.0f);
    t.up = pattern(static_cast<std::size_t>(g.experts) * g.expert_width * g.latent, 0.2f, 25.0f);
    t.down = pattern(static_cast<std::size_t>(g.experts) * g.latent * g.expert_width, 0.2f, 26.0f);
    t.shared_up = pattern(static_cast<std::size_t>(g.shared_width) * g.hidden, 0.15f, 27.0f);
    t.shared_down = pattern(static_cast<std::size_t>(g.hidden) * g.shared_width, 0.15f, 28.0f);
    auto store = [&](const std::vector<float>& values, std::initializer_list<std::int64_t> shape,
                     std::vector<double>& destination) {
        auto cpu = tb::tensor(values).reshape(shape).to(dtype).contiguous();
        const auto exact = host_values(cpu);
        destination.assign(exact.begin(), exact.end());
    };
    store(t.router, {g.experts, g.hidden}, w.router);
    store(t.router_bias, {g.experts}, w.router_bias);
    store(t.latent_down, {g.latent, g.hidden}, w.latent_down);
    store(t.latent_up, {g.hidden, g.latent}, w.latent_up);
    store(t.up, {g.experts, g.expert_width, g.latent}, w.up);
    store(t.down, {g.experts, g.latent, g.expert_width}, w.down);
    store(t.shared_up, {g.shared_width, g.hidden}, w.shared_up);
    store(t.shared_down, {g.hidden, g.shared_width}, w.shared_down);
    return t;
}

// Build the canonical router plus shared branch from already rounded values.
std::unique_ptr<tyloi::models::Moe> make_moe_ffn(const MoeGeometry& g, tyloi::tensor::ScalarType dtype,
                                                 const MoeWeights& w, bool with_latent) {
    auto ffn = std::make_unique<tyloi::models::Moe>();
    ffn->activation = tyloi::ops::MlpActivation::relu_squared;
    ffn->top_k = g.top_k;
    ffn->routing.activation = tyloi::ops::RouterActivation::sigmoid;
    ffn->routing.normalize = true;
    ffn->routing.delayed_softmax = false;
    ffn->routing.scale = 5.0;
    auto tensor = [&](const std::vector<double>& values, std::initializer_list<std::int64_t> shape) {
        std::vector<float> narrow(values.begin(), values.end());
        return upload(narrow, shape, dtype);
    };
    ffn->router = tensor(w.router, {g.experts, g.hidden}).to(tyloi::tensor::kFloat32).contiguous();
    ffn->router_bias = tensor(w.router_bias, {g.experts}).to(tyloi::tensor::kFloat32).contiguous();
    ffn->gate_up = {tensor(w.up, {g.experts, g.expert_width, g.latent})};
    ffn->down = tensor(w.down, {g.experts, g.latent, g.expert_width});
    if (with_latent) {
        ffn->latent_in = tensor(w.latent_down, {g.latent, g.hidden});
        ffn->latent_out = tensor(w.latent_up, {g.hidden, g.latent});
    }
    ffn->shared.activation = tyloi::ops::MlpActivation::relu_squared;
    ffn->shared.gate_up() = {tensor(w.shared_up, {g.shared_width, g.hidden})};
    ffn->shared.down() = tensor(w.shared_down, {g.hidden, g.shared_width});
    return ffn;
}

tyloi::tensor::DenseTensor forward_moe(const tyloi::models::Moe& weights, const tyloi::tensor::DenseTensor& input) {
    return tyloi::models::moe(weights, input.reshape({-1, input.size(-1)})).dense();
}

std::vector<double> reference_moe(const std::vector<double>& input, const MoeGeometry& g, const MoeWeights& w,
                                  bool with_latent, bool relu_squared) {
    const int tokens = static_cast<int>(input.size()) / g.hidden;
    const int routed_width = with_latent ? g.latent : g.hidden;
    auto project = [&](const std::vector<double>& weight, const std::vector<double>& source, int rows, int in,
                       int out) {
        std::vector<double> result(static_cast<std::size_t>(rows) * out);
        for (int r = 0; r < rows; ++r)
            for (int o = 0; o < out; ++o) {
                double value = 0.0;
                for (int i = 0; i < in; ++i)
                    value += weight[o * in + i] * source[r * in + i];
                result[r * out + o] = value;
            }
        return result;
    };
    std::vector<double> scores(static_cast<std::size_t>(tokens) * g.experts);
    for (int t = 0; t < tokens; ++t)
        for (int e = 0; e < g.experts; ++e) {
            double logit = 0.0;
            for (int i = 0; i < g.hidden; ++i)
                logit += w.router[e * g.hidden + i] * input[t * g.hidden + i];
            scores[t * g.experts + e] = 1.0 / (1.0 + std::exp(-logit));
        }
    std::vector<double> latent = input;
    if (with_latent)
        latent = project(w.latent_down, input, tokens, g.hidden, g.latent);
    std::vector<double> routed(static_cast<std::size_t>(tokens) * routed_width, 0.0);
    for (int t = 0; t < tokens; ++t) {
        std::vector<int> order(g.experts);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const double left = scores[t * g.experts + a] + w.router_bias[a];
            const double right = scores[t * g.experts + b] + w.router_bias[b];
            return left > right || (left == right && a < b);
        });
        double denominator = 0.0;
        for (int rank = 0; rank < g.top_k; ++rank)
            denominator += scores[t * g.experts + order[rank]];
        for (int rank = 0; rank < g.top_k; ++rank) {
            const int expert = order[rank];
            const double weight = scores[t * g.experts + expert] / denominator * 5.0;
            std::vector<double> up(g.expert_width);
            for (int o = 0; o < g.expert_width; ++o) {
                double value = 0.0;
                for (int i = 0; i < routed_width; ++i)
                    value += w.up[(static_cast<std::size_t>(expert) * g.expert_width + o) * routed_width + i] *
                             latent[t * routed_width + i];
                double activated = 0.0;
                if (relu_squared) {
                    activated = std::max(0.0, value);
                    activated *= activated;
                } else {
                    activated = value / (1.0 + std::exp(-value)) * value;
                }
                up[o] = activated;
            }
            for (int o = 0; o < routed_width; ++o) {
                double value = 0.0;
                for (int i = 0; i < g.expert_width; ++i)
                    value += w.down[(static_cast<std::size_t>(expert) * routed_width + o) * g.expert_width + i] * up[i];
                routed[t * routed_width + o] += weight * value;
            }
        }
    }
    if (with_latent)
        routed = project(w.latent_up, routed, tokens, routed_width, g.hidden);
    auto shared_up = project(w.shared_up, input, tokens, g.hidden, g.shared_width);
    for (double& value : shared_up) {
        const double positive = std::max(0.0, value);
        value = positive * positive;
    }
    auto shared = project(w.shared_down, shared_up, tokens, g.shared_width, g.hidden);
    for (std::size_t i = 0; i < routed.size(); ++i)
        routed[i] += shared[i];
    return routed;
}

double max_difference(const std::vector<double>& actual, const std::vector<double>& expected) {
    require(actual.size() == expected.size(), "difference size mismatch");
    double peak = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i)
        peak = std::max(peak, std::abs(actual[i] - expected[i]));
    return peak;
}

double max_difference(const std::vector<float>& actual, const std::vector<double>& expected) {
    return max_difference(std::vector<double>(actual.begin(), actual.end()), expected);
}

double max_difference(const std::vector<float>& actual, const std::vector<float>& expected) {
    return max_difference(std::vector<double>(actual.begin(), actual.end()),
                          std::vector<double>(expected.begin(), expected.end()));
}

void check_latent_removal_detected() {
    TestExecution execution;
    // A square latent keeps both variants runnable with the same expert bank.
    MoeGeometry g;
    g.latent = g.hidden;
    MoeWeights weights;
    make_moe_tensors(g, tyloi::tensor::kFloat16, weights);
    const int tokens = 3;
    std::vector<double> input;
    auto input_tensor = make_tensor(pattern(static_cast<std::size_t>(tokens) * g.hidden, 0.35f, 41.0f),
                                    {1, tokens, g.hidden}, tyloi::tensor::kFloat16, &input);
    auto with_latent = make_moe_ffn(g, tyloi::tensor::kFloat16, weights, true);
    auto without_latent = make_moe_ffn(g, tyloi::tensor::kFloat16, weights, false);
    auto expected = reference_moe(input, g, weights, true, true);
    auto expected_without = reference_moe(input, g, weights, false, true);
    auto actual = host_values(forward_moe(*with_latent, input_tensor));
    auto removed = host_values(forward_moe(*without_latent, input_tensor));
    const auto difference = max_difference(actual, expected);
    const auto removed_difference = max_difference(removed, expected_without);
    require(difference <= 3e-2f, "latent MoE does not match the double reference: " + std::to_string(difference));
    require(removed_difference <= 3e-2f,
            "latent removal reference is inconsistent: " + std::to_string(removed_difference));
    const auto removal_difference = max_difference(actual, removed);
    require(removal_difference > 1e-3,
            "latent projection removal was not detected: " + std::to_string(removal_difference));
}

void check_latent_moe(tyloi::tensor::ScalarType dtype, float tolerance) {
    TestExecution execution;
    const MoeGeometry g;
    const int tokens = 4;
    MoeWeights weights;
    make_moe_tensors(g, dtype, weights);
    // Isolate output zero through one latent channel and one neuron per expert.
    // The normalized route weights sum to five, regardless of the selected IDs.
    std::fill_n(weights.latent_down.begin(), g.hidden, 0.0);
    weights.latent_down[0] = 1.0;
    std::fill_n(weights.latent_up.begin(), g.latent, 0.0);
    weights.latent_up[0] = 1.0;
    std::fill_n(weights.shared_down.begin(), g.shared_width, 0.0);
    for (int expert = 0; expert < g.experts; ++expert) {
        auto up = weights.up.begin() + expert * g.expert_width * g.latent;
        std::fill_n(up, g.latent, 0.0);
        *up = 1.0;
        auto down = weights.down.begin() + expert * g.latent * g.expert_width;
        std::fill_n(down, g.expert_width, 0.0);
        *down = 0.25;
    }
    auto values = pattern(static_cast<std::size_t>(tokens) * g.hidden, 0.35f, 31.0f);
    for (int token = 0; token < tokens; ++token)
        values[token * g.hidden] = token % 2 ? 1.0f : -1.0f;
    auto ffn = make_moe_ffn(g, dtype, weights, true);
    std::vector<double> input;
    auto input_tensor = make_tensor(values, {1, tokens, g.hidden}, tyloi::tensor::kFloat16, &input);
    auto actual = host_values(forward_moe(*ffn, input_tensor));
    auto expected = reference_moe(input, g, weights, true, true);
    const auto difference = max_difference(actual, expected);
    require(difference <= tolerance,
            "latent relu-squared MoE differs from the double reference: " + std::to_string(difference));

    // At input -1, relu-squared gives zero and SiLU(x) * x gives 1 / (1 + e).
    auto swiglu = reference_moe(input, g, weights, true, false);
    const auto activation_difference = std::abs(actual[0] - swiglu[0]);
    require(activation_difference > 0.25,
            "relu-squared activation swap was not detected: " + std::to_string(activation_difference));

    // An ungated bank never carries a gate projection.
    auto mixed = make_moe_ffn(g, dtype, weights, true);
    mixed->gate_up.insert(mixed->gate_up.begin(), mixed->gate_up.front());
    bool rejected = false;
    try {
        (void)forward_moe(*mixed, input_tensor);
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()) != "routed expert input geometry mismatch")
            throw;
        rejected = true;
    }
    require(rejected, "ungated routed MoE silently accepted a gate projection");
}

// A long prompt must not gather every route's whole expert matrix at once:
// row chunks bounded by the gather budget give the same projection.
void check_dense_routed_chunking() {
    const int64_t experts = 9, output = 6, width = 5, rows = 11, routes = 3;
    auto bank = upload(pattern(static_cast<std::size_t>(experts * output * width), 0.4f, 3.0f),
                       {experts, output, width}, tyloi::tensor::kFloat32);
    std::vector<float> ids_values(static_cast<std::size_t>(rows * routes));
    for (std::size_t i = 0; i < ids_values.size(); ++i)
        ids_values[i] = static_cast<float>((i * 5 + i / 3) % static_cast<std::size_t>(experts));
    auto ids = upload(ids_values, {rows, routes}, tyloi::tensor::kFloat32).to(tyloi::tensor::kInt64);
    auto flat =
        upload(pattern(static_cast<std::size_t>(rows * width), 0.6f, 7.0f), {rows, width}, tyloi::tensor::kFloat32);
    auto routed = upload(pattern(static_cast<std::size_t>(rows * routes * width), 0.5f, 11.0f), {rows, routes, width},
                         tyloi::tensor::kFloat32);
    const std::size_t row_bytes = static_cast<std::size_t>(routes * output * width) * sizeof(float);
    const std::size_t unbounded = std::numeric_limits<std::size_t>::max();
    for (const auto& input : {flat, routed}) {
        const auto whole = host_values(dense_routed_projection(bank, input, ids, unbounded));
        // Four rows per chunk leaves a three-row remainder.
        const auto chunked = host_values(dense_routed_projection(bank, input, ids, 4 * row_bytes));
        const auto single = host_values(dense_routed_projection(bank, input, ids, 1));
        require(whole.size() == static_cast<std::size_t>(rows * routes * output),
                "dense routed projection returned the wrong shape");
        const std::vector<double> expected(whole.begin(), whole.end());
        const double chunk_difference = max_difference(chunked, expected);
        const double single_difference = max_difference(single, expected);
        require(chunk_difference <= 1e-6 && single_difference <= 1e-6,
                "chunked dense routed projection differs: " + std::to_string(chunk_difference) + " / " +
                    std::to_string(single_difference));
    }
}

std::vector<int64_t> reference_topk(const std::vector<float>& logits, const std::vector<float>& bias, int top_k) {
    const int experts = static_cast<int>(bias.size());
    std::vector<int64_t> result(top_k);
    std::vector<bool> used(static_cast<std::size_t>(experts), false);
    for (int rank = 0; rank < top_k; ++rank) {
        int best = -1;
        double best_score = -std::numeric_limits<double>::infinity();
        for (int e = 0; e < experts; ++e) {
            if (used[static_cast<std::size_t>(e)])
                continue;
            const double score = 1.0 / (1.0 + std::exp(-double(logits[e]))) + bias[e];
            if (score > best_score || (score == best_score && (best < 0 || e < best))) {
                best = e;
                best_score = score;
            }
        }
        used[static_cast<std::size_t>(best)] = true;
        result[rank] = best;
    }
    return result;
}

void check_latent_prepared_gate() {
    constexpr int batch = 3, heads = 2, rank = 32, width = 16;
    for (int tokens : {1, 4}) {
        auto attended = upload(pattern(batch * tokens * heads * rank, .3f, .1f), {batch, tokens, heads, rank},
                               tyloi::tensor::kFloat32);
        auto weights = upload(pattern(heads * width * rank, .2f, .2f), {heads, width, rank}, tyloi::tensor::kFloat16);
        auto gate = upload(pattern(batch * tokens * heads * width, 2.f, .3f), {batch, tokens, heads * width},
                           tyloi::tensor::kFloat32);
        const auto expected =
            host_values(tyloi::ops::latent_value_projection(attended, weights, gate, tyloi::tensor::kFloat32).dense());
        auto prepared = tyloi::ops::prepare_latent_gate(gate);
        require(bool(prepared), "CUDA latent gate preparation returned no activation");
        gate = {};
        for (int lane = 0; lane < batch; ++lane) {
            auto result =
                tyloi::ops::latent_value_projection(attended.narrow(0, lane, 1), weights, {}, tyloi::tensor::kFloat32,
                                                    tyloi::ops::slice(prepared, 0, lane, lane + 1));
            const auto values = host_values(result.dense());
            require(values.size() == std::size_t(tokens * heads * width),
                    "prepared latent gate changed the output shape");
            for (std::size_t i = 0; i < values.size(); ++i)
                require(std::abs(values[i] - expected[lane * values.size() + i]) <= 1e-5f,
                        "prepared latent gate changed a lane's output");
        }
    }
}

void check_topk_512() {
    TestExecution execution;
    constexpr int top_k = 22;
    for (const int experts : {512, 1024}) {
        std::vector<float> logits(static_cast<std::size_t>(experts));
        for (int i = 0; i < experts; ++i)
            logits[static_cast<std::size_t>(i)] = 0.6f * std::sin(float(i) * 0.171f) + 0.03f * float(i % 7);
        std::vector<float> bias(static_cast<std::size_t>(experts));
        for (int i = 0; i < experts; ++i)
            bias[static_cast<std::size_t>(i)] = 0.02f * std::cos(float(i) * 0.093f);
        tyloi::ops::MoeRouting routing;
        routing.activation = tyloi::ops::RouterActivation::sigmoid;
        routing.normalize = true;
        routing.scale = 5.0;
        auto selected = tyloi::ops::topk(upload(logits, {1, experts}, tyloi::tensor::kFloat32), top_k, routing,
                                         upload(bias, {experts}, tyloi::tensor::kFloat32));
        auto ids = host_values(selected.ids.dense());
        auto expected = reference_topk(logits, bias, top_k);
        for (int rank = 0; rank < top_k; ++rank)
            require(int64_t(ids[static_cast<std::size_t>(rank)]) == expected[static_cast<std::size_t>(rank)],
                    "top-22 selected a different expert");
        for (std::size_t i = 0; i < ids.size(); ++i)
            for (std::size_t j = i + 1; j < ids.size(); ++j)
                require(ids[i] != ids[j], "top-22 selected a duplicate expert");
    }
}
} // namespace

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
            return 77;
        TestExecution execution;
        check_attention_case(true, tyloi::tensor::kFloat16, 4e-3f);
        check_attention_case(false, tyloi::tensor::kFloat16, 4e-3f);
        check_latent_moe(tyloi::tensor::kFloat16, 3e-3f);
        check_latent_moe(tyloi::tensor::kBFloat16, 3e-2f);
        check_latent_removal_detected();
        check_dense_routed_chunking();
        check_topk_512();
        check_latent_prepared_gate();
        std::cout << "NoPE attention and latent MoE checks PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "NoPE/latent MoE test failed: " << error.what() << '\n';
        return 1;
    }
}
