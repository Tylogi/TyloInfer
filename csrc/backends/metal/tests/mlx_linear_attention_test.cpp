#include "mlx_linear_attention.h"
#include "engine/backends/metal/native/kernel_prepare.h"
#include "engine/backends/metal/native/device.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <mlx/mlx.h>
#include <mlx/fast_primitives.h>

namespace {

void require_close(float actual, float expected, float tolerance = 2e-4f) {
    if (!std::isfinite(actual) || !std::isfinite(expected) || std::fabs(actual - expected) > tolerance) {
        throw std::runtime_error("linear-attention mismatch: actual=" + std::to_string(actual) +
                                 " expected=" + std::to_string(expected));
    }
}

float silu(float value) { return value / (1.0f + std::exp(-value)); }

mlx::core::array patterned_bfloat(std::size_t count, const mlx::core::Shape& shape, int multiplier, float scale) {
    std::vector<float> values(count);
    for (std::size_t index = 0; index < count; ++index) {
        const int centered = static_cast<int>((index * multiplier) % 257) - 128;
        values[index] = static_cast<float>(centered) * scale;
    }
    return mlx::core::astype(mlx::core::array(values.begin(), shape, mlx::core::float32), mlx::core::bfloat16);
}

void require_bit_exact(mlx::core::array actual, mlx::core::array expected, const char* name) {
    if (actual.shape() != expected.shape() || actual.dtype() != expected.dtype()) {
        throw std::runtime_error(std::string(name) + " shape/dtype mismatch");
    }
    mlx::core::eval(actual, expected);
    if (std::memcmp(actual.data<std::uint8_t>(), expected.data<std::uint8_t>(), actual.nbytes()))
        throw std::runtime_error(std::string(name) + " changed tensor bytes");
}

void require_vector_close(const float* actual, const std::vector<float>& expected, float tolerance, const char* name) {
    for (std::size_t index = 0; index < expected.size(); ++index) {
        if (!std::isfinite(actual[index]) || std::fabs(actual[index] - expected[index]) > tolerance) {
            throw std::runtime_error(std::string(name) + " mismatch at " + std::to_string(index) + ": actual=" +
                                     std::to_string(actual[index]) + " expected=" + std::to_string(expected[index]));
        }
    }
}

tyloi::metal::MlxGatedDeltaGates reference_gates(const mlx::core::array& alpha, const mlx::core::array& beta,
                                                 const mlx::core::array& bias, const mlx::core::array& decay) {
    using namespace mlx::core;
    auto input = astype(alpha, float32) + astype(bias, float32);
    auto softplus = maximum(input, array(0.0f)) + log1p(exp(-abs(input)));
    return {
        transpose(astype(decay, float32) * softplus, {0, 2, 1}),
        transpose(sigmoid(astype(beta, float32)), {0, 2, 1}),
    };
}

void test_gdn_gates() {
    using namespace mlx::core;
    for (const auto alpha_type : {float16, bfloat16, float32}) {
        for (const auto beta_type : {float16, bfloat16, float32}) {
            for (const auto weight_type : {float16, bfloat16, float32}) {
                for (const int tokens : {1, 7, 30, 54}) {
                    constexpr int batch = 2;
                    constexpr int heads = 17;
                    const Shape shape{batch, tokens, heads};
                    std::vector<float> values(batch * tokens * heads);
                    for (std::size_t i = 0; i < values.size(); ++i) {
                        values[i] = float(int(i % 101) - 50) * 0.713f;
                    }
                    values[0] = -1000.0f;
                    values[1] = 1000.0f;
                    auto alpha = astype(array(values.begin(), shape), alpha_type);
                    auto beta = astype(array(values.rbegin(), shape), beta_type);
                    auto bias = astype(arange(heads) * array(0.0193f), weight_type);
                    auto decay = astype(-exp(arange(heads) * array(0.0321f)), weight_type);
                    auto expected = reference_gates(alpha, beta, bias, decay);
                    auto actual = tyloi::metal::gated_delta_gates(alpha, beta, bias, decay);
                    eval(actual.gate, actual.beta, expected.gate, expected.beta);
                    for (const auto& pair : {std::pair{actual.gate, contiguous(expected.gate)},
                                             std::pair{actual.beta, contiguous(expected.beta)}}) {
                        if (pair.first.dtype() != float32 || pair.first.shape() != Shape{batch, heads, tokens}) {
                            throw std::runtime_error("GDN gates output shape/dtype mismatch");
                        }
                        eval(pair.second);
                        const auto* a = pair.first.data<float>();
                        const auto* e = pair.second.data<float>();
                        for (std::size_t i = 0; i < pair.first.size(); ++i) {
                            if (!std::isfinite(a[i]) || a[i] != e[i]) {
                                throw std::runtime_error(
                                    "GDN fused gates numerical mismatch: actual=" + std::to_string(a[i]) +
                                    " expected=" + std::to_string(e[i]) + " index=" + std::to_string(i) +
                                    " types=" + std::to_string(static_cast<int>(alpha_type.val())) + "," +
                                    std::to_string(static_cast<int>(beta_type.val())) + "," +
                                    std::to_string(static_cast<int>(weight_type.val())) +
                                    " delta=" + std::to_string((a[i] - e[i]) * 1e8f) + "e-8");
                            }
                        }
                    }
                }
            }
        }
    }
    bool rejected = false;
    try {
        tyloi::metal::gated_delta_gates(zeros({1, 1, 4}), zeros({1, 1, 3}), zeros({4}), zeros({4}));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("GDN gates accepted invalid geometry");
}

void benchmark_gdn_gates() {
    using namespace mlx::core;
    constexpr int heads = 48;
    auto alpha = reshape(arange(heads) * array(0.0713f), Shape{1, 1, heads});
    auto beta = alpha - array(1.1f);
    auto bias = arange(heads) * array(0.0193f);
    auto decay = -exp(arange(heads) * array(0.0321f));
    eval(alpha, beta, bias, decay);
    auto execute = [&](bool fused) {
        auto gates = fused ? tyloi::metal::gated_delta_gates(alpha, beta, bias, decay)
                           : reference_gates(alpha, beta, bias, decay);
        eval(gates.gate, gates.beta);
    };
    for (int warm = 0; warm < 24; ++warm)
        execute(warm % 2 != 0);
    for (int pair = 0; pair < 12; ++pair) {
        double times[2]{};
        for (int arm = 0; arm < 2; ++arm) {
            const int fused = (pair + arm) % 2;
            const auto start = std::chrono::steady_clock::now();
            for (int rep = 0; rep < 100; ++rep)
                execute(fused != 0);
            times[fused] =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 100.0;
        }
        std::cout << "gdn_gates pair=" << pair << " reference_ms=" << times[0] << " fused_ms=" << times[1] << '\n';
    }
}

void test_linear_conv_prefill(int value_dim = 47, int layout = 0, int key_dim = 33) {
    using namespace mlx::core;
    constexpr int key_heads = 3, value_heads = 6, taps = 4;
    const int qk_width = 2 * key_heads * key_dim;
    const int value_width = value_heads * value_dim;
    const int channels = qk_width + value_width;
    for (int batch : {1, 2}) {
        for (int tokens : {1, 7, 30, 54, 63, 64, 65}) {
            for (auto dtype : {float16, bfloat16, float32}) {
                auto qk = astype(
                    patterned_bfloat(batch * tokens * qk_width, Shape{batch, tokens, qk_width}, 37, 1.0f / 257.0f),
                    dtype);
                auto value = astype(patterned_bfloat(batch * tokens * value_width, Shape{batch, tokens, value_width},
                                                     43, 1.0f / 257.0f),
                                    dtype);
                if (layout == 1) {
                    auto joined = concatenate({zeros(Shape{batch, tokens, 4}, dtype), qk, value}, -1);
                    joined = concatenate({zeros(Shape{batch, 1, channels + 4}, dtype), joined,
                                          zeros(Shape{batch, 1, channels + 4}, dtype)},
                                         1);
                    qk = slice(joined, Shape{0, 1, 4}, Shape{batch, tokens + 1, 4 + qk_width});
                    value = slice(joined, Shape{0, 1, 4 + qk_width}, Shape{batch, tokens + 1, 4 + channels});
                } else if (layout == 2) {
                    qk = transpose(contiguous(transpose(qk, {0, 2, 1})), {0, 2, 1});
                    value = transpose(contiguous(transpose(value, {0, 2, 1})), {0, 2, 1});
                } else if (layout == 3) {
                    qk = broadcast_to(slice(qk, Shape{0, 0, 0}, Shape{1, 1, qk_width}), qk.shape());
                    value = broadcast_to(slice(value, Shape{0, 0, 0}, Shape{1, 1, value_width}), value.shape());
                } else if (layout == 4) {
                    qk = slice(qk, Shape{0, 0, qk_width - 1}, Shape{batch, tokens, -qk_width - 1}, Shape{1, 1, -1});
                    value = slice(value, Shape{0, 0, value_width - 1}, Shape{batch, tokens, -value_width - 1},
                                  Shape{1, 1, -1});
                }
                auto state = astype(patterned_bfloat(batch * (taps - 1) * channels, Shape{batch, taps - 1, channels},
                                                     17, 1.0f / 511.0f),
                                    float32);
                auto weight =
                    astype(patterned_bfloat(channels * taps, Shape{channels, taps}, 19, 1.0f / 1021.0f), float32);
                auto bias = astype(patterned_bfloat(channels, Shape{channels}, 23, 1.0f / 2047.0f), float32);
                auto input = concatenate({state, concatenate({astype(qk, float32), astype(value, float32)}, -1)}, 1);
                auto expected = tyloi::metal::ssm_conv_silu(input, weight, tokens, bias);
                const auto normalized = [&](int begin, int end) {
                    auto rows = reshape(slice(expected, Shape{0, 0, begin}, Shape{batch, tokens, end}),
                                        Shape{batch, tokens, key_heads, key_dim});
                    rows = rows / maximum(sqrt(sum(rows * rows, -1, true)), array(1e-6f));
                    return contiguous(transpose(rows, {0, 2, 1, 3}));
                };
                auto expected_query = normalized(0, qk_width / 2);
                auto expected_key = normalized(qk_width / 2, qk_width);
                auto expected_value =
                    contiguous(transpose(reshape(slice(expected, Shape{0, 0, qk_width}, Shape{batch, tokens, channels}),
                                                 Shape{batch, tokens, value_heads, value_dim}),
                                         {0, 2, 1, 3}));
                auto expected_state =
                    contiguous(slice(input, Shape{0, tokens, 0}, Shape{batch, tokens + taps - 1, channels}));
                auto actual = tyloi::metal::linear_conv_qkv(state, qk, value, weight, key_heads, value_heads, key_dim,
                                                            value_dim, bias, 1e-6f);
                const auto compare = [&](array actual_value, array expected_value, const char* name) {
                    eval(actual_value, expected_value);
                    const auto label = std::string(name) + " layout=" + std::to_string(layout) +
                                       " batch=" + std::to_string(batch) + " tokens=" + std::to_string(tokens) +
                                       " dtype=" + std::to_string(static_cast<int>(dtype.val()));
                    require_vector_close(actual_value.data<float>(),
                                         std::vector<float>(expected_value.data<float>(),
                                                            expected_value.data<float>() + expected_value.size()),
                                         2e-5f, label.c_str());
                };
                compare(actual.query, expected_query, "prefill convolution query");
                compare(actual.key, expected_key, "prefill convolution key");
                compare(actual.value, expected_value, "prefill convolution value");
                compare(actual.state, expected_state, "prefill convolution state");
            }
        }
    }
}

void test_gdn_output_norm() {
    using namespace mlx::core;
    for (int dimension : {32, 64, 128}) {
        for (int tokens : {1, 7, 30, 54, 65}) {
            constexpr int batch = 2, heads = 3;
            auto recurrent = astype(patterned_bfloat(batch * heads * tokens * dimension,
                                                     Shape{batch, heads, tokens, dimension}, 37, 1.0f / 97.0f),
                                    float32);
            auto weight =
                astype(patterned_bfloat(dimension, Shape{dimension}, 17, 1.0f / 511.0f), float32) + array(1.0f);
            for (auto dtype : {float16, bfloat16, float32}) {
                auto gate = astype(patterned_bfloat(batch * heads * tokens * dimension,
                                                    Shape{batch, tokens, heads * dimension}, 43, 1.0f / 193.0f),
                                   dtype);
                for (bool silu_gate : {false, true}) {
                    constexpr float eps = 3e-5f;
                    auto activation =
                        astype(transpose(reshape(gate, Shape{batch, tokens, heads, dimension}), {0, 2, 1, 3}), float32);
                    activation = silu_gate ? activation * sigmoid(activation) : sigmoid(activation);
                    auto expected = astype(
                        reshape(transpose(fast::rms_norm(recurrent, std::optional<array>(weight), eps) * activation,
                                          {0, 2, 1, 3}),
                                gate.shape()),
                        dtype);
                    auto actual = tyloi::metal::gated_delta_output_norm(recurrent, gate, weight, eps, silu_gate, dtype);
                    if (actual.dtype() != dtype || actual.shape() != gate.shape())
                        throw std::runtime_error("GDN output norm shape/dtype mismatch");
                    actual = astype(actual, float32);
                    expected = astype(expected, float32);
                    eval(actual, expected);
                    require_vector_close(
                        actual.data<float>(),
                        std::vector<float>(expected.data<float>(), expected.data<float>() + expected.size()),
                        dtype == bfloat16  ? 8e-3f
                        : dtype == float16 ? 1e-3f
                                           : 3e-6f,
                        "GDN fused output norm");
                }
            }
        }
    }
    bool rejected = false;
    try {
        tyloi::metal::gated_delta_output_norm(zeros(Shape{1, 1, 7, 128}), zeros(Shape{1, 7, 127}), ones(Shape{128}),
                                              1e-6f, true, float16);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("GDN output norm accepted mismatched gate");
}

void test_gdn_decode_step(int key_heads, int value_heads, mlx::core::Dtype projection_dtype,
                          mlx::core::Dtype gate_dtype, bool strided = false) {
    using namespace mlx::core;
    constexpr int dimension = 128;
    const int qk_width = 2 * key_heads * dimension;
    const int value_width = value_heads * dimension;
    const int channels = qk_width + value_width;

    std::vector<float> qk_data(qk_width);
    std::vector<float> value_data(value_width);
    std::vector<float> output_gate_data(value_width);
    std::vector<float> convolution_state_data(3 * channels);
    std::vector<float> convolution_weight_data(4 * channels);
    std::vector<float> recurrent_state_data(value_heads * dimension * dimension);
    std::vector<float> alpha_data(value_heads);
    std::vector<float> beta_data(value_heads);
    std::vector<float> bias_data(value_heads);
    std::vector<float> decay_data(value_heads);
    std::vector<float> norm_data(dimension);
    const auto fill = [](std::vector<float>& values, int stride, float scale) {
        for (std::size_t index = 0; index < values.size(); ++index) {
            values[index] = static_cast<float>(static_cast<int>((index * stride) % 67) - 33) * scale;
        }
    };
    fill(qk_data, 11, 0.007f);
    fill(value_data, 13, 0.006f);
    fill(output_gate_data, 17, 0.009f);
    fill(convolution_state_data, 19, 0.002f);
    fill(convolution_weight_data, 23, 0.001f);
    fill(recurrent_state_data, 29, 0.0002f);
    fill(alpha_data, 31, 0.03f);
    fill(beta_data, 37, 0.04f);
    fill(bias_data, 41, 0.01f);
    fill(decay_data, 43, -0.02f);
    fill(norm_data, 47, 0.002f);
    for (auto& value : norm_data)
        value += 1.0f;
    for (auto& value : decay_data)
        value -= 0.4f;

    const auto layout = [strided](const array& input) {
        if (!strided)
            return input;
        auto shape = input.shape();
        shape.back() *= 2;
        auto padded = reshape(stack({input, zeros_like(input)}, -1), shape);
        Shape strides(shape.size(), 1);
        strides.back() = 2;
        return slice(padded, Shape(shape.size(), 0), shape, strides);
    };
    const auto qk = layout(astype(array(qk_data.begin(), Shape{1, 1, qk_width}), projection_dtype));
    const auto value = layout(astype(array(value_data.begin(), Shape{1, 1, value_width}), projection_dtype));
    const auto output_gate =
        layout(astype(array(output_gate_data.begin(), Shape{1, 1, value_width}), projection_dtype));
    const auto alpha = layout(astype(array(alpha_data.begin(), Shape{1, 1, value_heads}), gate_dtype));
    const auto beta = layout(astype(array(beta_data.begin(), Shape{1, 1, value_heads}), gate_dtype));
    const array convolution_state(convolution_state_data.begin(), Shape{1, 3, channels});
    const array recurrent_state(recurrent_state_data.begin(), Shape{1, value_heads, dimension, dimension});
    const auto convolution_weight = layout(array(convolution_weight_data.begin(), Shape{channels, 4}));
    const auto bias = layout(array(bias_data.begin(), Shape{value_heads}));
    const auto decay = layout(array(decay_data.begin(), Shape{value_heads}));
    const auto norm = layout(array(norm_data.begin(), Shape{dimension}));

    const auto gates = tyloi::metal::gated_delta_gates(alpha, beta, bias, decay);

    for (const bool transposed_state : {false, true})
        for (const bool tiled_heads : {false, true})
            for (const bool silu_gate : {false, true}) {
                auto reference_conv_state = convolution_state;
                auto reference_recurrent_state = recurrent_state;
                auto actual_conv_state = convolution_state;
                auto actual_recurrent_state = recurrent_state;
                for (int step = 0; step < 8; ++step) {
                    const float convolution_eps = step % 2 ? 1e-5f : 1e-6f;
                    const float norm_eps = step % 3 ? 1e-4f : 1e-6f;
                    const auto convolved =
                        tyloi::metal::linear_conv_qkv(reference_conv_state, qk, value, convolution_weight, key_heads,
                                                      value_heads, dimension, dimension, std::nullopt, convolution_eps);
                    const auto recurrent = tyloi::metal::gated_delta_net(
                        convolved.query, convolved.key, convolved.value, gates.gate, gates.beta,
                        reference_recurrent_state, transposed_state, tiled_heads);
                    auto normalized = fast::rms_norm(recurrent.output, std::optional<array>(norm), norm_eps);
                    auto gate = astype(
                        transpose(reshape(output_gate, Shape{1, 1, value_heads, dimension}), {0, 2, 1, 3}), float32);
                    gate = silu_gate ? gate * sigmoid(gate) : sigmoid(gate);
                    auto reference_output =
                        reshape(transpose(normalized * gate, {0, 2, 1, 3}), Shape{1, 1, value_width});
                    auto actual = tyloi::metal::gated_delta_decode_step(
                        qk, value, output_gate, alpha, beta, actual_conv_state, actual_recurrent_state,
                        convolution_weight, bias, decay, norm, key_heads, value_heads, dimension, convolution_eps,
                        norm_eps, silu_gate, tiled_heads, float32, transposed_state);
                    const auto* prepared =
                        dynamic_cast<const tyloi::metal::MlxPreparableKernel*>(&actual.output.primitive());
                    if (!prepared || prepared->preparation_key().find("_split4") != std::string::npos)
                        throw std::runtime_error("GDN decode head partition dispatch mismatch");
                    eval(reference_output, convolved.state, recurrent.state, actual.output, actual.convolution_state,
                         actual.recurrent_state);
                    if (!step)
                        for (const auto output_dtype : {float16, bfloat16}) {
                            auto rounded = tyloi::metal::gated_delta_decode_step(
                                qk, value, output_gate, alpha, beta, actual_conv_state, actual_recurrent_state,
                                convolution_weight, bias, decay, norm, key_heads, value_heads, dimension,
                                convolution_eps, norm_eps, silu_gate, tiled_heads, output_dtype, transposed_state);
                            require_bit_exact(rounded.output, astype(actual.output, output_dtype),
                                              "GDN fused output cast");
                            require_bit_exact(rounded.convolution_state, actual.convolution_state,
                                              "GDN typed output convolution state");
                            require_bit_exact(rounded.recurrent_state, actual.recurrent_state,
                                              "GDN typed output recurrent state");
                            if (output_dtype == float16) {
                                auto projected = tyloi::metal::gated_delta_decode_step(
                                    qk, value, output_gate, alpha, beta, actual_conv_state, actual_recurrent_state,
                                    convolution_weight, bias, decay, norm, key_heads, value_heads, dimension,
                                    convolution_eps, norm_eps, silu_gate, tiled_heads, bfloat16, transposed_state,
                                    true);
                                require_bit_exact(projected.output, astype(rounded.output, bfloat16),
                                                  "GDN projection-input cast");
                                require_bit_exact(projected.recurrent_state, actual.recurrent_state,
                                                  "GDN projection-input recurrence");
                            }
                        }
                    require_vector_close(actual.output.data<float>(),
                                         std::vector<float>(reference_output.data<float>(),
                                                            reference_output.data<float>() + reference_output.size()),
                                         5e-5f, silu_gate ? "GDN fused SiLU output" : "GDN fused sigmoid output");
                    require_vector_close(actual.convolution_state.data<float>(),
                                         std::vector<float>(convolved.state.data<float>(),
                                                            convolved.state.data<float>() + convolved.state.size()),
                                         0.0f, "GDN fused convolution state");
                    require_vector_close(actual.recurrent_state.data<float>(),
                                         std::vector<float>(recurrent.state.data<float>(),
                                                            recurrent.state.data<float>() + recurrent.state.size()),
                                         5e-6f, "GDN fused recurrent state");
                    reference_conv_state = convolved.state;
                    reference_recurrent_state = recurrent.state;
                    actual_conv_state = std::move(actual.convolution_state);
                    actual_recurrent_state = std::move(actual.recurrent_state);
                }
            }
    require_vector_close(convolution_state.data<float>(), convolution_state_data, 0.0f,
                         "GDN retained convolution checkpoint");
    require_vector_close(recurrent_state.data<float>(), recurrent_state_data, 0.0f,
                         "GDN retained recurrent checkpoint");

    for (const bool silu_gate : {false, true}) {
        std::vector<tyloi::metal::MlxGatedDeltaDecodeInput> rows{
            {qk, value, output_gate, alpha, beta, convolution_state, recurrent_state},
            {astype(qk * array(.7f), qk.dtype()), astype(value * array(.8f), value.dtype()), output_gate, alpha, beta,
             convolution_state * array(.3f), recurrent_state * array(.5f)}};
        for (int step = 0; step < 4; ++step) {
            std::vector<tyloi::metal::MlxGatedDeltaDecodeResult> expected;
            for (const auto& row : rows)
                expected.push_back(tyloi::metal::gated_delta_decode_step(
                    row.qk, row.value, row.output_gate, row.alpha, row.beta, row.convolution_state, row.recurrent_state,
                    convolution_weight, bias, decay, norm, key_heads, value_heads, dimension, 1e-6f, 1e-6f, silu_gate));
            auto actual = tyloi::metal::gated_delta_decode_steps(rows, convolution_weight, bias, decay, norm, key_heads,
                                                                 value_heads, dimension, 1e-6f, 1e-6f, silu_gate);
            std::vector<array> evaluated;
            for (std::size_t row = 0; row < rows.size(); ++row)
                evaluated.insert(evaluated.end(),
                                 {expected[row].output, expected[row].convolution_state, expected[row].recurrent_state,
                                  actual[row].output, actual[row].convolution_state, actual[row].recurrent_state});
            eval(evaluated);
            for (std::size_t row = 0; row < rows.size(); ++row) {
                const std::array<array, 3> reference{expected[row].output, expected[row].convolution_state,
                                                     expected[row].recurrent_state};
                const std::array<array, 3> result{actual[row].output, actual[row].convolution_state,
                                                  actual[row].recurrent_state};
                for (int field = 0; field < 3; ++field)
                    require_vector_close(result[field].data<float>(),
                                         std::vector<float>(reference[field].data<float>(),
                                                            reference[field].data<float>() + reference[field].size()),
                                         0.0f, "GDN independent multi-request state");
                rows[row].convolution_state = std::move(actual[row].convolution_state);
                rows[row].recurrent_state = std::move(actual[row].recurrent_state);
            }
        }
    }

    for (int batch = 2; batch <= 8; ++batch) {
        std::vector<std::vector<array>> projections(5);
        std::vector<tyloi::metal::MlxGatedDeltaDecodeState> states;
        std::vector<tyloi::metal::MlxGatedDeltaDecodeResult> expected;
        states.reserve(batch);
        expected.reserve(batch);
        for (int row = 0; row < batch; ++row) {
            const auto scale = array(1.0f + 0.125f * row);
            projections[0].push_back(astype(qk * scale, qk.dtype()));
            projections[1].push_back(astype(value / scale, value.dtype()));
            projections[2].push_back(astype(output_gate * scale, output_gate.dtype()));
            projections[3].push_back(astype(alpha / scale, alpha.dtype()));
            projections[4].push_back(astype(beta * scale, beta.dtype()));
            states.push_back({convolution_state * scale, recurrent_state / scale});
            expected.push_back(tyloi::metal::gated_delta_decode_step(
                projections[0].back(), projections[1].back(), projections[2].back(), projections[3].back(),
                projections[4].back(), states.back().convolution, states.back().recurrent, convolution_weight, bias,
                decay, norm, key_heads, value_heads, dimension, 1e-6f, 1e-6f, true));
        }
        std::vector<array> packed;
        for (const auto& projection : projections)
            packed.push_back(concatenate(projection, 1));
        const int value_width = packed[1].shape(-1);
        const auto padding = zeros({1, batch, 1}, packed[1].dtype());
        packed[1] = slice(concatenate({padding, packed[1], padding}, -1), {0, 0, 1}, {1, batch, value_width + 1});
        const int gate_width = packed[3].shape(-1);
        const auto gate = expand_dims(packed[3], -1);
        packed[3] = slice(reshape(concatenate({zeros_like(gate), gate}, -1), {1, batch, 2 * gate_width}), {0, 0, 1},
                          {1, batch, 2 * gate_width}, {1, 1, 2});
        auto actual =
            tyloi::metal::gated_delta_decode_batch(packed, states, convolution_weight, bias, decay, norm, key_heads,
                                                   value_heads, 1e-6f, 1e-6f, true, false, float32);
        for (int row = 0; row < batch; ++row) {
            auto output = slice(actual.output, {0, row, 0}, {1, row + 1, actual.output.shape(2)});
            const std::array<array, 3> result{output, actual.states[row].convolution, actual.states[row].recurrent};
            const std::array<array, 3> reference{expected[row].output, expected[row].convolution_state,
                                                 expected[row].recurrent_state};
            for (int field = 0; field < 3; ++field) {
                eval(result[field], reference[field]);
                require_vector_close(result[field].data<float>(),
                                     std::vector<float>(reference[field].data<float>(),
                                                        reference[field].data<float>() + reference[field].size()),
                                     0.0f, "GDN grouped decode must match independent requests");
            }
        }
    }

    for (const bool transposed_state : {false, true})
        for (const bool tiled_heads : {false, true})
            for (const bool silu_gate : {false, true}) {
                for (int tokens = 2; tokens <= 8; ++tokens) {
                    std::vector<array> qs, vs, zs, as, bs;
                    for (int token = 0; token < tokens; ++token) {
                        const auto scaled = [&](const array& value, float amount) {
                            return astype(value * array(amount), value.dtype());
                        };
                        qs.push_back(scaled(qk, 1.0f + token * .13f));
                        vs.push_back(scaled(value, .8f + token * .07f));
                        zs.push_back(scaled(output_gate, .7f + token * .11f));
                        as.push_back(scaled(alpha, .9f + token * .05f));
                        bs.push_back(scaled(beta, .6f + token * .03f));
                    }
                    const std::vector<tyloi::metal::MlxGatedDeltaDecodeInput> requests{
                        {concatenate(qs, 1), concatenate(vs, 1), concatenate(zs, 1), concatenate(as, 1),
                         concatenate(bs, 1), convolution_state, recurrent_state},
                        {concatenate(qs, 1), concatenate(vs, 1), concatenate(zs, 1), concatenate(as, 1),
                         concatenate(bs, 1), convolution_state * array(.3f), recurrent_state * array(.5f)}};
                    auto actual = tyloi::metal::gated_delta_decode_steps(
                        requests, convolution_weight, bias, decay, norm, key_heads, value_heads, dimension, 1e-6f,
                        1e-6f, silu_gate, tiled_heads, float32, transposed_state);
                    const auto* prepared =
                        dynamic_cast<const tyloi::metal::MlxPreparableKernel*>(&actual[0].output.primitive());
                    const int cores = tyloi::metal::metal_apple_gpu_core_count();
                    const bool split_heads = !transposed_state && cores > 0 && value_heads < cores * 2;
                    if (!prepared || (prepared->preparation_key().find("_split4") != std::string::npos) != split_heads)
                        throw std::runtime_error("GDN sequence head partition dispatch mismatch");
                    if (transposed_state && tokens == 8 && !tiled_heads && !silu_gate) {
                        const auto& second = requests[1];
                        const tyloi::metal::MlxGatedDeltaDecodeInput short_request{
                            qs[0], vs[0], zs[0], as[0], bs[0], second.convolution_state, second.recurrent_state};
                        const auto ragged = tyloi::metal::gated_delta_decode_steps(
                            {requests[0], short_request}, convolution_weight, bias, decay, norm, key_heads, value_heads,
                            dimension, 1e-6f, 1e-6f);
                        const auto single = tyloi::metal::gated_delta_decode_steps({short_request}, convolution_weight,
                                                                                   bias, decay, norm, key_heads,
                                                                                   value_heads, dimension, 1e-6f, 1e-6f)
                                                .front();
                        require_bit_exact(ragged[0].output, actual[0].output, "GDN long window in mixed batch");
                        require_bit_exact(ragged[1].output, single.output, "GDN anchor-only window in mixed batch");
                        require_bit_exact(ragged[1].recurrent_state, single.recurrent_state,
                                          "GDN mixed anchor recurrent state");
                    }
                    for (const auto output_dtype : {float16, bfloat16}) {
                        auto rounded = tyloi::metal::gated_delta_decode_steps(
                            requests, convolution_weight, bias, decay, norm, key_heads, value_heads, dimension, 1e-6f,
                            1e-6f, silu_gate, tiled_heads, output_dtype, transposed_state);
                        for (std::size_t row = 0; row < requests.size(); ++row) {
                            require_bit_exact(rounded[row].output, astype(actual[row].output, output_dtype),
                                              "GDN sequence fused cast");
                            require_bit_exact(rounded[row].convolution_state, actual[row].convolution_state,
                                              "GDN sequence typed convolution");
                            require_bit_exact(rounded[row].recurrent_state, actual[row].recurrent_state,
                                              "GDN sequence typed recurrence");
                            require_bit_exact(*rounded[row].gate, *actual[row].gate, "GDN sequence typed gate replay");
                            require_bit_exact(*rounded[row].beta, *actual[row].beta, "GDN sequence typed beta replay");
                        }
                        if (output_dtype == float16) {
                            auto projected = tyloi::metal::gated_delta_decode_steps(
                                requests, convolution_weight, bias, decay, norm, key_heads, value_heads, dimension,
                                1e-6f, 1e-6f, silu_gate, tiled_heads, bfloat16, transposed_state, true);
                            for (std::size_t row = 0; row < requests.size(); ++row) {
                                require_bit_exact(projected[row].output, astype(rounded[row].output, bfloat16),
                                                  "GDN sequence projection-input cast");
                                require_bit_exact(projected[row].recurrent_state, actual[row].recurrent_state,
                                                  "GDN sequence projection-input recurrence");
                            }
                        }
                    }
                    for (std::size_t row = 0; row < requests.size(); ++row) {
                        auto conv = requests[row].convolution_state;
                        auto state = requests[row].recurrent_state;
                        std::vector<array> output;
                        for (int token = 0; token < tokens; ++token) {
                            auto step = tyloi::metal::gated_delta_decode_step(
                                qs[token], vs[token], zs[token], as[token], bs[token], conv, state, convolution_weight,
                                bias, decay, norm, key_heads, value_heads, dimension, 1e-6f, 1e-6f, silu_gate,
                                tiled_heads, float32, transposed_state);
                            output.push_back(std::move(step.output));
                            conv = std::move(step.convolution_state);
                            state = std::move(step.recurrent_state);
                        }
                        auto gates =
                            tyloi::metal::gated_delta_gates(requests[row].alpha, requests[row].beta, bias, decay);
                        const std::array<array, 5> expected{concatenate(output, 1), conv, state, gates.gate,
                                                            gates.beta};
                        if (!actual[row].gate || !actual[row].beta)
                            throw std::runtime_error("GDN sequence lost replay gates");
                        const std::array<array, 5> result{actual[row].output, actual[row].convolution_state,
                                                          actual[row].recurrent_state, *actual[row].gate,
                                                          *actual[row].beta};
                        for (int field = 0; field < 5; ++field) {
                            eval(expected[field], result[field]);
                            require_vector_close(
                                result[field].data<float>(),
                                std::vector<float>(expected[field].data<float>(),
                                                   expected[field].data<float>() + expected[field].size()),
                                field >= 3   ? 5e-7f
                                : field == 1 ? 0.0f
                                             : 5e-6f,
                                "GDN fused sequence versus independent decode");
                        }
                    }
                }
            }

    bool rejected = false;
    try {
        tyloi::metal::gated_delta_decode_step(qk, value, output_gate, alpha, beta, convolution_state, recurrent_state,
                                              convolution_weight, bias, decay, norm, key_heads, value_heads, 64, 1e-6f,
                                              1e-6f);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected) {
        throw std::runtime_error("GDN decode step accepted unsupported geometry");
    }
}

void test_blocked_gdn_prefill(bool tiled_heads, int tokens, int query_heads = 2, int value_heads = 4) {
    using namespace mlx::core;
    constexpr int batch = 1;
    constexpr int dimension = 128;
    const std::size_t query_size = batch * query_heads * tokens * dimension;
    const std::size_t value_size = batch * value_heads * tokens * dimension;
    const std::size_t gate_size = batch * value_heads * tokens;
    const std::size_t state_size = batch * value_heads * dimension * dimension;

    std::vector<float> query(query_size);
    std::vector<float> key(query_size);
    std::vector<float> value(value_size);
    std::vector<float> gate(gate_size);
    std::vector<float> beta(gate_size);
    std::vector<float> initial_state(state_size);
    for (std::size_t index = 0; index < query_size; ++index) {
        query[index] = static_cast<float>(static_cast<int>((index * 13) % 29) - 14) * 0.0015f;
        key[index] = static_cast<float>(static_cast<int>((index * 17) % 31) - 15) * 0.0012f;
    }
    for (std::size_t index = 0; index < value_size; ++index) {
        value[index] = static_cast<float>(static_cast<int>((index * 19) % 37) - 18) * 0.002f;
    }
    for (std::size_t index = 0; index < gate_size; ++index) {
        gate[index] = -0.015f - static_cast<float>(index % 7) * 0.004f;
        beta[index] = 0.35f + static_cast<float>(index % 5) * 0.07f;
    }
    for (std::size_t index = 0; index < state_size; ++index) {
        initial_state[index] = static_cast<float>(static_cast<int>((index * 23) % 41) - 20) * 0.00003f;
    }

    std::vector<float> expected_output(value_size, 0.0f);
    auto expected_state = initial_state;
    const float output_scale = 1.0f / std::sqrt(float(dimension));
    for (int value_head = 0; value_head < value_heads; ++value_head) {
        const int query_head = tiled_heads ? value_head % query_heads : value_head / (value_heads / query_heads);
        float* head_state = expected_state.data() + value_head * dimension * dimension;
        for (int token = 0; token < tokens; ++token) {
            const float* query_row = query.data() + (query_head * tokens + token) * dimension;
            const float* key_row = key.data() + (query_head * tokens + token) * dimension;
            const float decay = std::exp(gate[(value_head * tokens) + token]);
            const float beta_value = beta[(value_head * tokens) + token];
            for (int value_dimension = 0; value_dimension < dimension; ++value_dimension) {
                float projected_key = 0.0f;
                for (int key_dimension = 0; key_dimension < dimension; ++key_dimension) {
                    projected_key += head_state[key_dimension * dimension + value_dimension] * key_row[key_dimension];
                }
                const std::size_t output_index = (value_head * tokens + token) * dimension + value_dimension;
                const float delta = (value[output_index] - decay * projected_key) * beta_value;
                float output = 0.0f;
                for (int key_dimension = 0; key_dimension < dimension; ++key_dimension) {
                    float& state_value = head_state[key_dimension * dimension + value_dimension];
                    state_value = decay * state_value + key_row[key_dimension] * delta;
                    output += state_value * query_row[key_dimension];
                }
                expected_output[output_index] = output * output_scale;
            }
        }
    }

    auto result = tyloi::metal::gated_delta_net(
        array(query.begin(), Shape{batch, query_heads, tokens, dimension}),
        array(key.begin(), Shape{batch, query_heads, tokens, dimension}),
        array(value.begin(), Shape{batch, value_heads, tokens, dimension}),
        array(gate.begin(), Shape{batch, value_heads, tokens}), array(beta.begin(), Shape{batch, value_heads, tokens}),
        array(initial_state.begin(), Shape{batch, value_heads, dimension, dimension}), false, tiled_heads);
    eval(result.output, result.state);
    require_vector_close(result.output.data<float>(), expected_output, 3e-5f,
                         tiled_heads ? "blocked tiled GDN output" : "blocked GDN output");
    require_vector_close(result.state.data<float>(), expected_state, 3e-5f,
                         tiled_heads ? "blocked tiled GDN state" : "blocked GDN state");
}

void test_mixed_gdn_projection_types() {
    using namespace mlx::core;
    for (int tokens : {7, 64}) {
        auto qk = full(Shape{1, tokens, 256}, 1e20f, bfloat16);
        auto value = ones(Shape{1, tokens, 128}, float16);
        auto state = zeros(Shape{1, 3, 384});
        auto weight = full(Shape{384, 4}, 1e-20f);
        auto expected =
            tyloi::metal::linear_conv_qkv(state, astype(qk, float32), astype(value, float32), weight, 1, 1, 128, 128);
        auto actual = tyloi::metal::linear_conv_qkv(state, qk, value, weight, 1, 1, 128, 128);
        for (const auto& pair : {std::pair{actual.query, expected.query}, std::pair{actual.key, expected.key},
                                 std::pair{actual.value, expected.value}, std::pair{actual.state, expected.state}}) {
            eval(pair.first, pair.second);
            require_vector_close(
                pair.first.data<float>(),
                std::vector<float>(pair.second.data<float>(), pair.second.data<float>() + pair.second.size()), 1e-6f,
                "mixed BF16/F16 convolution projections");
        }
    }
}

void test_gdn_state_only() {
    using namespace mlx::core;
    const auto input = [](const Shape& shape, int multiplier, float scale) {
        std::size_t count = 1;
        for (int size : shape)
            count *= size;
        std::vector<float> values(count);
        for (std::size_t index = 0; index < count; ++index)
            values[index] = static_cast<float>(static_cast<int>((index * multiplier) % 257) - 128) * scale;
        return array(values.begin(), shape, float32);
    };
    for (const int dimension : {32, 64, 128}) {
        for (const int tokens : {0, 1, 2, 3, 4, 5, 6, 30, 54, 63, 64, 67}) {
            const Shape key_shape{2, 2, tokens, dimension};
            const Shape value_shape{2, 4, tokens, dimension};
            auto query = input(key_shape, 13, 0.0015f);
            auto key = input(key_shape, 17, 0.0012f);
            auto value = input(value_shape, 19, 0.002f);
            if (dimension == 64) {
                key = astype(key, float16);
                value = astype(value, float16);
            }
            auto state = input({2, 4, dimension, dimension}, 23, 0.0003f);
            auto beta = sigmoid(input({2, 4, tokens}, 29, 0.002f));
            for (const bool kda : {false, true}) {
                auto gate = -abs(input(kda ? value_shape : Shape{2, 4, tokens}, 31, 0.003f));
                for (const bool transposed : {false, true})
                    for (const bool tiled : {false, true}) {
                        auto expected =
                            tyloi::metal::gated_delta_net(query, key, value, gate, beta, state, transposed, tiled);
                        auto actual =
                            tyloi::metal::gated_delta_net_state(key, value, gate, beta, state, transposed, tiled);
                        auto matches = all(equal(actual, expected.state));
                        eval(matches);
                        if (!matches.item<bool>())
                            throw std::runtime_error("state-only GDN changed recurrent state");
                        auto second =
                            tyloi::metal::gated_delta_net_state(key, value, gate, beta, actual, transposed, tiled);
                        auto repeated = tyloi::metal::gated_delta_net(query, key, value, gate, beta, expected.state,
                                                                      transposed, tiled);
                        matches = all(equal(second, repeated.state));
                        eval(matches);
                        if (!matches.item<bool>())
                            throw std::runtime_error("state-only GDN feedback changed recurrent state");
                    }
            }
        }
    }
    const auto key = input({1, 1, 3, 32}, 13, 0.0015f);
    const auto value = input({1, 2, 3, 32}, 19, 0.002f);
    const auto gate = full({1, 2, 3}, -0.125f, float32);
    const auto beta = full({1, 2, 3}, 0.625f, float32);
    auto expected = tyloi::metal::gated_delta_net(key, key, value, gate, beta);
    auto actual = tyloi::metal::gated_delta_net_state(key, value, gate, beta);
    auto matches = all(equal(actual, expected.state));
    eval(matches);
    if (!matches.item<bool>())
        throw std::runtime_error("state-only GDN zero-initialized state differs");
}

void test_runtime_token_kernel_reuse() {
    using namespace mlx::core;
    using Signature = std::optional<std::pair<std::string, std::string>>;
    Signature gates_signature, norm_signature, ssm_signature;
    Signature recurrent_signatures[2], conv_signatures[2];
    const auto check = [](const array& value, Signature& expected, const char* name) {
        const auto& primitive = value.primitive();
        if (std::string(primitive.name()) != "CustomKernel")
            throw std::runtime_error(std::string(name) + " is not a custom kernel");
        const auto state = static_cast<const fast::CustomKernel&>(primitive).state();
        const auto actual = std::make_pair(std::get<0>(state), std::get<1>(state));
        if (expected && actual != *expected) {
            const auto common = std::mismatch(expected->second.begin(), expected->second.end(), actual.second.begin(),
                                              actual.second.end());
            const auto offset = static_cast<std::size_t>(common.first - expected->second.begin());
            throw std::runtime_error(std::string(name) + " specializes the token length: " + expected->first + " / " +
                                     actual.first + " source=" + expected->second.substr(offset, 180) + " / " +
                                     actual.second.substr(offset, 180));
        }
        expected = actual;
    };
    constexpr int key_heads = 2, value_heads = 4, dimension = 128, channels = 1024;
    const auto weight = full(Shape{channels, 3}, 0.01f);
    const auto convolution = zeros(Shape{1, 2, channels});
    const auto initial = zeros(Shape{1, value_heads, dimension, dimension});
    const auto bias = zeros(Shape{value_heads});
    const auto decay = full(Shape{value_heads}, -0.01f);
    const auto norm_weight = full(Shape{dimension}, 1.0f);
    for (const int tokens : {7, 30, 31, 53, 54, 63, 64, 65, 97, 129}) {
        const auto alpha = full(Shape{1, tokens, value_heads}, 0.02f);
        const auto beta = full(Shape{1, tokens, value_heads}, 0.03f);
        auto gates = tyloi::metal::gated_delta_gates(alpha, beta, bias, decay);
        check(gates.gate, gates_signature, "GDN gates");
        const auto qk = full(Shape{1, tokens, 2 * key_heads * dimension}, 0.004f);
        const auto value = full(Shape{1, tokens, value_heads * dimension}, 0.005f);
        auto convolved =
            tyloi::metal::linear_conv_qkv(convolution, qk, value, weight, key_heads, value_heads, dimension, dimension);
        check(convolved.query, conv_signatures[tokens >= 64], "GDN convolution");
        auto recurrent = tyloi::metal::gated_delta_net(convolved.query, convolved.key, convolved.value, gates.gate,
                                                       gates.beta, initial, true);
        check(recurrent.output, recurrent_signatures[tokens >= 64], "GDN recurrent");
        auto normalized =
            tyloi::metal::gated_delta_output_norm(recurrent.output, value, norm_weight, 1e-5f, false, float32);
        check(normalized, norm_signature, "GDN output norm");
        const auto input = full(Shape{1, tokens + 2, channels}, 0.01f);
        auto ssm = tyloi::metal::ssm_conv_silu(input, weight, tokens);
        check(ssm, ssm_signature, "SSM convolution");
        eval(normalized, recurrent.state, convolved.state, ssm);
    }
}

void test_cached_depthwise_dilated_decode() {
    using namespace mlx::core;
    constexpr int batch = 1;
    constexpr int channels = 10240;
    constexpr int kernel = 4;
    constexpr int dilation = 3;
    constexpr int state_length = (kernel - 1) * dilation;
    const auto input = patterned_bfloat(channels, Shape{batch, 1, channels}, 37, 1.0f / 53.0f);
    const auto weight =
        patterned_bfloat(static_cast<std::size_t>(channels) * kernel, Shape{channels, kernel}, 29, 1.0f / 4096.0f);
    const auto state = patterned_bfloat(static_cast<std::size_t>(batch) * state_length * channels,
                                        Shape{batch, state_length, channels}, 43, 1.0f / 61.0f);

    auto combined = concatenate({state, input}, 1);
    auto reference_output = zeros(Shape{batch, 1, channels}, float32);
    auto weight_float = astype(weight, float32);
    for (int tap = 0; tap < kernel; ++tap) {
        auto source = slice(combined, Shape{0, tap * dilation, 0}, Shape{batch, tap * dilation + 1, channels});
        auto coefficient = reshape(slice(weight_float, Shape{0, tap}, Shape{channels, tap + 1}), Shape{1, 1, channels});
        reference_output = reference_output + astype(source, float32) * coefficient;
    }
    reference_output = astype(reference_output * sigmoid(reference_output), bfloat16);
    auto reference_state = contiguous(slice(combined, Shape{0, 1, 0}, Shape{batch, state_length + 1, channels}));

    auto actual = tyloi::metal::cached_depthwise_conv_silu(input, weight, std::optional<array>(state), dilation);
    require_bit_exact(std::move(actual.output), std::move(reference_output), "cached depthwise convolution output");
    require_bit_exact(std::move(actual.state), std::move(reference_state), "cached depthwise convolution state");
}

} // namespace

void test_bfloat16_gdn_tree() {
    using namespace mlx::core;
    using namespace tyloi::metal;
    constexpr int heads = 2, key_heads = 1, rows = 3, width = 128, channels = 4 * width;
    const std::array parents{-1, 0, 0};
    const MlxGatedDeltaDecodeInput input{
        full({1, rows, 2 * width}, .25f, bfloat16), full({1, rows, heads * width}, .5f, bfloat16),
        zeros({1, rows, heads * width}, bfloat16),  zeros({1, rows, heads}, bfloat16),
        zeros({1, rows, heads}, bfloat16),          zeros({1, 3, channels}, float32),
        zeros({1, heads, width, width}, float32)};
    const auto weights = full({channels, 4}, .25f, float32);
    const auto bias = zeros({heads}, float32);
    const auto norm = ones({width}, float32);
    const auto result = gated_delta_decode_tree(input, parents, weights, bias, bias, norm, key_heads, heads, 1.e-6f,
                                                false, false, bfloat16);
    const auto reference = gated_delta_decode_tree(input, parents, weights, bias, bias, norm, key_heads, heads, 1.e-6f,
                                                   false, false, float32);
    if (result.output.dtype() != bfloat16 || !all(result.output == astype(reference.output, bfloat16)).item<bool>())
        throw std::runtime_error("GDN tree output rounding disagrees");
}

void test_packed_gdn_trees() {
    using namespace mlx::core;
    using namespace tyloi::metal;
    constexpr int heads = 2, key_heads = 1, width = 128, channels = 4 * width;
    const std::array first_parents{-1, 0, 0};
    const std::array second_parents{-1, 0, 1, 0, 3};
    const auto weight = full({channels, 4}, .25f, float32);
    const auto bias = full({heads}, .2f, float32);
    const auto scale = full({heads}, -.6f, float32);
    const auto norm = ones({width}, float32);
    const auto lane_input = [](int rows, float offset) {
        auto make = [&](int columns, float multiplier) {
            auto base = reshape(arange(rows * columns, float32), {1, rows, columns});
            return astype(sin(base * array(multiplier) + array(offset)), bfloat16);
        };
        return MlxGatedDeltaDecodeInput{make(2 * width, .91f),
                                        make(heads * width, 1.07f),
                                        make(heads * width, 1.13f),
                                        make(heads, .63f),
                                        make(heads, .44f),
                                        full({1, 3, channels}, offset, float32),
                                        full({1, heads, width, width}, offset * .005f, float32)};
    };
    const std::array third_parents{-1, 0};
    const std::array fourth_parents{-1, 0, 0, 2, 3, 0};
    const std::array<std::span<const int>, 4> parents{first_parents, second_parents, third_parents, fourth_parents};
    const std::array inputs{lane_input(first_parents.size(), .1f), lane_input(second_parents.size(), -.2f),
                            lane_input(third_parents.size(), .3f), lane_input(fourth_parents.size(), -.4f)};
    std::vector<MlxGatedDeltaTreeLane> lanes;
    std::vector<MlxGatedDeltaTreeResult> reference;
    std::vector<array> outputs;
    for (std::size_t i = 0; i < parents.size(); ++i) {
        const auto& input = inputs[i];
        lanes.push_back({parents[i], input.convolution_state, input.recurrent_state});
        reference.push_back(gated_delta_decode_tree(input, parents[i], weight, bias, scale, norm, key_heads, heads,
                                                    1.e-6f, true, false, bfloat16));
        outputs.push_back(reference.back().output);
    }
    for (std::size_t width = 2; width <= inputs.size(); ++width) {
        const auto pack = [&](auto member) {
            std::vector<array> cases;
            for (std::size_t i = 0; i < width; ++i)
                cases.push_back(inputs[i].*member);
            return concatenate(cases, 1);
        };
        using Input = MlxGatedDeltaDecodeInput;
        const auto packed = gated_delta_decode_packed_trees(
            {pack(&Input::qk), pack(&Input::value), pack(&Input::output_gate), pack(&Input::alpha), pack(&Input::beta)},
            std::span(lanes).first(width), weight, bias, scale, norm, key_heads, heads, 1.e-6f, true, false, bfloat16);
        require_bit_exact(packed.output, concatenate(std::vector<array>(outputs.begin(), outputs.begin() + width), 1),
                          "packed GDN verify output");
        for (std::size_t i = 0; i < width; ++i) {
            const auto& state = inputs[i];
            const auto& expected = reference[i];
            const auto& tape = packed.tapes[i];
            const auto retained = i == 1 ? array({0, 3, 4}) : array({0, 1});
            const auto fold = [&](const auto& tape) {
                return fold_gated_delta_tree({state.convolution_state, state.recurrent_state}, state.qk, state.value,
                                             tape.keys, tape.values, tape.decay, tape.beta, retained, false);
            };
            require_bit_exact(tape.keys, expected.keys, "packed GDN keys");
            require_bit_exact(tape.values, expected.values, "packed GDN values");
            require_bit_exact(tape.decay, expected.decay, "packed GDN decay");
            require_bit_exact(tape.beta, expected.beta, "packed GDN beta");
            const auto actual_fold = fold(tape);
            const auto expected_fold = fold(expected);
            require_bit_exact(actual_fold.convolution, expected_fold.convolution, "packed GDN committed convolution");
            require_bit_exact(actual_fold.recurrent, expected_fold.recurrent, "packed GDN committed recurrence");
        }
    }
}

int main(int argc, char** argv) {
    try {
        using namespace mlx::core;
        if (argc == 2 && std::string(argv[1]) == "--test-prefill-conv") {
            for (int layout = 0; layout < 5; ++layout)
                test_linear_conv_prefill(128, layout, 128);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--test-mixed-projections") {
            test_mixed_gdn_projection_types();
            return 0;
        }

        test_gdn_gates();
        test_runtime_token_kernel_reuse();
        test_gdn_output_norm();
        test_bfloat16_gdn_tree();
        test_packed_gdn_trees();
        test_mixed_gdn_projection_types();
        test_linear_conv_prefill();
        test_linear_conv_prefill(48);
        test_linear_conv_prefill(128);
        test_linear_conv_prefill(47, 1);
        test_linear_conv_prefill(48, 1);
        test_linear_conv_prefill(128, 1);
        test_linear_conv_prefill(47, 2);
        test_linear_conv_prefill(47, 3);
        test_linear_conv_prefill(128, 4, 128);
        test_gdn_decode_step(1, 2, float16, float16);
        test_gdn_decode_step(16, 48, float16, float32);
        test_gdn_decode_step(16, 48, float16, bfloat16);
        test_gdn_decode_step(2, 6, bfloat16, bfloat16);
        test_gdn_decode_step(2, 6, bfloat16, bfloat16, true);
        test_gdn_decode_step(1, 1, float32, float32);
        if (argc == 2 && std::string(argv[1]) == "--benchmark-gates") {
            benchmark_gdn_gates();
            return 0;
        }
        test_cached_depthwise_dilated_decode();
        for (int tokens : {64, 65, 67, 72, 129}) {
            test_blocked_gdn_prefill(false, tokens);
            test_blocked_gdn_prefill(true, tokens);
        }
        for (const bool tiled : {false, true})
            test_blocked_gdn_prefill(tiled, 65, 16, 48);
        test_gdn_state_only();

        const array conv_input(
            {
                1.0f,
                2.0f,
                3.0f,
                4.0f,
                5.0f,
                6.0f,
            },
            Shape{1, 3, 2});
        const array conv_weight(
            {
                1.0f,
                2.0f,
                -1.0f,
                0.5f,
            },
            Shape{2, 2});
        const array conv_bias({0.5f, -0.5f}, Shape{2});
        auto convolved = tyloi::metal::ssm_conv_silu(conv_input, conv_weight, 2, conv_bias);
        convolved.eval();
        const auto* convolved_values = convolved.data<float>();
        require_close(convolved_values[0], silu(7.5f));
        require_close(convolved_values[1], silu(-0.5f));
        require_close(convolved_values[2], silu(13.5f));
        require_close(convolved_values[3], silu(-1.5f));

        constexpr int dimension = 32;
        constexpr int qk_width = 2 * dimension;
        constexpr int value_width = dimension;
        constexpr int channels = qk_width + value_width;
        std::vector<float> qk_data(2 * qk_width, 1.0f);
        std::vector<float> value_data(2 * value_width, 1.0f);
        std::vector<float> weight_data(channels * 2, 0.0f);
        std::vector<float> state_data(channels, 0.0f);
        std::vector<float> gate_data(2, 0.0f);
        std::vector<float> beta_data(2, 1.0f);
        std::vector<float> recurrent_value_data(2 * dimension, 1.0f);
        for (int channel = 0; channel < channels; ++channel) {
            weight_data[channel * 2 + 1] = 1.0f;
        }
        const array state(state_data.begin(), Shape{1, 1, channels});
        const array qk_values(qk_data.begin(), Shape{1, 2, qk_width});
        const array value_values(value_data.begin(), Shape{1, 2, value_width});
        const array weights(weight_data.begin(), Shape{channels, 2});

        auto projected =
            tyloi::metal::linear_conv_qkv(state, qk_values, value_values, weights, 1, 1, dimension, dimension);
        projected.query.eval();
        projected.key.eval();
        projected.value.eval();
        projected.state.eval();
        const float normalized = 1.0f / std::sqrt(static_cast<float>(dimension));
        for (int index = 0; index < 2 * dimension; ++index) {
            require_close(projected.query.data<float>()[index], normalized);
            require_close(projected.key.data<float>()[index], normalized);
            require_close(projected.value.data<float>()[index], silu(1.0f));
        }
        const auto* next_state = projected.state.data<float>();
        for (int index = 0; index < channels; ++index) {
            require_close(next_state[index], 1.0f);
        }

        const array gate(gate_data.begin(), Shape{1, 1, 2});
        const array beta(beta_data.begin(), Shape{1, 1, 2});
        const array recurrent_value(recurrent_value_data.begin(), Shape{1, 1, 2, dimension});
        auto recurrent = tyloi::metal::gated_delta_net(projected.query, projected.key, recurrent_value, gate, beta);
        recurrent.output.eval();
        recurrent.state.eval();
        for (int index = 0; index < 2 * dimension; ++index) {
            require_close(recurrent.output.data<float>()[index], normalized);
        }
        for (std::size_t index = 0; index < recurrent.state.size(); ++index) {
            require_close(recurrent.state.data<float>()[index], normalized);
        }

        const auto initial_recurrent = zeros(Shape{1, 1, dimension, dimension}, float32);
        tyloi::metal::MlxGatedDeltaSpeculativeState transaction{
            state, initial_recurrent, qk_values, value_values, gate, beta, 7, 1, 1, 2,
        };
        auto restored =
            tyloi::metal::replay_gated_delta_speculative_prefix(transaction, 0, weights, 1, 1, dimension, dimension);
        auto prefix_convolution = tyloi::metal::linear_conv_qkv(
            state, slice(qk_values, Shape{0, 0, 0}, Shape{1, 1, qk_width}),
            slice(value_values, Shape{0, 0, 0}, Shape{1, 1, value_width}), weights, 1, 1, dimension, dimension);
        auto prefix_recurrent =
            tyloi::metal::gated_delta_net(prefix_convolution.query, prefix_convolution.key, prefix_convolution.value,
                                          slice(gate, Shape{0, 0, 0}, Shape{1, 1, 1}),
                                          slice(beta, Shape{0, 0, 0}, Shape{1, 1, 1}), initial_recurrent);
        eval(restored.convolution_state, restored.recurrent_state, prefix_convolution.state, prefix_recurrent.state);
        if (restored.position != 8) {
            throw std::runtime_error("speculative recurrent replay position mismatch");
        }
        require_vector_close(
            restored.convolution_state.data<float>(),
            std::vector<float>(prefix_convolution.state.data<float>(),
                               prefix_convolution.state.data<float>() + prefix_convolution.state.size()),
            0.0f, "speculative convolution replay");
        require_vector_close(restored.recurrent_state.data<float>(),
                             std::vector<float>(prefix_recurrent.state.data<float>(),
                                                prefix_recurrent.state.data<float>() + prefix_recurrent.state.size()),
                             2e-4f, "speculative recurrent replay");

        auto compiled_replay =
            tyloi::metal::compile_gated_delta_speculative_replay(weights, 1, 1, dimension, dimension);
        for (int accepted = 0; accepted <= 1; ++accepted) {
            auto expected = tyloi::metal::replay_gated_delta_speculative_prefix(transaction, accepted, weights, 1, 1,
                                                                                dimension, dimension);
            auto actual = compiled_replay(transaction, accepted);
            eval(expected.convolution_state, expected.recurrent_state, actual.convolution_state,
                 actual.recurrent_state);
            if (actual.position != expected.position)
                throw std::runtime_error("compiled recurrent replay position mismatch");
            for (const auto& pair : {std::pair{expected.convolution_state, actual.convolution_state},
                                     std::pair{expected.recurrent_state, actual.recurrent_state}}) {
                require_vector_close(
                    pair.second.data<float>(),
                    std::vector<float>(pair.first.data<float>(), pair.first.data<float>() + pair.first.size()), 0.0f,
                    "compiled recurrent replay state");
            }
        }
        bool rejected_replay = false;
        try {
            (void)compiled_replay(transaction, 2);
        } catch (const std::runtime_error&) {
            rejected_replay = true;
        }
        if (!rejected_replay)
            throw std::runtime_error("compiled replay accepted an invalid prefix");

        {
            const auto make = [](Shape shape, float scale) {
                std::int64_t count = 1;
                for (const auto n : shape)
                    count *= n;
                return reshape(sin(arange(count, float32) * scale), shape);
            };
            int replay_cases = 0;
            for (const auto dtype : {float16, bfloat16, float32})
                for (const auto value_dtype : {float16, bfloat16, float32})
                    for (const bool tiled : {false, true})
                        for (const bool transposed : {false, true})
                            for (int keep = 1; keep <= 8; ++keep) {
                                constexpr int hk = 2, hv = 6, channels = (2 * hk + hv) * 128;
                                auto qk = astype(make({1, 8, 2 * hk * 128}, .0013f), dtype);
                                auto value = astype(make({1, 8, hv * 128}, .0017f), value_dtype);
                                auto conv = make({1, 3, channels}, .0021f),
                                     state = make({1, hv, 128, 128}, .00003f) * .01f;
                                auto weight = make({channels, 4}, .0007f) * .1f;
                                auto gate = make({1, hv, 8}, .007f) * -.3f - .1f;
                                auto beta = make({1, hv, 8}, .03f) * .2f + .5f;
                                tyloi::metal::MlxGatedDeltaSpeculativeState transaction{conv, state, qk, value, gate,
                                                                                        beta, 7,     1,  1,     8};
                                auto reference_conv = tyloi::metal::linear_conv_qkv(
                                    conv, slice(qk, {0, 0, 0}, {1, keep, 2 * hk * 128}),
                                    slice(value, {0, 0, 0}, {1, keep, hv * 128}), weight, hk, hv, 128, 128);
                                auto reference_state = tyloi::metal::gated_delta_net_state(
                                    reference_conv.key, reference_conv.value, slice(gate, {0, 0, 0}, {1, hv, keep}),
                                    slice(beta, {0, 0, 0}, {1, hv, keep}), state, transposed, tiled);
                                auto actual = tyloi::metal::replay_gated_delta_speculative_prefix(
                                    transaction, keep - 1, weight, hk, hv, 128, 128, std::nullopt, 1e-6f, transposed,
                                    tiled);
                                if (tyloi::metal::mlx_kernel_preparation_key(actual.recurrent_state.primitive())
                                        .find("mfq_cpp_gdn_cache_replay_fused_v1") == std::string::npos)
                                    throw std::runtime_error(
                                        "eligible speculative replay did not select the fused kernel");
                                if (actual.position != 7 + keep ||
                                    !all(actual.convolution_state == reference_conv.state).item<bool>() ||
                                    !all(actual.recurrent_state == reference_state).item<bool>())
                                    throw std::runtime_error(
                                        "fused speculative cache replay differs from separate operators");
                                ++replay_cases;
                            }
            std::cout << "fused_replay_fixtures=" << replay_cases << std::endl;
        }
        std::cout << "MFQ C++ Gated DeltaNet Metal tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
