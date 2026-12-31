#include "engine/ops/loop.h"
#include "engine/ops/mhc.h"
#include "engine/ops/independent_hc.h"
#include "engine/backends/metal/executor/executor.h"
#include "engine/backends/metal/native/stream.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include <mlx/mlx.h>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace tyloi;
namespace mx = mlx::core;
tyloi::tensor::Tensor tensor(const std::vector<float>& values, const mx::Shape& shape) {
    return metal::tensor(mx::array(values.begin(), shape));
}
void check(const tyloi::tensor::Tensor& output, const std::vector<float>& expected, float tolerance = 3e-4f) {
    auto value = mx::contiguous(mx::astype(metal::as_array(output), mx::float32));
    value.eval();
    if (value.size() != expected.size())
        throw std::runtime_error("loop result shape differs");
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (!std::isfinite(value.data<float>()[i]) || std::abs(value.data<float>()[i] - expected[i]) > tolerance)
            throw std::runtime_error("loop numerical mismatch at " + std::to_string(i) + ": " +
                                     std::to_string(value.data<float>()[i]) + " vs " + std::to_string(expected[i]));
}
void convolution() {
    constexpr int B = 2, T = 5, C = 4, K = 3, G = 2;
    std::vector<float> x(B * T * C), w(C * K), dynamic(B * T * G * K), expected(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = float(int(i % 13) - 6) * 0.1f;
    for (std::size_t i = 0; i < w.size(); ++i)
        w[i] = float(int(i % 5) - 2) * 0.2f;
    for (std::size_t i = 0; i < dynamic.size(); ++i)
        dynamic[i] = float(int(i % 7) - 3) * 0.03f;
    const auto input = tensor(x, {B, T, C}), weight = tensor(w, {C, K}), adjust = tensor(dynamic, {B, T, G, K});
    for (bool adaptive : {false, true}) {
        std::array<tyloi::tensor::Tensor, B> history{tensor(std::vector<float>((K - 1) * C), {1, K - 1, C}),
                                                     tensor(std::vector<float>((K - 1) * C), {1, K - 1, C})};
        const auto previous = ops::clone(history[0]);
        std::array<tyloi::tensor::Tensor*, B> states{&history[0], &history[1]};
        for (int b = 0; b < B; ++b)
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < C; ++c) {
                    float v = x[(b * T + t) * C + c];
                    for (int k = 0; k < K; ++k)
                        if (t + k >= K - 1) {
                            const auto sample = x[(b * T + t + k - (K - 1)) * C + c];
                            v += sample * w[c * K + k];
                            if (adaptive)
                                v += sample * dynamic[((b * T + t) * G + c / (C / G)) * K + K - 1 - k];
                        }
                    expected[(b * T + t) * C + c] = v / std::sqrt(float((adaptive ? 2 : 1) * K + 1));
                }
        check(ops::residual_convolution(states, input, weight, adaptive ? adjust : tyloi::tensor::Tensor{}), expected);
        for (int b = 0; b < B; ++b)
            check(history[b], std::vector<float>(x.begin() + (b * T + T - K + 1) * C, x.begin() + (b + 1) * T * C));
        ops::retain_convolution(history[0], previous, ops::slice(input, 0, 0, 1), 2);
        check(history[0], std::vector<float>(x.begin(), x.begin() + 2 * C));
        check(history[1], std::vector<float>(x.begin() + (2 * T - K + 1) * C, x.end()));
    }
}
void depth() {
    constexpr int D = 4;
    std::array<std::vector<float>, 3> values{{{1, 2, 3, 4}, {4, 2, 1, 3}, {-1, 1, 2, -2}}};
    const std::vector<float> q{0.2f, -0.1f, 0.4f, 0.3f};
    std::array<float, 3> scores{};
    for (int i = 0; i < 3; ++i) {
        float ss = 0;
        for (float v : values[i])
            ss += v * v;
        for (float& v : values[i])
            v /= std::sqrt(ss / D + 1e-6f);
        for (int j = 0; j < D; ++j)
            scores[i] += values[i][j] * q[j] / std::sqrt(float(D));
    }
    float z = 0;
    for (float& x : scores) {
        x = std::exp(x);
        z += x;
    }
    std::vector<float> expected(D);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < D; ++j)
            expected[j] += scores[i] / z * values[i][j];
    std::array<tyloi::tensor::Tensor, 2> history{tensor({1, 2, 3, 4}, {1, 1, D}), tensor({4, 2, 1, 3}, {1, 1, D})};
    check(ops::depth_mix(history, tensor({-1, 1, 2, -2}, {1, 1, D}), tensor(q, {1, D}), 1e-6), expected);
}
void two_stream() {
    constexpr int D = 512;
    for (int rows : {1, 2, 4, 8})
        for (bool identity : {false, true}) {
            const int outputs = identity ? 4 : 8;
            std::vector<float> x(rows * 2 * D), w(outputs * 2 * D), b(outputs);
            for (std::size_t i = 0; i < x.size(); ++i)
                x[i] = float(int(i % 19) - 9) * 0.07f;
            for (std::size_t i = 0; i < w.size(); ++i)
                w[i] = float(int(i % 11) - 5) * 0.002f;
            for (int i = 0; i < outputs; ++i)
                b[i] = float(i - 3) * 0.08f;
            auto streams = ops::cast(tensor(x, {rows, 1, 2, D}), tyloi::tensor::kFloat16);
            auto matrix = tensor(w, {outputs, 2 * D}), bias = tensor(b, {outputs});
            const auto mix = ops::mix_two_streams(streams, matrix, bias, 0.75f, 4, identity);
            const auto& residual = metal::as_array(streams);
            auto flat = mx::reshape(mx::astype(residual, mx::float32), {rows, 1, 2 * D});
            auto projected =
                mx::matmul(mx::fast::rms_norm(flat, std::nullopt, 1e-6f), mx::transpose(metal::as_array(matrix))) +
                metal::as_array(bias);
            auto pre = mx::sigmoid(mx::slice(projected, {0, 0, 0}, {rows, 1, 2}));
            auto post = mx::sigmoid(mx::slice(projected, {0, 0, 2}, {rows, 1, 4})) * mx::array(2.f);
            auto branch = mx::squeeze(mx::matmul(mx::expand_dims(mx::astype(pre, mx::float16), -2), residual), -2) *
                          mx::array(0.75f, mx::float16);
            auto expected = mx::contiguous(mx::astype(branch, mx::float32));
            expected.eval();
            check(mix.branch, std::vector<float>(expected.data<float>(), expected.data<float>() + expected.size()),
                  0.003f);
            std::optional<mx::array> coefficients;
            if (!identity) {
                auto logmix = mx::reshape(mx::slice(projected, {0, 0, 4}, {rows, 1, 8}), {rows, 1, 2, 2});
                for (int i = 0; i < 4; ++i) {
                    logmix = logmix - mx::logsumexp(logmix, -1, true);
                    logmix = logmix - mx::logsumexp(logmix, -2, true);
                }
                coefficients = mx::exp(logmix);
            }
            auto mixed = coefficients ? mx::matmul(mx::astype(*coefficients, mx::float16), residual) : residual;
            auto result = mixed + mx::expand_dims(mx::astype(post, mx::float16), -1) * mx::expand_dims(branch, -2);
            expected = mx::contiguous(mx::astype(result, mx::float32));
            expected.eval();
            check(ops::merge_two_streams(streams, metal::tensor(branch), mix),
                  std::vector<float>(expected.data<float>(), expected.data<float>() + expected.size()), 0.004f);
        }
}
void relative() {
    constexpr int B = 2, T = 2, H = 2, D = 16, capacity = 5, window = 3;
    const std::array<std::int64_t, B> cursors{3, 9};
    std::vector<ops::RelativeCache> caches;
    for (int b = 0; b < B; ++b) {
        std::vector<float> old(capacity * D);
        for (int t = std::max(0, int(cursors[b]) - capacity); t < cursors[b]; ++t)
            for (int d = 0; d < D; ++d)
                old[(t % capacity) * D + d] = float(t + b * 10);
        caches.push_back(
            {ops::cast(tensor(std::vector<float>(capacity * D), {1, 1, capacity, D}), tyloi::tensor::kFloat16),
             ops::cast(tensor(old, {1, 1, capacity, D}), tyloi::tensor::kFloat16), window});
    }
    auto q = ops::cast(tensor(std::vector<float>(B * H * T * D), {B, H, T, D}), tyloi::tensor::kFloat16);
    auto k = ops::cast(tensor(std::vector<float>(B * T * D), {B, 1, T, D}), tyloi::tensor::kFloat16);
    std::vector<float> next(B * T * D), expected(B * H * T * D);
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t) {
            const int end = cursors[b] + t;
            const float mean = (float(end - 2 + b * 10) + float(end - 1 + b * 10) + float(end + b * 10)) / 4;
            for (int d = 0; d < D; ++d)
                next[(b * T + t) * D + d] = end + b * 10;
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < D; ++d)
                    expected[((b * H + h) * T + t) * D + d] = mean;
        }
    auto v = ops::cast(tensor(next, {B, 1, T, D}), tyloi::tensor::kFloat16);
    auto lengths =
        ops::tensor(std::array<std::int64_t, B>{5, 11}, tyloi::tensor::Device{tyloi::tensor::DeviceType::metal});
    auto bias = tensor(std::vector<float>(B * H * T * 4), {B, H, T, 4}),
         sinks = tensor(std::vector<float>(B * H * T), {B, H, T});
    check(ops::relative_attention(q, k, v, lengths, bias, sinks, caches, {}, cursors, {}), expected, 0.01f);
}
} // namespace
int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        auto stream = std::make_shared<tyloi::metal::Stream>(mx::default_stream(mx::Device::gpu));
        tyloi::metal::Executor executor(stream);
        auto scope = executor.enter();
        convolution();
        depth();
        relative();
        two_stream();
        executor.drain();
        std::cout << "Metal loop convolution, independent rollback, depth mix and ring relative attention PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
