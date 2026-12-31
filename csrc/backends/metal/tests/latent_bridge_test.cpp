#include "engine/ops/latent.h"
#include "engine/ops/ffn.h"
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
const tyloi::tensor::Device device{tyloi::tensor::DeviceType::metal};
tyloi::tensor::Tensor wrap(mx::array value) { return metal::tensor(std::move(value)); }
void close(const tyloi::tensor::Tensor& actual, const tyloi::tensor::Tensor& expected, float tolerance = 1e-4f) {
    const auto a = ops::read_floats(actual), b = ops::read_floats(expected);
    if (a.size() != b.size())
        throw std::runtime_error("latent result shape mismatch");
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!std::isfinite(a[i]) || std::abs(a[i] - b[i]) > tolerance)
            throw std::runtime_error("latent numerical mismatch at " + std::to_string(i));
}
void pooling() {
    const auto x = wrap(mx::reshape(mx::arange(1, 25, mx::float32), {1, 6, 4}));
    const auto g = wrap(mx::zeros({1, 6, 4})), bias = wrap(mx::zeros({2, 4})), norm = wrap(mx::ones({4}));
    auto table = ops::rope_table(32, 2, 10000, device);
    auto pending = wrap(mx::zeros({1, 2, 4})), gates = pending;
    const auto full = ops::pool_append(x, g, ops::arange(0, 6, device), pending, gates, bias, norm, table, 8, 1e-6, 0);
    auto expected = mx::mean(mx::reshape(metal::as_array(x), {1, 3, 2, 4}), 2);
    expected = mx::fast::rms_norm(expected, mx::ones({4}), 1e-6);
    const auto rotated =
        ops::pool_rotary(ops::unsqueeze(wrap(expected), 1), ops::slice(ops::arange(0, 6, device), 0, 0, 6, 2), table);
    close(full.keys, ops::select(rotated, 1, 0));
    if (ops::read_integers(full.positions) != std::vector<std::int64_t>{0, 1, 2})
        throw std::runtime_error("pool record positions");
    pending = wrap(mx::zeros({1, 2, 4}));
    gates = wrap(mx::zeros({1, 2, 4}));
    const auto first = ops::pool_append(ops::slice(x, 1, 0, 1), ops::slice(g, 1, 0, 1), ops::arange(0, 1, device),
                                        pending, gates, bias, norm, table, 8, 1e-6, 0);
    if (first.keys.size(1))
        throw std::runtime_error("partial group emitted");
    const auto saved = pending, saved_gates = gates;
    const auto rest = ops::pool_append(ops::slice(x, 1, 1, 6), ops::slice(g, 1, 1, 6), ops::arange(1, 6, device),
                                       pending, gates, bias, norm, table, 8, 1e-6, 1);
    close(rest.keys, full.keys);
    pending = saved;
    gates = saved_gates;
    const auto retained = ops::pool_append(ops::slice(x, 1, 1, 3), ops::slice(g, 1, 1, 3), ops::arange(1, 3, device),
                                           pending, gates, bias, norm, table, 8, 1e-6, 1);
    close(retained.keys, ops::slice(full.keys, 1, 0, 1));
    close(ops::slice(pending, 1, 0, 1), ops::slice(x, 1, 2, 3));
    auto records = wrap(mx::zeros({1, 8, 4}, mx::float16));
    ops::pool_pack(records, full);
    close(ops::slice(records, 1, 0, 3), ops::cast(full.keys, tyloi::tensor::kFloat16));
}
void attention() {
    constexpr int W = 576, V = 512, H = 2, T = 2;
    std::vector<float> data(6 * W);
    for (int t = 0; t < 6; ++t)
        for (int d = 0; d < W; ++d)
            data[t * W + d] = t + 1;
    auto cache = ops::cast(wrap(mx::array(data.begin(), {1, 6, W})), tyloi::tensor::kFloat16);
    auto q = wrap(mx::zeros({1, H, T, W}, mx::float16)), sinks = wrap(mx::zeros({H}));
    auto positions = ops::arange(4, 6, device);
    tyloi::tensor::Tensor selected;
    const auto dense = ops::latent_attention(q, cache, {}, positions, sinks, 2, 6, false, true, V, 1.0, &selected);
    std::vector<float> expected(T * H * V);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < V; ++d)
                expected[(t * H + h) * V + d] = t ? 3.0f : 2.5f;
    close(dense, wrap(mx::array(expected.begin(), {1, T, H, V})), 0.01f);
    close(ops::selected_latent_attention(q, cache, selected, sinks, V, 1.0), dense, 0.01f);
    auto ring = ops::index_select(cache, 1, ops::tensor(std::array<std::int64_t, 4>{4, 5, 2, 3}, device));
    const auto windowed = ops::latent_attention(q, ring, {}, positions, sinks, 2, 3, true, true, V, 1.0);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < V; ++d)
                expected[(t * H + h) * V + d] = t ? 3.75f : 3.0f;
    close(windowed, wrap(mx::array(expected.begin(), {1, T, H, V})), 0.01f);
    auto indices = ops::tensor(std::array<std::int32_t, 3>{0, 2, -1}, device);
    auto history = ops::latent_history(cache, ops::reshape(indices, {1, 1, 3}), 6, 2);
    if (ops::read_integers(history.second) != std::vector<std::int64_t>{0, 1, -1, 3, 4})
        throw std::runtime_error("history index mask");
    auto draft = ops::draft_latent_selection(history.second, 3, 5);
    if (draft.size(1) != 3 || draft.size(2) != 8)
        throw std::runtime_error("draft causal selection shape");
    auto other = ops::reshape(ops::tensor(std::array<std::int32_t, 5>{1, -1, 2, 3, -1}, device), {1, 5});
    const auto paired = ops::draft_latent_selection(ops::cat(std::array{history.second, other}, 0), 3, 5);
    close(ops::slice(paired, 0, 0, 1), draft);
    close(ops::slice(paired, 0, 1, 2), ops::draft_latent_selection(other, 3, 5));
    auto keys = ops::cast(wrap(mx::reshape(mx::sin(mx::arange(2 * 8 * W, mx::float32) * .013f), {2, 8, W})),
                          tyloi::tensor::kFloat16);
    auto queries = ops::cast(wrap(mx::reshape(mx::cos(mx::arange(2 * H * 3 * W, mx::float32) * .017f), {2, H, 3, W})),
                             tyloi::tensor::kFloat16);
    const auto combined = ops::selected_latent_attention(queries, keys, paired, sinks, V, .04);
    for (int lane = 0; lane < 2; ++lane)
        close(ops::slice(combined, 0, lane, lane + 1),
              ops::selected_latent_attention(ops::slice(queries, 0, lane, lane + 1),
                                             ops::slice(keys, 0, lane, lane + 1), ops::slice(paired, 0, lane, lane + 1),
                                             sinks, V, .04),
              .01f);
}
void batch_attention() {
    constexpr int W = 576, V = 512, H = 2, T = 2;
    auto cache = ops::cast(wrap(mx::reshape(mx::sin(mx::arange(2 * 8 * W, mx::float32) * .013f), {2, 8, W})),
                           tyloi::tensor::kFloat16);
    auto q = ops::cast(wrap(mx::reshape(mx::cos(mx::arange(2 * H * T * W, mx::float32) * .017f), {2, H, T, W})),
                       tyloi::tensor::kFloat16);
    auto sinks = wrap(mx::zeros({H}));
    for (bool sparse : {false, true})
        for (bool ring : {false, true}) {
            std::vector<ops::LatentAttentionRow> rows;
            std::vector<tyloi::tensor::Tensor> expected;
            std::array<tyloi::tensor::Tensor, 2> selections;
            for (int lane = 0; lane < 2; ++lane) {
                const int start = lane ? (sparse && !ring ? 6 : 9) : 4;
                auto positions = ops::arange(start, start + 2, device);
                auto groups = sparse ? ops::reshape(ops::tensor(std::array<std::int32_t, 2>{0, -1}, device), {1, 2, 1})
                                     : tyloi::tensor::Tensor{};
                auto kv = ops::slice(cache, 0, lane, lane + 1);
                if (!ring && lane == 0)
                    kv = ops::slice(kv, 1, 0, 6);
                auto query = ops::slice(q, 0, lane, lane + 1);
                rows.push_back({query, kv, groups, positions, ring ? 5 : 8, &selections[lane]});
                expected.push_back(
                    ops::latent_attention(query, kv, groups, positions, sinks, 2, ring ? 5 : 8, ring, true, V, .04));
            }
            // Sparse rows must refer to existing cache rows.
            if (sparse && !ring)
                rows[1].positions = ops::arange(6, 8, device);
            if (sparse && !ring)
                expected[1] = ops::latent_attention(rows[1].query, rows[1].cache, rows[1].groups, rows[1].positions,
                                                    sinks, 2, 8, false, true, V, .04);
            auto output = ops::latent_attention_batch(rows, sinks, 2, ring, true, V, .04);
            close(output, ops::cat(expected, 0), .01f);
            for (const auto& selection : selections)
                if (!selection)
                    throw std::runtime_error("missing per-lane selection");
        }
}
void packed_projections() {
    constexpr int H = 32, D = 256, R = 512, P = 192;
    auto key = ops::cast(wrap(mx::reshape(mx::sin(mx::arange(H * R * P, mx::float32) * .013f) * .01f, {H, R, P})),
                         tyloi::tensor::kFloat16);
    auto value = ops::cast(wrap(mx::reshape(mx::cos(mx::arange(H * D * R, mx::float32) * .017f) * .01f, {H, D, R})),
                           tyloi::tensor::kFloat16);
    const auto prepared = ops::prepare_latent_weights(key, value);
    close(prepared.first, key);
    close(prepared.second, value);
    auto rope = ops::rope_table(32, 64, 10000, device);
    for (int batch : {1, 2, 3, 4}) {
        constexpr int T = 2;
        auto q = ops::cast(wrap(mx::reshape(mx::sin(mx::arange(batch * T * H * D, mx::float32)), {batch, T, H, D})),
                           tyloi::tensor::kBFloat16);
        auto positions = ops::reshape(ops::arange(3, 3 + batch * T, device), {batch, T});
        auto output = ops::latent_query_projection(q, prepared.first, positions, rope);
        auto plain =
            ops::cast(ops::matmul(ops::cast(ops::transpose(ops::slice(q, 3, 0, P), 1, 2), tyloi::tensor::kFloat16),
                                  ops::transpose(key, 1, 2)),
                      tyloi::tensor::kFloat32);
        auto rotated = ops::cast(ops::pool_rotary(ops::transpose(ops::slice(q, 3, P, D), 1, 2), positions, rope),
                                 tyloi::tensor::kFloat32);
        close(output, ops::cat(std::array{plain, rotated}, -1), .02f);
        auto input = wrap(mx::reshape(mx::sin(mx::arange(batch * T * H * R, mx::float32)), {batch, T, H, R}));
        auto gate = wrap(mx::reshape(mx::cos(mx::arange(batch * T * H * D, mx::float32)), {batch, T, H * D}));
        auto projected =
            ops::matmul(ops::cast(ops::transpose(input, 1, 2), tyloi::tensor::kFloat16), ops::transpose(value, 1, 2));
        auto reference = ops::cast(
            ops::multiply(ops::reshape(ops::transpose(projected, 1, 2), {batch, T, H * D}), ops::latent_sigmoid(gate)),
            tyloi::tensor::kBFloat16);
        close(ops::latent_value_projection(input, prepared.second, gate, tyloi::tensor::kBFloat16), reference, .02f);
        auto low = ops::cast(wrap(mx::reshape(mx::sin(mx::arange(batch * T * 1024, mx::float32)), {batch, T, 1024})),
                             tyloi::tensor::kBFloat16);
        auto kv = ops::cast(wrap(mx::reshape(mx::cos(mx::arange(batch * T * 576, mx::float32)), {batch, T, 576})),
                            tyloi::tensor::kBFloat16);
        auto qnorm = wrap(mx::ones({1024})), knorm = wrap(mx::ones({512}));
        auto normalized = ops::normalize_latent_projection(low, kv, qnorm, knorm, positions, rope, R, 1e-6);
        if (!normalized)
            throw std::runtime_error("batched MLA normalization declined");
        close(normalized->first, ops::rms_norm(low, qnorm, 1e-6, 0, tyloi::tensor::kBFloat16), .01f);
        auto tail = ops::select(ops::pool_rotary(ops::unsqueeze(ops::slice(kv, -1, R, 576), 1), positions, rope), 1, 0);
        close(normalized->second,
              ops::cast(
                  ops::cat(std::array{ops::rms_norm(ops::slice(kv, -1, 0, R), knorm, 1e-6, 0, tyloi::tensor::kBFloat16),
                                      tail},
                           -1),
                  tyloi::tensor::kFloat16),
              .01f);
    }
}
void router() {
    auto weight =
        ops::cast(ops::cast(wrap(mx::reshape(mx::sin(mx::arange(512 * 3072, mx::float32) * .013f) * .01f, {512, 3072})),
                            tyloi::tensor::kBFloat16),
                  tyloi::tensor::kFloat32);
    auto compact = ops::Ffn::prepare_router(weight);
    if (compact.scalar_type() != tyloi::tensor::kBFloat16)
        throw std::runtime_error("exact compact router declined");
    for (int rows : {1, 2, 3, 4, 8, 16, 32, 33}) {
        auto input = ops::cast(wrap(mx::reshape(mx::cos(mx::arange(rows * 3072, mx::float32) * .017f), {rows, 3072})),
                               tyloi::tensor::kBFloat16);
        auto expected = ops::matmul(ops::cast(input, tyloi::tensor::kFloat32), ops::transpose(weight, 0, 1));
        close(ops::Ffn::router(input, compact), expected, 1e-4f);
    }
    auto original = wrap(metal::as_array(weight) + mx::array(1e-7f));
    if (ops::Ffn::prepare_router(original).scalar_type() != tyloi::tensor::kFloat32)
        throw std::runtime_error("router lost nonrepresentable weight precision");
}
void lookup() {
    auto x = mx::reshape(mx::arange(1, 25, mx::float32), {1, 2, 3, 4});
    auto weight = mx::reshape(mx::arange(1, 13, mx::float32), {3, 4});
    auto expected = x * mx::rsqrt(mx::mean(x * x, -1, true) + mx::array(1e-6f)) * weight;
    close(ops::engram_lookup(wrap(x), wrap(weight)), wrap(expected));
}
void normalized_projection() {
    auto query = wrap(mx::astype(mx::reshape(mx::sin(mx::arange(1024, mx::float32)), {1, 1, 1024}), mx::bfloat16));
    auto kv = wrap(mx::astype(mx::reshape(mx::cos(mx::arange(576, mx::float32)), {1, 1, 576}), mx::bfloat16));
    auto qnorm = wrap(mx::ones({1024})), knorm = wrap(mx::ones({512}));
    auto rope = ops::rope_table(32, 64, 10000, device);
    auto at = ops::arange(7, 8, device);
    auto fused = ops::normalize_latent_projection(query, kv, qnorm, knorm, at, rope, 512, 1e-6);
    if (!fused)
        throw std::runtime_error("native MLA normalization declined");
    close(fused->first, ops::rms_norm(query, qnorm, 1e-6, 0, tyloi::tensor::kBFloat16), 0.01f);
    auto latent = ops::rms_norm(ops::slice(kv, -1, 0, 512), knorm, 1e-6, 0, tyloi::tensor::kBFloat16);
    auto tail = ops::select(ops::pool_rotary(ops::unsqueeze(ops::slice(kv, -1, 512, 576), 1), at, rope), 1, 0);
    close(fused->second, ops::cast(ops::cat(std::array{latent, tail}, -1), tyloi::tensor::kFloat16), 0.01f);
}
void independent() {
    constexpr int C = 4, D = 3072;
    auto x =
        mx::astype(mx::reshape(mx::sin(mx::arange(C * D, mx::float32) * mx::array(.03f)), {1, 1, C, D}), mx::bfloat16);
    auto f = mx::reshape(mx::sin(mx::arange(2 * C * C * D, mx::float32) * mx::array(.013f)) * mx::array(.001f),
                         {2 * C, C * D});
    auto scale = mx::array({.8f, 1.2f}), bias = mx::arange(2 * C, mx::float32) * mx::array(.05f), norm = mx::ones({D});
    ops::IndependentHc op(wrap(f), wrap(scale), wrap(bias), {C, 1e-6, 1e-6, 2});
    auto actual = op.pre(wrap(x), wrap(norm));
    auto flat = mx::reshape(mx::astype(x, mx::float32), {1, 1, C * D});
    auto logits = mx::matmul(mx::fast::rms_norm(flat, std::nullopt, 1e-6), mx::transpose(f));
    auto factor = mx::reshape(mx::broadcast_to(mx::reshape(scale, {2, 1}), {2, C}), {2 * C});
    auto gates = mx::sigmoid(logits * factor + bias);
    auto pre = mx::slice(gates, {0, 0, 0}, {1, 1, C}) + mx::array(1e-6f);
    auto post = mx::slice(gates, {0, 0, C}, {1, 1, 2 * C}) * mx::array(2.f);
    auto branch = mx::sum(mx::astype(x, mx::float32) * mx::expand_dims(pre, -1), 2);
    auto expected = mx::astype(mx::fast::rms_norm(branch, norm, 1e-6), mx::bfloat16);
    close(actual.branch, wrap(expected), 0.02f);
    close(actual.post, wrap(post), 0.001f);
    auto merged = ops::IndependentHc::post(wrap(x), actual.branch, actual);
    auto fused = op.pre_after(wrap(x), actual.branch, actual, wrap(norm));
    close(fused.first, merged, 0.02f);
    close(fused.second.branch, op.pre(merged, wrap(norm)).branch, 0.02f);
    for (int rows : {1, 2, 3, 4, 6, 8, 16}) {
        auto residual = wrap(mx::astype(
            mx::reshape(mx::sin(mx::arange(rows * C * D, mx::float32) * .019f), {rows, 1, C, D}), mx::bfloat16));
        auto update = wrap(
            mx::astype(mx::reshape(mx::cos(mx::arange(rows * D, mx::float32) * .011f), {rows, 1, D}), mx::bfloat16));
        auto mixed = op.pre(residual, wrap(norm));
        std::vector<tyloi::tensor::Tensor> separate;
        for (int row = 0; row < rows; ++row)
            separate.push_back(op.pre(ops::slice(residual, 0, row, row + 1), wrap(norm)).branch);
        close(mixed.branch, ops::cat(separate, 0), .02f);
        auto normalized = ops::rms_norm(update, wrap(norm), 1e-6, 0, tyloi::tensor::kBFloat16);
        auto reference = ops::IndependentHc::post(residual, normalized, mixed);
        auto next = op.pre_after(residual, update, mixed, wrap(norm), wrap(norm));
        close(next.first, reference, .02f);
        close(next.second.branch, op.pre(reference, wrap(norm)).branch, .03f);
    }
}
} // namespace
int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        auto stream = std::make_shared<tyloi::metal::Stream>(mx::default_stream(mx::Device::gpu));
        tyloi::metal::Executor executor(stream);
        auto scope = executor.enter();
        pooling();
        attention();
        independent();
        normalized_projection();
        lookup();
        batch_attention();
        packed_projections();
        router();
        executor.drain();
        std::cout << "Metal pooled index, partial replay, latent attention, draft history and independent HC PASS\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
