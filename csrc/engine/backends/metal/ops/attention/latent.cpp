#include "engine/ops/latent.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/backends/metal/ops/common/mlx_sparse_attention.h"
#include <mlx/mlx.h>
#include "engine/backends/metal/native/device.h"
#include "engine/backends/metal/native/kernel_prepare.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace tyloi::ops {
namespace mx = mlx::core;
using metal::as_array;
using metal::tensor;
namespace {
mx::array cut(const mx::array& x, int axis, int first, int last) {
    if (axis < 0)
        axis += x.ndim();
    auto begin = mx::Shape(x.ndim(), 0), end = x.shape();
    begin[axis] = first;
    end[axis] = last;
    return mx::slice(x, begin, end);
}
using namespace mx;
using metal::mlx_apple_chip_starts_with;
std::optional<array> absorb_mla_decode_query(const array& query, const array& weights, const array& cosine,
                                             const array& sine) {
    const int heads = query.shape(2);
    if (query.shape() != Shape{1, 1, heads, 256} || query.dtype() != bfloat16 ||
        weights.shape() != Shape{heads, 192, 512} || weights.dtype() != float16 || cosine.size() != 32 ||
        sine.shape() != cosine.shape() || default_device() != mx::Device::gpu)
        return std::nullopt;
    static const auto kernel = [] {
        CompileOptions options;
        options.math_mode = MathMode::Fast;
        return fast::metal_kernel("hy4_decode_absorb_rope", {"q", "w", "cs", "sn"}, {"output"}, R"METAL(
            const uint head = threadgroup_position_in_grid.y;
            const uint stripe = threadgroup_position_in_grid.x;
            const uint lane = thread_index_in_simdgroup;
            const uint subgroup = simdgroup_index_in_threadgroup;
            const auto query = q + head * 256u;
            auto out = output + head * 576u;
            if (stripe == 16u) {
                const uint at = thread_index_in_threadgroup;
                const uint pair = at / 2u;
                const float first = float(query[192u + 2u * pair]);
                const float second = float(query[193u + 2u * pair]);
                const float value = (at & 1u) ? first * sn[pair] + second * cs[pair]
                    : first * cs[pair] - second * sn[pair];
                out[512u + at] = float(bfloat(value));
                return;
            }
            {
            #pragma clang fp reassociate(off)
                const uint column = stripe * 32u + subgroup * 16u + (lane & 3u) * 4u;
                const uint part = lane / 4u;
                const auto weights = w + head * 192u * 512u + column;
                float4 acc(0.0f);
                for (uint k = part * 4u; k < 192u; k += 32u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        const float activation = float(half(float(query[k + i])));
                        const auto values = float4(*reinterpret_cast<device const half4*>(weights + (k + i) * 512u));
                        acc = fma(values, float4(activation), acc);
                    }
                }
                for (ushort offset = 16u; offset >= 4u; offset /= 2u)
                    acc += simd_shuffle_down(acc, offset);
                if (part == 0u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) out[column + i] = float(half(acc[i]));
                }
            }
            )METAL",
                                  "", true, false, options);
    }();
    return kernel({query, weights, cosine, sine}, {{1, heads, 1, 576}}, {float32}, {17 * 64, heads, 1}, {64, 1, 1}, {},
                  std::nullopt, false, {})
        .front();
}

bool short_mla_nax_available() {
    if (default_device() != mx::Device::gpu)
        return false;
    if (!__builtin_available(macOS 26.2, iOS 26.2, tvOS 26.2, visionOS 26.2, *))
        return false;
    return mlx_apple_chip_starts_with("Apple M5");
}

array packed_mla_query_absorb_rope(const array& q, const array& w, const array& cosine, const array& sine) {
    static const auto kernel = [] {
        CompileOptions options;
        options.math_mode = MathMode::Safe;
        return fast::metal_kernel("hy4_packed_mla_query_absorb_rope", {"q", "w", "cosine", "sine"}, {"out"}, R"METAL(
        constexpr ushort M = 8, N = TILE, K = 32, D = 192, W = 512, OUT = 576;
        const uint head = threadgroup_position_in_grid.y;
        const uint column = threadgroup_position_in_grid.x * N;
        const uint lane = thread_index_in_simdgroup;
        if (column == W) {
            for (uint element = lane; element < ROWS * 64u; element += 32u) {
                const uint row = element / 64u, channel = element % 64u, pair = channel / 2u;
                const auto input = q + (ulong(row) * HEADS + head) * 256u + 192u + 2u * pair;
                const float c = cosine[row * 32u + pair], s = sine[row * 32u + pair];
                const float even = float(input[0]), odd = float(input[1]);
                const float value = (channel & 1u) ? even * s + odd * c : even * c - odd * s;
                out[(ulong(head) * ROWS + row) * OUT + W + channel] = float(bfloat(value));
            }
            return;
        }
        threadgroup half a_values[M * K];
        tensor<threadgroup half, dextents<int, 2>, tensor_inline> a(a_values, dextents<int, 2>(K, M));
        tensor<device half, dextents<int, 2>, tensor_inline> b(const_cast<device half*>(w + ulong(head) * D * W),
            dextents<int, 2>(W, D));
        constexpr auto desc = matmul2d_descriptor(M, N, K, false, false, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto left = a.template slice<K, M>(0, 0);
        auto right = b.template slice<N, K>(column, 0);
        auto sums = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
        for (ushort i = 0; i < sums.get_capacity(); ++i) sums[i] = 0.f;
        for (uint offset = 0; offset < D; offset += K) {
            #pragma clang loop unroll(full)
            for (uint row = 0; row < M; ++row)
                a_values[row * K + lane] = row < uint(ROWS)
                    ? half(float(q[(ulong(row) * HEADS + head) * 256u + offset + lane])) : half(0);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            right = b.template slice<N, K>(column, offset);
            op.run(left, right, sums);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (ushort i = 0; i < sums.get_capacity(); ++i) if (sums.is_valid_element(i)) {
            const auto at = sums.get_multidimensional_index(i);
            if (at[1] < ROWS) out[(ulong(head) * ROWS + at[1]) * OUT + column + at[0]] = float(half(sums[i]));
        }
        )METAL",
                                  R"METAL(
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace mpp::tensor_ops;
        )METAL",
                                  true, false, options);
    }();
    const int rows = q.shape(1), heads = q.shape(2);
    const int tile = heads == 32 && rows == 8 ? 64 : 32;
    return kernel({q, w, cosine, sine}, {{1, heads, rows, 576}}, {float32}, {(512 / tile + 1) * 32, heads, 1},
                  {32, 1, 1}, {{"ROWS", rows}, {"HEADS", heads}, {"TILE", tile}}, std::nullopt, false, {})
        .front();
}

array absorb_mla_query(const array& query, const array& weights) {
    const auto source = contiguous(astype(query, weights.dtype()));
    const int heads = source.shape(1);
    if (source.shape(2) != 2 || source.shape(3) != 192 || weights.shape() != Shape{heads, 192, 512} ||
        weights.dtype() != float16 || default_device() != mx::Device::gpu)
        return matmul(source, weights);
    static const auto kernel = fast::metal_kernel("hy4_decode_absorb_query_pair", {"x", "w"}, {"out"}, R"METAL(
        constexpr uint DIM = 192, WIDTH = 512;
        const uint head = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup, subgroup = simdgroup_index_in_threadgroup;
        const uint column = (threadgroup_position_in_grid.x * 32u + lane) * 4u;
        const auto first = x + head * 2u * DIM;
        const auto second = first + DIM;
        const auto weight = w + head * DIM * WIDTH + column;
        float4 first_sum(0.f), second_sum(0.f);
        // Reuse each weight vector for both queries of this head.
        for (uint k = subgroup; k < DIM; k += 4u) {
            const auto v = float4(*reinterpret_cast<device const half4*>(weight + k * WIDTH));
            first_sum = fma(v, float4(first[k]), first_sum);
            second_sum = fma(v, float4(second[k]), second_sum);
        }
        threadgroup float4 partial[4][2][32];
        partial[subgroup][0][lane] = first_sum;
        partial[subgroup][1][lane] = second_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (subgroup == 0u) {
            first_sum = (first_sum + partial[1][0][lane]) + (partial[2][0][lane] + partial[3][0][lane]);
            second_sum = (second_sum + partial[1][1][lane]) + (partial[2][1][lane] + partial[3][1][lane]);
            auto dest = out + head * 2u * WIDTH + column;
            *reinterpret_cast<device half4*>(dest) = half4(first_sum);
            *reinterpret_cast<device half4*>(dest + WIDTH) = half4(second_sum);
        }
        )METAL");
    return kernel({source, weights}, {{1, heads, 2, 512}}, {float16}, {512, heads, 1}, {128, 1, 1}, {}, std::nullopt,
                  false, {})
        .front();
}

array expand_and_gate_mla_values(const array& input, const array& values, const array& gate) {
    static const auto kernel = [] {
        CompileOptions options;
        options.math_mode = MathMode::Safe;
        return fast::metal_kernel("hy4_short_mla_value_projection", {"x", "w", "g"}, {"y"}, R"METAL(
        constexpr ushort M = 8, N = COLUMN_TILE, K = 32, D = 512;
        const uint head = threadgroup_position_in_grid.y;
        const uint column = threadgroup_position_in_grid.x * N;
        const uint lane = thread_index_in_simdgroup;
        threadgroup half activations[M * K];
        const auto weights = w + ulong(head) * D * WIDTH;
        tensor<threadgroup half, dextents<int, 2>, tensor_inline> a(activations, dextents<int, 2>(K, M));
        tensor<device half, dextents<int, 2>, tensor_inline> b(const_cast<device half*>(weights),
            dextents<int, 2>(WIDTH, D));
        constexpr auto descriptor = matmul2d_descriptor(M, N, K, false, false, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<descriptor, execution_simdgroup> op;
        auto left = a.template slice<K, M>(0, 0);
        auto right = b.template slice<N, K>(column, 0);
        auto output = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
        for (ushort i = 0; i < output.get_capacity(); ++i) output[i] = 0.f;
        for (uint offset = 0; offset < D; offset += K) {
            #pragma clang loop unroll(full)
            for (uint row = 0; row < M; ++row)
                activations[row * K + lane] = row < uint(ROWS)
                    ? x[(ulong(row) * HEADS + head) * D + offset + lane] : half(0);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            right = b.template slice<N, K>(column, offset);
            op.run(left, right, output);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (ushort i = 0; i < output.get_capacity(); ++i) if (output.is_valid_element(i)) {
            const auto at = output.get_multidimensional_index(i);
            if (at[1] >= ROWS) continue;
            const auto out = (ulong(at[1]) * HEADS + head) * WIDTH + column + at[0];
            const half expanded = half(output[i]);
            y[out] = bfloat(float(expanded) / (1.f + metal::exp(-float(g[out]))));
        }
        )METAL",
                                  R"METAL(
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace mpp::tensor_ops;
        )METAL",
                                  true, false, options);
    }();
    const int rows = input.shape(1), heads = input.shape(2), width = values.shape(2);
    const int columns = heads == 64 ? 64 : 32;
    return kernel({contiguous(astype(input, float16)), values, gate}, {{1, rows, heads * width}}, {bfloat16},
                  {width / columns * 32, heads, 1}, {32, 1, 1},
                  {{"HEADS", heads}, {"WIDTH", width}, {"ROWS", rows}, {"COLUMN_TILE", columns}}, std::nullopt, false,
                  {})
        .front();
}

} // namespace
tensor::Tensor pool_rotary(const tensor::Tensor& input, const tensor::Tensor& positions, const RopeTable& rope) {
    const auto& x = as_array(input);
    const int width = x.shape(-1), rotary = rope.rotary_dim;
    auto ids = mx::astype(as_array(positions), mx::int32);
    auto shape = mx::Shape{x.shape(0), 1, x.shape(2), rotary / 2};
    if (ids.ndim() == 1)
        shape[0] = 1;
    auto cosine = mx::reshape(mx::take(as_array(rope.cos), ids, 0), shape);
    auto sine = mx::reshape(mx::take(as_array(rope.sin), ids, 0), shape);
    auto tail = mx::reshape(cut(x, -1, width - rotary, width), {x.shape(0), x.shape(1), x.shape(2), rotary / 2, 2});
    auto even = mx::take(tail, mx::array(0, mx::int32), -1), odd = mx::take(tail, mx::array(1, mx::int32), -1);
    auto rotated = mx::reshape(mx::stack({even * cosine - odd * sine, even * sine + odd * cosine}, -1),
                               {x.shape(0), x.shape(1), x.shape(2), rotary});
    return tensor(mx::astype(mx::concatenate({cut(x, -1, 0, width - rotary), rotated}, -1), x.dtype()));
}
tensor::Tensor latent_sigmoid(const tensor::Tensor& input) { return tensor(mx::sigmoid(as_array(input))); }
tensor::Tensor latent_history_indices(const tensor::Tensor& selection, std::int64_t position, std::int64_t recent) {
    auto ids = mx::reshape(as_array(selection), {-1});
    const int first = std::max<std::int64_t>(0, position - recent);
    auto valid = mx::logical_and(ids >= mx::array(0), ids < mx::array(first));
    return tensor(mx::expand_dims(
        mx::concatenate({mx::where(valid, ids, mx::array(-1, mx::int32)), mx::arange(first, int(position), mx::int32)},
                        0),
        0));
}
std::pair<tensor::Tensor, tensor::Tensor> latent_history(const tensor::Tensor& cache, const tensor::Tensor& selection,
                                                         std::int64_t position, std::int64_t recent) {
    auto ids = as_array(latent_history_indices(selection, position, recent));
    auto valid = ids >= mx::array(0);
    auto safe = mx::reshape(mx::where(valid, ids, mx::array(0, mx::int32)), {-1});
    auto values = mx::take(as_array(cache), safe, 1);
    auto compact =
        mx::where(valid, mx::reshape(mx::arange(ids.size(), mx::int32), ids.shape()), mx::array(-1, mx::int32));
    return {tensor(std::move(values)), tensor(std::move(compact))};
}
tensor::Tensor draft_latent_selection(const tensor::Tensor& indices, std::int64_t tokens, std::int64_t history) {
    auto local = mx::arange(int(tokens), mx::int32);
    auto suffix = mx::where(mx::expand_dims(local, 1) >= mx::expand_dims(local, 0), local + mx::array(int(history)),
                            mx::array(-1, mx::int32));
    auto selected = mx::broadcast_to(mx::expand_dims(as_array(indices), 1),
                                     {int(indices.size(0)), int(tokens), int(indices.size(1))});
    return tensor(mx::concatenate(
        {selected, mx::broadcast_to(mx::expand_dims(suffix, 0), {int(indices.size(0)), int(tokens), int(tokens)})}, 2));
}
tensor::Tensor engram_lookup(const tensor::Tensor& values, const tensor::Tensor& weight) {
    return tensor(mx::fast::rms_norm(mx::astype(as_array(values), mx::float32), std::nullopt, 1e-6) * as_array(weight));
}
tensor::Tensor engram_residual(const tensor::Tensor& streams, const tensor::Tensor& projected,
                               const tensor::Tensor& valid, const tensor::Tensor& norm, const tensor::Tensor& gate,
                               const tensor::Tensor& scale, const tensor::Tensor&) {
    const auto& x = as_array(streams);
    const auto& p = as_array(projected);
    const int channels = x.shape(2), width = x.shape(3);
    auto keys = cut(p, 2, 0, channels);
    auto signal = mx::fast::rms_norm(cut(p, 2, channels, channels + 1), std::nullopt, 1e-6) * as_array(norm);
    auto dot = mx::sum(mx::fast::rms_norm(mx::astype(x, mx::float32), std::nullopt, 1e-6) *
                           mx::fast::rms_norm(keys, std::nullopt, 1e-6) * as_array(gate),
                       -1, true) /
               std::sqrt(float(width));
    auto magnitude = mx::sqrt(mx::maximum(mx::abs(dot), mx::array(1e-6f)));
    auto sign = mx::where(dot >= mx::array(0.f), mx::array(1.f), mx::array(-1.f));
    auto factors = mx::sigmoid(magnitude * sign) + as_array(scale);
    return tensor(x + mx::astype(signal * factors * as_array(valid), x.dtype()));
}
std::optional<std::pair<tensor::Tensor, tensor::Tensor>>
normalize_latent_projection(const tensor::Tensor& query, const tensor::Tensor& kv, const tensor::Tensor& query_norm,
                            const tensor::Tensor& kv_norm, const tensor::Tensor& positions, const RopeTable& rope,
                            std::int64_t rank, double epsilon) {
    using namespace mx;
    const auto& q = as_array(query);
    const auto& k = as_array(kv);
    if (rank != 512 || rope.rotary_dim != 64 || q.ndim() != 3 || k.ndim() != 3 || q.shape(0) != k.shape(0) ||
        q.shape(1) != k.shape(1) || q.shape(2) != 1024 || k.shape(2) != 576 || q.shape(0) * q.shape(1) > 64 ||
        q.dtype() != bfloat16 || k.dtype() != bfloat16 || query_norm.size(-1) != 1024 || kv_norm.size(-1) != 512 ||
        positions.numel() != q.shape(0) * q.shape(1))
        return std::nullopt;
    auto ids = astype(as_array(positions), int32);
    auto cosine = take(as_array(rope.cos), ids, 0), sine = take(as_array(rope.sin), ids, 0);
    static const auto kernel = [] {
        CompileOptions options;
        options.math_mode = MathMode::Fast;
        return fast::metal_kernel("hy4_mla_decode_norm_rope", {"qa", "kv", "qw", "kw", "cosines", "sines", "epsilon"},
                                  {"low", "latent"}, R"METAL(
            const uint row = PACKED_ROWS ? threadgroup_position_in_grid.x >> 1u : 0u;
            const bool key = (threadgroup_position_in_grid.x & 1u) != 0u;
            const auto query_input = qa + row * 1024u;
            const auto key_input = kv + row * 576u;
            const auto query_output = low + row * 1024u;
            const auto key_output = latent + row * 576u;
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint simd = simdgroup_index_in_threadgroup;
            if (key && tid >= 128u && tid < 192u) {
                const uint rotary_column = tid - 128u;
                const uint pair = rotary_column >> 1u;
                const uint pair_base = 512u + (pair << 1u);
                const float cosine = cosines[row * 32u + pair];
                const float sine = sines[row * 32u + pair];
                const float first = float(key_input[pair_base]);
                const float second = float(key_input[pair_base + 1u]);
                const float result = (rotary_column & 1u) == 0u
                    ? first * cosine - second * sine
                    : first * sine + second * cosine;
                key_output[512u + rotary_column] = half(float(bfloat(result)));
            }
            {
            #pragma clang fp reassociate(off)
                const uint width = key ? 512u : 1024u;
                const uint column = tid * 4u;
                const auto input = key ? key_input : query_input;
                float values[4] = {};
                float total = 0.0f;
                if (column < width) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4u; ++i) {
                        values[i] = float(input[column + i]);
                        total += values[i] * values[i];
                    }
                }
                total = simd_sum(total);
                threadgroup float groups[8];
                threadgroup float inv_rms;
                if (lane == 0u) groups[simd] = total;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd == 0u) {
                    const float square_sum = simd_sum(lane < 8u ? groups[lane] : 0.0f);
                    if (lane == 0u) inv_rms = precise::rsqrt(square_sum / float(width) + epsilon[key ? 1u : 0u]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (column < width) {
                    const auto weights = key ? kw : qw;
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4u; ++i) {
                        const bfloat result = bfloat((values[i] * inv_rms) * weights[column + i]);
                        if (key) key_output[column + i] = half(float(result));
                        else query_output[column + i] = result;
                    }
                }
            }
            )METAL",
                                  "", true, false, options);
    }();
    const int count = q.shape(0) * q.shape(1);
    auto outputs = kernel({contiguous(q), contiguous(k), as_array(query_norm), as_array(kv_norm), cosine, sine,
                           array({float(epsilon), float(epsilon)}, float32)},
                          {q.shape(), k.shape()}, {bfloat16, float16}, {count * 512, 1, 1}, {256, 1, 1},
                          {{"PACKED_ROWS", count > 1}}, std::nullopt, false, {});
    return std::pair{tensor(std::move(outputs[0])), tensor(std::move(outputs[1]))};
}
std::pair<tensor::Tensor, tensor::Tensor> prepare_latent_weights(const tensor::Tensor& key,
                                                                 const tensor::Tensor& value) {
    const auto prepare = [](const tensor::Tensor& weight) {
        return tensor(mx::transpose(mx::contiguous(mx::transpose(as_array(weight), {0, 2, 1})), {0, 2, 1}));
    };
    return {prepare(key), prepare(value)};
}
tensor::Tensor latent_query_projection(const tensor::Tensor& query, const tensor::Tensor& weights,
                                       const tensor::Tensor& positions, const RopeTable& rope,
                                       std::optional<tensor::ScalarType> dtype) {
    using namespace mx;
    const auto& x = as_array(query);
    const int batch = x.shape(0), tokens = x.shape(1), heads = x.shape(2), dim = x.shape(3);
    const int count = batch * tokens, plain = dim - rope.rotary_dim;
    auto q = contiguous(reshape(x, {1, count, heads, dim}));
    auto w = contiguous(transpose(as_array(weights), {0, 2, 1}));
    auto ids = reshape(astype(as_array(positions), int32), {-1});
    auto cosine = take(as_array(rope.cos), ids, 0), sine = take(as_array(rope.sin), ids, 0);
    std::optional<array> fused;
    if (plain == 192 && rope.rotary_dim == 64) {
        if (count == 1)
            fused = absorb_mla_decode_query(q, w, cosine, sine);
        if (!fused && (count == 6 || count == 8) && (heads == 32 || heads == 64) && q.dtype() == bfloat16 &&
            w.dtype() == float16 && w.shape() == Shape{heads, 192, 512} && short_mla_nax_available())
            fused = packed_mla_query_absorb_rope(q, w, cosine, sine);
    }
    if (!fused) {
        auto absorbed = absorb_mla_query(transpose(cut(q, -1, 0, plain), {0, 2, 1, 3}), w);
        auto rotated =
            as_array(pool_rotary(tensor(transpose(cut(q, -1, plain, dim), {0, 2, 1, 3})), tensor(ids), rope));
        fused = concatenate({astype(absorbed, float32), astype(rotated, float32)}, -1);
    }
    auto result = tensor(transpose(reshape(*fused, {heads, batch, tokens, fused->shape(-1)}), {1, 0, 2, 3}));
    return dtype ? ops::cast(result, *dtype) : result;
}
tensor::Tensor prepare_latent_gate(const tensor::Tensor&) { return {}; }
tensor::Tensor latent_value_projection(const tensor::Tensor& attended, const tensor::Tensor& weights,
                                       const tensor::Tensor& gate, tensor::ScalarType dtype,
                                       const tensor::Tensor& prepared_gate) {
    using namespace mx;
    const auto& x = as_array(attended);
    const int batch = x.shape(0), tokens = x.shape(1), heads = x.shape(2), count = batch * tokens;
    auto w = contiguous(transpose(as_array(weights), {0, 2, 1}));
    if (!prepared_gate && dtype == tensor::kBFloat16 && (count == 6 || count == 8) && (heads == 32 || heads == 64) &&
        x.shape(3) == 512 && w.shape() == Shape{heads, 512, 256} && w.dtype() == float16 && short_mla_nax_available())
        return tensor(reshape(expand_and_gate_mla_values(reshape(x, {1, count, heads, 512}), w,
                                                         reshape(as_array(gate), {1, count, heads * 256})),
                              {batch, tokens, heads * 256}));
    auto expanded = matmul(astype(transpose(x, {0, 2, 1, 3}), w.dtype()), w);
    auto output = reshape(transpose(expanded, {0, 2, 1, 3}), {batch, tokens, heads * w.shape(2)}) *
                  (prepared_gate ? as_array(prepared_gate) : sigmoid(as_array(gate)));
    return tensor(astype(output, metal::dtype(dtype)));
}
void prepare_latent_projection(const tensor::Tensor& query_norm, const tensor::Tensor& kv_norm,
                               const tensor::Tensor& key, const tensor::Tensor& value, const RopeTable& rope,
                               std::int64_t rank, double epsilon) {
    auto* preparation = metal::MlxKernelPreparation::current();
    if (!preparation)
        return;
    preparation->collect([&] {
        const int heads = key.size(0), dim = key.size(2) + rope.rotary_dim;
        for (int rows : {1, 2, 3, 4, 6, 8}) {
            auto positions = arange(0, rows, key.device());
            auto normalized =
                normalize_latent_projection(tensor(mx::zeros({1, rows, int(query_norm.numel())}, mx::bfloat16)),
                                            tensor(mx::zeros({1, rows, int(rank + rope.rotary_dim)}, mx::bfloat16)),
                                            query_norm, kv_norm, positions, rope, rank, epsilon);
            if (normalized) {
                preparation->add(as_array(normalized->first));
                preparation->add(as_array(normalized->second));
            }
            auto query =
                latent_query_projection(tensor(mx::zeros({1, rows, heads, dim}, mx::bfloat16)), key, positions, rope);
            preparation->add(as_array(query));
            auto projected = latent_value_projection(
                tensor(mx::zeros({1, rows, heads, int(rank)}, mx::float32)), value,
                tensor(mx::zeros({1, rows, int(heads * value.size(1))}, mx::float32)), tensor::kBFloat16);
            preparation->add(as_array(projected));
        }
    });
}
tensor::ScalarType pool_record_type() { return tensor::kFloat16; }
std::int64_t pool_record_width(std::int64_t width) { return width; }
PoolAppend pool_append(const tensor::Tensor& values, const tensor::Tensor& logits, const tensor::Tensor& positions,
                       tensor::Tensor& pending_values, tensor::Tensor& pending_logits, const tensor::Tensor& bias,
                       const tensor::Tensor& norm, const RopeTable& rope, std::int64_t, double epsilon,
                       std::int64_t start) {
    const int group = pending_values.size(1), width = values.size(2), batch = values.size(0);
    const int offset = start % group, total = offset + values.size(1), complete = total / group,
              split = complete * group;
    auto x = mx::concatenate({cut(as_array(pending_values), 1, 0, offset), as_array(values)}, 1);
    auto g = mx::concatenate({cut(as_array(pending_logits), 1, 0, offset), as_array(logits)}, 1);
    const auto pending = [&](const mx::array& v) {
        auto tail = cut(v, 1, split, total);
        return mx::concatenate({tail, mx::zeros({batch, group - tail.shape(1), width}, v.dtype())}, 1);
    };
    pending_values = tensor(pending(x));
    pending_logits = tensor(pending(g));
    auto at = ops::arange(start - offset, start - offset + complete * group, values.device());
    if (!complete)
        return {tensor(mx::zeros({batch, 0, width}, mx::float32)), ops::slice(at, 0, 0, 0)};
    const auto pooled =
        mx::sum(mx::reshape(cut(x, 1, 0, split), {batch, complete, group, width}) *
                    mx::softmax(mx::reshape(cut(g, 1, 0, split), {batch, complete, group, width}) + as_array(bias), 2),
                2);
    auto normalized = ops::rms_norm(tensor(pooled), norm, epsilon, 0, tensor::kFloat32);
    at = ops::slice(at, 0, 0, complete * group, group);
    const auto rotated =
        pool_rotary(ops::unsqueeze(ops::slice(normalized, -1, width - rope.rotary_dim, width), 1), at, rope);
    auto keys =
        ops::cat(std::array{ops::slice(normalized, -1, 0, width - rope.rotary_dim), ops::select(rotated, 1, 0)}, -1);
    return {keys, ops::cast(ops::divide(ops::cast(at, tensor::kFloat32), group), tensor::kInt64)};
}
void pool_pack(tensor::Tensor& records, const PoolAppend& complete) {
    if (complete.keys.size(1) == 0)
        return;
    ops::index_copy(records, 1, complete.positions, ops::cast(complete.keys, records.scalar_type()));
}
tensor::Tensor pool_select(const tensor::Tensor& records, const tensor::Tensor& query, const tensor::Tensor& learned,
                           const tensor::Tensor& positions, PoolIndexConfig c, std::int64_t start) {
    const auto& q = as_array(query);
    const int tokens = q.shape(1), available = std::min(records.size(1), (start + tokens - 1) / c.group);
    const int count = std::min(records.size(1), c.budget / c.group - int(c.keep_tail));
    auto current = mx::reshape(mx::floor_divide(mx::astype(as_array(positions), mx::int32), mx::array(int(c.group))),
                               {1, tokens, 1});
    auto all = mx::reshape(mx::arange(count, mx::int32), {1, 1, count});
    if (available <= count)
        return tensor(mx::where(all < current, all, mx::array(-1, mx::int32)));
    auto keys = mx::astype(cut(as_array(records), 1, 0, available), mx::float32);
    auto weights = as_array(learned) / std::sqrt(float(c.heads * c.width));
    auto scores = metal::mlx_sparse_indexer_weighted_scores(q, keys, weights);
    const auto history = mx::reshape(mx::arange(available, mx::int32), {1, 1, available});
    scores = mx::where(history < current, scores, mx::array(-std::numeric_limits<float>::infinity()));
    auto selected = mx::astype(mx::sort(cut(mx::argpartition(-scores, count - 1, -1), -1, 0, count), -1), mx::int32);
    selected = mx::where(current <= count, all, selected);
    return tensor(mx::where(selected < current, selected, mx::array(-1, mx::int32)));
}
tensor::Tensor latent_indices(const tensor::Tensor& query, const tensor::Tensor& groups,
                              const tensor::Tensor& positions, std::int64_t group, std::int64_t window,
                              std::int64_t ring_capacity, bool keep_tail) {
    const int batch = query.size(0), tokens = query.size(2);
    auto pos = mx::reshape(mx::astype(as_array(positions), mx::int32), {-1, tokens, 1});
    mx::array ids = mx::zeros({batch, tokens, 0}, mx::int32);
    if (groups) {
        auto selected = as_array(groups);
        if (keep_tail)
            selected = mx::concatenate({selected, mx::floor_divide(pos, mx::array(int(group)))}, -1);
        ids = mx::reshape(mx::expand_dims(selected * mx::array(int(group)), -1) + mx::arange(int(group), mx::int32),
                          {batch, tokens, selected.shape(2) * int(group)});
        ids = mx::where(mx::logical_and(ids >= mx::array(0), ids <= pos), ids, mx::array(-1, mx::int32));
    } else {
        ids = mx::broadcast_to(pos + mx::reshape(mx::arange(-int(window) + 1, 1, mx::int32), {1, 1, int(window)}),
                               {batch, tokens, int(window)});
        ids = mx::where(ids >= mx::array(0), ids, mx::array(-1, mx::int32));
    }
    if (ring_capacity)
        ids = mx::where(ids >= mx::array(0), mx::remainder(ids, mx::array(int(ring_capacity))), ids);
    return tensor(std::move(ids));
}
tensor::Tensor selected_latent_attention(const tensor::Tensor& query, const tensor::Tensor& cache,
                                         const tensor::Tensor& selected, const tensor::Tensor& sinks,
                                         std::int64_t value_width, double scale) {
    auto ids = as_array(selected);
    const int padding = (32 - ids.shape(2) % 32) % 32;
    if (padding)
        ids = mx::concatenate({ids, mx::full({ids.shape(0), ids.shape(1), padding}, mx::array(-1, mx::int32))}, 2);
    auto mask = mx::where(ids >= mx::array(0), mx::array(0.f), mx::array(-std::numeric_limits<float>::infinity()));
    return tensor(metal::mlx_sparse_selected_mla_attention(as_array(query), as_array(cache), ids, mask, as_array(sinks),
                                                           scale, value_width));
}
tensor::Tensor latent_attention_batch(std::span<const LatentAttentionRow> rows, const tensor::Tensor& sinks,
                                      std::int64_t group, bool ring, bool keep_tail, std::int64_t value_width,
                                      double scale) {
    using namespace mx;
    if (rows.empty())
        throw std::invalid_argument("empty latent attention batch");
    const int tokens = rows.front().query.size(2), heads = rows.front().query.size(1),
              width = rows.front().query.size(3);
    const bool sparse = std::ranges::any_of(rows, [](const auto& row) { return bool(row.groups); });
    std::vector<array> queries, caches, masks, selections;
    int longest = 0;
    for (const auto& row : rows) {
        if (row.query.size(0) != 1 || row.query.size(1) != heads || row.query.size(2) != tokens ||
            row.query.size(3) != width)
            throw std::invalid_argument("incompatible latent attention batch rows");
        queries.push_back(as_array(row.query));
        auto ids = latent_indices(row.query, row.groups, row.positions, group, row.window, ring ? row.cache.size(1) : 0,
                                  keep_tail);
        if (row.selections)
            *row.selections = ids;
        if (sparse) {
            longest = std::max(longest, int(ids.size(2)));
            selections.push_back(as_array(ids));
        } else {
            const auto& source = as_array(row.cache);
            const int length = ring ? source.shape(1) : std::min<std::int64_t>(source.shape(1), row.window);
            longest = std::max(longest, length);
            auto columns = reshape(mx::arange(length, int32), {1, 1, length});
            auto pos = reshape(astype(as_array(row.positions), int32), {1, tokens, 1});
            if (ring) {
                auto end = cut(pos, 1, tokens - 1, tokens);
                auto base = floor_divide(end, array(length)) * array(length);
                columns =
                    where(columns <= remainder(end, array(length)), base + columns, base - array(length) + columns);
            }
            auto mask =
                logical_and(logical_and(columns <= pos, columns > pos - array(int(row.window))), columns >= array(0));
            caches.push_back(cut(source, 1, 0, length));
            masks.push_back(mask);
        }
    }
    auto query = concatenate(queries, 0);
    if (sparse) {
        for (std::size_t lane = 0; lane < rows.size(); ++lane) {
            auto ids = selections[lane];
            if (ids.shape(2) < longest)
                ids = concatenate({ids, mx::full({1, tokens, longest - ids.shape(2)}, array(-1, int32))}, 2);
            caches.push_back(reshape(metal::mlx_gather_selected_mla_rows(as_array(rows[lane].cache), ids),
                                     {tokens, 1, longest, width}));
            masks.push_back(reshape(where(ids >= array(0), array(0.f), array(-std::numeric_limits<float>::infinity())),
                                    {tokens, 1, longest}));
        }
        auto q = reshape(transpose(query, {0, 2, 1, 3}), {int(rows.size()) * tokens, heads, 1, width});
        auto output = metal::mlx_gathered_mla_attention(q, concatenate(caches, 0), concatenate(masks, 0),
                                                        as_array(sinks), scale, value_width);
        return tensor(reshape(output, {int(rows.size()), tokens, heads, int(value_width)}));
    }
    for (std::size_t lane = 0; lane < caches.size(); ++lane) {
        const int extra = longest - caches[lane].shape(1);
        if (extra) {
            caches[lane] = concatenate({caches[lane], mx::zeros({1, extra, width}, caches[lane].dtype())}, 1);
            masks[lane] = concatenate({masks[lane], mx::zeros({1, tokens, extra}, bool_)}, 2);
        }
    }
    auto keys = expand_dims(concatenate(caches, 0), 1), values = cut(keys, -1, 0, value_width);
    query = astype(query, keys.dtype());
    auto output = fast::scaled_dot_product_attention(
        query, keys, values, scale, "", expand_dims(concatenate(masks, 0), 1), astype(as_array(sinks), query.dtype()));
    return tensor(transpose(output, {0, 2, 1, 3}));
}
tensor::Tensor latent_attention(const tensor::Tensor& query, const tensor::Tensor& cache, const tensor::Tensor& groups,
                                const tensor::Tensor& positions, const tensor::Tensor& sinks, std::int64_t group,
                                std::int64_t window, bool ring, bool keep_tail, std::int64_t value_width, double scale,
                                tensor::Tensor* selections) {
    auto ids = latent_indices(query, groups, positions, group, window, ring ? cache.size(1) : 0, keep_tail);
    if (selections)
        *selections = ids;
    if (!groups) {
        const auto& source = as_array(cache);
        const int length = ring ? source.shape(1) : std::min<std::int64_t>(source.shape(1), window);
        auto rows = cut(source, 1, 0, length);
        auto columns = mx::reshape(mx::arange(length, mx::int32), {1, 1, length});
        auto pos = mx::reshape(mx::astype(as_array(positions), mx::int32), {-1, int(query.size(2)), 1});
        if (ring) {
            auto end = cut(pos, 1, pos.shape(1) - 1, pos.shape(1));
            auto base = mx::floor_divide(end, mx::array(length)) * mx::array(length);
            columns = mx::where(columns <= mx::remainder(end, mx::array(length)), base + columns,
                                base - mx::array(length) + columns);
        }
        auto mask = mx::logical_and(columns <= pos, columns > pos - mx::array(int(window)));
        mask = mx::logical_and(mask, columns >= mx::array(0));
        auto keys = mx::expand_dims(rows, 1);
        auto values = cut(keys, -1, 0, value_width);
        auto q = mx::astype(as_array(query), source.dtype());
        auto output = mx::fast::scaled_dot_product_attention(q, keys, values, scale, "", mx::expand_dims(mask, 1),
                                                             mx::astype(as_array(sinks), q.dtype()));
        return tensor(mx::transpose(output, {0, 2, 1, 3}));
    }
    return selected_latent_attention(query, cache, ids, sinks, value_width, scale);
}
} // namespace tyloi::ops
