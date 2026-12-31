#include "engine/ops/loop.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/backends/metal/ops/common/mlx_staged_attention.h"
#include <mlx/mlx.h>
#include "engine/backends/metal/ops/ffn/projection.h"
#include "backends/metal/runtime/mlx_projection_batch.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace tyloi::ops {
namespace {
using namespace mlx::core;
using metal::as_array;
using metal::tensor;
array time_slice(const array& x, int first, int last) {
    auto start = Shape(x.ndim(), 0), end = x.shape();
    start[1] = first;
    end[1] = last;
    return slice(x, start, end);
}
array rms(const array& x, float eps = 1e-6f) { return fast::rms_norm(x, std::nullopt, eps); }

array depth_mix(const array& history, const array& current, const array& query) {
    const int hidden = current.shape(-1), depth = history.shape(2) + 1;
    auto rows = reshape(astype(query, float32), {-1, hidden});
    const auto threads = std::int64_t(current.shape(0)) * current.shape(1) * rows.shape(0) * 256;
    if (default_device() == mlx::core::Device::gpu && current.shape(1) <= 8 && depth <= 16 &&
        threads <= std::numeric_limits<int>::max() &&
        (current.dtype() == float16 || current.dtype() == bfloat16 || current.dtype() == float32)) {
        // History is already normalized. Reduce the active stream's RMS alongside its query score.
        static const auto kernel = [] {
            CompileOptions options;
            options.math_mode = MathMode::Safe;
            return fast::metal_kernel("tyloinfer_inkling_depth_mix", {"history", "current", "queries"}, {"mixed"},
                                      R"MSL(
                const uint row = threadgroup_position_in_grid.x;
                const uint token = row / QUERIES;
                const uint query = row % QUERIES;
                const uint tid = thread_index_in_threadgroup;
                const uint lane = thread_index_in_simdgroup;
                const uint group = simdgroup_index_in_threadgroup;
                threadgroup float partial[DEPTH][8];
                threadgroup float squares[8];
                threadgroup float weights[DEPTH];
                threadgroup float current_scale;
                const auto previous = history + ulong(token) * (DEPTH - 1) * WIDTH;
                const auto active = current + ulong(token) * WIDTH;
                const auto q = queries + query * WIDTH;
                for (uint depth = 0; depth + 1 < DEPTH; ++depth) {
                    float sum = 0.f;
                    const auto v = previous + depth * WIDTH;
                    for (uint i = tid; i < WIDTH; i += 256)
                        sum = metal::fma(q[i], v[i], sum);
                    sum = simd_sum(sum);
                    if (lane == 0) partial[depth][group] = sum;
                }
                float dot = 0.f, squared = 0.f;
                for (uint i = tid; i < WIDTH; i += 256) {
                    const float value = float(active[i]);
                    dot = metal::fma(q[i], value, dot);
                    squared = metal::fma(value, value, squared);
                }
                dot = simd_sum(dot);
                squared = simd_sum(squared);
                if (lane == 0) {
                    partial[DEPTH - 1][group] = dot;
                    squares[group] = squared;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    float square_sum = 0.f;
                    for (uint group = 0; group < 8; ++group) square_sum += squares[group];
                    current_scale = 1.f / metal::precise::sqrt(square_sum / float(WIDTH) + 1e-6f);
                    float maximum = -INFINITY;
                    for (uint depth = 0; depth < DEPTH; ++depth) {
                        float dot = 0.f;
                        for (uint group = 0; group < 8; ++group) dot += partial[depth][group];
                        if (depth + 1 == DEPTH) dot *= current_scale;
                        weights[depth] = dot / metal::precise::sqrt(float(WIDTH));
                        maximum = max(maximum, weights[depth]);
                    }
                    float norm = 0.f;
                    for (uint depth = 0; depth < DEPTH; ++depth) {
                        weights[depth] = metal::exp(weights[depth] - maximum);
                        norm += weights[depth];
                    }
                    for (uint depth = 0; depth < DEPTH; ++depth) weights[depth] /= norm;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < WIDTH; i += 256) {
                    float value = 0.f;
                    for (uint depth = 0; depth + 1 < DEPTH; ++depth)
                        value = metal::fma(weights[depth], previous[depth * WIDTH + i], value);
                    value = metal::fma(weights[DEPTH - 1], float(active[i]) * current_scale, value);
                    mixed[ulong(row) * WIDTH + i] = T(value);
                }
                )MSL",
                                      "", true, false, options);
        }();
        const Shape shape{current.shape(0), current.shape(1), rows.shape(0), hidden};
        return kernel({depth > 1 ? history : zeros({1}, float32), current, rows}, {shape}, {current.dtype()},
                      {static_cast<int>(threads), 1, 1}, {256, 1, 1},
                      {{"T", current.dtype()}, {"DEPTH", depth}, {"WIDTH", hidden}, {"QUERIES", rows.shape(0)}},
                      std::nullopt, false, {})
            .front();
    }
    const auto normalized = rms(astype(current, float32));
    const auto last = expand_dims(normalized, -2);
    const auto values = depth > 1 ? concatenate({history, last}, -2) : last;
    auto score = matmul(rows, transpose(values, {0, 1, 3, 2})) / std::sqrt(float(hidden));
    return astype(matmul(softmax(score, -1, true), values), current.dtype());
}

array clip_norm(array x, const std::optional<array>& scale, float threshold) {
    const int width = x.shape(-1), heads = x.shape(-2);
    const auto rows = x.size() / width;
    const bool per_head = scale && scale->shape() == Shape{heads, width};
    if (default_device() == mlx::core::Device::gpu && width <= 256 && rows < std::numeric_limits<int>::max() / 32 - 4 &&
        (!scale || (scale->dtype() == float32 && (per_head || scale->shape() == Shape{width})))) {
        static const auto kernel = [] {
            CompileOptions options;
            options.math_mode = MathMode::Safe;
            return fast::metal_kernel("tyloinfer_inkling_clip_norm", {"source", "scale", "threshold", "count"},
                                      {"output"}, R"MSL(
                const uint index = thread_position_in_grid.x / 32u;
                if (index >= count[0]) return;
                const uint lane = thread_index_in_simdgroup;
                const ulong start = ulong(index) * WIDTH;
                const uint weights = HEADS > 1 ? (index % HEADS) * WIDTH : 0u;
                float values[(WIDTH + 31) / 32];
                float squares = 0.f;
                for (uint i = lane; i < WIDTH; i += 32u) {
                    float value = float(source[start + i]);
                    if constexpr (SCALED) value *= scale[weights + i];
                    values[i / 32u] = value;
                    squares += value * value;
                }
                const float factor = min(1.f, threshold / (metal::precise::sqrt(simd_sum(squares)) + 1e-6f));
                for (uint i = lane; i < WIDTH; i += 32u) output[start + i] = values[i / 32u] * factor;
                )MSL",
                                      "", true, false, options);
        }();
        const auto count = array({uint32_t(rows)}, uint32);
        return kernel({x, scale ? *scale : zeros({1}, float32), array(threshold), count}, {x.shape()}, {float32},
                      {static_cast<int>((rows + 3) / 4 * 128), 1, 1}, {128, 1, 1},
                      {{"WIDTH", width}, {"HEADS", per_head ? heads : 1}, {"SCALED", bool(scale)}}, std::nullopt, false,
                      {})
            .front();
    }
    x = astype(x, float32);
    if (scale)
        x = x * *scale;
    auto length = sqrt(sum(square(x), -1, true)) + array(1e-6f);
    return x * minimum(array(1.0f), array(threshold) / length);
}
struct Controller {
    metal::MlxLinear down;
    metal::MlxProjectionBatch gates;
    std::optional<std::pair<array, array>> decode_gates;

    Controller(metal::MlxLinear down, metal::MlxLinear gain, metal::MlxLinear forget)
        : down(std::move(down)), gates({&gain, &forget}) {
        const auto* gain_weight = gain.dense_weight_ref();
        const auto* forget_weight = forget.dense_weight_ref();
        if (gain_weight && forget_weight && gain_weight->dtype() == float32 && forget_weight->dtype() == float32 &&
            gain_weight->shape() == forget_weight->shape() && gain.input_size() == 64 && gain.output_size() % 16 == 0)
            decode_gates.emplace(*gain_weight, *forget_weight);
    }

    array operator()(const array& current, const array& message) const {
        const int width = current.shape(-1);
        const auto low = [&] {
            const auto* weight = down.dense_weight_ref();
            if (weight && weight->dtype() == float32 && down.output_size() == 64 && down.input_size() == 2 * width &&
                width % 4 == 0 && current.shape() == message.shape() &&
                promote_types(current.dtype(), message.dtype()) == float32 && current.size() / width <= 4 &&
                default_device() == mlx::core::Device::gpu) {
                // Fold each FP32 stream's RMS scale into its projected dot product.
                static const auto projection = [] {
                    CompileOptions options;
                    options.math_mode = MathMode::Safe;
                    return fast::metal_kernel("tyloinfer_inkling_message_down", {"current", "message", "weight"},
                                              {"low"}, R"MSL(
                        const uint row = threadgroup_position_in_grid.x;
                        const uint sample = row / 64u;
                        const uint tid = thread_index_in_threadgroup;
                        const uint group = simdgroup_index_in_threadgroup;
                        const uint lane = thread_index_in_simdgroup;
                        const auto weights = reinterpret_cast<device const float4*>(weight + (row % 64u) * WIDTH * 2);
                        const auto main = current + ulong(sample) * WIDTH;
                        const auto other = message + ulong(sample) * WIDTH;
                        float4 sums(0.f);
                        for (uint col = tid; col < WIDTH / 4; col += 256) {
                            const uint i = col * 4;
                            const float4 x(main[i], main[i + 1], main[i + 2], main[i + 3]);
                            const float4 y(other[i], other[i + 1], other[i + 2], other[i + 3]);
                            sums += float4(dot(x, weights[col]), dot(y, weights[col + WIDTH / 4]), dot(x, x), dot(y, y));
                        }
                        sums = float4(simd_sum(sums.x), simd_sum(sums.y), simd_sum(sums.z), simd_sum(sums.w));
                        threadgroup float4 partial[8];
                        if (lane == 0) partial[group] = sums;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (tid == 0) {
                            sums = float4(0.f);
                            for (uint i = 0; i < 8; ++i) sums += partial[i];
                            const float a = metal::precise::rsqrt(sums.z / float(WIDTH) + 1e-6f);
                            const float b = metal::precise::rsqrt(sums.w / float(WIDTH) + 1e-6f);
                            low[row] = sums.x * a + sums.y * b;
                        }
                        )MSL",
                                              "", true, false, options);
                }();
                const Shape shape{current.shape(0), current.shape(1), 64};
                return projection({current, message, *weight}, {shape}, {float32},
                                  {current.shape(0) * current.shape(1) * 64 * 256, 1, 1}, {256, 1, 1},
                                  {{"WIDTH", width}}, std::nullopt, false, {})
                    .front();
            }
            const auto inputs =
                reshape(rms(stack({current, message}, -2)), {current.shape(0), current.shape(1), width * 2});
            return down(inputs);
        }();
        if (decode_gates && default_device() == mlx::core::Device::gpu && low.dtype() == float32 &&
            low.shape(-1) == 64 && current.shape() == message.shape() && width == decode_gates->first.shape(0) &&
            current.size() / width <= 4 && current.size() <= std::size_t(std::numeric_limits<int>::max() / 8)) {
            static const auto kernel = [] {
                CompileOptions options;
                options.math_mode = MathMode::Safe;
                return fast::metal_kernel("tyloinfer_inkling_message_gates",
                                          {"current", "message", "low", "gain", "forget"}, {"output"}, R"MSL(
                    const uint index = thread_position_in_grid.x / 8u;
                    const uint lane = thread_index_in_simdgroup % 8u;
                    const uint channel = index % WIDTH;
                    const auto hidden = low + ulong(index / WIDTH) * 64;
                    const auto g = gain + ulong(channel) * 64;
                    const auto f = forget + ulong(channel) * 64;
                    float add = 0.f, keep = 0.f;
                    for (uint i = lane; i < 64; i += 8) {
                        add = metal::fma(hidden[i], g[i], add);
                        keep = metal::fma(hidden[i], f[i], keep);
                    }
                    for (uint step = 4; step; step /= 2) {
                        add += simd_shuffle_xor(add, step);
                        keep += simd_shuffle_xor(keep, step);
                    }
                    if (lane == 0)
                        output[index] = float(current[index]) * (1.f - metal::tanh(keep)) +
                            float(message[index]) * metal::tanh(add);
                    )MSL",
                                          "", true, false, options);
            }();
            return kernel({current, message, low, decode_gates->first, decode_gates->second}, {current.shape()},
                          {float32}, {static_cast<int>(current.size() * 8), 1, 1}, {128, 1, 1}, {{"WIDTH", width}},
                          std::nullopt, false, {})
                .front();
        }
        const auto projected = gates(low);
        static const auto blend = compile([](const std::vector<array>& values) {
            return std::vector<array>{values[0] * (array(1.0f, values[0].dtype()) - tanh(values[3])) +
                                      values[1] * tanh(values[2])};
        });
        return blend({current, message, projected[0], projected[1]}).front();
    }
};

array short_convolution(const array& input, const array& weight, std::optional<array>& state,
                        const std::optional<array>& dynamic = std::nullopt, const array* residual = nullptr) {
    const int batch = input.shape(0), tokens = input.shape(1), channels = input.shape(2);
    if (weight.ndim() != 2 || weight.shape(0) != channels || weight.shape(1) <= 0)
        throw std::invalid_argument("Inkling short convolution filter dimensions disagree");
    const int taps = weight.shape(1);
    const Shape state_shape{batch, taps - 1, channels};
    const int groups = dynamic ? dynamic->shape(-1) / taps : 1;
    if ((state && state->shape() != state_shape) || (residual && residual->shape() != input.shape()) ||
        (dynamic && (groups < 1 || channels % groups || dynamic->shape() != Shape{batch, tokens, groups * taps})))
        throw std::invalid_argument("Inkling short convolution state or group dimensions disagree");
    const auto previous = state ? *state : zeros(state_shape, input.dtype());
    if (default_device() == mlx::core::Device::gpu && taps >= 2 && taps <= 16 &&
        (input.dtype() == float16 || input.dtype() == bfloat16 || input.dtype() == float32)) {
        static const auto kernel = [] {
            CompileOptions options;
            options.math_mode = MathMode::Safe;
            return fast::metal_kernel("tyloinfer_inkling_short_convolution",
                                      {"source", "filter", "previous", "adjust", "residual"}, {"output", "next_state"},
                                      R"MSL(
                const uint channel = thread_position_in_grid.x;
                const uint tokens = uint(source_shape[1]);
                const uint channels = uint(source_shape[2]);
                if (channel >= channels) return;
                const uint rows = metal::max(tokens, uint(TAPS - 1));
                const uint batch = thread_position_in_grid.y / rows;
                const uint row = thread_position_in_grid.y % rows;
                const ulong source_base = ulong(batch) * tokens * channels + channel;
                const ulong state_base = ulong(batch) * (TAPS - 1) * channels + channel;
                if (row < tokens) {
                    float value = float(source[source_base + ulong(row) * channels]);
                    for (uint tap = 0u; tap < TAPS; ++tap) {
                        const uint at = row + tap;
                        const float sample = at < TAPS - 1
                            ? float(previous[state_base + ulong(at) * channels])
                            : float(source[source_base + ulong(at - (TAPS - 1)) * channels]);
                        value += sample * filter[ulong(channel) * TAPS + tap];
                        if (DYNAMIC) {
                            const uint group = channel / (channels / GROUPS);
                            const ulong offset = ((ulong(batch) * tokens + row) * GROUPS + group) * TAPS;
                            value += sample * float(adjust[offset + (TAPS - 1 - tap)]);
                        }
                    }
                    const ulong at = source_base + ulong(row) * channels;
                    const T convolved = T(value / metal::precise::sqrt(float((DYNAMIC ? 2 : 1) * TAPS + 1)));
                    if constexpr (ADD_RESIDUAL) output[at] = R(float(convolved) + float(residual[at]));
                    else output[at] = R(convolved);
                }
                if (row < TAPS - 1) {
                    const uint at = tokens + row;
                    next_state[state_base + ulong(row) * channels] = at < TAPS - 1
                        ? previous[state_base + ulong(at) * channels]
                        : source[source_base + ulong(at - (TAPS - 1)) * channels];
                }
                )MSL",
                                      "", true, false, options);
        }();
        const auto output_dtype = residual ? promote_types(input.dtype(), residual->dtype()) : input.dtype();
        auto outputs =
            kernel({input, weight, previous, dynamic ? *dynamic : zeros({2}, float32), residual ? *residual : input},
                   {input.shape(), state_shape}, {output_dtype, input.dtype()},
                   {channels, batch * std::max(tokens, taps - 1), 1}, {std::min(channels, 256), 1, 1},
                   {{"T", input.dtype()},
                    {"R", output_dtype},
                    {"TAPS", taps},
                    {"DYNAMIC", int(dynamic.has_value())},
                    {"GROUPS", groups},
                    {"ADD_RESIDUAL", residual != nullptr}},
                   std::nullopt, false, {});
        state = std::move(outputs.at(1));
        return std::move(outputs.at(0));
    }
    const auto history = concatenate({previous, input}, 1);
    auto output = astype(input, float32);
    const auto adjustment =
        dynamic ? std::optional<array>(reshape(astype(*dynamic, float32), {batch, tokens, groups, taps}))
                : std::nullopt;
    for (int tap = 0; tap < taps; ++tap) {
        const auto sample = astype(time_slice(history, tap, tap + tokens), float32);
        const auto coefficient = reshape(slice(weight, {0, tap}, {channels, tap + 1}), {1, 1, channels});
        output = output + sample * coefficient;
        if (adjustment) {
            const int lag = taps - 1 - tap;
            auto dynamic_tap = slice(*adjustment, {0, 0, 0, lag}, {batch, tokens, groups, lag + 1});
            auto term = reshape(sample, {batch, tokens, groups, channels / groups}) * dynamic_tap;
            output = output + reshape(term, input.shape());
        }
    }
    state = contiguous(time_slice(history, tokens, tokens + taps - 1));
    output = astype(output / std::sqrt(float((dynamic ? 2 : 1) * taps + 1)), input.dtype());
    return residual ? *residual + output : output;
}

} // namespace
tensor::Tensor depth_mix(std::span<const tensor::Tensor> history, const tensor::Tensor& current,
                         const tensor::Tensor& query, double epsilon) {
    if (std::abs(epsilon - 1e-6) > 1e-12)
        throw std::invalid_argument("loop depth RMS epsilon must be 1e-6");
    std::vector<array> normalized;
    for (const auto& value : history)
        normalized.push_back(expand_dims(rms(as_array(value)), 2));
    const auto& x = as_array(current);
    auto bank =
        normalized.empty() ? zeros({x.shape(0), x.shape(1), 0, x.shape(2)}, float32) : concatenate(normalized, 2);
    return tensor(depth_mix(bank, x, as_array(query)));
}
tensor::Tensor loop_blend(const tensor::Tensor& current, const tensor::Tensor& message, const tensor::Tensor& gain,
                          const tensor::Tensor& forget) {
    static const auto blend = compile([](const std::vector<array>& x) {
        return std::vector<array>{x[0] * (array(1.f) - tanh(x[3])) + x[1] * tanh(x[2])};
    });
    return tensor(blend({as_array(current), as_array(message), as_array(gain), as_array(forget)}).front());
}
tensor::Tensor loop_clip(const tensor::Tensor& input, const tensor::Tensor& weight, double limit, bool clip) {
    if (clip)
        return tensor(
            clip_norm(as_array(input), weight ? std::optional<array>(as_array(weight)) : std::nullopt, limit));
    return tensor(
        fast::rms_norm(as_array(input), weight ? std::optional<array>(as_array(weight)) : std::nullopt, limit));
}
tensor::Tensor loop_position_scale(const tensor::Tensor& input, const tensor::Tensor& positions, double floor,
                                   double alpha) {
    const auto& x = as_array(input);
    auto scale =
        array(1.f) +
        log(maximum((astype(as_array(positions), float32) + array(1.f)) / float(floor), array(1.f))) * float(alpha);
    return tensor(x * reshape(scale, {-1, x.shape(1), 1, 1}));
}
tensor::Tensor residual_convolution(std::span<tensor::Tensor* const> histories, const tensor::Tensor& input,
                                    const tensor::Tensor& weight, const tensor::Tensor& dynamic) {
    if (histories.empty() || (histories.size() > 1 && histories.size() != std::size_t(input.size(0))))
        throw std::invalid_argument("convolution state batch mismatch");
    std::vector<array> states;
    for (const auto* history : histories)
        states.push_back(as_array(*history));
    std::optional<array> history = states.size() == 1 ? states.front() : concatenate(states, 0);
    auto adjust = dynamic
                      ? std::optional<array>(reshape(as_array(dynamic), {int(input.size(0)), int(input.size(1)), -1}))
                      : std::nullopt;
    auto result = short_convolution(as_array(input), as_array(weight), history, adjust);
    for (std::size_t i = 0; i < histories.size(); ++i) {
        auto next = histories.size() == 1
                        ? *history
                        : slice(*history, {int(i), 0, 0}, {int(i + 1), history->shape(1), history->shape(2)});
        *histories[i] = tensor(std::move(next));
    }
    return tensor(std::move(result));
}
void retain_convolution(tensor::Tensor& history, const tensor::Tensor& previous, const tensor::Tensor& input,
                        std::int64_t retained) {
    if (retained < 0 || retained > input.size(1))
        throw std::invalid_argument("invalid convolution prefix");
    auto joined = concatenate({as_array(previous), as_array(input)}, 1);
    history = tensor(contiguous(time_slice(joined, int(retained), int(retained + previous.size(1)))));
}
tensor::Tensor situ(const tensor::Tensor& projected, double beta, double linear_beta) {
    static const auto activate = compile([](const std::vector<array>& x) {
        const auto parts = split(astype(x[0], float32), Shape{x[0].shape(-1) / 2}, -1);
        return std::vector<array>{
            astype(tanh(parts[0] / x[1]) * sigmoid(parts[0]) * tanh(parts[1] / x[2]) * (x[1] * x[2]), x[0].dtype())};
    });
    return tensor(activate({as_array(projected), array(float(beta)), array(float(linear_beta))}).front());
}

tensor::Tensor relative_attention(const tensor::Tensor& query, const tensor::Tensor& key, const tensor::Tensor& value,
                                  const tensor::Tensor&, const tensor::Tensor& bias, const tensor::Tensor& sinks,
                                  std::span<const RelativeCache> caches, std::span<const RelativeCache> staged,
                                  std::span<const std::int64_t> cursors, const tensor::Tensor&) {
    if (!staged.empty() || caches.empty() || caches.size() != cursors.size() ||
        (caches.size() > 1 && caches.size() != std::size_t(query.size(0))))
        throw std::invalid_argument("relative attention cache geometry mismatch");
    const auto select_row = [&](const tensor::Tensor& x, int row) {
        if (caches.size() == 1)
            return as_array(x);
        auto start = Shape(x.dim(), 0), stop = as_array(x).shape();
        start[0] = row;
        stop[0] = row + 1;
        return slice(as_array(x), start, stop);
    };
    std::vector<array> output;
    const int tokens = query.size(2);
    for (std::size_t lane = 0; lane < caches.size(); ++lane) {
        auto cache = caches[lane];
        const int capacity = cache.key.size(2), end = cursors[lane] + tokens;
        if (capacity <= 0 || tokens > capacity)
            throw std::invalid_argument("relative KV capacity is insufficient");
        auto k = as_array(cache.key), v = as_array(cache.value);
        auto new_k = select_row(key, lane), new_v = select_row(value, lane);
        for (int first = 0; first < tokens;) {
            const int slot = (cursors[lane] + first) % capacity;
            const int count = std::min(tokens - first, capacity - slot);
            const auto begin = Shape{0, 0, first, 0},
                       stop = Shape{new_k.shape(0), new_k.shape(1), first + count, new_k.shape(3)};
            k = slice_update(k, slice(new_k, begin, stop), {0, 0, slot, 0},
                             {k.shape(0), k.shape(1), slot + count, k.shape(3)});
            v = slice_update(v, slice(new_v, begin, stop), {0, 0, slot, 0},
                             {v.shape(0), v.shape(1), slot + count, v.shape(3)});
            first += count;
        }
        metal::replace(cache.key, k);
        metal::replace(cache.value, v);
        const int length = std::min(end, capacity);
        k = slice(k, {0, 0, 0, 0}, {k.shape(0), k.shape(1), length, k.shape(3)});
        v = slice(v, {0, 0, 0, 0}, {v.shape(0), v.shape(1), length, v.shape(3)});
        auto positions = arange(length, int32);
        if (end > capacity)
            positions = array(end - capacity) +
                        remainder(positions + array(capacity - (end - capacity) % capacity), array(capacity));
        const auto q = select_row(query, lane);
        const auto table = transpose(select_row(bias, lane), {0, 2, 1, 3});
        const auto sink = transpose(select_row(sinks, lane), {0, 2, 1});
        const int tile = std::clamp((1 << 18) / length, 1, 128);
        std::vector<array> chunks;
        for (int first = 0; first < tokens; first += tile) {
            const int count = std::min(tile, tokens - first);
            auto mask = metal::mlx_attention_relative_bias(table, sink, positions, first, count, cursors[lane] + first,
                                                           cache.window, q.dtype());
            auto selected = slice(q, {0, 0, first, 0}, {q.shape(0), q.shape(1), first + count, q.shape(3)});
            chunks.push_back(fast::scaled_dot_product_attention(selected, k, v, 1.f / std::sqrt(float(q.shape(3))), "",
                                                                mask, zeros({q.shape(1)}, q.dtype())));
        }
        output.push_back(chunks.size() == 1 ? chunks.front() : concatenate(chunks, 2));
    }
    return tensor(output.size() == 1 ? output.front() : concatenate(output, 0));
}

tensor::Tensor relative_attention_project(const tensor::Tensor& attended, const tensor::Tensor& gate,
                                          const tensor::Tensor& weight) {
    auto flat = ops::reshape(ops::transpose(attended, 1, 2), {attended.size(0), attended.size(2), -1});
    return ops::sigmoid_project(flat, gate, weight);
}

std::vector<tensor::Tensor> loop_controls(std::span<const LoopControl> controls, double epsilon) {
    if (std::abs(epsilon - 1e-6) > 1e-12)
        throw std::invalid_argument("loop controller epsilon must be 1e-6");
    std::vector<tensor::Tensor> result;
    for (const auto& c : controls) {
        Controller control(metal::ffn_projection(c.down), metal::ffn_projection(c.gain),
                           metal::ffn_projection(c.forget));
        result.push_back(tensor(control(as_array(c.current), as_array(c.message))));
    }
    return result;
}
RoutedExperts situ_experts(const tensor::Tensor& input, const tensor::Tensor& ids, const tensor::Tensor& coefficients,
                           const tensor::Tensor& gate_up, const tensor::Tensor& down, double beta, double linear_beta,
                           std::int64_t, std::int64_t, std::int64_t, std::int64_t) {
    const auto activated = situ(ops::project(input, gate_up, ids), beta, linear_beta);
    if (const auto* encoded = down.representation<encoding::MetalTensor>()) {
        const auto* gguf = encoded->linear().gguf_weight_ref();
        if (!gguf)
            throw std::invalid_argument("SITU encoded experts require GGUF weights");
        return {tensor(gguf->routed_weighted_matmul(as_array(activated), as_array(ids), as_array(coefficients))), true};
    }
    return {ops::weighted_reduce(ops::project(activated, down, ids), coefficients), true};
}
std::optional<tensor::Tensor> routed_residual_convolution(std::span<tensor::Tensor* const>, const tensor::Tensor&,
                                                          const tensor::Tensor&, const tensor::Tensor&,
                                                          const tensor::Tensor&) {
    return std::nullopt;
}
std::array<tensor::Tensor, 4> normalize_loop_projections(std::span<const LoopProjectionNormalization> inputs,
                                                         const tensor::Tensor& positions, double position_floor,
                                                         double position_alpha) {
    if (inputs.size() != 4)
        throw std::invalid_argument("loop attention requires four projections");
    std::array<tensor::Tensor, 4> result;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& p = inputs[i];
        auto value = loop_clip(p.input, p.weight, p.limit, p.clip);
        if (p.position_scale)
            value = loop_position_scale(value, positions, position_floor, position_alpha);
        result[i] = p.head_major_half ? contiguous(transpose(cast(value, tensor::kFloat16), 1, 2)) : value;
    }
    return result;
}
} // namespace tyloi::ops
