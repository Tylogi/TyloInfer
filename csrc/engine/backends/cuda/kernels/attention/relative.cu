#include "relative.h"
#include "window.cuh"
#include "../reduce.cuh"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/error.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <math_constants.h>

namespace tyloi::cuda::attention {
namespace {

constexpr int max_parts = 16;
constexpr int max_grouped_parts = 128;

struct SharedCache {
    unsigned char* keys;
    unsigned char* values;
    int capacity, window, heads, stride;
    bool int8;

    __device__ auto lane(int batch, int head) const { return (std::int64_t(batch) * heads + head) * capacity * stride; }
};

struct DecodeCache {
    unsigned char* keys;
    unsigned char* values;
    int capacity, window, stride;
    bool int8;

    __device__ auto lane(int, int head) const { return std::int64_t(head) * capacity * stride; }
};

struct IndependentCaches {
    DecodeCache rows[max_relative_cache_rows];
};

__device__ inline float cached_value(const unsigned char* row, int column, int width, bool int8) {
    if (!int8)
        return __half2float(reinterpret_cast<const __half*>(row)[column]);
    const float scale = *reinterpret_cast<const float*>(row + width);
    return reinterpret_cast<const signed char*>(row)[column] * scale;
}

__device__ inline void unpack_kv8(const unsigned char* row, __half* destination, int column, int width) {
    const auto codes = *reinterpret_cast<const uint2*>(row + column);
    const float scale = *reinterpret_cast<const float*>(row + width);
    const unsigned words[]{codes.x, codes.y};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int code = int(words[i] << (24 - 8 * j)) >> 24;
            destination[4 * i + j] = __float2half_rn(code * scale);
        }
    }
}

struct BiasView {
    const float* data;
    std::int64_t batch_stride, head_stride, token_stride;

    __device__ const float* row(int batch, int head, int token) const {
        return data + batch * batch_stride + head * head_stride + token * token_stride;
    }
};

struct ProjectionNormView {
    const float* input;
    const float* weight;
    void* output;
    int heads, width, weight_stride;
    float limit_or_epsilon;
    bool clip, half, position_scale;
};

struct ProjectionNormBatch {
    ProjectionNormView tasks[4];
};

__global__ void gate_attention_rows(const __half* attention, const float* gate, float* out, std::int64_t count,
                                    int tokens, int heads, int width) {
    const auto index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const auto row = index / width;
    const auto token = row / heads % tokens, batch = row / (heads * tokens);
    const auto feature = ((batch * heads + row % heads) * tokens + token) * width + index % width;
    const float multiplier = 1.f / (1.f + expf(-gate[index]));
    out[index] = __half2float(attention[feature]) * multiplier;
}

__global__ void normalize_projections(ProjectionNormBatch batch, const std::int64_t* positions, int tokens,
                                      int positions_count, float position_floor, float position_alpha) {
    const auto& task = batch.tasks[blockIdx.y];
    const int lane = threadIdx.x % 32;
    const auto row = std::int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    const auto position = row / task.heads;
    if (position >= positions_count)
        return;
    const auto head = row % task.heads;
    const auto* input = task.input + row * task.width;
    const auto* weight = task.weight ? task.weight + head * task.weight_stride : nullptr;
    float square = 0.f;
    for (int i = lane; i < task.width; i += 32) {
        const float val = input[i] * (weight ? weight[i] : 1.f);
        square = fmaf(val, val, square);
    }
    square = warp_sum(square);
    float factor = task.clip ? fminf(task.limit_or_epsilon / (sqrtf(square) + 1e-6f), 1.f)
                             : rsqrtf(square / float(task.width) + task.limit_or_epsilon);
    if (task.position_scale)
        factor *= 1.f + logf(fmaxf((float(positions[position]) + 1.f) / position_floor, 1.f)) * position_alpha;
    const auto transposed = ((position / tokens * task.heads + head) * tokens + position % tokens) * task.width;
    for (int i = lane; i < task.width; i += 32) {
        const auto value = input[i] * (weight ? weight[i] : 1.f) * factor;
        if (task.half)
            static_cast<__half*>(task.output)[transposed + i] = __float2half_rn(value);
        else
            static_cast<float*>(task.output)[row * task.width + i] = value;
    }
}

template <class Cache> __device__ auto request_cache(Cache caches, int batch) {
    if constexpr (std::is_same_v<Cache, IndependentCaches>)
        return caches.rows[batch];
    else
        return caches;
}

#include "relative_prompt.cuh"
#include "relative_decode_mma.cuh"

template <class Caches, bool Int8, bool Mirror>
__global__ void append(Caches caches, Caches staged, const __half* keys, const __half* values,
                       const std::int64_t* lengths, int heads, int tokens, int width) {
    const int batch = blockIdx.y;
    const auto cache = request_cache(caches, batch);
    const int lane = threadIdx.x % 32;
    const auto row = std::int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= std::int64_t(heads) * tokens)
        return;
    const int head = int(row / tokens), token = int(row % tokens);
    const auto slot = (lengths[batch] - tokens + token) % cache.capacity;
    const auto source = (std::int64_t(batch) * heads * tokens + row) * width;
    const auto destination = cache.lane(batch, head) + slot * cache.stride;
    const auto mirror = Mirror ? request_cache(staged, batch) : decltype(cache){};
    if constexpr (Int8) {
        const auto pack = [&](const __half* input, unsigned char* output, unsigned char* duplicate) {
            float maximum = 0.f;
            for (int d = lane; d < width; d += 32)
                maximum = fmaxf(maximum, fabsf(__half2float(input[source + d])));
            maximum = warp_max(maximum);
            const float scale = maximum / 127.f;
            const float reciprocal = maximum > 0.f ? 127.f / maximum : 0.f;
            if (!lane) {
                *reinterpret_cast<float*>(output + destination + width) = scale;
                if constexpr (Mirror)
                    *reinterpret_cast<float*>(duplicate + destination + width) = scale;
            }
            auto* codes = reinterpret_cast<signed char*>(output + destination);
            for (int d = lane; d < width; d += 32) {
                const auto code =
                    static_cast<signed char>(__float2int_rn(__half2float(input[source + d]) * reciprocal));
                codes[d] = code;
                if constexpr (Mirror)
                    reinterpret_cast<signed char*>(duplicate + destination)[d] = code;
            }
            if (lane < 12) {
                output[destination + width + 4 + lane] = 0;
                if constexpr (Mirror)
                    duplicate[destination + width + 4 + lane] = 0;
            }
        };
        pack(keys, cache.keys, mirror.keys);
        pack(values, cache.values, mirror.values);
    } else {
        auto* key_out = reinterpret_cast<__half*>(cache.keys + destination);
        auto* value_out = reinterpret_cast<__half*>(cache.values + destination);
        for (int d = lane; d < width; d += 32) {
            key_out[d] = keys[source + d];
            value_out[d] = values[source + d];
            if constexpr (Mirror) {
                reinterpret_cast<__half*>(mirror.keys + destination)[d] = key_out[d];
                reinterpret_cast<__half*>(mirror.values + destination)[d] = value_out[d];
            }
        }
    }
}

template <class Cache>
void write_cache(Cache cache, const tensor::DenseTensor& key, const tensor::DenseTensor& value,
                 const tensor::DenseTensor& lengths, bool int8, const Cache* mirror = nullptr) {
    constexpr int threads = 128;
    const auto heads = int(key.size(1)), tokens = int(key.size(2)), width = int(key.size(3));
    const dim3 grid{unsigned((std::int64_t(heads) * tokens + 3) / 4), unsigned(key.size(0))};
    const auto stream = current_stream(key.get_device()).stream();
    const auto launch = [&]<bool Int8, bool Mirror>(Cache staged) {
        append<Cache, Int8, Mirror>
            <<<grid, threads, 0, stream>>>(cache, staged, key.data_ptr<__half>(), value.data_ptr<__half>(),
                                           lengths.data_ptr<std::int64_t>(), heads, tokens, width);
    };
    const auto select = [&]<bool Int8>() {
        if (mirror)
            launch.template operator()<Int8, true>(*mirror);
        else
            launch.template operator()<Int8, false>({});
    };
    if (int8)
        select.template operator()<true>();
    else
        select.template operator()<false>();
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int Fragments, int Warps, bool Split, class Cache>
__global__ void attend(const __half* q, Cache caches, const std::int64_t* lengths, BiasView bias, const float* sinks,
                       __half* output, float* partial, float* maxima, float* denominators, int rows, int heads,
                       int kv_heads, int tokens, int width, int extent, int parts, float scale) {
    const int lane = threadIdx.x % 32;
    const auto section = std::int64_t(blockIdx.x) * Warps + threadIdx.x / 32;
    const int row = int(section / parts), part = int(section % parts);
    if (row >= rows)
        return;
    const int batch = row / (tokens * heads);
    const int kv_head = row / tokens % heads / (heads / kv_heads);
    const auto cache = request_cache(caches, batch);
    const auto position = lengths[batch] - tokens + row % tokens;
    const auto begin = position + 1 - cache.window;
    const auto first_visible = begin > 0 ? begin : 0;
    const auto part_length = (position + parts - first_visible) / parts;
    const auto first = first_visible + part * part_length;
    const auto next_part = first + part_length;
    const auto end = next_part < position + 1 ? next_part : position + 1;
    const auto bank = cache.lane(batch, kv_head);
    const auto* query = q + std::int64_t(row) * width;
    const auto* bias_row = bias.row(batch, row / tokens % heads, row % tokens);
    float values[Fragments]{}, result[Fragments]{};
#pragma unroll
    for (int i = 0; i < Fragments; ++i)
        if (const int column = lane + i * 32; column < width)
            values[i] = __half2float(query[column]);
    float maximum = part == 0 ? sinks[row] : -CUDART_INF_F;
    float denominator = part == 0 ? 1.f : 0.f;
    int slot = int(first % cache.capacity);
    for (auto token = first; token < end; ++token) {
        const auto at = bank + std::int64_t(slot) * cache.stride;
        float dot = 0;
#pragma unroll
        for (int i = 0; i < Fragments; ++i)
            if (const int column = lane + i * 32; column < width)
                dot += values[i] * cached_value(cache.keys + at, column, width, cache.int8);
        for (int offset = 16; offset; offset /= 2)
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        const auto distance = position - token;
        float score = __shfl_sync(0xffffffff, dot, 0) * scale;
        if (distance < extent)
            score += bias_row[distance];
        const float next = fmaxf(maximum, score);
        const float prior = expf(maximum - next), weight = expf(score - next);
#pragma unroll
        for (int i = 0; i < Fragments; ++i)
            if (const int column = lane + i * 32; column < width)
                result[i] = result[i] * prior + weight * cached_value(cache.values + at, column, width, cache.int8);
        denominator = denominator * prior + weight;
        maximum = next;
        if (++slot == cache.capacity)
            slot = 0;
    }
    if constexpr (Split) {
        if (!lane) {
            maxima[section] = maximum;
            denominators[section] = denominator;
        }
#pragma unroll
        for (int i = 0; i < Fragments; ++i)
            if (const int column = lane + i * 32; column < width)
                partial[section * width + column] = result[i];
    } else {
        const float inverse = denominator > 0 ? 1.f / denominator : 1.f;
#pragma unroll
        for (int i = 0; i < Fragments; ++i)
            if (const int column = lane + i * 32; column < width)
                output[std::int64_t(row) * width + column] = __float2half_rn(result[i] * inverse);
    }
}

// Grouped split-K follows Xolotl's Inkling decode: lanes compute different
// scores, then switch to value channels while all query heads share each K/V row.
template <int Width, int Group, class Cache>
__global__ void attend_grouped(const __half* q, Cache caches, const std::int64_t* lengths, BiasView bias,
                               const float* sinks, float* partial, float* maxima, float* denominators, int kv_heads,
                               int tokens, int width, int extent, int parts, float scale) {
    const int lane = threadIdx.x, part = blockIdx.x;
    const int time = blockIdx.y % tokens, batch = blockIdx.y / tokens;
    const int head = blockIdx.z;
    const auto cache = request_cache(caches, batch);
    const auto bank = cache.lane(batch, head);
    const auto position = lengths[batch] - tokens + time;
    const auto begin = window_begin(position, cache.window);
    const auto tiles = (position + 32 - begin) / 32;
    const auto first = begin + (part * tiles / parts) * 32;
    const auto tile_end = begin + ((part + 1) * tiles / parts) * 32;
    const auto last = position + 1 < tile_end ? position + 1 : tile_end;
    const auto query_row = (std::int64_t(batch) * kv_heads + head) * Group * tokens + time;
    __shared__ float queries[Group][Width];
    const float* bias_rows[Group];
#pragma unroll
    for (int h = 0; h < Group; ++h)
        bias_rows[h] = bias.row(batch, head * Group + h, time);
    float maximum[Group], mass[Group]{}, value[Group][Width / 32]{};
#pragma unroll
    for (int h = 0; h < Group; ++h) {
        const auto row = query_row + h * tokens;
        maximum[h] = part == 0 ? sinks[row] : -CUDART_INF_F;
        mass[h] = part == 0 ? 1.f : 0.f;
#pragma unroll
        for (int d = 0; d < Width; d += 32)
            queries[h][d + lane] = d + lane < width ? __half2float(q[row * width + d + lane]) : 0.f;
    }
    __syncwarp();
    for (auto base = first; base < last; base += 32) {
        const int count = last - base < 32 ? int(last - base) : 32;
        int slot = int(base % cache.capacity) + lane;
        if (slot >= cache.capacity)
            slot -= cache.capacity;
        float scores[Group]{};
        if (lane < count) {
            const auto* key = reinterpret_cast<const __half*>(cache.keys + bank + std::int64_t(slot) * cache.stride);
#pragma unroll
            for (int d = 0; d < Width; d += 8) {
                if (d >= width)
                    break;
                const auto packed = *reinterpret_cast<const uint4*>(key + d);
                const unsigned pairs[]{packed.x, packed.y, packed.z, packed.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned word = pairs[i];
                    const float lo = __half2float(__ushort_as_half(static_cast<unsigned short>(word)));
                    const float hi = __half2float(__ushort_as_half(static_cast<unsigned short>(word >> 16)));
#pragma unroll
                    for (int h = 0; h < Group; ++h)
                        scores[h] = fmaf(lo, queries[h][d + 2 * i], fmaf(hi, queries[h][d + 2 * i + 1], scores[h]));
                }
            }
        }
        const auto distance = position - base - lane;
        float probability[Group];
#pragma unroll
        for (int h = 0; h < Group; ++h) {
            const float score =
                lane >= count ? -CUDART_INF_F : scores[h] * scale + (distance < extent ? bias_rows[h][distance] : 0.f);
            const float top = fmaxf(maximum[h], warp_max(score));
            const float correction = maximum[h] == -CUDART_INF_F ? 0.f : __expf(maximum[h] - top);
            probability[h] = score == -CUDART_INF_F ? 0.f : __expf(score - top);
            mass[h] = mass[h] * correction + warp_sum(probability[h]);
            maximum[h] = top;
#pragma unroll
            for (int d = 0; d < Width / 32; ++d)
                value[h][d] *= correction;
        }
        const int first_slot = int(base % cache.capacity);
        const auto accumulate = [&](int cell) {
            int value_slot = first_slot + cell;
            if (value_slot >= cache.capacity)
                value_slot -= cache.capacity;
            const auto* v =
                reinterpret_cast<const __half*>(cache.values + bank + std::int64_t(value_slot) * cache.stride);
            float weights[Group];
#pragma unroll
            for (int h = 0; h < Group; ++h)
                weights[h] = __shfl_sync(0xffffffffu, probability[h], cell);
#pragma unroll
            for (int d = 0; d < Width / 32; ++d) {
                const int col = d * 32 + lane;
                if (col >= width)
                    break;
                const float element = __half2float(v[col]);
#pragma unroll
                for (int h = 0; h < Group; ++h)
                    value[h][d] = fmaf(element, weights[h], value[h][d]);
            }
        };
        if (count == 32) {
#pragma unroll 8
            for (int cell = 0; cell < 32; ++cell)
                accumulate(cell);
        } else {
            for (int cell = 0; cell < count; ++cell)
                accumulate(cell);
        }
    }
#pragma unroll
    for (int h = 0; h < Group; ++h) {
        const auto section = (query_row + h * tokens) * parts + part;
        if (lane == 0) {
            maxima[section] = maximum[h];
            denominators[section] = mass[h];
        }
#pragma unroll
        for (int d = 0; d < Width / 32; ++d)
            if (const int col = d * 32 + lane; col < width)
                partial[section * width + col] = value[h][d];
    }
}

template <int MaxParts, bool Parallel = false>
__global__ void combine_attention(const float* partial, const float* maxima, const float* denominators, __half* output,
                                  int parts, int width) {
    __shared__ float factors[MaxParts], denominator;
    const auto begin = std::int64_t(blockIdx.x) * parts;
    if constexpr (Parallel) {
        if (threadIdx.x < 32) {
            const auto lane = int(threadIdx.x);
            float best = -CUDART_INF_F;
            for (int part = lane; part < parts; part += 32)
                best = fmaxf(best, maxima[begin + part]);
            best = warp_max(best);
            float total = 0.f;
            for (int part = lane; part < parts; part += 32) {
                const auto size = denominators[begin + part];
                factors[part] = size == 0.f ? 0.f : __expf(maxima[begin + part] - best);
                total = fmaf(size, factors[part], total);
            }
            total = warp_sum(total);
            if (!lane)
                denominator = total > 0.f ? 1.f / total : 0.f;
        }
    } else if (!threadIdx.x) {
        float best = maxima[begin];
        for (int part = 1; part < parts; ++part)
            best = fmaxf(best, maxima[begin + part]);
        float total = 0.f;
        for (int part = 0; part < parts; ++part) {
            const auto size = denominators[begin + part];
            factors[part] = size == 0.f ? 0.f : expf(maxima[begin + part] - best);
            total += size * factors[part];
        }
        denominator = total > 0.f ? 1.f / total : 0.f;
    }
    __syncthreads();
    const auto column = int(threadIdx.x);
    if (column >= width)
        return;
    float value = 0.f;
    for (int part = 0; part < parts; ++part)
        value += partial[(begin + part) * width + column] * factors[part];
    output[std::int64_t(blockIdx.x) * width + column] = __float2half_rn(value * denominator);
}

bool half_on(const tensor::DenseTensor& tensor, const tensor::DenseTensor& owner) {
    return tensor.device() == owner.device() && tensor.is_contiguous() && tensor.scalar_type() == tensor::kFloat16;
}

bool vector_aligned(const tensor::DenseTensor& tensor) {
    return reinterpret_cast<std::uintptr_t>(tensor.data_ptr()) % alignof(uint4) == 0;
}

template <class Cache>
tensor::DenseTensor launch_attention(const tensor::DenseTensor& q, Cache caches, int kv_heads,
                                     const tensor::DenseTensor& lengths, const tensor::DenseTensor& bias,
                                     const tensor::DenseTensor& sink, std::int64_t window, bool aligned_cache,
                                     bool int8) {
    if (!q.is_cuda() || !half_on(q, q) || q.dim() != 4 || q.size(1) <= 0 || kv_heads <= 0 || q.size(1) % kv_heads ||
        q.size(3) <= 0 || q.size(3) > 512 || window <= 0 || !lengths.is_contiguous() ||
        lengths.scalar_type() != tensor::kInt64 || lengths.numel() != q.size(0) || lengths.device() != q.device() ||
        bias.device() != q.device() || sink.device() != q.device())
        throw std::invalid_argument("invalid relative attention geometry");
    const auto rows = q.numel() / q.size(3), extent = bias.size(-1);
    if (rows <= 0 || rows > INT_MAX || extent <= 0 || extent > INT_MAX || bias.dim() != 4 || bias.stride(3) != 1 ||
        bias.size(0) != q.size(0) || bias.size(1) != q.size(1) || bias.size(2) != q.size(2) ||
        bias.scalar_type() != tensor::kFloat32 || bias.numel() != rows * extent || !sink.is_contiguous() ||
        sink.scalar_type() != tensor::kFloat32 || sink.numel() != rows)
        throw std::invalid_argument("invalid relative attention bias or sinks");
    const auto output = empty_like(q);
    const BiasView biases{bias.data_ptr<float>(), bias.stride(0), bias.stride(1), bias.stride(2)};
    const auto stream = current_stream(q.get_device()).stream();
    const auto width = int(q.size(3));
    const auto tokens = int(q.size(2));
    const auto heads = int(q.size(1));
    const auto batch_heads = q.size(0) * heads;
    const auto group = heads / kv_heads;
    if (tokens >= 16 && width % 16 == 0 && width <= 256 && batch_heads <= 65535 && aligned_cache && vector_aligned(q)) {
        const auto launch_prompt = [&]<int Width, bool Int8>() {
            if (!relative_prompt_available<Width, Cache, Int8>(q.get_device()))
                return false;
            const int shared_heads = Width <= 128 ? std::min(group, 3) : 1;
            const int tile = shared_heads == 1 ? 64 : 32;
            const int subdivisions = (group + shared_heads - 1) / shared_heads;
            const dim3 grid(unsigned((std::int64_t(tokens) + tile - 1) / tile),
                            unsigned(q.size(0) * kv_heads * subdivisions));
            relative_prompt<Width, Cache, Int8><<<grid, tile * 2 * shared_heads, 0, stream>>>(
                q.data_ptr<__half>(), caches, lengths.data_ptr<std::int64_t>(), biases, sink.data_ptr<float>(),
                output.data_ptr<__half>(), heads, kv_heads, shared_heads, tokens, width, int(extent),
                1.f / std::sqrt(float(width)));
            TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
            return true;
        };
        const auto select_width = [&]<bool Int8>() {
            return width <= 64    ? launch_prompt.template operator()<64, Int8>()
                   : width <= 128 ? launch_prompt.template operator()<128, Int8>()
                                  : launch_prompt.template operator()<256, Int8>();
        };
        const bool launched =
            int8 ? select_width.template operator()<true>() : select_width.template operator()<false>();
        if (launched)
            return output;
    }
    const bool try_mma = tokens <= 8 && group <= 8 && width % 16 == 0 && width <= 256 && aligned_cache &&
                         q.size(0) * tokens <= 65535 && kv_heads <= 65535 && window >= 128;
    const auto mma_available = [&]<bool Int8>() {
        return width <= 64    ? relative_decode_mma_available<64, Cache, Int8>(q.get_device())
               : width <= 128 ? relative_decode_mma_available<128, Cache, Int8>(q.get_device())
                              : relative_decode_mma_available<256, Cache, Int8>(q.get_device());
    };
    const bool grouped_mma =
        try_mma && (int8 ? mma_available.template operator()<true>() : mma_available.template operator()<false>());
    // Small query groups amortize a single vectorized K/V load. The vector
    // loads require eight-half alignment in every consecutive cache row.
    const bool grouped = !int8 && tokens <= 8 && group <= 4 && width % 8 == 0 && width <= 256 && aligned_cache &&
                         q.size(0) * tokens <= 65535 && kv_heads <= 65535 && window >= 128;
    const int span = tokens <= 8 ? 64 : 256;
    const bool split = (rows < 128 || tokens <= 8 || std::is_same_v<Cache, IndependentCaches>) && window >= 512;
    const auto parts = grouped_mma ? int(std::min((window + 15) / 16, std::int64_t{max_grouped_parts}))
                       : grouped   ? int(std::min((window + 31) / 32, std::int64_t{max_grouped_parts}))
                       : split     ? int(std::min((window + span - 1) / span, std::int64_t{max_parts}))
                                   : 1;
    tensor::DenseTensor partial, maximum, denominator;
    if (parts > 1) {
        const auto options = q.options().dtype(tensor::kFloat32);
        partial = empty({rows, parts, width}, options);
        maximum = empty({rows, parts}, options);
        denominator = empty({rows, parts}, options);
    }
    if (grouped_mma || grouped) {
        const auto launch_mma = [&]<int Width, bool Int8>() {
            constexpr int warps = Width <= 128 ? 4 : 2;
            const dim3 grid(unsigned((parts + warps - 1) / warps), unsigned(q.size(0) * tokens), unsigned(kv_heads));
            attend_grouped_mma<Width, Cache, Int8><<<grid, warps * 32, 0, stream>>>(
                q.data_ptr<__half>(), caches, lengths.data_ptr<std::int64_t>(), biases, sink.data_ptr<float>(),
                partial.data_ptr<float>(), maximum.data_ptr<float>(), denominator.data_ptr<float>(), kv_heads, group,
                tokens, width, int(extent), parts, 1.f / std::sqrt(float(width)));
        };
        const auto launch = [&]<int Width, int Group>() {
            const dim3 grid(unsigned(parts), unsigned(q.size(0) * tokens), unsigned(kv_heads));
            attend_grouped<Width, Group><<<grid, 32, 0, stream>>>(
                q.data_ptr<__half>(), caches, lengths.data_ptr<std::int64_t>(), biases, sink.data_ptr<float>(),
                partial.data_ptr<float>(), maximum.data_ptr<float>(), denominator.data_ptr<float>(), kv_heads, tokens,
                width, int(extent), parts, 1.f / std::sqrt(float(width)));
        };
        const auto select_width = [&]<int Group>() {
            if (width <= 32)
                launch.template operator()<32, Group>();
            else if (width <= 64)
                launch.template operator()<64, Group>();
            else if (width <= 128)
                launch.template operator()<128, Group>();
            else
                launch.template operator()<256, Group>();
        };
        if (grouped_mma) {
            const auto select_mma = [&]<bool Int8>() {
                if (width <= 64)
                    launch_mma.template operator()<64, Int8>();
                else if (width <= 128)
                    launch_mma.template operator()<128, Int8>();
                else
                    launch_mma.template operator()<256, Int8>();
            };
            if (int8)
                select_mma.template operator()<true>();
            else
                select_mma.template operator()<false>();
        } else if (group == 1)
            select_width.template operator()<1>();
        else if (group == 2)
            select_width.template operator()<2>();
        else if (group == 3)
            select_width.template operator()<3>();
        else
            select_width.template operator()<4>();
        combine_attention<max_grouped_parts, true><<<unsigned(rows), unsigned((width + 31) / 32 * 32), 0, stream>>>(
            partial.data_ptr<float>(), maximum.data_ptr<float>(), denominator.data_ptr<float>(),
            output.data_ptr<__half>(), parts, width);
        TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
        return output;
    }
    const auto launch = [&]<int Fragments, int Warps, bool Split>() {
        attend<Fragments, Warps, Split><<<unsigned((rows * parts + Warps - 1) / Warps), Warps * 32, 0, stream>>>(
            q.data_ptr<__half>(), caches, lengths.data_ptr<std::int64_t>(), biases, sink.data_ptr<float>(),
            output.data_ptr<__half>(), Split ? partial.data_ptr<float>() : nullptr,
            Split ? maximum.data_ptr<float>() : nullptr, Split ? denominator.data_ptr<float>() : nullptr, int(rows),
            int(q.size(1)), kv_heads, tokens, width, int(extent), parts, 1.f / std::sqrt(float(width)));
    };
    const auto dispatch = [&]<int Fragments>() {
        if (parts > 1) {
            if (rows >= 128)
                launch.template operator()<Fragments, 4, true>();
            else
                launch.template operator()<Fragments, 1, true>();
        } else if (rows < 256)
            launch.template operator()<Fragments, 1, false>();
        else
            launch.template operator()<Fragments, 4, false>();
    };
    if (width <= 32)
        dispatch.template operator()<1>();
    else if (width <= 64)
        dispatch.template operator()<2>();
    else if (width <= 128)
        dispatch.template operator()<4>();
    else if (width <= 256)
        dispatch.template operator()<8>();
    else
        dispatch.template operator()<16>();
    if (parts > 1)
        combine_attention<max_parts><<<unsigned(rows), unsigned(width), 0, stream>>>(
            partial.data_ptr<float>(), maximum.data_ptr<float>(), denominator.data_ptr<float>(),
            output.data_ptr<__half>(), parts, width);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

} // namespace

tensor::DenseTensor apply_attention_gate(const tensor::DenseTensor& attention, const tensor::DenseTensor& gate) {
    if (!attention.is_cuda() || !half_on(attention, attention) || attention.dim() != 4 || !gate.is_contiguous() ||
        gate.device() != attention.device() || gate.scalar_type() != tensor::kFloat32 || gate.dim() != 3 ||
        gate.size(0) != attention.size(0) || gate.size(1) != attention.size(2) ||
        gate.size(2) != attention.size(1) * attention.size(3))
        return {};
    const auto count = gate.numel();
    if (count <= 0 || (count - 1) / 256 + 1 > INT_MAX || attention.size(1) * attention.size(2) > INT_MAX ||
        attention.size(3) > INT_MAX)
        return {};
    auto output = empty_like(gate);
    gate_attention_rows<<<unsigned((count - 1) / 256 + 1), 256, 0, current_stream(gate.get_device()).stream()>>>(
        attention.data_ptr<__half>(), gate.data_ptr<float>(), output.data_ptr<float>(), count, int(gate.size(1)),
        int(attention.size(1)), int(attention.size(3)));
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

std::array<tensor::DenseTensor, 4> normalize_attention_projections(std::span<const ProjectionNormalization> projections,
                                                                   const tensor::DenseTensor& positions,
                                                                   float position_floor, float position_alpha) {
    if (projections.empty() || projections.size() > 4)
        return {};
    const auto& first = projections.front().input;
    if (!first.is_cuda() || first.dim() != 4)
        return {};
    const auto batches = first.size(0), tokens = first.size(1);
    if (batches <= 0 || tokens <= 0 || batches * tokens > INT_MAX)
        return {};
    std::array<tensor::DenseTensor, 4> outputs{};
    ProjectionNormBatch views{};
    int64_t rows = 0;
    bool scale = false;
    for (std::size_t i = 0; i < projections.size(); ++i) {
        const auto& [input, weight, limit, clip, half, scaled] = projections[i];
        if (input.device() != first.device() || !input.is_contiguous() || input.scalar_type() != tensor::kFloat32 ||
            input.dim() != 4 || input.size(0) != batches || input.size(1) != tokens || input.size(2) <= 0 ||
            input.size(2) > INT_MAX || input.size(3) <= 0 || input.size(3) > INT_MAX)
            return {};
        const auto heads = input.size(2), width = input.size(3);
        int stride = 0;
        if (weight.defined()) {
            if (weight.device() != first.device() || !weight.is_contiguous() ||
                weight.scalar_type() != tensor::kFloat32 ||
                (weight.dim() != 1 && (weight.dim() != 2 || weight.size(0) != heads)) || weight.size(-1) != width)
                return {};
            stride = weight.dim() == 2 ? int(width) : 0;
        }
        outputs[i] =
            half ? empty({batches, heads, tokens, width}, input.options().dtype(tensor::kFloat16)) : empty_like(input);
        views.tasks[i] = {input.data_ptr<float>(),
                          weight.defined() ? weight.data_ptr<float>() : nullptr,
                          outputs[i].data_ptr(),
                          int(heads),
                          int(width),
                          stride,
                          limit,
                          clip,
                          half,
                          scaled};
        rows = std::max(rows, input.numel() / width);
        scale = scale || scaled;
    }
    if (rows > INT_MAX || (scale && (positions.device() != first.device() || !positions.is_contiguous() ||
                                     positions.scalar_type() != tensor::kInt64 ||
                                     positions.numel() != batches * tokens || position_floor <= 0)))
        return {};
    const auto stream = current_stream(first.get_device()).stream();
    constexpr int threads = 128, warps = threads / 32;
    normalize_projections<<<dim3(unsigned((rows + warps - 1) / warps), unsigned(projections.size())), threads, 0,
                            stream>>>(views, scale ? positions.data_ptr<std::int64_t>() : nullptr, int(tokens),
                                      int(batches * tokens), position_floor, position_alpha);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return outputs;
}

int relative_kv_width(int head_width, tensor::ScalarType storage) {
    if (head_width <= 0 || head_width > 512 || (storage != tensor::kFloat16 && storage != tensor::kUInt8) ||
        (storage == tensor::kUInt8 && head_width % 16 != 0))
        throw std::invalid_argument("invalid relative KV storage geometry");
    return storage == tensor::kUInt8 ? head_width + 16 : head_width;
}

namespace {
bool valid_storage(const tensor::DenseTensor& key, const tensor::DenseTensor& value, const tensor::DenseTensor& owner,
                   int width) {
    if (!key.defined() || !value.defined() || key.dim() != 4 || key.sizes() != value.sizes() ||
        key.scalar_type() != value.scalar_type() || key.device() != value.device() || !key.is_contiguous() ||
        !value.is_contiguous() || key.size(2) <= 0 || key.size(2) > INT_MAX)
        return false;
    if (key.device() != owner.device() &&
        !(key.device().is_cpu() && key.options().pinned() && value.options().pinned()))
        return false;
    return key.size(3) == relative_kv_width(width, key.scalar_type());
}

unsigned char* cache_pointer(const tensor::DenseTensor& tensor) {
    auto* data = const_cast<void*>(static_cast<const void*>(tensor.data_ptr()));
    if (tensor.device().is_cpu()) {
        void* mapped = nullptr;
        TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&mapped, data, 0));
        data = mapped;
    }
    return static_cast<unsigned char*>(data);
}

RelativeCache stage_relative_cache(const RelativeCache& source, tensor::Device device) {
    if (!source.key.device().is_cpu())
        return source;
    const auto options = source.key.options().device(device).pinned_memory(false);
    RelativeCache staging{{}, {}, source.window};
    try {
        staging.key = empty(source.key.sizes(), options);
        staging.value = empty(source.value.sizes(), options);
    } catch (const engine::ResourceExhausted&) {
        return source;
    }
    copy_into(staging.key, source.key, true);
    copy_into(staging.value, source.value, true);
    return staging;
}

SharedCache shared_cache(const tensor::DenseTensor& key, const tensor::DenseTensor& value, int window) {
    return {cache_pointer(key),
            cache_pointer(value),
            int(key.size(2)),
            window,
            int(key.size(1)),
            int(key.size(3) * key.element_size()),
            key.scalar_type() == tensor::kUInt8};
}

bool cache_lengths(const tensor::DenseTensor& lengths, const tensor::DenseTensor& source) {
    return lengths.device() == source.device() && lengths.is_contiguous() && lengths.scalar_type() == tensor::kInt64 &&
           lengths.numel() == source.size(0);
}
} // namespace

void append_relative_kv(const tensor::DenseTensor& key, const tensor::DenseTensor& value,
                        const tensor::DenseTensor& lengths, const RelativeCache& cache) {
    if (!key.is_cuda() || key.dim() != 4 || key.sizes() != value.sizes() || !half_on(key, key) ||
        !half_on(value, key) || !valid_storage(cache.key, cache.value, key, int(key.size(3))) ||
        cache.key.size(0) != key.size(0) || cache.key.size(1) != key.size(1) || key.size(2) <= 0 ||
        key.size(2) > cache.key.size(2) || key.size(0) <= 0 || key.size(0) > 65535 || key.size(1) <= 0 ||
        key.size(1) > INT_MAX || key.size(1) > std::int64_t(INT_MAX) * 4 / key.size(2) || !cache_lengths(lengths, key))
        throw std::invalid_argument("invalid writable relative KV geometry");
    const auto storage = shared_cache(cache.key, cache.value, cache.window);
    write_cache(storage, key, value, lengths, storage.int8);
}

tensor::DenseTensor relative_attention(const tensor::DenseTensor& q, const tensor::DenseTensor& k,
                                       const tensor::DenseTensor& v, const tensor::DenseTensor& lengths,
                                       const tensor::DenseTensor& bias, const tensor::DenseTensor& sink,
                                       std::int64_t window) {
    if (!q.is_cuda() || q.dim() != 4 || q.size(3) <= 0 || q.size(3) > 512 || !valid_storage(k, v, q, int(q.size(3))) ||
        k.size(0) != q.size(0) || window <= 0 || window > k.size(2) || k.size(1) <= 0 || k.size(1) > INT_MAX)
        throw std::invalid_argument("invalid relative attention cache geometry");
    // Prefill tiles and query heads revisit the cache. For decode, stage dense
    // windows to issue bulk DMA reads without copying mostly inactive rows.
    const auto live = RelativeCache{k, v, int(window)};
    const auto backing =
        q.size(2) >= 16 || k.size(2) - window <= window ? stage_relative_cache(live, q.device()) : live;
    const auto storage = shared_cache(backing.key, backing.value, backing.window);
    return launch_attention(q, storage, storage.heads, lengths, bias, sink, window,
                            vector_aligned(backing.key) && vector_aligned(backing.value), storage.int8);
}

tensor::DenseTensor relative_decode(const tensor::DenseTensor& query, const tensor::DenseTensor& key,
                                    const tensor::DenseTensor& value, const tensor::DenseTensor& lengths,
                                    const tensor::DenseTensor& bias, const tensor::DenseTensor& sink,
                                    std::span<const RelativeCache> caches, std::span<const RelativeCache> staged) {
    if (!query.is_cuda() || query.dim() != 4 || key.dim() != 4 || key.size(2) <= 0 || key.size(2) > 65535 ||
        query.size(2) != key.size(2) || query.size(0) != key.size(0) || query.size(3) != key.size(3) ||
        key.sizes() != value.sizes() || !half_on(key, query) || !half_on(value, query) || caches.empty() ||
        caches.size() > max_relative_cache_rows || caches.size() != std::size_t(key.size(0)) || key.size(1) <= 0 ||
        key.size(1) > INT_MAX || key.size(3) <= 0 || key.size(3) > 512 || !cache_lengths(lengths, key))
        throw std::invalid_argument("invalid independent relative attention inputs");
    IndependentCaches storage{};
    int maximum_window = 0;
    bool aligned_cache = true;
    const auto type = caches.front().key.scalar_type();
    for (std::size_t i = 0; i < caches.size(); ++i) {
        const auto& cache = caches[i];
        if (!valid_storage(cache.key, cache.value, key, int(key.size(3))) || cache.key.scalar_type() != type ||
            cache.key.size(0) != 1 || cache.key.size(1) != key.size(1) || cache.window <= 0 ||
            cache.window > cache.key.size(2) || key.size(2) > cache.key.size(2))
            throw std::invalid_argument("invalid independent relative attention cache geometry");
        const auto view = shared_cache(cache.key, cache.value, cache.window);
        storage.rows[i] = {view.keys, view.values, view.capacity, view.window, view.stride, view.int8};
        maximum_window = std::max(maximum_window, cache.window);
        aligned_cache = aligned_cache && vector_aligned(cache.key) && vector_aligned(cache.value);
    }
    IndependentCaches mirror{};
    const bool int8 = type == tensor::kUInt8;
    if (!staged.empty()) {
        if (staged.size() != caches.size())
            throw std::invalid_argument("relative KV staging row count differs");
        for (std::size_t i = 0; i < caches.size(); ++i) {
            const auto& next = staged[i];
            if (!caches[i].key.is_cpu() || next.key.device() != query.device() ||
                !valid_storage(next.key, next.value, query, int(key.size(3))) ||
                next.key.sizes() != caches[i].key.sizes() || next.key.scalar_type() != type)
                throw std::invalid_argument("invalid relative KV staging layout");
            const auto view = shared_cache(next.key, next.value, caches[i].window);
            mirror.rows[i] = {view.keys, view.values, view.capacity, view.window, view.stride, view.int8};
            aligned_cache = aligned_cache && vector_aligned(next.key) && vector_aligned(next.value);
        }
        write_cache(storage, key, value, lengths, int8, &mirror);
        return launch_attention(query, mirror, int(key.size(1)), lengths, bias, sink, maximum_window, aligned_cache,
                                int8);
    }
    write_cache(storage, key, value, lengths, int8);
    std::array<RelativeCache, max_relative_cache_rows> transfers;
    for (std::size_t i = 0; i < caches.size(); ++i) {
        const auto& cache = caches[i];
        if (!cache.key.device().is_cpu() || cache.key.size(2) - cache.window > cache.window)
            continue;
        transfers[i] = stage_relative_cache(cache, key.device());
        const auto view = shared_cache(transfers[i].key, transfers[i].value, cache.window);
        storage.rows[i] = {view.keys, view.values, view.capacity, view.window, view.stride, view.int8};
    }
    return launch_attention(query, storage, int(key.size(1)), lengths, bias, sink, maximum_window, aligned_cache, int8);
}

} // namespace tyloi::cuda::attention
