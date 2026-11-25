#include "attention.h"
#include "engine/backends/cuda/native/tensor/backend.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <math_constants.h>

namespace tyloi::cuda::inkling2 {
namespace {

constexpr int max_parts = 16;

struct SharedCache {
    const __half* keys;
    const __half* values;
    int capacity, window, heads, width;

    __device__ auto lane(int batch, int head) const {
        return (std::int64_t(batch) * heads + head) * capacity * width;
    }
};

struct DecodeCache {
    __half* keys;
    __half* values;
    int capacity, window;

    __device__ auto lane(int, int head, int width) const {
        return std::int64_t(head) * capacity * width;
    }
};

struct IndependentCaches {
    DecodeCache rows[max_decode_rows];
};

__global__ void append(IndependentCaches caches, const __half* keys, const __half* values,
    const std::int64_t* lengths, int heads, int width) {
    const auto cache = caches.rows[blockIdx.y];
    const auto slot = (lengths[blockIdx.y] - 1) % cache.capacity;
    for (auto offset = int(blockIdx.x * blockDim.x + threadIdx.x); offset < heads * width;
            offset += int(gridDim.x * blockDim.x)) {
        const auto source = std::int64_t(blockIdx.y) * heads * width + offset;
        const auto destination = (std::int64_t(offset / width) * cache.capacity + slot) * width + offset % width;
        cache.keys[destination] = keys[source];
        cache.values[destination] = values[source];
    }
}

template<int Fragments, int Warps, bool Split, class Cache>
__global__ void attend(const __half* q, Cache caches, const std::int64_t* lengths,
    const float* bias, const float* sinks, __half* output, float* partial, float* maxima, float* denominators,
    int rows, int heads, int kv_heads, int tokens, int width, int extent, int parts, float scale) {
    const int lane = threadIdx.x % 32;
    const auto section = std::int64_t(blockIdx.x) * Warps + threadIdx.x / 32;
    const int row = int(section / parts), part = int(section % parts);
    if (row >= rows) return;
    const int batch = row / (tokens * heads);
    const int kv_head = row / tokens % heads / (heads / kv_heads);
    const auto cache = [&] {
        if constexpr (std::is_same_v<Cache, IndependentCaches>) return caches.rows[batch];
        else return caches;
    }();
    const auto position = lengths[batch] - tokens + row % tokens;
    const auto begin = position + 1 - cache.window;
    const auto first_visible = begin > 0 ? begin : 0;
    const auto part_length = (position + parts - first_visible) / parts;
    const auto first = first_visible + part * part_length;
    const auto next_part = first + part_length;
    const auto end = next_part < position + 1 ? next_part : position + 1;
    const auto bank = [&] {
        if constexpr (std::is_same_v<Cache, IndependentCaches>) return cache.lane(batch, kv_head, width);
        else return cache.lane(batch, kv_head);
    }();
    const auto* query = q + std::int64_t(row) * width;
    float values[Fragments]{}, result[Fragments]{};
    #pragma unroll
    for (int i = 0; i < Fragments; ++i)
        if (const int column = lane + i * 32; column < width) values[i] = __half2float(query[column]);
    float maximum = part == 0 ? sinks[row] : -CUDART_INF_F;
    float denominator = part == 0 ? 1.f : 0.f;
    int slot = int(first % cache.capacity);
    for (auto token = first; token < end; ++token) {
        const auto at = bank + std::int64_t(slot) * width;
        float dot = 0;
        #pragma unroll
        for (int i = 0; i < Fragments; ++i)
            if (const int column = lane + i * 32; column < width) dot += values[i] * __half2float(cache.keys[at + column]);
        for (int offset = 16; offset; offset /= 2) dot += __shfl_down_sync(0xffffffff, dot, offset);
        const auto distance = position - token;
        float score = __shfl_sync(0xffffffff, dot, 0) * scale;
        if (distance < extent) score += bias[std::int64_t(row) * extent + distance];
        const float next = fmaxf(maximum, score);
        const float prior = expf(maximum - next), weight = expf(score - next);
        #pragma unroll
        for (int i = 0; i < Fragments; ++i)
            if (const int column = lane + i * 32; column < width)
                result[i] = result[i] * prior + weight * __half2float(cache.values[at + column]);
        denominator = denominator * prior + weight;
        maximum = next;
        if (++slot == cache.capacity) slot = 0;
    }
    if constexpr (Split) {
        if (!lane) {
            maxima[section] = maximum;
            denominators[section] = denominator;
        }
        #pragma unroll
        for (int i = 0; i < Fragments; ++i)
            if (const int column = lane + i * 32; column < width) partial[section * width + column] = result[i];
    } else {
        const float inverse = denominator > 0 ? 1.f / denominator : 1.f;
        #pragma unroll
        for (int i = 0; i < Fragments; ++i)
            if (const int column = lane + i * 32; column < width)
                output[std::int64_t(row) * width + column] = __float2half_rn(result[i] * inverse);
    }
}

__global__ void combine_attention(const float* partial, const float* maxima, const float* denominators,
    __half* output, int parts, int width) {
    __shared__ float factors[max_parts], denominator;
    const auto begin = std::int64_t(blockIdx.x) * parts;
    if (!threadIdx.x) {
        float best = maxima[begin];
        for (int part = 1; part < parts; ++part) best = fmaxf(best, maxima[begin + part]);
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
    if (column >= width) return;
    float value = 0.f;
    for (int part = 0; part < parts; ++part)
        value += partial[(begin + part) * width + column] * factors[part];
    output[std::int64_t(blockIdx.x) * width + column] = __float2half_rn(value * denominator);
}

template<class T>
__global__ void situ(const T* input, T* output, std::int64_t elements, std::int64_t width, float beta, float linear_beta) {
    const float inverse = 1 / beta, inverse_linear = linear_beta > 0 ? 1 / linear_beta : 0;
    for (auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < elements;
            i += std::int64_t(gridDim.x) * blockDim.x) {
        const auto offset = i + i / width * width;
        const float gate = float(input[offset]), up = float(input[offset + width]);
        const float gated = beta * tanhf(gate * inverse) / (1.0f + expf(-gate));
        const float linear = linear_beta > 0 ? linear_beta * tanhf(up * inverse_linear) : up;
        output[i] = T(gated * linear);
    }
}

bool half_on(const DenseTensor& tensor, const DenseTensor& owner) {
    return tensor.device() == owner.device() && tensor.is_contiguous() && tensor.scalar_type() == kFloat16;
}

template<class Cache>
DenseTensor launch_attention(const DenseTensor& q, Cache caches, int kv_heads, const DenseTensor& lengths,
        const DenseTensor& bias, const DenseTensor& sink, std::int64_t window) {
    if (!q.is_cuda() || !half_on(q, q) || q.dim() != 4 || q.size(1) <= 0 || kv_heads <= 0 ||
            q.size(1) % kv_heads || q.size(3) <= 0 || q.size(3) > 512 || window <= 0 ||
            !lengths.is_contiguous() || lengths.scalar_type() != kInt64 || lengths.numel() != q.size(0) ||
            lengths.device() != q.device() || bias.device() != q.device() || sink.device() != q.device())
        throw std::invalid_argument("invalid Inkling relative-attention geometry");
    const auto rows = q.numel() / q.size(3), extent = bias.size(-1);
    if (rows <= 0 || rows > INT_MAX || extent <= 0 || extent > INT_MAX ||
            !bias.is_contiguous() || bias.scalar_type() != kFloat32 || bias.numel() != rows * extent ||
            !sink.is_contiguous() || sink.scalar_type() != kFloat32 || sink.numel() != rows)
        throw std::invalid_argument("invalid Inkling attention bias or sinks");
    const auto output = empty_like(q);
    const auto stream = current_stream(q.get_device()).stream();
    const auto width = int(q.size(3));
    const auto tokens = int(q.size(2));
    const auto parts = (rows < 128 || (tokens > 1 && tokens <= 8) || std::is_same_v<Cache, IndependentCaches>) && window >= 512
        ? int(std::min<std::int64_t>((window + 255) / 256, max_parts)) : 1;
    DenseTensor partial, maximum, denominator;
    if (parts > 1) {
        const auto options = q.options().dtype(kFloat32);
        partial = empty({rows, parts, width}, options);
        maximum = empty({rows, parts}, options);
        denominator = empty({rows, parts}, options);
    }
    const auto launch = [&]<int Fragments, int Warps, bool Split>() {
        attend<Fragments, Warps, Split><<<unsigned((rows * parts + Warps - 1) / Warps), Warps * 32, 0, stream>>>(
            q.data_ptr<__half>(), caches, lengths.data_ptr<std::int64_t>(),
            bias.data_ptr<float>(), sink.data_ptr<float>(), output.data_ptr<__half>(),
            Split ? partial.data_ptr<float>() : nullptr, Split ? maximum.data_ptr<float>() : nullptr,
            Split ? denominator.data_ptr<float>() : nullptr, int(rows),
            int(q.size(1)), kv_heads, tokens, width, int(extent), parts,
            1.f / std::sqrt(float(width)));
    };
    const auto dispatch = [&]<int Fragments>() {
        if (parts > 1) {
            if (rows >= 128) launch.template operator()<Fragments, 4, true>();
            else launch.template operator()<Fragments, 1, true>();
        } else if (rows < 256) launch.template operator()<Fragments, 1, false>();
        else launch.template operator()<Fragments, 4, false>();
    };
    if (width <= 32) dispatch.template operator()<1>();
    else if (width <= 64) dispatch.template operator()<2>();
    else if (width <= 128) dispatch.template operator()<4>();
    else if (width <= 256) dispatch.template operator()<8>();
    else dispatch.template operator()<16>();
    if (parts > 1)
        combine_attention<<<unsigned(rows), unsigned(width), 0, stream>>>(
            partial.data_ptr<float>(), maximum.data_ptr<float>(), denominator.data_ptr<float>(),
            output.data_ptr<__half>(), parts, width);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

} // namespace

DenseTensor relative_attention(const DenseTensor& q, const DenseTensor& k, const DenseTensor& v,
        const DenseTensor& lengths, const DenseTensor& bias, const DenseTensor& sink, std::int64_t window) {
    if (!half_on(k, q) || !half_on(v, q) || k.dim() != 4 || q.dim() != 4 ||
            k.sizes() != v.sizes() || q.size(0) != k.size(0) || q.size(3) != k.size(3) ||
            window <= 0 || window > k.size(2) || k.size(2) > INT_MAX)
        throw std::invalid_argument("invalid Inkling relative-attention cache geometry");
    return launch_attention(q, SharedCache{k.data_ptr<__half>(), v.data_ptr<__half>(),
        int(k.size(2)), int(window), int(k.size(1)), int(q.size(3))}, int(k.size(1)), lengths, bias, sink, window);
}

DenseTensor relative_decode(const DenseTensor& query, const DenseTensor& key, const DenseTensor& value,
        const DenseTensor& lengths, const DenseTensor& bias, const DenseTensor& sink,
        std::span<const RelativeCache> caches) {
    if (query.dim() != 4 || key.dim() != 4 || query.size(2) != 1 || key.size(2) != 1 ||
            query.size(0) != key.size(0) || query.size(3) != key.size(3) || key.sizes() != value.sizes() ||
            !half_on(key, query) || !half_on(value, query) || caches.empty() || caches.size() > max_decode_rows ||
            caches.size() != std::size_t(key.size(0)) || key.size(1) <= 0 || key.size(3) <= 0 ||
            key.size(1) > INT_MAX / key.size(3) || lengths.scalar_type() != kInt64 || lengths.device() != query.device() ||
            !lengths.is_contiguous() || lengths.numel() != key.size(0))
        throw std::invalid_argument("invalid Inkling independent attention inputs");
    IndependentCaches storage{};
    int maximum_window = 0;
    for (std::size_t i = 0; i < caches.size(); ++i) {
        const auto& cache = caches[i];
        if (!half_on(cache.key, query) || !half_on(cache.value, query) ||
                cache.key.dim() != 4 || cache.key.sizes() != cache.value.sizes() ||
                cache.key.size(0) != 1 || cache.key.size(1) != key.size(1) || cache.key.size(3) != key.size(3) ||
                cache.window <= 0 || cache.window > cache.key.size(2) || cache.key.size(2) > INT_MAX)
            throw std::invalid_argument("invalid Inkling independent attention cache geometry");
        storage.rows[i] = {static_cast<__half*>(cache.key.data_ptr()), static_cast<__half*>(cache.value.data_ptr()),
            int(cache.key.size(2)), cache.window};
        maximum_window = std::max(maximum_window, cache.window);
    }
    const auto stream = current_stream(query.get_device()).stream();
    constexpr int threads = 256;
    const auto width = int(key.size(3)), heads = int(key.size(1));
    const auto blocks = (width * heads - 1) / threads + 1;
    append<<<dim3(unsigned(blocks), unsigned(caches.size())), threads, 0, stream>>>(storage,
        key.data_ptr<__half>(), value.data_ptr<__half>(), lengths.data_ptr<std::int64_t>(), heads, width);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return launch_attention(query, storage, heads, lengths, bias, sink, maximum_window);
}

DenseTensor situ_gate_up(const DenseTensor& gate_up, float beta, float linear_beta) {
    const auto type = gate_up.scalar_type();
    if (!gate_up.is_cuda() || !gate_up.is_contiguous() || gate_up.dim() < 2 ||
            gate_up.size(-1) <= 0 || gate_up.size(-1) % 2 ||
            (type != kFloat32 && type != kFloat16) || beta <= 0 || !std::isfinite(beta) ||
            linear_beta < 0 || !std::isfinite(linear_beta))
        throw std::invalid_argument("invalid Inkling SiTU activation");
    auto shape = gate_up.sizes().vec();
    const auto width = shape.back() /= 2;
    const auto output = empty(shape, gate_up.options());
    const auto elements = output.numel();
    if (!elements) return output;
    const auto blocks = int(std::min<std::int64_t>((elements - 1) / 256 + 1, 65535));
    const auto stream = current_stream(gate_up.get_device()).stream();
    if (type == kFloat32)
        situ<<<blocks, 256, 0, stream>>>(gate_up.data_ptr<float>(), output.data_ptr<float>(), elements, width, beta, linear_beta);
    else
        situ<<<blocks, 256, 0, stream>>>(gate_up.data_ptr<__half>(), output.data_ptr<__half>(), elements, width, beta, linear_beta);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

} // namespace tyloi::cuda::inkling2
