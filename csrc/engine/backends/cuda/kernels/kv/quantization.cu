#include "env.h"
#include "engine/config.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include <stdexcept>
#include <string>
#include <math_constants.h>
#include <cuda_fp16.h>
#include "../../ops/attention/kv/quantization.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

namespace tyloi::cuda {
namespace {
int rotation_width(int dimension) {
    if (!(dimension > 0 && dimension <= 1024))
        throw std::runtime_error("unsupported TurboQuant KV head dimension");
    int width = 1;
    while (width < dimension)
        width *= 2;
    return width;
}
bool valid_bits(double b) { return b == 0 || b == 2 || b == 2.5 || b == 3 || b == 3.5 || b == 4 || b == 6 || b == 8; }
struct Tables {
    ::tyloi::DenseTensor centers, signs;
};
struct TableCache {
    std::mutex mutex;
    std::map<std::tuple<int, int, bool>, Tables> values;
};
Tables tables(int width, int bits, bool value, const ::tyloi::Device& device) {
    static const auto owner = std::make_shared<const int>(0);
    int ordinal = 0;
    TYLOINFER_CUDA_CHECK(cudaGetDevice(&ordinal));
    auto cache = Executor::current().operator_resources().get<TableCache>(
        owner, ordinal, [] { return std::make_shared<TableCache>(); });
    std::lock_guard guard(cache->mutex);
    auto& cached = cache->values;
    const auto key = std::make_tuple(width, bits, value);
    if (auto found = cached.find(key); found != cached.end())
        return found->second;
    // Same deterministic sphere codebook and signed Hadamard rotation as Metal v1.
    constexpr int grid = 32768;
    const int levels = 1 << bits;
    std::vector<double> points(grid), weights(grid), cumulative(grid);
    double total = 0;
    for (int i = 0; i < grid; ++i) {
        const double x = -1.0 + 1e-6 + (2.0 - 2e-6) * i / (grid - 1);
        points[i] = x;
        weights[i] = std::pow(1.0 - x * x, (width - 3) / 2.0);
        cumulative[i] = total += weights[i];
    }
    std::vector<float> centers(levels), signs(width);
    for (int i = 0; i < levels; ++i) {
        const auto at = std::lower_bound(cumulative.begin(), cumulative.end(), total * (i + 0.5) / levels);
        centers[i] = float(points[std::min(grid - 1, int(at - cumulative.begin()))]);
    }
    for (int iteration = 0; iteration < 100; ++iteration) {
        std::vector<double> sums(levels, 0), masses(levels, 0);
        int cell = 0;
        for (int i = 0; i < grid; ++i) {
            while (cell + 1 < levels && points[i] > (centers[cell] + centers[cell + 1]) * 0.5)
                ++cell;
            sums[cell] += points[i] * weights[i];
            masses[cell] += weights[i];
        }
        double change = 0;
        for (int i = 0; i < levels; ++i)
            if (masses[i] > 0) {
                const float next = float(sums[i] / masses[i]);
                change = std::max(change, std::abs(double(next - centers[i])));
                centers[i] = next;
            }
        if (change < 1e-6)
            break;
    }
    uint32_t state = 0x6d2b79f5u ^ uint32_t(width * 7919 + (value ? 1 : 0));
    for (auto& sign : signs) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        sign = state & 1 ? 1.f : -1.f;
    }
    const auto copy = [&](const std::vector<float>& source) {
        auto cpu = ::tyloi::cuda::empty({int64_t(source.size())},
                                        ::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kFloat32));
        std::copy(source.begin(), source.end(), cpu.data_ptr<float>());
        return cpu.to(device);
    };
    const ResidentAllocationScope resident;
    Tables result{copy(centers), copy(signs)};
    // A cached table can be reused by a different execution stream.
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_get_current_cuda_stream()));
    cached.emplace(key, result);
    return result;
}
__device__ float hadamard_value(float value, float* work, int width) {
    const int lane = threadIdx.x;
    const unsigned active = __activemask();
    for (int stride = 1; stride < min(width, 32); stride *= 2) {
        const float other = __shfl_xor_sync(active, value, stride);
        value = lane & stride ? other - value : value + other;
    }
    for (int stride = 32; stride < width; stride *= 2) {
        work[lane] = value;
        __syncthreads();
        const float other = work[lane ^ stride];
        __syncthreads();
        value = lane & stride ? other - value : value + other;
    }
    return value;
}
template <class Input>
__global__ void encode_kernel(const Input* input, uint32_t* out, const float* centers, const float* signs, int d, int w,
                              int bits, int packed, int input_stride, int output_stride) {
    const int lane = threadIdx.x, row = blockIdx.x;
    __shared__ float work[1024], norms[1024];
    __shared__ uint32_t codes[1024];
    const float x = lane < d ? float(input[int64_t(row) * input_stride + lane]) : 0.f;
    norms[lane] = x * x;
    __syncthreads();
    for (int stride = w / 2; stride; stride /= 2) {
        if (lane < stride)
            norms[lane] += norms[lane + stride];
        __syncthreads();
    }
    const float norm = sqrtf(norms[0]);
    const float transformed = hadamard_value(x * signs[lane], work, w);
    const float rotated = norm > 0 ? transformed / (norm * sqrtf(float(w))) : 0.f;
    int lo = 0, hi = (1 << bits) - 1;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (rotated > (centers[mid] + centers[mid + 1]) * 0.5f)
            lo = mid + 1;
        else
            hi = mid;
    }
    codes[lane] = lo;
    __syncthreads();
    auto* dest = out + int64_t(row) * output_stride;
    if (lane == 0)
        dest[0] = __float_as_uint(norm);
    for (int word = lane; word < packed - 1; word += w) {
        uint32_t result = 0;
        for (int bit = 0; bit < 32; ++bit) {
            const int offset = word * 32 + bit;
            if (offset < w * bits)
                result |= ((codes[offset / bits] >> (offset % bits)) & 1u) << bit;
        }
        dest[1 + word] = result;
    }
}
__device__ float code(const uint32_t* row, int d, int bits, const float* centers) {
    const int offset = d * bits, shift = offset % 32;
    uint32_t value = row[1 + offset / 32] >> shift;
    if (shift + bits > 32)
        value |= row[2 + offset / 32] << (32 - shift);
    return centers[value & ((1u << bits) - 1)];
}
template <class Output>
__device__ void decode_row(const uint32_t* source, Output* out, const float* centers, const float* signs, float* work,
                           int d, int w, int bits) {
    const int lane = threadIdx.x;
    const float transformed = hadamard_value(source ? code(source, lane, bits, centers) : 0.f, work, w);
    if (lane < d)
        out[lane] = Output(transformed * signs[lane] * (source ? __uint_as_float(source[0]) : 0.f) / sqrtf(float(w)));
}
template <class Output>
__global__ void decode_kernel(const uint32_t* input, Output* out, const float* centers, const float* signs, int d,
                              int w, int bits, int input_stride, int output_stride, int capacity = 0,
                              const int32_t* lengths = nullptr) {
    const int lane = threadIdx.x, row = blockIdx.x;
    if (lengths) {
        const auto index = row % capacity;
        if (index >= lengths[row / capacity]) {
            // Masked attention lanes can still gather their row zero.
            if (index == 0 && lane < d)
                out[int64_t(row) * output_stride + lane] = Output(0.0f);
            return;
        }
    }
    __shared__ float work[1024];
    decode_row(input + int64_t(row) * input_stride, out + int64_t(row) * output_stride, centers, signs, work, d, w,
               bits);
}
struct CacheView {
    const uint32_t* data;
    int64_t batch_stride, head_stride, token_stride;
    const int64_t* chunks = nullptr;
    const int32_t* table = nullptr;
    int table_width = 0, page_size = 0, chunk_pages = 0, heads = 0, packed = 0;
    const uint32_t* hot_data = nullptr;
    const int32_t* hot_mapping = nullptr;
    int64_t hot_cells = 0, cold_cells = 0;
    const int32_t* cold_mapping = nullptr;
    template <bool use_hot = false> __device__ const uint32_t* row(int batch, int head, int token) const {
        if constexpr (use_hot) {
            const int slot = hot_mapping[token];
            if (slot >= 0)
                return hot_data + (int64_t(head) * hot_cells + slot) * token_stride;
            if (cold_mapping)
                return data + (int64_t(head) * cold_cells + cold_mapping[token]) * token_stride;
        }
        if (!page_size)
            return data + int64_t(batch) * batch_stride + int64_t(head) * head_stride + int64_t(token) * token_stride;
        const int physical = table[int64_t(batch) * table_width + token / page_size];
        if (physical < 0)
            return nullptr;
        auto* base = reinterpret_cast<const uint32_t*>(chunks[physical / chunk_pages]);
        return base + ((int64_t(physical % chunk_pages) * heads + head) * page_size + token % page_size) * packed;
    }
};
template <class Output>
__global__ void decode_paged_kernel(CacheView cache, Output* out, const float* centers, const float* signs, int d,
                                    int w, int bits, int length) {
    const int row = blockIdx.x;
    const auto* source = cache.row(row / (cache.heads * length), (row / length) % cache.heads, row % length);
    __shared__ float work[1024];
    decode_row(source, out + int64_t(row) * d, centers, signs, work, d, w, bits);
}
__global__ void paged_write_kernel(CacheView view, const uint32_t* source, const int64_t* positions, int tokens,
                                   int position_batches) {
    const int row = blockIdx.x, token = row % tokens, head = (row / tokens) % view.heads,
              batch = row / (tokens * view.heads);
    const int64_t pos = positions[(position_batches ? int64_t(batch) * tokens : 0) + token];
    if (pos < 0 || pos >= int64_t(view.table_width) * view.page_size)
        return;
    auto* dest = const_cast<uint32_t*>(view.row(batch, head, int(pos)));
    if (dest)
        for (int i = threadIdx.x; i < view.packed; i += blockDim.x)
            dest[i] = source[int64_t(row) * view.packed + i];
}
__device__ float warp_sum(float x) {
    for (int i = 16; i; i /= 2)
        x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}
__device__ float warp_max(float x) {
    for (int i = 16; i; i /= 2)
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, i));
    return x;
}
template <int W, bool use_hot = false, int Bits = 0>
__global__ void attention_kernel(const float* query, CacheView keys, CacheView values, const float* kc, const float* vc,
                                 const float* signs, const int32_t* selected, const int64_t* positions,
                                 const int64_t* lengths, const float* mask, int mask_width, float* partial,
                                 float* stats, int heads, int kv_heads, int tokens, int d, int capacity, int slots,
                                 int parts, int span, int offset, int position_batches, int bk, int bv, float scale) {
    constexpr int SG = 4, TILE = W <= 256 ? 8 : W <= 512 ? 4 : 2, N = (W + 31) / 32;
    constexpr int ROW_WARPS = TILE < SG ? SG / TILE : 1, LOAD_ROWS = SG / ROW_WARPS;
    const int lane = threadIdx.x % 32, sg = threadIdx.x / 32;
    const int part = blockIdx.x, group = blockIdx.y, bt = blockIdx.z, batch = bt / tokens, token = bt % tokens;
    const int gqa = heads / kv_heads, groups = (gqa + SG - 1) / SG, kh = group / groups,
              local = (group % groups) * SG + sg, head = kh * gqa + local;
    const bool active = local < gqa;
    const int boundary =
        positions ? int(positions[(position_batches ? int64_t(batch) * tokens : 0) + token]) : offset + token;
    const int visible = min(capacity, min(boundary + 1, lengths ? int(lengths[batch]) : capacity));
    const int64_t qrow = (int64_t(batch) * heads + head) * tokens + token;
    __shared__ float kt[TILE * W], vt[TILE * W];
    __shared__ int ids[TILE];
    float q[N], acc[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        int dim = lane + i * 32;
        q[i] = active && dim < d ? query[qrow * d + dim] * signs[dim] : 0.f;
        acc[i] = 0.f;
    }
    for (int stride = 1; stride < min(W, 32); stride *= 2)
        for (int i = 0; i < N; ++i) {
            float other = __shfl_xor_sync(0xffffffff, q[i], stride);
            q[i] = lane & stride ? other - q[i] : q[i] + other;
        }
    for (int stride = 1; stride < N; stride *= 2) {
        float next[N];
        for (int i = 0; i < N; ++i) {
            float a = q[i & ~stride], b = q[i | stride];
            next[i] = i & stride ? a - b : a + b;
        }
        for (int i = 0; i < N; ++i)
            q[i] = next[i];
    }
    for (int i = 0; i < N; ++i)
        q[i] *= rsqrtf(float(W));
    float maximum = -CUDART_INF_F, mass = 0;
    const int end = selected ? slots : ::min(slots, ::max(0, visible));
    int first = part * span, last = min((part + 1) * span, end);
    if (!selected) {
        // Positions and row lengths change during graph replay. Distribute
        // visible tiles instead of assigning work to unused cache capacity.
        const int tiles = int((int64_t(end) + TILE - 1) / TILE);
        const int each = tiles / parts, extra = tiles % parts;
        const int64_t begin_tile = int64_t(part) * each + min(part, extra);
        first = int(min(int64_t(end), begin_tile * TILE));
        last = int(min(int64_t(end), (begin_tile + each + int(part < extra)) * TILE));
    }
    for (int start = first; start < last; start += TILE) {
        for (int j = sg % LOAD_ROWS; j < TILE; j += LOAD_ROWS) {
            unsigned long long key_address = 0, value_address = 0;
            float key_norm = 0, value_norm = 0;
            if (lane == 0) {
                const int slot = start + j;
                const int id = slot < last ? (selected ? selected[int64_t(bt) * slots + slot] : slot) : -1;
                bool valid = id >= 0 && id < visible;
                if (valid && mask)
                    valid = mask[int64_t(batch) * mask_width + id] != 0;
                const auto* kr = valid ? keys.row<use_hot>(batch, kh, id) : nullptr;
                const auto* vr = valid ? values.row<use_hot>(batch, kh, id) : nullptr;
                valid = valid && kr && vr;
                if (sg < LOAD_ROWS)
                    ids[j] = valid ? id : -1;
                if (valid) {
                    key_address = reinterpret_cast<unsigned long long>(kr);
                    value_address = reinterpret_cast<unsigned long long>(vr);
                    key_norm = __uint_as_float(kr[0]);
                    value_norm = __uint_as_float(vr[0]);
                }
            }
            // All coordinates in a warp share the same physical cache row.
            const auto* kr = reinterpret_cast<const uint32_t*>(__shfl_sync(0xffffffff, key_address, 0));
            const auto* vr = reinterpret_cast<const uint32_t*>(__shfl_sync(0xffffffff, value_address, 0));
            key_norm = __shfl_sync(0xffffffff, key_norm, 0);
            value_norm = __shfl_sync(0xffffffff, value_norm, 0);
            for (int dim = lane + (sg / LOAD_ROWS) * 32; dim < W; dim += 32 * ROW_WARPS) {
                kt[j * W + dim] = kr ? key_norm * code(kr, dim, Bits ? Bits : bk, kc) : 0.f;
                vt[j * W + dim] = vr ? value_norm * code(vr, dim, Bits ? Bits : bv, vc) : 0.f;
            }
        }
        __syncthreads();
        float scores[TILE], weights[TILE], top = maximum;
        for (int j = 0; j < TILE; ++j) {
            float score = 0;
            for (int i = 0; i < N; ++i)
                if (lane + i * 32 < W)
                    score += q[i] * kt[j * W + lane + i * 32];
            score = warp_sum(score);
            scores[j] = ids[j] >= 0 ? score * scale : -CUDART_INF_F;
            top = fmaxf(top, scores[j]);
        }
        const float factor = ::isfinite(maximum) ? expf(maximum - top) : 0.f;
        mass *= factor;
        for (int j = 0; j < TILE; ++j) {
            weights[j] = ::isfinite(scores[j]) ? expf(scores[j] - top) : 0.f;
            mass += weights[j];
        }
        maximum = top;
        for (int i = 0; i < N; ++i) {
            acc[i] *= factor;
            if (lane + i * 32 < W)
                for (int j = 0; j < TILE; ++j)
                    acc[i] += weights[j] * vt[j * W + lane + i * 32];
        }
        __syncthreads();
    }
    if (active) {
        const int64_t row = qrow * parts + part;
        for (int i = 0; i < N; ++i)
            if (lane + i * 32 < W)
                partial[row * W + lane + i * 32] = acc[i];
        if (lane == 0) {
            stats[row * 2] = maximum;
            stats[row * 2 + 1] = mass;
        }
    }
}
__global__ void attention_output(const float* partial, const float* stats, const float* signs, float* out, int w, int d,
                                 int parts, int heads, int tokens) {
    const int lane = threadIdx.x, row = blockIdx.x;
    __shared__ float factors[128], norm, work[1024];
    if (lane < 32) {
        float top = -CUDART_INF_F;
        for (int i = lane; i < parts; i += 32)
            top = fmaxf(top, stats[(int64_t(row) * parts + i) * 2]);
        top = warp_max(top);
        float mass = 0;
        for (int i = lane; i < parts; i += 32) {
            int64_t at = (int64_t(row) * parts + i) * 2;
            float f = ::isfinite(stats[at]) ? expf(stats[at] - top) : 0.f;
            factors[i] = f;
            mass += f * stats[at + 1];
        }
        mass = warp_sum(mass);
        if (lane == 0)
            norm = mass;
    }
    __syncthreads();
    float x = 0;
    if (lane < w)
        for (int i = 0; i < parts; ++i)
            x += factors[i] * partial[(int64_t(row) * parts + i) * w + lane];
    x = hadamard_value(norm > 0 ? x / norm : 0.f, work, w);
    const int token = row % tokens, head = (row / tokens) % heads, batch = row / (tokens * heads);
    if (lane < d)
        out[((int64_t(batch) * tokens + token) * heads + head) * d + lane] = x * signs[lane] * rsqrtf(float(w));
}
CacheView view(const ::tyloi::DenseTensor& data, const ::tyloi::DenseTensor& chunks, const QuantizedKvPages& pages,
               int packed) {
    CacheView result{};
    result.packed = packed;
    if (pages.enabled()) {
        result.chunks = chunks.data_ptr<int64_t>();
        result.table = pages.table.data_ptr<int32_t>();
        result.table_width = int(pages.table.size(1));
        result.page_size = pages.page_size;
        result.chunk_pages = pages.pages_per_chunk;
        result.heads = pages.heads;
    } else {
        if (!(data.is_cuda() && data.dim() == 4 && data.scalar_type() == ::tyloi::kInt32 && data.size(3) == packed &&
              data.stride(3) == 1))
            throw std::runtime_error("invalid packed KV layout");
        result.data = reinterpret_cast<const uint32_t*>(data.data_ptr());
        result.batch_stride = data.stride(0);
        result.head_stride = data.stride(1);
        result.token_stride = data.stride(2);
    }
    return result;
}
} // namespace

tyloi::state::KvQuantization cuda_kv_quantization() { return tyloi::engine::kv_quantization(); }
int cuda_kv_packed_width(int d, int bits) {
    if (!(bits >= 2 && bits <= 8))
        throw std::runtime_error("invalid TurboQuant component bits");
    return 1 + (rotation_width(d) * bits + 31) / 32;
}
std::string cuda_kv_quantization_tag() { return tyloi::engine::kv_quantization_tag(); }
::tyloi::DenseTensor cuda_kv_encode(const ::tyloi::DenseTensor& source, int bits, bool value) {
    if (!(source.is_cuda() && source.dim() > 0))
        throw std::runtime_error("TurboQuant requires a CUDA tensor");
    MfqCudaGuard guard(source.get_device());
    const int d = int(source.size(-1)), w = rotation_width(d), p = cuda_kv_packed_width(d, bits);
    auto input = source.to(::tyloi::kFloat32).contiguous();
    auto shape = source.sizes().vec();
    shape.back() = p;
    auto output = ::tyloi::cuda::empty(shape, source.options().dtype(::tyloi::kInt32));
    const auto rows = input.numel() / d;
    if (!(rows <= std::numeric_limits<int>::max()))
        throw std::runtime_error("TurboQuant encode grid overflow");
    auto table = tables(w, bits, value, source.device());
    if (rows)
        encode_kernel<<<unsigned(rows), w, 0, mfq_get_current_cuda_stream()>>>(
            input.data_ptr<float>(), reinterpret_cast<uint32_t*>(output.data_ptr()), table.centers.data_ptr<float>(),
            table.signs.data_ptr<float>(), d, w, bits, p, d, p);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
::tyloi::DenseTensor cuda_kv_decode(const ::tyloi::DenseTensor& source, int d, int bits, bool value,
                                    ::tyloi::ScalarType dtype) {
    const int w = rotation_width(d), p = cuda_kv_packed_width(d, bits);
    if (!(source.is_cuda() && source.dim() > 0 && source.scalar_type() == ::tyloi::kInt32 && source.size(-1) == p))
        throw std::runtime_error("invalid packed TurboQuant tensor");
    MfqCudaGuard guard(source.get_device());
    auto input = source.contiguous();
    auto shape = source.sizes().vec();
    shape.back() = d;
    auto output = ::tyloi::cuda::empty(shape, source.options().dtype(::tyloi::kFloat32));
    const auto rows = source.numel() / p;
    if (!(rows <= std::numeric_limits<int>::max()))
        throw std::runtime_error("TurboQuant decode grid overflow");
    auto table = tables(w, bits, value, source.device());
    if (rows)
        decode_kernel<<<unsigned(rows), w, 0, mfq_get_current_cuda_stream()>>>(
            reinterpret_cast<const uint32_t*>(input.data_ptr()), output.data_ptr<float>(),
            table.centers.data_ptr<float>(), table.signs.data_ptr<float>(), d, w, bits, p, d);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output.to(dtype);
}
DenseTensor cuda_kv_decode_paged(const QuantizedKvPages& pages, int batch, int length, int d, int bits, bool value,
                                 ScalarType dtype) {
    const int w = rotation_width(d), packed = cuda_kv_packed_width(d, bits);
    if (!(pages.enabled() && pages.pages_per_chunk > 0 && pages.heads > 0 && batch > 0 && length > 0 &&
          pages.table.is_cuda() && pages.table.scalar_type() == kInt32 && pages.table.dim() == 2 &&
          pages.table.is_contiguous() && pages.table.size(0) >= batch &&
          int64_t(length) <= pages.table.size(1) * pages.page_size && pages.keys.is_cuda() && pages.values.is_cuda() &&
          pages.keys.scalar_type() == kInt64 && pages.values.scalar_type() == kInt64 && pages.keys.is_contiguous() &&
          pages.values.is_contiguous() && pages.keys.device() == pages.table.device() &&
          pages.values.device() == pages.table.device() && pages.keys.numel() == pages.values.numel() &&
          pages.keys.numel() > 0 && (dtype == kFloat16 || dtype == kFloat32)))
        throw std::runtime_error("invalid paged TurboQuant decode geometry");
    const int64_t rows = int64_t(batch) * pages.heads * length;
    if (rows > std::numeric_limits<int>::max())
        throw std::runtime_error("TurboQuant decode grid overflow");
    MfqCudaGuard guard(pages.table.get_device());
    auto result = ::tyloi::cuda::empty({batch, pages.heads, length, d}, pages.table.options().dtype(dtype));
    const auto table = tables(w, bits, value, pages.table.device());
    const auto cache = view({}, value ? pages.values : pages.keys, pages, packed);
    if (dtype == kFloat16)
        decode_paged_kernel<<<unsigned(rows), w, 0, mfq_get_current_cuda_stream()>>>(
            cache, reinterpret_cast<__half*>(result.data_ptr()), table.centers.data_ptr<float>(),
            table.signs.data_ptr<float>(), d, w, bits, length);
    else
        decode_paged_kernel<<<unsigned(rows), w, 0, mfq_get_current_cuda_stream()>>>(
            cache, result.data_ptr<float>(), table.centers.data_ptr<float>(), table.signs.data_ptr<float>(), d, w, bits,
            length);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}
DenseTensor cuda_kv_encode_latent(const DenseTensor& source, int latent, int rotary, int bits) {
    if (!source.is_cuda() || source.dim() < 2 || source.scalar_type() != kFloat16 || !source.is_contiguous() ||
        source.size(-1) != int64_t(latent) + rotary)
        throw std::invalid_argument("invalid latent KV input");
    const auto latent_words = cuda_kv_packed_width(latent, bits);
    const auto rotary_words = cuda_kv_packed_width(rotary, bits);
    const auto width = latent + rotary, packed = latent_words + rotary_words;
    const auto rows = source.numel() / width;
    if (rows > std::numeric_limits<int>::max())
        throw std::overflow_error("latent KV encode grid overflow");
    MfqCudaGuard guard(source.get_device());
    auto shape = source.sizes().vec();
    shape.back() = packed;
    auto output = cuda::empty(shape, source.options().dtype(kInt32));
    const auto launch = [&](int dim, int words, int input_offset, int output_offset) {
        const int rotation = rotation_width(dim);
        const auto table = tables(rotation, bits, false, source.device());
        encode_kernel<<<unsigned(rows), rotation, 0, mfq_get_current_cuda_stream()>>>(
            source.data_ptr<__half>() + input_offset, output.data_ptr<uint32_t>() + output_offset,
            table.centers.data_ptr<float>(), table.signs.data_ptr<float>(), dim, rotation, bits, words, width, packed);
        TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (rows) {
        launch(latent, latent_words, 0, 0);
        launch(rotary, rotary_words, latent, latent_words);
    }
    return output;
}

DenseTensor cuda_kv_decode_latent(const DenseTensor& source, int latent, int rotary, int bits,
                                  const DenseTensor& lengths) {
    const auto latent_words = cuda_kv_packed_width(latent, bits);
    const auto packed = latent_words + cuda_kv_packed_width(rotary, bits);
    if (!source.is_cuda() || source.dim() < 2 || source.scalar_type() != kInt32 || !source.is_contiguous() ||
        source.size(-1) != packed)
        throw std::invalid_argument("invalid packed latent KV input");
    const auto rows = source.numel() / packed;
    if (rows > std::numeric_limits<int>::max())
        throw std::overflow_error("latent KV decode grid overflow");
    const bool bounded = lengths.defined();
    if (bounded && (source.dim() != 3 || source.size(1) > std::numeric_limits<int>::max() ||
                    lengths.device() != source.device() || lengths.scalar_type() != kInt32 ||
                    !lengths.is_contiguous() || lengths.dim() != 1 || lengths.size(0) != source.size(0)))
        throw std::invalid_argument("invalid latent KV row lengths");
    MfqCudaGuard guard(source.get_device());
    const auto width = latent + rotary;
    auto shape = source.sizes().vec();
    shape.back() = width;
    auto output = cuda::empty(shape, source.options().dtype(kFloat16));
    const auto launch = [&](int dim, int input_offset, int output_offset) {
        const int rotation = rotation_width(dim);
        const auto table = tables(rotation, bits, false, source.device());
        decode_kernel<<<unsigned(rows), rotation, 0, mfq_get_current_cuda_stream()>>>(
            source.data_ptr<uint32_t>() + input_offset, output.data_ptr<__half>() + output_offset,
            table.centers.data_ptr<float>(), table.signs.data_ptr<float>(), dim, rotation, bits, packed, width,
            bounded ? int(source.size(1)) : 0, bounded ? lengths.data_ptr<int32_t>() : nullptr);
        TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (rows) {
        launch(latent, 0, 0);
        launch(rotary, latent_words, latent);
    }
    return output;
}
void cuda_kv_write_paged(const QuantizedKvPages& pages, const ::tyloi::DenseTensor& keys,
                         const ::tyloi::DenseTensor& values, const ::tyloi::DenseTensor& positions) {
    if (!(pages.enabled() && keys.dim() == 4 && values.dim() == 4 && keys.scalar_type() == ::tyloi::kInt32 &&
          values.scalar_type() == ::tyloi::kInt32))
        throw std::runtime_error("invalid paged TurboQuant write");
    auto pos = positions.to(::tyloi::kInt64).contiguous();
    MfqCudaGuard guard(keys.get_device());
    for (auto pair : {std::pair{keys, pages.keys}, std::pair{values, pages.values}}) {
        auto source = pair.first.contiguous();
        auto cache = view({}, pair.second, pages, int(source.size(-1)));
        const auto rows = source.numel() / source.size(-1);
        paged_write_kernel<<<unsigned(rows), 128, 0, mfq_get_current_cuda_stream()>>>(
            cache, reinterpret_cast<const uint32_t*>(source.data_ptr()), pos.data_ptr<int64_t>(), int(source.size(2)),
            pos.dim() == 2);
    }
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
}
::tyloi::DenseTensor cuda_kv_attention(const ::tyloi::DenseTensor& query, const ::tyloi::DenseTensor& keys,
                                       const ::tyloi::DenseTensor& values, tyloi::state::KvQuantization quant,
                                       const ::tyloi::DenseTensor& selected, const ::tyloi::DenseTensor& positions,
                                       int64_t offset, const QuantizedKvPages& pages, int64_t capacity,
                                       const ::tyloi::DenseTensor& lengths, const ::tyloi::DenseTensor& mask,
                                       double scale, HotKvView hot) {
    if (!(quant.enabled() && valid_bits(quant.bits) && query.is_cuda() && query.dim() == 4))
        throw std::runtime_error("invalid TurboQuant attention");
    MfqCudaGuard guard(query.get_device());
    const int b = int(query.size(0)), h = int(query.size(1)), t = int(query.size(2)), d = int(query.size(3)),
              w = rotation_width(d);
    if (pages.enabled()) {
        if (!(pages.table.is_cuda() && pages.table.scalar_type() == ::tyloi::kInt32 && pages.table.dim() == 2 &&
              pages.table.size(0) >= b && pages.table.is_contiguous() && pages.pages_per_chunk > 0))
            throw std::runtime_error("invalid TurboQuant page table");
        if (!(pages.keys.is_cuda() && pages.values.is_cuda() && pages.keys.scalar_type() == ::tyloi::kInt64 &&
              pages.values.scalar_type() == ::tyloi::kInt64 && pages.keys.is_contiguous() &&
              pages.values.is_contiguous() && pages.keys.numel() == pages.values.numel()))
            throw std::runtime_error("invalid TurboQuant page pointers");
    } else {
        if (!(keys.dim() == 4 && values.dim() == 4 && keys.size(0) == b && values.size(0) == b &&
              keys.size(1) == values.size(1) && keys.size(2) == values.size(2)))
            throw std::runtime_error("invalid TurboQuant cache geometry");
    }
    const int kh = pages.enabled() ? pages.heads : int(keys.size(1));
    const int64_t allocated = pages.enabled() ? pages.table.size(1) * pages.page_size : keys.size(2);
    if (!capacity)
        capacity = allocated;
    if (!(capacity <= allocated && capacity <= std::numeric_limits<int>::max()))
        throw std::runtime_error("TurboQuant attention capacity exceeds allocation");
    const int slots = selected.defined() ? int(selected.size(-1)) : int(capacity);
    if (!(b > 0 && h > 0 && kh > 0 && h % kh == 0 && t > 0 && b * t <= 65535 && capacity > 0 && slots > 0))
        throw std::runtime_error("invalid TurboQuant attention dimensions");
    if (selected.defined()) {
        if (!(selected.dim() == 3 && selected.size(0) == b && selected.size(1) == t))
            throw std::runtime_error("invalid TurboQuant selection");
    }
    if (positions.defined()) {
        if (!((positions.dim() == 1 && positions.numel() == t) ||
              (positions.dim() == 2 && positions.size(0) == b && positions.size(1) == t)))
            throw std::runtime_error("invalid TurboQuant positions");
    }
    if (lengths.defined()) {
        if (!(lengths.numel() == b))
            throw std::runtime_error("invalid TurboQuant sequence lengths");
    }
    if (mask.defined()) {
        if (!(mask.dim() == 2 && mask.size(0) == b && mask.size(1) >= capacity))
            throw std::runtime_error("invalid TurboQuant attention mask");
    }
    auto q = query.to(::tyloi::kFloat32).contiguous();
    auto ids = selected.defined() ? selected.to(::tyloi::kInt32).contiguous() : ::tyloi::DenseTensor{};
    auto pos = positions.defined() ? positions.to(::tyloi::kInt64).contiguous() : ::tyloi::DenseTensor{};
    auto len = lengths.defined() ? lengths.to(::tyloi::kInt64).contiguous() : ::tyloi::DenseTensor{};
    auto valid = mask.defined() ? mask.to(::tyloi::kFloat32).contiguous() : ::tyloi::DenseTensor{};
    const auto kt = tables(w, quant.key_bits(), false, query.device()),
               vt = tables(w, quant.value_bits(), true, query.device());
    auto kv = view(keys, pages.keys, pages, cuda_kv_packed_width(d, quant.key_bits()));
    auto vv = view(values, pages.values, pages, cuda_kv_packed_width(d, quant.value_bits()));
    if (hot.mapping) {
        kv.hot_data = static_cast<const uint32_t*>(hot.keys);
        vv.hot_data = static_cast<const uint32_t*>(hot.values);
        kv.hot_mapping = vv.hot_mapping = hot.mapping;
        kv.hot_cells = vv.hot_cells = hot.cells;
        kv.cold_mapping = vv.cold_mapping = hot.cold_mapping;
        kv.cold_cells = vv.cold_cells = hot.cold_cells;
    }
    // Each CTA shares decoded rows across four query heads. Count those CTAs,
    // rather than query heads, when splitting short queries across the device.
    // Long prefills already supply enough CTAs and retain a single partition.
    int multiprocessors = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, query.get_device()));
    const int64_t groups = int64_t(b) * t * kh * ((h / kh + 3) / 4);
    const int parallel_parts = int((4LL * multiprocessors + groups - 1) / groups);
    const int parts = std::max(1, std::min({128, (slots + 63) / 64, parallel_parts}));
    const int span = ((slots + parts * 8 - 1) / (parts * 8)) * 8;
    auto partial = ::tyloi::cuda::empty({b, h, t, parts, w}, q.options()),
         stats = ::tyloi::cuda::empty({b, h, t, parts, 2}, q.options());
    auto output = ::tyloi::cuda::empty({b, t, h, d}, q.options());
    const dim3 grid(parts, kh * ((h / kh + 3) / 4), b * t);
#define TQ_LAUNCH_BITS(W, H, B)                                                                                        \
    attention_kernel<W, H, B><<<grid, 128, 0, mfq_get_current_cuda_stream()>>>(                                        \
        q.data_ptr<float>(), kv, vv, kt.centers.data_ptr<float>(), vt.centers.data_ptr<float>(),                       \
        kt.signs.data_ptr<float>(), ids.defined() ? ids.data_ptr<int32_t>() : nullptr,                                 \
        pos.defined() ? pos.data_ptr<int64_t>() : nullptr, len.defined() ? len.data_ptr<int64_t>() : nullptr,          \
        valid.defined() ? valid.data_ptr<float>() : nullptr, valid.defined() ? int(valid.size(1)) : 0,                 \
        partial.data_ptr<float>(), stats.data_ptr<float>(), h, kh, t, d, int(capacity), slots, parts, span,            \
        int(offset), pos.defined() && pos.dim() == 2, quant.key_bits(), quant.value_bits(),                            \
        float(scale > 0 ? scale : 1 / std::sqrt(double(d))))
#define TQ_LAUNCH_H(W, H)                                                                                              \
    do {                                                                                                               \
        if (quant.bits == 8) {                                                                                         \
            TQ_LAUNCH_BITS(W, H, 8);                                                                                   \
        } else {                                                                                                       \
            TQ_LAUNCH_BITS(W, H, 0);                                                                                   \
        }                                                                                                              \
    } while (false)
#define TQ_LAUNCH(W)                                                                                                   \
    if (hot.mapping) {                                                                                                 \
        TQ_LAUNCH_H(W, true);                                                                                          \
    } else {                                                                                                           \
        TQ_LAUNCH_H(W, false);                                                                                         \
    }
    switch (w) {
    case 1:
        TQ_LAUNCH(1);
        break;
    case 2:
        TQ_LAUNCH(2);
        break;
    case 4:
        TQ_LAUNCH(4);
        break;
    case 8:
        TQ_LAUNCH(8);
        break;
    case 16:
        TQ_LAUNCH(16);
        break;
    case 32:
        TQ_LAUNCH(32);
        break;
    case 64:
        TQ_LAUNCH(64);
        break;
    case 128:
        TQ_LAUNCH(128);
        break;
    case 256:
        TQ_LAUNCH(256);
        break;
    case 512:
        TQ_LAUNCH(512);
        break;
    case 1024:
        TQ_LAUNCH(1024);
        break;
    }
#undef TQ_LAUNCH
#undef TQ_LAUNCH_H
#undef TQ_LAUNCH_BITS
    attention_output<<<b * h * t, std::max(32, w), 0, mfq_get_current_cuda_stream()>>>(
        partial.data_ptr<float>(), stats.data_ptr<float>(), vt.signs.data_ptr<float>(), output.data_ptr<float>(), w, d,
        parts, h, t);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
} // namespace tyloi::cuda
