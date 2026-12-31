#include "engine.h"
#include "engine/weights/source/meta.h"
#include "layer_weights.h"
#include "request.h"
#include "engine/models/common/vision/prepare.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/weights/loader.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>

namespace tyloi::models::lfm3::d1 {
namespace {
using B = __nv_bfloat16;
using Clock = std::chrono::steady_clock;

template <typename Value> tyloi::weights::Metadata::Object metadata_object(const std::map<std::string, Value>& values) {
    tyloi::weights::Metadata::Object result;
    for (const auto& [key, value] : values)
        result.emplace(key, tyloi::weights::Metadata(value));
    return result;
}

void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
void blas(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("d1 cuBLAS failure: " + std::to_string(int(e)));
}
cudaStream_t stream() {
    int device = 0;
    check(cudaGetDevice(&device));
    return cuda::current_stream(device).stream();
}
tensor::DenseTensor allocate_bytes(std::size_t bytes) {
    int device = 0;
    check(cudaGetDevice(&device));
    return cuda::empty({static_cast<std::int64_t>(bytes)},
                       tensor::TensorOptions{}.device(tensor::Device(tensor::kCUDA, device)).dtype(tensor::kUInt8));
}
struct Tensor {
    std::shared_ptr<void> owner;
    tensor::Tensor backing;
    std::vector<tensor::DenseTensor> fragments;
    B* data = nullptr;
    std::size_t count = 0, storage_bytes = 0;
    bool packed = false, host = false;
    std::string label;
    int weight_rows = 0, weight_columns = 0;
    Tensor() = default;
    static Tensor host_weight(std::size_t elements, std::size_t bytes, bool quantized) {
        Tensor result;
        auto* p = new std::uint8_t[bytes];
        result.owner = std::shared_ptr<void>(p, [](void* x) { delete[] static_cast<std::uint8_t*>(x); });
        result.data = reinterpret_cast<B*>(p);
        result.count = elements;
        result.storage_bytes = bytes;
        result.packed = quantized;
        result.host = true;
        return result;
    }
    static Tensor packed_weight(std::size_t elements, std::size_t bytes) {
        Tensor result;
        auto buffer = allocate_bytes(bytes);
        void* p = buffer.data_ptr();
        result.backing = std::move(buffer);
        result.data = static_cast<B*>(p);
        result.count = elements;
        result.storage_bytes = bytes;
        result.packed = true;
        return result;
    }
    explicit Tensor(std::size_t n, bool asynchronous = true) : count(n), storage_bytes(n * sizeof(B)) {
        if (!n || n > SIZE_MAX / sizeof(B))
            throw std::invalid_argument("invalid d1 allocation size");
        auto buffer = allocate_bytes(storage_bytes);
        data = static_cast<B*>(buffer.data_ptr());
        backing = std::move(buffer);
    }
};
struct Raw {
    tensor::DenseTensor backing;
    void* p = nullptr;
    explicit Raw(std::size_t bytes) : backing(allocate_bytes(bytes)), p(backing.data_ptr()) {}
    Raw(const Raw&) = delete;
    Raw& operator=(const Raw&) = delete;
};
struct Pinned {
    std::shared_ptr<void> owner;
    std::size_t bytes = 0;
    void allocate(std::size_t size) {
        if (size <= bytes)
            return;
        void* p = nullptr;
        check(cudaMallocHost(&p, size));
        owner = std::shared_ptr<void>(p, [](void* x) { cudaFreeHost(x); });
        bytes = size;
    }
    std::uint8_t* data() const { return static_cast<std::uint8_t*>(owner.get()); }
};
struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreateWithFlags(&value, cudaEventDisableTiming)); }
    ~Event() { cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};
__device__ float value(B x) { return __bfloat162float(x); }
__device__ B rounded(float x) { return __float2bfloat16_rn(x); }
__device__ B q8_weight(const std::uint8_t* weights, std::size_t index) {
    const auto* block = weights + index / 32 * 34;
    const auto scale = *reinterpret_cast<const __half*>(block);
    const auto code = reinterpret_cast<const std::int8_t*>(block + 2)[index % 32];
    return rounded(__half2float(scale) * code);
}

__global__ void unpack_q8_weights(const std::uint8_t* weights, B* output, std::size_t count) {
    const auto index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count)
        output[index] = q8_weight(weights, index);
}
__device__ float reduction(float x, float* scratch, bool maximum = false) {
    scratch[threadIdx.x] = x;
    __syncthreads();
    for (int step = blockDim.x / 2; step; step /= 2) {
        if (threadIdx.x < step)
            scratch[threadIdx.x] = maximum ? fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + step])
                                           : scratch[threadIdx.x] + scratch[threadIdx.x + step];
        __syncthreads();
    }
    const float result = scratch[0];
    __syncthreads();
    return result;
}
__global__ void embedding_kernel(const B* table, const int* ids, B* y, int width, int tokens) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < std::size_t(tokens) * width)
        y[i] = table[std::size_t(ids[i / width]) * width + i % width];
}
__global__ void packed_embedding_kernel(const std::uint8_t* table, const int* ids, B* y, int width, int tokens) {
    const auto i = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (i >= std::size_t(tokens) * width)
        return;
    const auto row = ids ? std::size_t(ids[i / width]) : i / width, column = i % width;
    for (int k = 0; k < 8; ++k)
        y[i + k] = q8_weight(table, row * width + column + k);
}
__global__ void norm_kernel(const B* x, const B* weight, B* y, int width, float eps) {
    __shared__ float sums[256];
    const auto row = std::size_t(blockIdx.x) * width;
    float sum = 0;
    for (int d = threadIdx.x; d < width; d += blockDim.x)
        sum += value(x[row + d]) * value(x[row + d]);
    const float scale = rsqrtf(reduction(sum, sums) / width + eps);
    for (int d = threadIdx.x; d < width; d += blockDim.x)
        y[row + d] = rounded(value(rounded(value(x[row + d]) * scale)) * value(weight[d]));
}
__global__ void add_kernel(const B* x, const B* y, B* out, std::size_t n) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = rounded(value(x[i]) + value(y[i]));
}
__global__ void signal_kernel(const B* projected, B* out, int h, int tokens) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < std::size_t(tokens) * h) {
        const auto t = i / h, d = i % h;
        out[i] = rounded(value(projected[t * 3 * h + d]) * value(projected[t * 3 * h + 2 * h + d]));
    }
}
__global__ void convolution_kernel(const B* signal, const B* projected, const B* weight, B* out, int h, int tokens,
                                   int kernel) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(tokens) * h)
        return;
    const int t = int(i / h), d = int(i % h);
    float sum = 0;
    for (int k = 0; k < kernel; ++k) {
        const int at = t + k - kernel + 1;
        if (at >= 0)
            sum = fmaf(value(signal[std::size_t(at) * h + d]), value(weight[std::size_t(d) * kernel + k]), sum);
    }
    out[i] = rounded(value(rounded(sum)) * value(projected[std::size_t(t) * 3 * h + h + d]));
}
__global__ void swiglu_kernel(const B* gate, const B* up, B* out, int width, int stride, int tokens) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < std::size_t(tokens) * width) {
        const auto at = i / width * stride + i % width;
        const float g = value(gate[at]);
        out[i] = rounded(value(rounded(g / (1.0f + expf(-g)))) * value(up[at]));
    }
}
__global__ void prepare_qk_kernel(const B* x, const B* weight, B* out, int tokens, int stride, int heads,
                                  int source_heads, int dim, float eps, double theta, double factor) {
    __shared__ float sums[256];
    const int head = blockIdx.x / tokens, token = blockIdx.x % tokens;
    const int source_head = head / (heads / source_heads);
    const auto input = std::size_t(token) * stride + source_head * dim;
    const auto output = (std::size_t(head) * tokens + token) * dim;
    float sum = 0;
    for (int d = threadIdx.x; d < dim; d += blockDim.x)
        sum += value(x[input + d]) * value(x[input + d]);
    const float scale = rsqrtf(reduction(sum, sums) / dim + eps);
    const int angles = int(dim * factor) / 2;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const int pair = d < dim / 2 ? d + dim / 2 : d - dim / 2;
        const int frequency = d % (dim / 2);
        const float inv = frequency < angles ? 1.0f / powf(float(theta), float(2 * frequency) / dim) : 0.0f;
        const float phase = token * inv;
        const float cosine = value(rounded(cosf(phase))), sine = value(rounded(sinf(phase)));
        const float a = value(rounded(value(rounded(value(x[input + d]) * scale)) * value(weight[d])));
        const float b = value(rounded(value(rounded(value(x[input + pair]) * scale)) * value(weight[pair])));
        out[output + d] = rounded(a * cosine + (d < dim / 2 ? -b : b) * sine);
    }
}
__global__ void prepare_v_kernel(const B* x, float* out, int tokens, int stride, int heads, int source_heads, int dim) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < std::size_t(heads) * tokens * dim) {
        const int d = i % dim, token = (i / dim) % tokens, head = int(i / dim / tokens);
        out[i] = value(x[std::size_t(token) * stride + (head / (heads / source_heads)) * dim + d]);
    }
}
__global__ void softmax_kernel(const float* scores, float* probability, const int* groups, int tokens, int chunk,
                               int start, int state, int window, float scale) {
    __shared__ float sums[256];
    const auto row = std::size_t(blockIdx.x) * tokens;
    const int query = start + int(blockIdx.x % chunk);
    float maximum = -INFINITY;
    for (int key = threadIdx.x; key < tokens; key += blockDim.x) {
        const bool visible = window ? key <= query && key > query - window
                                    : query < state || key < state || groups[key] == groups[query];
        if (visible)
            maximum = fmaxf(maximum, scores[row + key] * scale);
    }
    maximum = reduction(maximum, sums, true);
    float total = 0;
    for (int key = threadIdx.x; key < tokens; key += blockDim.x) {
        const bool visible = window ? key <= query && key > query - window
                                    : query < state || key < state || groups[key] == groups[query];
        if (visible)
            total += expf(scores[row + key] * scale - maximum);
    }
    total = reduction(total, sums);
    for (int key = threadIdx.x; key < tokens; key += blockDim.x) {
        const bool visible = window ? key <= query && key > query - window
                                    : query < state || key < state || groups[key] == groups[query];
        probability[row + key] = visible ? expf(scores[row + key] * scale - maximum) / total : 0.0f;
    }
}
__global__ void gate_output_kernel(const float* attention, const B* gate, B* out, int tokens, int heads, int dim,
                                   int stride) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < std::size_t(tokens) * heads * dim) {
        const int d = i % dim, head = (i / dim) % heads, token = int(i / dim / heads);
        const float g = value(rounded(1.0f / (1.0f + expf(-value(gate[std::size_t(token) * stride + head])))));
        out[i] = rounded(value(rounded(attention[(std::size_t(head) * tokens + token) * dim + d])) * g);
    }
}
__global__ void gather_slots_kernel(const B* hidden, const int* slots, B* out, int count, int width) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < std::size_t(count) * width)
        out[i] = hidden[std::size_t(slots[i / width]) * width + i % width];
}
int blocks(std::size_t n) {
    const auto count = (n + 255) / 256;
    if (count > std::size_t(INT_MAX))
        throw std::invalid_argument("native d1 launch size overflow");
    return int(count);
}
} // namespace
struct Engine::Impl {
    models::lfm3::Config c;
    cublasHandle_t handle = nullptr;
    std::unique_ptr<Vision> vision;
    bool fused, streaming;
    std::string format;
    double load_ms = 0, conversion_ms = 0;
    std::map<std::string, Tensor> weights;
    int tokens = 0, state = 0;
    const int* groups = nullptr;
    Tensor projection_workspace;
    std::map<std::string, std::uint64_t> packed_dispatch, packed_kernel_dispatch;
    std::uint64_t bf16_gemm_calls = 0, packed_embedding_rows = 0;
    std::size_t resident_packed_bytes = 0, resident_bf16_bytes = 0;
    weights::LayerStream::PackedLayers layers;
    std::shared_ptr<weights::LayerStream> layer_stream;
    weights::LayerFileRanges files;
    Pinned embedding_stage;
    Event embedding_copied;
    bool embedding_copy_pending = false;
    std::size_t host_bytes = 0, buffer_bytes = 0;
    std::size_t layer_h2d_bytes = 0, embedding_h2d_bytes = 0;
    tyloi::weights::Metadata tensor_manifest;
    std::size_t ready_device_used = 0;
    Impl(Input& input, bool fuse, bool streamed)
        : c(input.config), fused(fuse), streaming(streamed), format(input.format) {
        int device_id = 0;
        check(cudaGetDevice(&device_id));
        cudaDeviceProp device{};
        check(cudaGetDeviceProperties(&device, device_id));
        if (device.major < 8)
            throw std::invalid_argument("native BF16 cuBLAS execution requires BF16-capable CUDA hardware");
        blas(cublasCreate(&handle));
        blas(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
        blas(cublasSetStream(handle, stream()));
        const auto start = Clock::now();
        const auto load = [&](const std::string& key, const std::vector<std::int64_t>& shape) {
            auto host = input.load("model.language_model." + key, shape, streaming && key != "embedding_norm.weight");
            std::size_t n = 1;
            for (auto d : shape)
                n *= std::size_t(d);
            const bool quantized = host.quantized || !host.packed.empty();
            const auto bytes = host.mapping ? std::size_t(host.range.nbytes)
                               : quantized  ? host.packed.size()
                                            : n * sizeof(B);
            Tensor tensor;
            if (host.mapping) {
                tensor.owner = std::shared_ptr<void>(host.mapping, const_cast<std::byte*>(host.mapping.get()));
                tensor.data = reinterpret_cast<B*>(const_cast<std::byte*>(host.mapping.get()));
                tensor.count = n;
                tensor.storage_bytes = bytes;
                tensor.packed = quantized;
                tensor.host = true;
                files.emplace(tensor.data, host.range);
            } else {
                tensor = streaming && key != "embedding_norm.weight" ? Tensor::host_weight(n, bytes, quantized)
                         : quantized                                 ? Tensor::packed_weight(n, bytes)
                                                                     : Tensor(n, false);
                const void* data = quantized ? static_cast<const void*>(host.packed.data())
                                             : static_cast<const void*>(host.values.data());
                if (tensor.host)
                    std::memcpy(tensor.data, data, tensor.storage_bytes);
                else {
                    check(cudaMemcpyAsync(tensor.data, data, bytes, cudaMemcpyHostToDevice, stream()));
                    check(cudaStreamSynchronize(stream()));
                }
            }
            if (tensor.host) {
                auto storage = std::make_shared<tensor::TensorStorage>();
                storage->owner = tensor.owner;
                storage->base = tensor.data;
                storage->bytes = bytes;
                storage->device = tensor::Device(tensor::kCPU);
                const std::array dims{static_cast<std::int64_t>(bytes)};
                tensor.fragments.emplace_back(storage, tensor::make_contiguous_view(tensor.data, dims, tensor::kUInt8,
                                                                                    tensor::Device(tensor::kCPU)));
            }
            tensor.label = key;
            if (shape.size() == 2) {
                tensor.weight_rows = int(shape[0]);
                tensor.weight_columns = int(shape[1]);
            }
            weights.emplace(key, std::move(tensor));
        };
        load("embed_tokens.weight", {c.vocabulary, c.hidden});
        load("embedding_norm.weight", {c.hidden});
        for (std::size_t i = 0; i < c.layers.size(); ++i) {
            const auto p = "layers." + std::to_string(i) + ".";
            load_layer_weights(
                c, i, [&](const std::string& key, const std::vector<std::int64_t>& shape) { load(p + key, shape); });
            if (fused) {
                pack(p + "feed_forward.fused", {p + "feed_forward.w1.weight", p + "feed_forward.w3.weight"});
                if (c.layers[i] != "conv") {
                    const auto a = p + "self_attn.";
                    pack(a + "fused",
                         {a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight", a + "gate_proj.weight"});
                }
            }
        }
        if (input.has_visual()) {
            vision = std::make_unique<Vision>(input, tensor::Device(tensor::kCUDA, device_id));
            resident_bf16_bytes += vision->bytes();
        }
        check(cudaStreamSynchronize(stream()));
        if (streaming)
            prepare_stream();
        tensor_manifest = tyloi::weights::Metadata::Array{};
        for (const auto& item : weights) {
            const auto& w = item.second;
            if (!w.host)
                (w.packed ? resident_packed_bytes : resident_bf16_bytes) += w.storage_bytes;
            tensor_manifest.elements().push_back({{"name", item.first},
                                                  {"storage", w.packed ? "Q8_0" : "BF16"},
                                                  {"bytes", w.storage_bytes},
                                                  {"elements", w.count},
                                                  {"rows", w.weight_rows},
                                                  {"columns", w.weight_columns},
                                                  {"placement", w.host ? "ram" : "vram"},
                                                  {"layout", w.packed ? "ggml-Q8_0-blocks" : "dense-BF16"}});
        }
        std::size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total));
        ready_device_used = total - free;
        conversion_ms = input.conversion_ms;
        load_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    ~Impl() {
        cudaStreamSynchronize(stream());
        if (handle)
            cublasDestroy(handle);
    }
    void prepare_stream() {
        layers.resize(c.layers.size());
        for (std::size_t index = 0; index < layers.size(); ++index) {
            const auto name = prefix(index);
            for (auto& [key, weight] : weights)
                if (key.rfind(name, 0) == 0)
                    layers[index].push_back({&weight.backing, std::move(weight.fragments)});
        }
        int device = 0;
        check(cudaGetDevice(&device));
        layer_stream =
            weights::LayerStream::prepare_payloads(tensor::Device(tensor::kCUDA, device), true, layers, files, true);
        buffer_bytes = layer_stream->required_device_bytes();
        for (auto& [key, weight] : weights)
            if (key.rfind("layers.", 0) == 0) {
                weight.owner.reset();
                weight.data = nullptr;
            }
        layers.clear();
        files.clear();
        host_bytes = weights.at("embed_tokens.weight").storage_bytes;
    }
    struct LayerLease {
        explicit LayerLease(Impl*) {}
    };
    LayerLease enter_layer(std::size_t index) {
        if (streaming) {
            cuda::Executor::current().stage_layer(index);
            const auto name = prefix(index);
            for (auto& [key, weight] : weights)
                if (key.rfind(name, 0) == 0) {
                    weight.data = static_cast<B*>(weight.backing.dense().data_ptr());
                    layer_h2d_bytes += weight.storage_bytes;
                }
        }
        return LayerLease(this);
    }
    void pack(const std::string& key, const std::vector<std::string>& names) {
        std::size_t count = 0, bytes = 0;
        const auto& first = weights.at(names.at(0));
        const bool packed = first.packed;
        const int columns = first.weight_columns;
        for (const auto& name : names) {
            const auto& source = weights.at(name);
            if (source.packed != packed || source.weight_columns != columns)
                throw std::invalid_argument("incompatible d1 fused weight storage");
            count += source.count;
            bytes += source.storage_bytes;
        }
        Tensor merged;
        if (streaming) {
            merged.host = true;
            merged.count = count;
            merged.storage_bytes = bytes;
            merged.packed = packed;
            for (const auto& name : names) {
                const auto& source = weights.at(name);
                merged.fragments.insert(merged.fragments.end(), source.fragments.begin(), source.fragments.end());
            }
        } else {
            merged = packed ? Tensor::packed_weight(count, bytes) : Tensor(count, false);
            std::size_t offset = 0;
            for (const auto& name : names) {
                const auto& source = weights.at(name);
                check(cudaMemcpyAsync(reinterpret_cast<std::uint8_t*>(merged.data) + offset, source.data,
                                      source.storage_bytes, cudaMemcpyDeviceToDevice, stream()));
                offset += source.storage_bytes;
            }
            check(cudaStreamSynchronize(stream()));
        }
        merged.label = key;
        merged.weight_columns = columns;
        merged.weight_rows = int(count / columns);
        for (const auto& name : names)
            weights.erase(name);
        weights.emplace(key, std::move(merged));
    }
    std::string prefix(std::size_t layer) { return "layers." + std::to_string(layer) + "."; }
    Tensor linear(const Tensor& x, const Tensor& w, int out, int in, int rows = -1) {
        if (rows < 0)
            rows = tokens;
        Tensor y(std::size_t(rows) * out);
        const B* weight = w.data;
        if (w.packed) {
            if (in % 32 || w.weight_columns != in || w.weight_rows != out)
                throw std::invalid_argument("unsupported packed d1 projection geometry");
            if (projection_workspace.count < w.count)
                projection_workspace = Tensor(w.count);
            unpack_q8_weights<<<blocks(w.count), 256, 0, stream()>>>(reinterpret_cast<const std::uint8_t*>(w.data),
                                                                     projection_workspace.data, w.count);
            check(cudaGetLastError());
            weight = projection_workspace.data;
            ++packed_dispatch[w.label];
            ++packed_kernel_dispatch["q8-bf16-workspace"];
        } else
            ++bf16_gemm_calls;
        const float one = 1, zero = 0;
        blas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one, weight, CUDA_R_16BF, in, x.data,
                          CUDA_R_16BF, in, &zero, y.data, CUDA_R_16BF, out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        return y;
    }
    Tensor norm(const Tensor& x, const Tensor& weight) {
        Tensor y(x.count);
        norm_kernel<<<tokens, 256, 0, stream()>>>(x.data, weight.data, y.data, c.hidden, c.epsilon);
        check(cudaGetLastError());
        return y;
    }
    Tensor normalize(const Tensor& x, std::size_t layer, const char* name) {
        return norm(x, weights.at(prefix(layer) + name + ".weight"));
    }
    Tensor finalize(const Tensor& x) { return norm(x, weights.at("embedding_norm.weight")); }
    void finish_layer(const Tensor&) {}
    Tensor add(const Tensor& x, const Tensor& y) {
        Tensor out(x.count);
        add_kernel<<<blocks(x.count), 256, 0, stream()>>>(x.data, y.data, out.data, x.count);
        check(cudaGetLastError());
        return out;
    }
    Tensor convolve(const Tensor& x, std::size_t layer) {
        const auto p = prefix(layer) + "conv.";
        auto projected = linear(x, weights.at(p + "in_proj.weight"), 3 * c.hidden, c.hidden);
        Tensor signal(std::size_t(tokens) * c.hidden), mixed(signal.count);
        signal_kernel<<<blocks(signal.count), 256, 0, stream()>>>(projected.data, signal.data, c.hidden, tokens);
        convolution_kernel<<<blocks(mixed.count), 256, 0, stream()>>>(signal.data, projected.data,
                                                                      weights.at(p + "conv.weight").data, mixed.data,
                                                                      c.hidden, tokens, c.convolution);
        check(cudaGetLastError());
        return linear(mixed, weights.at(p + "out_proj.weight"), c.hidden, c.hidden);
    }
    Tensor feed_forward(const Tensor& x, std::size_t layer) {
        const auto p = prefix(layer) + "feed_forward.";
        Tensor projected, gate, up;
        const B* g;
        const B* u;
        int stride;
        if (fused) {
            projected = linear(x, weights.at(p + "fused"), 2 * c.intermediate, c.hidden);
            g = projected.data;
            u = g + c.intermediate;
            stride = 2 * c.intermediate;
        } else {
            gate = linear(x, weights.at(p + "w1.weight"), c.intermediate, c.hidden);
            up = linear(x, weights.at(p + "w3.weight"), c.intermediate, c.hidden);
            g = gate.data;
            u = up.data;
            stride = c.intermediate;
        }
        Tensor activated(std::size_t(tokens) * c.intermediate);
        swiglu_kernel<<<blocks(activated.count), 256, 0, stream()>>>(g, u, activated.data, c.intermediate, stride,
                                                                     tokens);
        check(cudaGetLastError());
        return linear(activated, weights.at(p + "w2.weight"), c.hidden, c.intermediate);
    }
    Tensor attend(const Tensor& x, std::size_t layer) {
        const auto p = prefix(layer) + "self_attn.";
        const int qn = c.heads * c.head_dim, kn = c.kv_heads * c.head_dim;
        Tensor combined, query, key, val, gate;
        const B *qp, *kp, *vp, *gp;
        int stride, gate_stride;
        if (fused) {
            stride = qn + 2 * kn + c.heads;
            combined = linear(x, weights.at(p + "fused"), stride, c.hidden);
            qp = combined.data;
            kp = qp + qn;
            vp = kp + kn;
            gp = vp + kn;
            gate_stride = stride;
        } else {
            query = linear(x, weights.at(p + "q_proj.weight"), qn, c.hidden);
            key = linear(x, weights.at(p + "k_proj.weight"), kn, c.hidden);
            val = linear(x, weights.at(p + "v_proj.weight"), kn, c.hidden);
            gate = linear(x, weights.at(p + "gate_proj.weight"), c.heads, c.hidden);
            qp = query.data;
            kp = key.data;
            vp = val.data;
            gp = gate.data;
            stride = 0;
            gate_stride = c.heads;
        }
        const auto count = std::size_t(c.heads) * tokens * c.head_dim;
        Tensor q(count), k(count), flattened(count);
        Raw v(count * sizeof(float)), attended(count * sizeof(float));
        const bool sliding = c.layers[layer] == "sliding_attention";
        const double theta = sliding ? c.sliding_theta : c.full_theta,
                     factor = sliding ? c.sliding_factor : c.full_factor;
        prepare_qk_kernel<<<c.heads * tokens, 256, 0, stream()>>>(qp, weights.at(p + "q_norm.weight").data, q.data,
                                                                  tokens, fused ? stride : qn, c.heads, c.heads,
                                                                  c.head_dim, c.epsilon, theta, factor);
        prepare_qk_kernel<<<c.heads * tokens, 256, 0, stream()>>>(kp, weights.at(p + "k_norm.weight").data, k.data,
                                                                  tokens, fused ? stride : kn, c.heads, c.kv_heads,
                                                                  c.head_dim, c.epsilon, theta, factor);
        prepare_v_kernel<<<blocks(count), 256, 0, stream()>>>(vp, static_cast<float*>(v.p), tokens, fused ? stride : kn,
                                                              c.heads, c.kv_heads, c.head_dim);
        const int tile = std::min(256, tokens);
        Raw scores(std::size_t(c.heads) * tile * tokens * sizeof(float));
        // Do not round probabilities to BF16: SDPA accumulates PV before its
        // BF16 output cast, and an extra rounding can change median Score bins.
        Raw probability(std::size_t(c.heads) * tile * tokens * sizeof(float));
        const float one = 1, zero = 0;
        for (int start = 0; start < tokens; start += tile) {
            const int chunk = std::min(tile, tokens - start);
            const long long head_stride = std::int64_t(tokens) * c.head_dim;
            const long long score_stride = std::int64_t(chunk) * tokens;
            blas(cublasGemmStridedBatchedEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N, tokens, chunk, c.head_dim, &one, k.data, CUDA_R_16BF, c.head_dim,
                head_stride, q.data + std::size_t(start) * c.head_dim, CUDA_R_16BF, c.head_dim, head_stride, &zero,
                scores.p, CUDA_R_32F, tokens, score_stride, c.heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            softmax_kernel<<<c.heads * chunk, 256, 0, stream()>>>(
                static_cast<float*>(scores.p), static_cast<float*>(probability.p), groups, tokens, chunk, start, state,
                sliding ? c.window : 0, 1.0f / std::sqrt(float(c.head_dim)));
            blas(cublasGemmStridedBatchedEx(
                handle, CUBLAS_OP_N, CUBLAS_OP_N, c.head_dim, chunk, tokens, &one, v.p, CUDA_R_32F, c.head_dim,
                head_stride, probability.p, CUDA_R_32F, tokens, score_stride, &zero,
                static_cast<float*>(attended.p) + std::size_t(start) * c.head_dim, CUDA_R_32F, c.head_dim, head_stride,
                c.heads, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
        }
        gate_output_kernel<<<blocks(count), 256, 0, stream()>>>(static_cast<float*>(attended.p), gp, flattened.data,
                                                                tokens, c.heads, c.head_dim, gate_stride);
        check(cudaGetLastError());
        return linear(flattened, weights.at(p + "o_proj.weight"), c.hidden, qn);
    }
    Tensor embedding(const int* ids, int rows, const std::vector<int>& host_ids) {
        Tensor output(std::size_t(rows) * c.hidden);
        const auto& table = weights.at("embed_tokens.weight");
        if (streaming) {
            if (embedding_copy_pending)
                check(cudaEventSynchronize(embedding_copied.value));
            const auto stride = table.storage_bytes / std::size_t(c.vocabulary);
            const auto bytes = std::size_t(rows) * stride;
            embedding_stage.allocate(bytes);
            for (int row = 0; row < rows; ++row)
                std::memcpy(embedding_stage.data() + std::size_t(row) * stride,
                            reinterpret_cast<const std::uint8_t*>(table.data) + std::size_t(host_ids[row]) * stride,
                            stride);
            if (table.packed) {
                Raw gathered(bytes);
                check(cudaMemcpyAsync(gathered.p, embedding_stage.data(), bytes, cudaMemcpyHostToDevice, stream()));
                check(cudaEventRecord(embedding_copied.value, stream()));
                packed_embedding_kernel<<<blocks((output.count + 7) / 8), 256, 0, stream()>>>(
                    static_cast<const std::uint8_t*>(gathered.p), nullptr, output.data, c.hidden, rows);
                packed_embedding_rows += rows;
            } else {
                check(cudaMemcpyAsync(output.data, embedding_stage.data(), bytes, cudaMemcpyHostToDevice, stream()));
                check(cudaEventRecord(embedding_copied.value, stream()));
            }
            embedding_copy_pending = true;
            embedding_h2d_bytes += bytes;
            check(cudaGetLastError());
            return output;
        }
        if (table.packed) {
            packed_embedding_kernel<<<blocks((output.count + 7) / 8), 256, 0, stream()>>>(
                reinterpret_cast<const std::uint8_t*>(table.data), ids, output.data, c.hidden, rows);
            packed_embedding_rows += rows;
        } else
            embedding_kernel<<<blocks(output.count), 256, 0, stream()>>>(table.data, ids, output.data, c.hidden, rows);
        check(cudaGetLastError());
        return output;
    }
    Tensor run(const int* ids, const std::vector<int>& host_ids, const std::vector<int>& slots,
               const std::vector<int>& candidates, const int* dslots, const int* dcandidates,
               const VisualInput* media) {
        packed_dispatch.clear();
        packed_kernel_dispatch.clear();
        bf16_gemm_calls = 0;
        packed_embedding_rows = 0;
        layer_h2d_bytes = 0;
        embedding_h2d_bytes = 0;
        auto x = embedding(ids, tokens, host_ids);
        if (media) {
            models::Prepared prompt;
            prompt.token_ids.assign(host_ids.begin(), host_ids.end());
            prompt.embeddings =
                ops::from_blob(x.data, {1, tokens, c.hidden},
                               tensor::TensorOptions{}.device(x.backing.device()).dtype(tensor::kBFloat16));
            models::vision::inject(prompt, media->features, media->indices);
        }
        auto hidden = models::lfm3::forward(c, *this, std::move(x));
        Tensor chosen(std::size_t(slots.size()) * c.hidden);
        auto output_weights = embedding(dcandidates, int(candidates.size()), candidates);
        gather_slots_kernel<<<blocks(chosen.count), 256, 0, stream()>>>(hidden.data, dslots, chosen.data,
                                                                        int(slots.size()), c.hidden);
        check(cudaGetLastError());
        return linear(chosen, output_weights, int(candidates.size()), c.hidden, int(slots.size()));
    }
};
Engine::Engine(Input& input, bool fused, bool streaming) : impl_(std::make_unique<Impl>(input, fused, streaming)) {}
Engine::~Engine() = default;
void Engine::release() {
    check(cudaStreamSynchronize(stream()));
    impl_->projection_workspace = {};
    impl_->embedding_stage = {};
    impl_->embedding_copy_pending = false;
    cuda::Executor::current().release_transient_storage();
}
std::size_t Engine::workspace_bytes(std::size_t tokens) const {
    const auto& c = impl_->c;
    const auto h = std::size_t(c.hidden), q = std::size_t(c.heads) * c.head_dim;
    const auto attention = tokens * (16 * q + 2 * (q + 2 * c.kv_heads * c.head_dim + c.heads)) +
                           std::size_t(c.heads) * std::min<std::size_t>(256, tokens) * tokens * 8;
    const auto ffn = tokens * (8 * h + 6 * std::size_t(c.intermediate));
    std::size_t decoded = 0;
    for (const auto& [key, weight] : impl_->weights)
        if (weight.packed && key.rfind("layers.", 0) == 0)
            decoded = std::max(decoded, weight.count * 2);
    return impl_->buffer_bytes + std::max(attention, ffn) + decoded + tokens * h * 4;
}
weights::Metadata Engine::ready() const {
    return tyloi::weights::Metadata{
        {"ready", true},
        {"backend", "native-cuda-cublas-lfm3"},
        {"native_runtime", true},
        {"weight_format", impl_->format},
        {"fused_projections", impl_->fused},
        {"load_ms", impl_->load_ms},
        {"weight_conversion_ms", impl_->conversion_ms},
        {"resident_packed_weight_bytes", impl_->resident_packed_bytes},
        {"resident_bf16_weight_bytes", impl_->resident_bf16_bytes},
        {"full_matrix_dequant_cache_bytes", 0},
        {"weight_placement", impl_->streaming ? "stream" : "vram"},
        {"streamed_weight_bytes", impl_->host_bytes + (impl_->layer_stream ? impl_->layer_stream->host_bytes() : 0)},
        {"file_layer_weight_bytes", impl_->layer_stream ? impl_->layer_stream->file_bytes() : 0},
        {"layer_buffer_bytes", impl_->layer_stream ? impl_->layer_stream->device_bytes() : 0},
        {"layer_buffer_count", impl_->streaming ? 2 : 0},
        {"device_used_after_load_bytes", impl_->ready_device_used},
        {"vision_available", bool(impl_->vision)},
        {"tensors", impl_->tensor_manifest}};
}
VisualInput Engine::prepare_media(const engine::MultimodalInput& input, std::span<const int> prefix) const {
    if (!impl_->vision)
        throw std::invalid_argument("D1 visual input requires vision weights");
    return impl_->vision->prepare(input, prefix);
}

weights::Metadata Engine::evaluate(const Request& input, const VisualInput* media) {
    auto& m = *impl_;
    blas(cublasSetStream(m.handle, stream()));
    input.validate(m.c);
    const auto& ids = input.tokens;
    const auto& groups = input.groups;
    const auto& slots = input.slots;
    const auto& candidates = input.candidates;
    const int state = input.state_tokens;
    const int iterations = input.iterations, warmup = input.warmup;
    Raw dids(ids.size() * 4), dgroups(groups.size() * 4), dslots(slots.size() * 4), dcandidates(candidates.size() * 4);
    check(cudaMemcpyAsync(dids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice, stream()));
    check(cudaStreamSynchronize(stream()));
    check(cudaMemcpyAsync(dgroups.p, groups.data(), groups.size() * 4, cudaMemcpyHostToDevice, stream()));
    check(cudaStreamSynchronize(stream()));
    check(cudaMemcpyAsync(dslots.p, slots.data(), slots.size() * 4, cudaMemcpyHostToDevice, stream()));
    check(cudaStreamSynchronize(stream()));
    check(cudaMemcpyAsync(dcandidates.p, candidates.data(), candidates.size() * 4, cudaMemcpyHostToDevice, stream()));
    check(cudaStreamSynchronize(stream()));
    m.tokens = int(ids.size());
    m.state = state;
    m.groups = static_cast<const int*>(dgroups.p);
    cudaEvent_t begin{}, end{};
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    struct Events {
        cudaEvent_t a, b;
        ~Events() {
            cudaEventDestroy(a);
            cudaEventDestroy(b);
        }
    } events{begin, end};
    Tensor result;
    std::vector<float> milliseconds;
    const auto wall = Clock::now();
    for (int i = -warmup; i < iterations; ++i) {
        check(cudaEventRecord(begin, stream()));
        result = m.run(static_cast<const int*>(dids.p), ids, slots, candidates, static_cast<const int*>(dslots.p),
                       static_cast<const int*>(dcandidates.p), media);
        check(cudaEventRecord(end, stream()));
        check(cudaEventSynchronize(end));
        float elapsed = 0;
        check(cudaEventElapsedTime(&elapsed, begin, end));
        if (i >= 0)
            milliseconds.push_back(elapsed);
    }
    std::vector<std::uint16_t> output(result.count);
    check(cudaMemcpyAsync(output.data(), result.data, result.count * 2, cudaMemcpyDeviceToHost, stream()));
    check(cudaStreamSynchronize(stream()));
    std::size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total));
    std::uint64_t pool_reserved_high = 0, pool_used_high = 0;
    cudaMemPool_t pool{};
    int device = 0;
    check(cudaGetDevice(&device));
    if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess) {
        check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &pool_reserved_high));
        check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &pool_used_high));
    } else
        cudaGetLastError();
    std::uint64_t packed_calls = 0;
    for (const auto& item : m.packed_dispatch)
        packed_calls += item.second;
    weights::Metadata::Array logits;
    logits.reserve(slots.size());
    for (std::size_t row = 0; row < slots.size(); ++row) {
        weights::Metadata::Array values;
        values.reserve(candidates.size());
        for (std::size_t col = 0; col < candidates.size(); ++col) {
            const std::uint32_t bits = std::uint32_t(output[row * candidates.size() + col]) << 16;
            float x;
            std::memcpy(&x, &bits, 4);
            if (!std::isfinite(x))
                throw std::runtime_error("non-finite native d1 logit");
            values.push_back(x);
        }
        logits.push_back(std::move(values));
    }
    auto sorted = milliseconds;
    std::sort(sorted.begin(), sorted.end());
    return tyloi::weights::Metadata{
        {"backend", "native-cuda-cublas-lfm3"},
        {"native_runtime", true},
        {"logits", std::move(logits)},
        {"candidate_ids", candidates},
        {"gpu_ms", milliseconds},
        {"gpu_median_ms", sorted[sorted.size() / 2]},
        {"benchmark_wall_ms", std::chrono::duration<double, std::milli>(Clock::now() - wall).count()},
        {"fused_projections", m.fused},
        {"weight_format", m.format},
        {"output_tokens", 0},
        {"packed_kernel", packed_calls ? "Q8_0 unpack plus cuBLAS BF16" : "none"},
        {"packed_gemm_calls_per_forward", packed_calls},
        {"packed_projection_dispatch", metadata_object(m.packed_dispatch)},
        {"packed_kernel_dispatch", metadata_object(m.packed_kernel_dispatch)},
        {"packed_projection_workspace_bytes", m.projection_workspace.storage_bytes},
        {"bf16_gemm_calls_per_forward", m.bf16_gemm_calls},
        {"packed_embedding_rows_per_forward", m.packed_embedding_rows},
        {"layer_h2d_bytes", m.layer_h2d_bytes},
        {"embedding_h2d_bytes", m.embedding_h2d_bytes},
        {"device_used_after_forward_bytes", total - free},
        {"temporary_pool_reserved_high_bytes", pool_reserved_high},
        {"temporary_pool_used_high_bytes", pool_used_high}};
}
} // namespace tyloi::models::lfm3::d1
