#include "launch.h"
#include "engine/backends/cuda/kernels/sampling/raw.h"
#include <stdexcept>
#include <climits>
#include <cstdint>
#include <utility>
#include <algorithm>

constexpr int SAMPLE_BD = tyloi::cuda::sampling_raw::block_size;
constexpr int SAMPLE_GREEDY_CHUNK = 4096;
constexpr int SAMPLE_MAX_TOP_K = 1024;
constexpr int SAMPLE_RADIX_MAX_TOP_K = tyloi::cuda::sampling_raw::radix_max_top_k;

namespace {
int greedy_chunks(int vocabulary, int rows) {
    return vocabulary >= 16384 && rows <= 65535 ? (vocabulary - 1) / SAMPLE_GREEDY_CHUNK + 1 : 0;
}

struct TopKWorkspace {
    bool radix, keys;
    int items;
    std::int64_t capacity;
};

TopKWorkspace top_k_workspace(int vocabulary, int rows, std::int64_t top_k) {
    const bool radix_candidate = rows > 0 && rows <= 65535 && top_k <= SAMPLE_RADIX_MAX_TOP_K;
    const bool keys = radix_candidate;
    const bool radix = radix_candidate && (keys || rows == 1);
    const int items = vocabulary <= 8192 ? 1 : vocabulary <= 65536 ? 4 : 8;
    const int span = keys ? SAMPLE_BD * items : SAMPLE_BD;
    const auto blocks = (vocabulary - 1) / span + 1;
    return {radix, keys, items, radix ? std::int64_t(blocks) * top_k * rows : 0};
}
} // namespace

std::size_t sample_workspace_bytes_cuda(std::int64_t vocabulary, std::int64_t top_k, bool greedy, bool constrained) {
    if (vocabulary <= 0 || vocabulary > INT_MAX)
        throw std::invalid_argument("invalid sampling vocabulary");
    std::size_t bytes = sizeof(std::int64_t);
    if (greedy)
        bytes += std::size_t(greedy_chunks(int(vocabulary), 1)) * (sizeof(float) + sizeof(std::int64_t));
    else if (top_k > 0) {
        if (top_k > std::min<std::int64_t>(vocabulary, SAMPLE_MAX_TOP_K))
            throw std::invalid_argument("invalid sampling top-k");
        const auto workspace = top_k_workspace(int(vocabulary), 1, top_k);
        bytes += std::size_t(workspace.capacity) *
                 (workspace.keys ? 2 * sizeof(std::int64_t) : 2 * (sizeof(float) + sizeof(std::int32_t)));
    }
    if (constrained)
        bytes += std::size_t(vocabulary) * sizeof(float) + sizeof(std::int64_t);
    return bytes;
}

static tyloi::cuda::NumericType sample_type(const tyloi::tensor::DenseTensor& x) {
    return x.scalar_type() == tyloi::tensor::kFloat16    ? tyloi::cuda::NumericType::f16
           : x.scalar_type() == tyloi::tensor::kBFloat16 ? tyloi::cuda::NumericType::bf16
                                                         : tyloi::cuda::NumericType::f32;
}
tyloi::tensor::DenseTensor sample_greedy_cuda(tyloi::tensor::DenseTensor logits) {
    if (!(logits.is_cuda() && logits.is_contiguous()))
        throw std::runtime_error("sample_greedy: logits must be cuda contiguous");
    if (!(logits.dim() == 2))
        throw std::runtime_error("sample_greedy: logits must be [B,V]");
    if (!(logits.scalar_type() == tyloi::tensor::kFloat32 || logits.scalar_type() == tyloi::tensor::kFloat16 ||
          logits.scalar_type() == tyloi::tensor::kBFloat16))
        throw std::runtime_error("sample_greedy: logits dtype must be f32, f16, or bf16");
    int B = (int)logits.size(0);
    int V = (int)logits.size(1);
    auto out = ::tyloi::cuda::empty({B}, logits.options().dtype(tyloi::tensor::kInt64));
    tyloi::tensor::DenseTensor values, indices;
    if (const int chunks = greedy_chunks(V, B)) {
        values = ::tyloi::cuda::empty({B, chunks}, logits.options().dtype(tyloi::tensor::kFloat32));
        indices = ::tyloi::cuda::empty({B, chunks}, logits.options().dtype(tyloi::tensor::kInt64));
    }
    tyloi::cuda::sampling_raw::greedy(logits.data_ptr(), out.data_ptr<int64_t>(),
                                      values.defined() ? values.data_ptr<float>() : nullptr,
                                      indices.defined() ? indices.data_ptr<int64_t>() : nullptr, B, V,
                                      sample_type(logits), mfq_current_cuda_stream());
    return out;
}

tyloi::tensor::DenseTensor sample_softmax_cuda(tyloi::tensor::DenseTensor logits, tyloi::tensor::DenseTensor random,
                                               double temperature) {
    if (!(logits.is_cuda() && logits.is_contiguous()))
        throw std::runtime_error("sample_softmax: logits must be cuda contiguous");
    if (!(random.is_cuda() && random.is_contiguous() && random.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("sample_softmax: random must be cuda contiguous f32");
    if (!(logits.dim() == 2))
        throw std::runtime_error("sample_softmax: logits must be [B,V]");
    if (!(logits.scalar_type() == tyloi::tensor::kFloat32 || logits.scalar_type() == tyloi::tensor::kFloat16 ||
          logits.scalar_type() == tyloi::tensor::kBFloat16))
        throw std::runtime_error("sample_softmax: logits dtype must be f32, f16, or bf16");
    int B = (int)logits.size(0);
    int V = (int)logits.size(1);
    if (!(random.numel() == B))
        throw std::runtime_error("sample_softmax: random length must match B");
    if (!(temperature > 0.0))
        throw std::runtime_error("sample_softmax: temperature must be > 0");
    auto out = ::tyloi::cuda::empty({B}, logits.options().dtype(tyloi::tensor::kInt64));
    tyloi::cuda::sampling_raw::softmax(logits.data_ptr(), random.data_ptr<float>(), out.data_ptr<int64_t>(), B, V,
                                       float(temperature), sample_type(logits), mfq_current_cuda_stream());
    return out;
}

template <bool Conditional>
static tyloi::tensor::DenseTensor
sample_top_k_compact_impl(tyloi::tensor::DenseTensor logits, int64_t top_k, const volatile int32_t* enabled,
                          tyloi::tensor::DenseTensor out = {}, bool read_host = false) {
    if (!(logits.is_cuda() && logits.is_contiguous() && logits.dim() == 2))
        throw std::runtime_error("sample_top_k_compact: logits must be contiguous CUDA [B,V]");
    if (!(logits.scalar_type() == tyloi::tensor::kFloat32 || logits.scalar_type() == tyloi::tensor::kFloat16 ||
          logits.scalar_type() == tyloi::tensor::kBFloat16))
        throw std::runtime_error("sample_top_k_compact: unsupported logit dtype");
    const int B = int(logits.size(0)), V = int(logits.size(1));
    if (!(B > 0 && B <= 32 && logits.size(1) <= INT_MAX && top_k > 0 && top_k <= V && top_k <= SAMPLE_RADIX_MAX_TOP_K))
        throw std::runtime_error("sample_top_k_compact: unsupported rows, vocab or top-k");
    const MfqCudaGuard guard(logits.get_device());
    const int items = V <= 8192 ? 1 : V <= 65536 ? 4 : 8;
    const int blocks = (V + SAMPLE_BD * items - 1) / (SAMPLE_BD * items);
    // Explicit types keep these non-dependent for nvcc's MSVC-mode front end.
    int64_t* host_output = nullptr;
    if (read_host) {
        out = ::tyloi::cuda::empty(
            {B, top_k}, logits.options().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kInt64).pinned_memory(true));
        void* mapped = nullptr;
        if (cudaHostGetDevicePointer(&mapped, out.data_ptr(), 0) == cudaSuccess && mapped)
            host_output = static_cast<int64_t*>(mapped);
        else {
            (void)cudaGetLastError();
            out = {};
        }
    }
    if (!out.defined())
        out = ::tyloi::cuda::empty({B, top_k}, logits.options().dtype(tyloi::tensor::kInt64));
    if (!((host_output || (out.is_cuda() && out.device() == logits.device())) && out.is_contiguous() &&
          out.scalar_type() == tyloi::tensor::kInt64 && out.dim() == 2 && out.size(0) == B && out.size(1) == top_k))
        throw std::runtime_error(
            "sample_top_k_compact: output must be contiguous int64 CUDA [B,K] on the logit device");
    tyloi::tensor::DenseTensor a =
        ::tyloi::cuda::empty({int64_t(B) * blocks * top_k}, logits.options().dtype(tyloi::tensor::kInt64));
    tyloi::tensor::DenseTensor b = ::tyloi::cuda::empty(a.sizes(), a.options());
    tyloi::cuda::sampling_raw::compact(logits.data_ptr(), host_output ? host_output : out.data_ptr<int64_t>(),
                                       a.data_ptr<int64_t>(), b.data_ptr<int64_t>(), B, V, int(top_k),
                                       Conditional ? enabled : nullptr, sample_type(logits), mfq_current_cuda_stream());
    TYLOINFER_CUDA_CHECK(cudaGetLastError());
    if (host_output)
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
    else if (read_host)
        return out.cpu();
    return out;
}

tyloi::tensor::DenseTensor sample_top_k_compact_cuda(tyloi::tensor::DenseTensor logits, int64_t top_k) {
    return sample_top_k_compact_impl<false>(std::move(logits), top_k, nullptr);
}
tyloi::tensor::DenseTensor sample_top_k_compact_host_cuda(tyloi::tensor::DenseTensor logits, int64_t top_k) {
    return sample_top_k_compact_impl<false>(std::move(logits), top_k, nullptr, {}, true);
}
tyloi::tensor::DenseTensor sample_top_k_compact_if_cuda(tyloi::tensor::DenseTensor logits, int64_t top_k,
                                                        const volatile int32_t* enabled,
                                                        tyloi::tensor::DenseTensor output) {
    if (!enabled)
        throw std::runtime_error("sample_top_k_compact_if: null replay flag");
    return sample_top_k_compact_impl<true>(std::move(logits), top_k, enabled, std::move(output));
}

namespace {
void sample_top_k_top_p_into(const tyloi::tensor::DenseTensor& logits, const float* random, int64_t* output,
                             double temperature, int64_t top_k, double top_p) {
    if (!(logits.is_cuda() && logits.is_contiguous()))
        throw std::runtime_error("sample_top_k_top_p: logits must be cuda contiguous");
    if (!(logits.dim() == 2))
        throw std::runtime_error("sample_top_k_top_p: logits must be [B,V]");
    if (!(logits.scalar_type() == tyloi::tensor::kFloat32 || logits.scalar_type() == tyloi::tensor::kFloat16 ||
          logits.scalar_type() == tyloi::tensor::kBFloat16))
        throw std::runtime_error("sample_top_k_top_p: logits dtype must be f32, f16, or bf16");
    int B = (int)logits.size(0);
    int V = (int)logits.size(1);
    if (!(temperature > 0.0))
        throw std::runtime_error("sample_top_k_top_p: temperature must be > 0");
    if (!(top_k > 0 && top_k <= V && top_k <= SAMPLE_MAX_TOP_K))
        throw std::runtime_error("sample_top_k_top_p: top_k must be in [1, min(V,1024)]");
    const auto [radix, keys, items, capacity] = top_k_workspace(V, B, top_k);
    tyloi::tensor::DenseTensor a, b, c, d;
    if (radix) {
        a = ::tyloi::cuda::empty({capacity},
                                 logits.options().dtype(keys ? tyloi::tensor::kInt64 : tyloi::tensor::kFloat32));
        b = ::tyloi::cuda::empty({capacity},
                                 logits.options().dtype(keys ? tyloi::tensor::kInt64 : tyloi::tensor::kInt32));
        if (!keys) {
            c = ::tyloi::cuda::empty({capacity}, a.options());
            d = ::tyloi::cuda::empty({capacity}, b.options());
        }
    }
    tyloi::cuda::sampling_raw::topk(logits.data_ptr(), random, output, a.defined() ? a.data_ptr() : nullptr,
                                    b.defined() ? b.data_ptr() : nullptr, c.defined() ? c.data_ptr() : nullptr,
                                    d.defined() ? d.data_ptr() : nullptr, B, V, int(top_k), float(temperature),
                                    float(top_p), radix, keys, items, sample_type(logits), mfq_current_cuda_stream());
}
} // namespace

tyloi::tensor::DenseTensor sample_top_k_top_p_cuda(tyloi::tensor::DenseTensor logits, tyloi::tensor::DenseTensor random,
                                                   double temperature, int64_t top_k, double top_p) {
    if (!random.is_cuda() || random.device() != logits.device() || !random.is_contiguous() ||
        random.scalar_type() != tyloi::tensor::kFloat32 || random.numel() != logits.size(0))
        throw std::runtime_error("sample_top_k_top_p: random must be contiguous CUDA f32 [B]");
    auto output = ::tyloi::cuda::empty({logits.size(0)}, logits.options().dtype(tyloi::tensor::kInt64));
    sample_top_k_top_p_into(logits, random.data_ptr<float>(), output.data_ptr<int64_t>(), temperature, top_k, top_p);
    return output;
}

bool sample_top_k_top_p_host_cuda(const tyloi::tensor::DenseTensor& logits, const tyloi::tensor::DenseTensor& random,
                                  const tyloi::tensor::DenseTensor& output, double temperature, int64_t top_k,
                                  double top_p) {
    if (!random.is_cpu() || !output.is_cpu() || !random.options().pinned() || !output.options().pinned() ||
        !random.is_contiguous() || !output.is_contiguous() || random.scalar_type() != tyloi::tensor::kFloat32 ||
        output.scalar_type() != tyloi::tensor::kInt64 || random.numel() != logits.size(0) ||
        output.numel() != logits.size(0))
        throw std::runtime_error("sample_top_k_top_p: mapped buffers must be pinned f32 and int64 [B]");
    const MfqCudaGuard guard(logits.get_device());
    void* random_alias = nullptr;
    void* output_alias = nullptr;
    if (cudaHostGetDevicePointer(&random_alias, random.data_ptr(), 0) != cudaSuccess ||
        cudaHostGetDevicePointer(&output_alias, output.data_ptr(), 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    sample_top_k_top_p_into(logits, static_cast<const float*>(random_alias), static_cast<int64_t*>(output_alias),
                            temperature, top_k, top_p);
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
    return true;
}

void sample_token_counts_add_cuda(tyloi::tensor::DenseTensor counts, tyloi::tensor::DenseTensor tokens) {
    if (!(counts.is_cuda() && counts.is_contiguous() && counts.scalar_type() == tyloi::tensor::kInt32))
        throw std::runtime_error("sample_token_counts_add: counts must be contiguous CUDA int32");
    if (!(tokens.is_cuda() && tokens.is_contiguous() && tokens.scalar_type() == tyloi::tensor::kInt64))
        throw std::runtime_error("sample_token_counts_add: tokens must be contiguous CUDA int64");
    if (!(counts.dim() == 1))
        throw std::runtime_error("sample_token_counts_add: counts must be [V]");
    int64_t n = tokens.numel();
    if (n == 0)
        return;
    tyloi::cuda::sampling_raw::counts(counts.data_ptr<int32_t>(), tokens.data_ptr<int64_t>(), n, int(counts.numel()),
                                      mfq_current_cuda_stream());
}

tyloi::tensor::DenseTensor sample_apply_penalties_cuda(tyloi::tensor::DenseTensor logits,
                                                       tyloi::tensor::DenseTensor counts, double presence_penalty,
                                                       double frequency_penalty, double repetition_penalty) {
    if (!(logits.is_cuda() && logits.is_contiguous()))
        throw std::runtime_error("sample_apply_penalties: logits must be contiguous CUDA");
    if (!(logits.dim() == 2 && logits.size(0) == 1))
        throw std::runtime_error("sample_apply_penalties: logits must be [1,V]");
    if (!(logits.scalar_type() == tyloi::tensor::kFloat32 || logits.scalar_type() == tyloi::tensor::kFloat16 ||
          logits.scalar_type() == tyloi::tensor::kBFloat16))
        throw std::runtime_error("sample_apply_penalties: logits dtype must be f32, f16, or bf16");
    if (!(counts.is_cuda() && counts.is_contiguous() && counts.scalar_type() == tyloi::tensor::kInt32))
        throw std::runtime_error("sample_apply_penalties: counts must be contiguous CUDA int32");
    if (!(counts.dim() == 1 && counts.numel() == logits.size(1)))
        throw std::runtime_error("sample_apply_penalties: counts must be [V]");
    int vocab_size = (int)logits.size(1);
    tyloi::cuda::sampling_raw::penalties(logits.data_ptr(), counts.data_ptr<int32_t>(), vocab_size,
                                         float(presence_penalty), float(frequency_penalty), float(repetition_penalty),
                                         sample_type(logits), mfq_current_cuda_stream());
    return logits;
}

void sample_publish_packets_cuda(tyloi::tensor::DenseTensor packets, int64_t* mapped_packets) {
    sample_publish_packets_cuda(std::move(packets), mapped_packets, {}, nullptr);
}
void sample_publish_packets_cuda(tyloi::tensor::DenseTensor packets, int64_t* mapped_packets,
                                 tyloi::tensor::DenseTensor second, int64_t* second_mapped) {

    if (!(packets.is_cuda() && packets.scalar_type() == tyloi::tensor::kInt64 && packets.is_contiguous()))
        throw std::runtime_error("packet publication requires contiguous int64 CUDA packets");
    const auto count = packets.numel(), second_count = second.defined() ? second.numel() : 0;
    if (second.defined() && !(second.is_cuda() && second.device() == packets.device() &&
                              second.scalar_type() == tyloi::tensor::kInt64 && second.is_contiguous()))
        throw std::runtime_error("packet publication requires contiguous int64 packets on one CUDA device");
    if (second_count > INT64_MAX - count)
        throw std::overflow_error("packet publication count overflows");
    if (!count && !second_count)
        return;
    if ((count && !(mapped_packets && reinterpret_cast<std::uintptr_t>(mapped_packets) % alignof(int64_t) == 0)) ||
        (second_count && !(second_mapped && reinterpret_cast<std::uintptr_t>(second_mapped) % alignof(int64_t) == 0)))
        throw std::runtime_error("packet publication requires an aligned mapped output alias");
    if (count && second_count) {
        const auto a = reinterpret_cast<std::uintptr_t>(mapped_packets),
                   b = reinterpret_cast<std::uintptr_t>(second_mapped);
        if (b >= a ? b - a < packets.nbytes() : a - b < second.nbytes())
            throw std::invalid_argument("packet publication outputs must not overlap");
    }
    const MfqCudaGuard guard(packets.get_device());
    const auto stream = mfq_get_current_cuda_stream(packets.get_device());
    mfq_cuda_record_stream(packets, stream);
    if (second_count)
        mfq_cuda_record_stream(second, stream);
    tyloi::cuda::sampling_raw::publish_packets(packets.data_ptr<int64_t>(), mapped_packets, count, stream,
                                               second_count ? second.data_ptr<int64_t>() : nullptr, second_mapped,
                                               second_count);
    TYLOINFER_CUDA_CHECK(cudaGetLastError());
}

void sample_export_greedy_ids_cuda(tyloi::tensor::DenseTensor packets, tyloi::tensor::DenseTensor ids,
                                   int32_t* mapped) {

    if (!(packets.is_cuda() && ids.is_cuda() && packets.device() == ids.device() &&
          packets.scalar_type() == tyloi::tensor::kInt64 && ids.scalar_type() == tyloi::tensor::kInt64 &&
          packets.is_contiguous() && ids.is_contiguous() && packets.numel() == ids.numel()))
        throw std::runtime_error("greedy packet export requires contiguous int64 packets and IDs on one CUDA device");
    const auto count = packets.numel();
    if (!count)
        return;
    const MfqCudaGuard guard(packets.get_device());
    const auto stream = mfq_get_current_cuda_stream(packets.get_device());
    for (const auto& tensor : {packets, ids})
        mfq_cuda_record_stream(tensor, stream);
    tyloi::cuda::sampling_raw::export_greedy_ids(packets.data_ptr<int64_t>(), ids.data_ptr<int64_t>(), mapped, count,
                                                 stream);
    TYLOINFER_CUDA_CHECK(cudaGetLastError());
}

tyloi::tensor::DenseTensor sample_greedy_probability_cuda(tyloi::tensor::DenseTensor logits,
                                                          tyloi::tensor::DenseTensor output,
                                                          const volatile int32_t* probability_enabled) {

    if (!(logits.is_cuda() && logits.is_contiguous() && logits.dim() == 2 && logits.size(0) <= INT_MAX &&
          logits.size(1) > 0 && logits.size(1) <= INT_MAX))
        throw std::runtime_error("greedy probability requires contiguous CUDA [B,V] logits within launch limits");
    if (!(logits.scalar_type() == tyloi::tensor::kFloat32 || logits.scalar_type() == tyloi::tensor::kFloat16 ||
          logits.scalar_type() == tyloi::tensor::kBFloat16))
        throw std::runtime_error("greedy probability requires f32, f16 or bf16 logits");
    const int batch = int(logits.size(0)), vocabulary = int(logits.size(1)), chunks = (vocabulary - 1) / 4096 + 1;
    if (!(batch <= INT_MAX / chunks))
        throw std::runtime_error("greedy probability grid exceeds CUDA launch limits");
    const MfqCudaGuard guard(logits.get_device());
    if (!output.defined())
        output = ::tyloi::cuda::empty({batch}, logits.options().dtype(tyloi::tensor::kInt64));
    if (!(output.is_cuda() && output.device() == logits.device() && output.is_contiguous() &&
          output.scalar_type() == tyloi::tensor::kInt64 && output.dim() == 1 && output.size(0) == batch))
        throw std::runtime_error("greedy probability output must be contiguous int64 CUDA [B] on the logit device");
    if (!batch)
        return output;
    auto partial = ::tyloi::cuda::empty({batch, chunks, 2}, logits.options().dtype(tyloi::tensor::kInt64));
    const auto stream = mfq_get_current_cuda_stream(logits.get_device());
    for (const auto& tensor : {logits, partial, output})
        mfq_cuda_record_stream(tensor, stream);
    tyloi::cuda::sampling_raw::greedy_probability(logits.data_ptr(), partial.data_ptr<int64_t>(),
                                                  output.data_ptr<int64_t>(), batch, vocabulary, chunks,
                                                  probability_enabled, sample_type(logits), stream);
    TYLOINFER_CUDA_CHECK(cudaGetLastError());
    return output;
}
