#include "geometry.h"
#include "plugins/cuda/qwen4/indexed.h"
#include "plugins/cuda/qwen4/repeat.h"
#include "plugins/cuda/qwen4/prefill.h"
#include "plugins/cuda/qwen4/decode.h"
#include "plugins/cuda/qwen4/fixed.h"
#include "plugins/cuda/qwen4/topk.h"
#include "plugins/cuda/qwen4/tail.h"
#include "plugins/cuda/qwen4/gdn.h"
#include "plugins/cuda/qwen4/mmq_prepare.h"
#include "plugins/cuda/trellis.h"
#include "plugins/cuda/qwen4/router.h"
#include "plugins/cuda/qwen4/residual.h"
#include "plugins/cuda/qwen4/gate_up.h"
#include "plugins/cuda/qwen4/down.h"
#include "plugins/qwen4.h"
#include "engine/backends/cuda/native/env.h"
#include <cstdio>
#include <cstring>
#include <exception>

namespace {
const char*(TYLOINFER_PLUGIN_CALL* host_environment)(const char*) = nullptr;
template <class F> int32_t protect(char* error, size_t capacity, F&& operation) noexcept {
    try {
        const bool launched = operation();
        if (!launched)
            return 0;
        const auto status = cudaGetLastError();
        if (status == cudaSuccess)
            return 1;
        if (error && capacity)
            std::snprintf(error, capacity, "%s", cudaGetErrorString(status));
    } catch (const std::exception& failure) {
        if (error && capacity)
            std::snprintf(error, capacity, "%s", failure.what());
    } catch (...) {
        if (error && capacity)
            std::snprintf(error, capacity, "unknown launch error");
    }
    return -1;
}
} // namespace
namespace tyloi::cuda {
const char* env_lookup(const char* name) { return host_environment ? host_environment(name) : nullptr; }
} // namespace tyloi::cuda
namespace tyloi::optimizations::qwen4 {
bool probe_cuda();
}
namespace {
using namespace tyloi::optimizations::qwen4;
static_assert(sizeof(tyloi::cuda::RouteGroup) == sizeof(TyloInferRouteGroupV1));
int32_t TYLOINFER_PLUGIN_CALL launch_tq_wide_cuda(const void* views, int32_t view_bytes, int32_t count,
                                                  const float* input, uint32_t* scratch, float* output, void* stream,
                                                  char* error, size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return view_bytes == sizeof(TrellisProjectionView) &&
               tq_wide_cuda(views, count, input, scratch, output, static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_tq_shared_gate_cuda(const void* input, const void* weight, const void* expert,
                                                         void* output, void* stream, char* error,
                                                         size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return tq_shared_gate_cuda(input, weight, expert, output, static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_tq_gr_up_cuda(const float* input, const float* normalized, const void* weight,
                                                   float* output, void* stream, char* error, size_t capacity) noexcept {
    return protect(error, capacity,
                   [&] { return tq_gr_up_cuda(input, normalized, weight, output, static_cast<cudaStream_t>(stream)); });
}
int32_t TYLOINFER_PLUGIN_CALL launch_topk256_cuda(const void* logits, int32_t half_input, int32_t* ids, float* weights,
                                                  float scale, void* stream, char* error, size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return topk256_cuda(logits, half_input, ids, weights, scale, static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_repeat_hidden_cuda(const void* input, void* output, int64_t count, int64_t width,
                                                        int64_t streams, int32_t half_input, void* stream, char* error,
                                                        size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        repeat_hidden_cuda(input, output, count, width, streams, half_input, static_cast<cudaStream_t>(stream));
        return true;
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_router_projection_cuda(const void* input, int32_t half_input, void* prepared_input,
                                                            const float* weight, float* output, int32_t tokens,
                                                            int64_t experts, int64_t width, void* stream, char* error,
                                                            size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        router_projection_cuda(input, half_input, prepared_input, weight, output, tokens, experts, width,
                               static_cast<cudaStream_t>(stream));
        return true;
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_residual_mix_q8_cuda(const void* weight, uint64_t stride, int32_t hidden,
                                                          int32_t rank, int32_t streams, int32_t tokens,
                                                          const void* activation, const float* normalized,
                                                          float* output, void* stream, char* error,
                                                          size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return residual_mix_q8_cuda(weight, stride, hidden, rank, streams, tokens, activation, normalized, output,
                                    static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_residual_activate_mix_q8_cuda(const void* weight, uint64_t stride, int32_t hidden,
                                                                   int32_t rank, int32_t streams, int32_t tokens,
                                                                   const float* down, const float* injection,
                                                                   const float* normalized, float* output, float* gate,
                                                                   void* stream, char* error,
                                                                   size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return residual_activate_mix_q8_cuda(weight, stride, hidden, rank, streams, tokens, down, injection, normalized,
                                             output, gate, static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_gate_up_cuda(int32_t type, const uint64_t* gate, const uint64_t* up,
                                                  uint64_t gate_stride, uint64_t up_stride, int32_t experts,
                                                  int32_t rows, int32_t columns, const int64_t* ids, const void* groups,
                                                  int32_t tokens, int32_t routes, const void* input, float* gate_output,
                                                  float* up_output, void* hidden, void* stream, char* error,
                                                  size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return gate_up_cuda(static_cast<ggml_type>(type), gate, up, gate_stride, up_stride, experts, rows, columns, ids,
                            static_cast<const tyloi::cuda::RouteGroup*>(groups), tokens, routes, input, gate_output,
                            up_output, hidden, static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_down_cuda(int32_t type, const uint64_t* addresses, uint64_t stride,
                                               int32_t experts, int32_t rows, int32_t columns, const int64_t* ids,
                                               const void* groups, int32_t tokens, int32_t routes, const void* input,
                                               float* output, int32_t preserve_missing, void* stream, char* error,
                                               size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return down_cuda(static_cast<ggml_type>(type), addresses, stride, experts, rows, columns, ids,
                         static_cast<const tyloi::cuda::RouteGroup*>(groups), tokens, routes, input, output,
                         preserve_missing, static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL probe(char* error, size_t capacity) noexcept {
    try {
        if (probe_cuda())
            return 1;
        if (error && capacity)
            std::snprintf(error, capacity, "GPU code is not compatible");
    } catch (...) {
    }
    return 0;
}
int32_t TYLOINFER_PLUGIN_CALL launch_residual_prepare_input_cuda(
    const float* residual, const void* branch, int32_t half_branch, const void* injection, int32_t half_injection,
    const float* norm, int64_t tokens, int64_t hidden, int64_t streams, float eps, float* updated, float* normalized,
    void* native_q8, void* stream, char* error, size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return residual_prepare_input_cuda(residual, branch, half_branch, injection, half_injection, norm, tokens,
                                           hidden, streams, eps, updated, normalized, native_q8,
                                           static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_tq_residual_input_cuda(const float* residual, const void* branch,
                                                            int32_t half_branch, const float* prior, const float* norm,
                                                            int32_t tokens, int32_t hidden, int32_t streams, float eps,
                                                            float* updated, float* normalized, void* stream,
                                                            char* error, size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return tq_residual_input_cuda(residual, branch, half_branch, prior, norm, tokens, hidden, streams, eps, updated,
                                      normalized, static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_tq_prefill_f32_cuda(const void* decoded_half, const float* input, float* partial,
                                                         float* output, int32_t rows, int32_t columns, int32_t tokens,
                                                         int32_t output_stride, void* stream, char* error,
                                                         size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return tq_prefill_f32_cuda(decoded_half, input, partial, output, rows, columns, tokens, output_stride,
                                   static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_tq_decode_f32_cuda(const uint32_t* words, const uint64_t* descriptors,
                                                        const void* scales, const float* bias, int32_t rows,
                                                        int32_t columns, const float* input, uint32_t* scratch,
                                                        float* output, void* stream, char* error,
                                                        size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return tq_decode_f32_cuda(words, descriptors, scales, bias, rows, columns, input, scratch, output,
                                  static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_tq_fixed_cuda(const void* gate, const void* up, const void* down,
                                                   int32_t view_bytes, const void* ids, int32_t id_bytes,
                                                   const void* input, const float* weights, void* hidden, void* output,
                                                   int32_t experts, float limit, void* stream, char* error,
                                                   size_t capacity) noexcept {
    if (view_bytes != sizeof(TrellisProjectionView))
        return 0;
    return protect(error, capacity, [&] {
        return tq_fixed_cuda(gate, up, down, ids, id_bytes, input, weights, hidden, output, experts, limit,
                             static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_tq_gr_down_cuda(const float* input, const void* down, const void* injection,
                                                     float* output, float* gates, void* stream, char* error,
                                                     size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return tq_gr_down_cuda(input, down, injection, output, gates, static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_tq_gdn_decode_cuda(const TyloInferQwen4GdnDecodeV1* args, void* stream,
                                                        char* error, size_t capacity) noexcept {
    if (!args || args->struct_size != sizeof(*args))
        return 0;
    return protect(error, capacity, [&] { return tq_gdn_decode_cuda(*args, static_cast<cudaStream_t>(stream)); });
}
int32_t TYLOINFER_PLUGIN_CALL launch_mmq_scaled_cuda(const float* input, void* packet, int32_t* exponents,
                                                     int32_t layout, int64_t rows, int64_t columns, void* stream,
                                                     char* error, size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return mmq_scaled_cuda(input, packet, exponents, layout, rows, columns, static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_tq_indexed_down_cuda(const void* host_jobs, const void* device_jobs,
                                                          uint32_t job_bytes, const void* input, void* output,
                                                          int32_t count, int32_t rows, void* stream, char* error,
                                                          size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return tq_indexed_down_cuda(host_jobs, device_jobs, job_bytes, input, output, count, rows,
                                    static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_tq_indexed_short_cuda(const void* host_jobs, const void* device_jobs,
                                                           uint32_t job_bytes, const void* input, void* output,
                                                           int32_t count, int32_t rows, int32_t tile, int32_t pair,
                                                           float limit, void* stream, char* error,
                                                           size_t capacity) noexcept {
    if (pair < 0 || pair > 1)
        return 0;
    return protect(error, capacity, [&] {
        return tq_indexed_short_cuda(host_jobs, device_jobs, job_bytes, input, output, count, rows, tile, bool(pair),
                                     limit, static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_residual_activate_mix_q8_half_cuda(const void* weight, uint64_t stride,
                                                                        int32_t hidden, int32_t rank, int32_t streams,
                                                                        int32_t tokens, const void* down,
                                                                        const void* injection, const void* normalized,
                                                                        void* output, void* gate, void* stream,
                                                                        char* error, size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return residual_activate_mix_q8_half_cuda(weight, stride, hidden, rank, streams, tokens, down, injection,
                                                  normalized, output, gate, static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_residual_finalize_q8_cuda(const void* weight, uint64_t stride, int32_t hidden,
                                                               int32_t rank, int32_t streams, int32_t tokens,
                                                               const float* down, const float* normalized,
                                                               float* output, void* stream, char* error,
                                                               size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return residual_finalize_q8_cuda(weight, stride, hidden, rank, streams, tokens, down, normalized, output,
                                         static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_topk256_wide_cuda(const void* logits, int32_t half_input, int64_t* ids,
                                                       float* weights, float scale, void* stream, char* error,
                                                       size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return topk256_wide_cuda(logits, half_input, ids, weights, scale, static_cast<cudaStream_t>(stream));
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_topk256_rows_cuda(const void* logits, int32_t half_input, int32_t* ids,
                                                       float* weights, int32_t rows, float scale, void* stream,
                                                       char* error, size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return topk256_rows_cuda(logits, half_input, ids, weights, rows, scale, static_cast<cudaStream_t>(stream));
    });
}
// The fixed launches in fixed.cu and tail.cu bake these extents into their grids.
int32_t TYLOINFER_PLUGIN_CALL supports_fixed_experts(int32_t input, int32_t hidden, int32_t output,
                                                     int32_t routes) noexcept {
    return input == 2048 && hidden == 512 && output == 2048 && routes == 8;
}
int32_t TYLOINFER_PLUGIN_CALL supports_shared_gate(int32_t width) noexcept { return width == 2048; }
int32_t TYLOINFER_PLUGIN_CALL decode_scratch_words(int32_t rows, int32_t columns, int32_t count) noexcept {
    return scratch_words(rows, columns, count);
}
int32_t TYLOINFER_PLUGIN_CALL supports_prefill(int32_t rows, int32_t columns, int32_t blas_major, int32_t blas_minor,
                                               int32_t blas_patch) noexcept {
    // The ordered K128 partials reproduce this pedantic cuBLAS reduction.
    return blas_major == 13 && blas_minor == 1 && blas_patch == 0 &&
           (columns == 2048 || columns == 4096 || columns == 8192) && rows > 0 && rows <= 12288 &&
           rows % ((8 << 20) / (columns * 4)) == 0;
}
const TyloInferQwen4V1 functions{sizeof(TyloInferQwen4V1),
                                 TYLOINFER_QWEN4_INTERFACE_VERSION,
                                 launch_repeat_hidden_cuda,
                                 launch_router_projection_cuda,
                                 launch_residual_mix_q8_cuda,
                                 launch_residual_activate_mix_q8_cuda,
                                 launch_gate_up_cuda,
                                 launch_down_cuda,
                                 launch_residual_prepare_input_cuda,
                                 launch_tq_residual_input_cuda,
                                 launch_tq_prefill_f32_cuda,
                                 launch_tq_decode_f32_cuda,
                                 launch_tq_fixed_cuda,
                                 launch_topk256_cuda,
                                 launch_tq_wide_cuda,
                                 launch_tq_shared_gate_cuda,
                                 launch_tq_gr_up_cuda,
                                 launch_tq_gr_down_cuda,
                                 launch_tq_gdn_decode_cuda,
                                 launch_mmq_scaled_cuda,
                                 launch_tq_indexed_down_cuda,
                                 launch_tq_indexed_short_cuda,
                                 launch_residual_activate_mix_q8_half_cuda,
                                 launch_residual_finalize_q8_cuda,
                                 launch_topk256_wide_cuda,
                                 launch_topk256_rows_cuda,
                                 supports_fixed_experts,
                                 supports_shared_gate,
                                 decode_scratch_words,
                                 supports_prefill};
const void* TYLOINFER_PLUGIN_CALL get_interface(const char* name, uint32_t version) noexcept {
    return name && std::strcmp(name, TYLOINFER_QWEN4_INTERFACE) == 0 && version == TYLOINFER_QWEN4_INTERFACE_VERSION
               ? &functions
               : nullptr;
}
const TyloInferPluginV1 plugin{sizeof(TyloInferPluginV1),
                               TYLOINFER_PLUGIN_ABI,
                               TYLOINFER_PLUGIN_CUDA,
                               CUDART_VERSION / 1000,
                               "qwen4",
                               "1.22.0",
                               probe,
                               get_interface};
} // namespace
extern "C" TYLOINFER_PLUGIN_EXPORT const TyloInferPluginV1* TYLOINFER_PLUGIN_CALL
tyloinfer_optimization_query(const TyloInferPluginHostV1* host) noexcept {
    if (!host || host->struct_size < sizeof(TyloInferPluginHostV1) || host->abi_version != TYLOINFER_PLUGIN_ABI ||
        host->pointer_bits != sizeof(void*) * 8 || host->cuda_runtime_major != CUDART_VERSION / 1000)
        return nullptr;
    host_environment = host->environment;
    return &plugin;
}
