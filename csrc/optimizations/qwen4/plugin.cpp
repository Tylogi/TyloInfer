#include "optimizations/qwen4/repeat.h"
#include "optimizations/qwen4/router.h"
#include "optimizations/qwen4/residual.h"
#include "optimizations/qwen4/gate_up.h"
#include "optimizations/qwen4/down.h"
#include "plugins/qwen4.h"
#include "engine/backends/cuda/native/env.h"
#include <cstdio>
#include <cstring>
#include <exception>

namespace {
const char* (TYLOINFER_PLUGIN_CALL *host_environment)(const char*) = nullptr;
template<class F>
int32_t protect(char* error, size_t capacity, F&& operation) noexcept {
    try {
        const bool launched = operation();
        if (!launched) return 0;
        const auto status = cudaGetLastError();
        if (status == cudaSuccess) return 1;
        if (error && capacity) std::snprintf(error, capacity, "%s", cudaGetErrorString(status));
    } catch (const std::exception& failure) {
        if (error && capacity) std::snprintf(error, capacity, "%s", failure.what());
    } catch (...) {
        if (error && capacity) std::snprintf(error, capacity, "unknown launch error");
    }
    return -1;
}
}
namespace tyloi::cuda {
const char* env_lookup(const char* name) {
    return host_environment ? host_environment(name) : nullptr;
}
}
namespace tyloi::optimizations::qwen4 {
bool probe_cuda();
}
namespace {
using namespace tyloi::optimizations::qwen4;
static_assert(sizeof(tyloi::cuda::RouteGroup) == sizeof(TyloInferRouteGroupV1));
int32_t TYLOINFER_PLUGIN_CALL launch_repeat_hidden_cuda(
    const void* input, void* output, int64_t count, int64_t width, int64_t streams, int32_t half_input, void* stream, char* error, size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        repeat_hidden_cuda(input, output, count, width, streams, half_input, static_cast<cudaStream_t>(stream));
        return true;
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_router_projection_cuda(
    const void* input, int32_t half_input, void* prepared_input, const float* weight, float* output, int32_t tokens, int64_t experts, int64_t width, void* stream, char* error, size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        router_projection_cuda(input, half_input, prepared_input, weight, output, tokens, experts, width, static_cast<cudaStream_t>(stream));
        return true;
    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_residual_mix_q8_cuda(
    const void* weight, uint64_t stride, int32_t hidden, int32_t rank, int32_t streams, int32_t tokens, const void* activation, const float* normalized, float* output, void* stream, char* error, size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return residual_mix_q8_cuda(weight, stride, hidden, rank, streams, tokens, activation, normalized, output, static_cast<cudaStream_t>(stream));

    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_residual_activate_mix_q8_cuda(
    const void* weight, uint64_t stride, int32_t hidden, int32_t rank, int32_t streams, int32_t tokens, const float* down, const float* injection, const float* normalized, float* output, float* gate, void* stream, char* error, size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return residual_activate_mix_q8_cuda(weight, stride, hidden, rank, streams, tokens, down, injection, normalized, output, gate, static_cast<cudaStream_t>(stream));

    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_gate_up_cuda(
    int32_t type, const uint64_t* gate, const uint64_t* up, uint64_t gate_stride, uint64_t up_stride, int32_t experts, int32_t rows, int32_t columns, const int64_t* ids, const void* groups, int32_t tokens, int32_t routes, const void* input, float* gate_output, float* up_output, void* hidden, void* stream, char* error, size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return gate_up_cuda(static_cast<ggml_type>(type), gate, up, gate_stride, up_stride, experts, rows, columns, ids, static_cast<const tyloi::cuda::RouteGroup*>(groups), tokens, routes, input, gate_output, up_output, hidden, static_cast<cudaStream_t>(stream));

    });
}
int32_t TYLOINFER_PLUGIN_CALL launch_down_cuda(
    int32_t type, const uint64_t* addresses, uint64_t stride, int32_t experts, int32_t rows, int32_t columns, const int64_t* ids, const void* groups, int32_t tokens, int32_t routes, const void* input, float* output, int32_t preserve_missing, void* stream, char* error, size_t capacity) noexcept {
    return protect(error, capacity, [&] {
        return down_cuda(static_cast<ggml_type>(type), addresses, stride, experts, rows, columns, ids, static_cast<const tyloi::cuda::RouteGroup*>(groups), tokens, routes, input, output, preserve_missing, static_cast<cudaStream_t>(stream));

    });
}
int32_t TYLOINFER_PLUGIN_CALL probe(char* error, size_t capacity) noexcept {
    try {
        if (probe_cuda()) return 1;
        if (error && capacity) std::snprintf(error, capacity, "GPU code is not compatible");
    } catch (...) {}
    return 0;
}
int32_t TYLOINFER_PLUGIN_CALL launch_residual_prepare_input_cuda(
        const float* residual,const void* branch,int32_t half_branch,
        const void* injection,int32_t half_injection,const float* norm,
        int64_t tokens,int64_t hidden,int64_t streams,float eps,
        float* updated,float* normalized,void* native_q8,void* stream,char* error,size_t capacity) noexcept {
    return protect(error,capacity,[&] {
        return residual_prepare_input_cuda(residual,branch,half_branch,injection,half_injection,norm,
            tokens,hidden,streams,eps,updated,normalized,native_q8,static_cast<cudaStream_t>(stream));
    });
}
const TyloInferQwen4V1 functions{sizeof(TyloInferQwen4V1), TYLOINFER_QWEN4_INTERFACE_VERSION,
    launch_repeat_hidden_cuda,
    launch_router_projection_cuda,
    launch_residual_mix_q8_cuda,
    launch_residual_activate_mix_q8_cuda,
    launch_gate_up_cuda,
    launch_down_cuda,
    launch_residual_prepare_input_cuda};
const void* TYLOINFER_PLUGIN_CALL get_interface(const char* name, uint32_t version) noexcept {
    return name && std::strcmp(name, TYLOINFER_QWEN4_INTERFACE) == 0 &&
        version == TYLOINFER_QWEN4_INTERFACE_VERSION ? &functions : nullptr;
}
const TyloInferPluginV1 plugin{sizeof(TyloInferPluginV1), TYLOINFER_PLUGIN_ABI,
    TYLOINFER_PLUGIN_CUDA, CUDART_VERSION / 1000, "qwen4", "1.0.0", probe, get_interface};
}
extern "C" TYLOINFER_PLUGIN_EXPORT const TyloInferPluginV1* TYLOINFER_PLUGIN_CALL
tyloinfer_optimization_query(const TyloInferPluginHostV1* host) noexcept {
    if (!host || host->struct_size < sizeof(TyloInferPluginHostV1) ||
        host->abi_version != TYLOINFER_PLUGIN_ABI || host->pointer_bits != sizeof(void*) * 8 ||
        host->cuda_runtime_major != CUDART_VERSION / 1000) return nullptr;
    host_environment = host->environment;
    return &plugin;
}
