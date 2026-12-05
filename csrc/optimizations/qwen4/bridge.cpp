#include "optimizations/qwen4/repeat.h"
#include "optimizations/qwen4/router.h"
#include "optimizations/qwen4/residual.h"
#include "optimizations/qwen4/gate_up.h"
#include "optimizations/qwen4/down.h"
#include "plugins/qwen4.h"
#include "optimizations/qwen4/bridge.h"
#include "engine/plugins/loader.h"
#include "engine/backends/cuda/native/env.h"
#include <atomic>
#include <stdexcept>
#include <string>

namespace tyloi::optimizations::qwen4 {
namespace {
std::atomic<const TyloInferQwen4V1*> active{};
const char* TYLOINFER_PLUGIN_CALL environment(const char* name) noexcept {
    try { return cuda::env_lookup(name); } catch (...) { return nullptr; }
}
const TyloInferPluginHostV1 host{
    sizeof(TyloInferPluginHostV1), TYLOINFER_PLUGIN_ABI, CUDART_VERSION / 1000,
    sizeof(void*) * 8, environment};
const TyloInferQwen4V1& api() {
    const auto* value = active.load(std::memory_order_acquire);
    if (!value) throw std::logic_error("Qwen4 optimization plugin is not loaded");
    return *value;
}
bool checked(int32_t result, const char* error) {
    if (result < 0) throw std::runtime_error(std::string("Qwen4 optimization failed: ") + error);
    return result != 0;
}
static_assert(sizeof(cuda::RouteGroup) == sizeof(TyloInferRouteGroupV1));
static_assert(alignof(cuda::RouteGroup) == alignof(TyloInferRouteGroupV1));
static_assert(offsetof(cuda::RouteGroup, count) == offsetof(TyloInferRouteGroupV1, count));
static_assert(offsetof(cuda::RouteGroup, slots) == offsetof(TyloInferRouteGroupV1, slots));
}
bool available() noexcept {
    try {
        const auto* plugin = plugins::load("qwen4", host);
        if (!plugin) return false;
        char error[256]{};
        if (plugin->probe(error, sizeof(error)) != 1) return false;
        const auto* value = static_cast<const TyloInferQwen4V1*>(
            plugin->get_interface(TYLOINFER_QWEN4_INTERFACE, TYLOINFER_QWEN4_INTERFACE_VERSION));
        if (!value || value->struct_size < offsetof(TyloInferQwen4V1, residual_prepare_input_cuda) ||
            value->version != TYLOINFER_QWEN4_INTERFACE_VERSION ||
            !value->repeat_hidden_cuda ||
            !value->router_projection_cuda ||
            !value->residual_mix_q8_cuda ||
            !value->residual_activate_mix_q8_cuda ||
            !value->gate_up_cuda ||
            !value->down_cuda) return false;
        active.store(value, std::memory_order_release);
        return true;
    } catch (...) { return false; }
}
void repeat_hidden_cuda(const void* input, void* output, int64_t count, int64_t width, int64_t streams, bool half_input, cudaStream_t stream) {
    char error[256]{};
    if (!checked(api().repeat_hidden_cuda(input, output, count, width, streams, half_input, stream, error, sizeof(error)), error)) throw std::runtime_error("Qwen4 plugin rejected repeat_hidden_cuda");
}
void router_projection_cuda(const void* input, bool half_input, void* prepared_input, const float* weight, float* output, int32_t tokens, int64_t experts, int64_t width, cudaStream_t stream) {
    char error[256]{};
    if (!checked(api().router_projection_cuda(input, half_input, prepared_input, weight, output, tokens, experts, width, stream, error, sizeof(error)), error)) throw std::runtime_error("Qwen4 plugin rejected router_projection_cuda");
}
bool residual_mix_q8_cuda(const void* weight, uint64_t stride, int32_t hidden, int32_t rank, int32_t streams, int32_t tokens, const void* activation, const float* normalized, float* output, cudaStream_t stream) {
    char error[256]{};
    return checked(api().residual_mix_q8_cuda(weight, stride, hidden, rank, streams, tokens, activation, normalized, output, stream, error, sizeof(error)), error);
}
bool residual_prepare_input_cuda(const float* residual,const void* branch,bool half_branch,
        const void* injection,bool half_injection,const float* norm,
        std::int64_t tokens,std::int64_t hidden,std::int64_t streams,float eps,
        float* updated,float* normalized,void* native_q8,cudaStream_t stream) {
    const auto& functions=api();
    if(functions.struct_size<sizeof(TyloInferQwen4V1) || !functions.residual_prepare_input_cuda)return false;
    char error[256]{};
    return checked(functions.residual_prepare_input_cuda(residual,branch,half_branch,injection,half_injection,
        norm,tokens,hidden,streams,eps,updated,normalized,native_q8,stream,error,sizeof(error)),error);
}
bool residual_activate_mix_q8_cuda(const void* weight, uint64_t stride, int32_t hidden, int32_t rank, int32_t streams, int32_t tokens, const float* down, const float* injection, const float* normalized, float* output, float* gate, cudaStream_t stream) {
    char error[256]{};
    return checked(api().residual_activate_mix_q8_cuda(weight, stride, hidden, rank, streams, tokens, down, injection, normalized, output, gate, stream, error, sizeof(error)), error);
}
bool gate_up_cuda(ggml_type type, const uint64_t* gate, const uint64_t* up, uint64_t gate_stride, uint64_t up_stride, int32_t experts, int32_t rows, int32_t columns, const int64_t* ids, const cuda::RouteGroup* groups, int32_t tokens, int32_t routes, const void* input, float* gate_output, float* up_output, void* hidden, cudaStream_t stream) {
    char error[256]{};
    return checked(api().gate_up_cuda(type, gate, up, gate_stride, up_stride, experts, rows, columns, ids, groups, tokens, routes, input, gate_output, up_output, hidden, stream, error, sizeof(error)), error);
}
bool down_cuda(ggml_type type, const uint64_t* addresses, uint64_t stride, int32_t experts, int32_t rows, int32_t columns, const int64_t* ids, const cuda::RouteGroup* groups, int32_t tokens, int32_t routes, const void* input, float* output, bool preserve_missing, cudaStream_t stream) {
    char error[256]{};
    return checked(api().down_cuda(type, addresses, stride, experts, rows, columns, ids, groups, tokens, routes, input, output, preserve_missing, stream, error, sizeof(error)), error);
}
}
