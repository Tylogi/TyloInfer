#ifndef TYLOINFER_PLUGIN_QWEN4_H
#define TYLOINFER_PLUGIN_QWEN4_H
#include "abi.h"
#ifdef __cplusplus
extern "C" {
#endif

#define TYLOINFER_QWEN4_INTERFACE "qwen4.cuda"
#define TYLOINFER_QWEN4_INTERFACE_VERSION 1u

/* Packed Q8 activation and GGUF block layouts are part of interface v1.
   Changing their encoding or route layout requires a new interface version.
   groups points to device records with this exact layout. */
typedef struct TyloInferRouteGroupV1 {
    int64_t expert;
    int32_t slots[8];
    int32_t count;
    int32_t reserved;
} TyloInferRouteGroupV1;

typedef struct TyloInferQwen4V1 {
    uint32_t struct_size;
    uint32_t version;
    int32_t (TYLOINFER_PLUGIN_CALL *repeat_hidden_cuda)(
        const void* input, void* output, int64_t count, int64_t width, int64_t streams, int32_t half_input, void* stream,
        char* error, size_t capacity);
    int32_t (TYLOINFER_PLUGIN_CALL *router_projection_cuda)(
        const void* input, int32_t half_input, void* prepared_input, const float* weight, float* output, int32_t tokens, int64_t experts, int64_t width, void* stream,
        char* error, size_t capacity);
    int32_t (TYLOINFER_PLUGIN_CALL *residual_mix_q8_cuda)(
        const void* weight, uint64_t stride, int32_t hidden, int32_t rank, int32_t streams, int32_t tokens, const void* activation, const float* normalized, float* output, void* stream,
        char* error, size_t capacity);
    int32_t (TYLOINFER_PLUGIN_CALL *residual_activate_mix_q8_cuda)(
        const void* weight, uint64_t stride, int32_t hidden, int32_t rank, int32_t streams, int32_t tokens, const float* down, const float* injection, const float* normalized, float* output, float* gate, void* stream,
        char* error, size_t capacity);
    int32_t (TYLOINFER_PLUGIN_CALL *gate_up_cuda)(
        int32_t type, const uint64_t* gate, const uint64_t* up, uint64_t gate_stride, uint64_t up_stride, int32_t experts, int32_t rows, int32_t columns, const int64_t* ids, const void* groups, int32_t tokens, int32_t routes, const void* input, float* gate_output, float* up_output, void* hidden, void* stream,
        char* error, size_t capacity);
    int32_t (TYLOINFER_PLUGIN_CALL *down_cuda)(
        int32_t type, const uint64_t* addresses, uint64_t stride, int32_t experts, int32_t rows, int32_t columns, const int64_t* ids, const void* groups, int32_t tokens, int32_t routes, const void* input, float* output, int32_t preserve_missing, void* stream,
        char* error, size_t capacity);
    /* Optional extension; older plugins retain the Core input preparation. */
    int32_t (TYLOINFER_PLUGIN_CALL *residual_prepare_input_cuda)(
        const float* residual, const void* branch, int32_t half_branch,
        const void* injection, int32_t half_injection, const float* norm,
        int64_t tokens, int64_t hidden, int64_t streams, float eps,
        float* updated, float* normalized, void* native_q8, void* stream,
        char* error, size_t capacity);
} TyloInferQwen4V1;
#ifdef __cplusplus
}
#endif
#endif
