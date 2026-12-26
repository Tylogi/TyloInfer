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

typedef struct TyloInferQwen4GdnDecodeV1 {
    uint32_t struct_size, tiled_heads;
    const float *qkv, *gate, *alpha, *beta, *conv_state, *state, *weight, *dt_bias, *a_log, *norm;
    float *output, *conv_out, *state_out, *workspace;
    float conv_eps;
    double norm_eps;
    // Optional exact Q8_1 epilogue; output is unused when this is non-null.
    void* quantized_output;
} TyloInferQwen4GdnDecodeV1;

typedef struct TyloInferQwen4V1 {
    uint32_t struct_size;
    uint32_t version;
    int32_t(TYLOINFER_PLUGIN_CALL* repeat_hidden_cuda)(const void* input, void* output, int64_t count, int64_t width,
                                                       int64_t streams, int32_t half_input, void* stream, char* error,
                                                       size_t capacity);
    int32_t(TYLOINFER_PLUGIN_CALL* router_projection_cuda)(const void* input, int32_t half_input, void* prepared_input,
                                                           const float* weight, float* output, int32_t tokens,
                                                           int64_t experts, int64_t width, void* stream, char* error,
                                                           size_t capacity);
    int32_t(TYLOINFER_PLUGIN_CALL* residual_mix_q8_cuda)(const void* weight, uint64_t stride, int32_t hidden,
                                                         int32_t rank, int32_t streams, int32_t tokens,
                                                         const void* activation, const float* normalized, float* output,
                                                         void* stream, char* error, size_t capacity);
    int32_t(TYLOINFER_PLUGIN_CALL* residual_activate_mix_q8_cuda)(const void* weight, uint64_t stride, int32_t hidden,
                                                                  int32_t rank, int32_t streams, int32_t tokens,
                                                                  const float* down, const float* injection,
                                                                  const float* normalized, float* output, float* gate,
                                                                  void* stream, char* error, size_t capacity);
    int32_t(TYLOINFER_PLUGIN_CALL* gate_up_cuda)(int32_t type, const uint64_t* gate, const uint64_t* up,
                                                 uint64_t gate_stride, uint64_t up_stride, int32_t experts,
                                                 int32_t rows, int32_t columns, const int64_t* ids, const void* groups,
                                                 int32_t tokens, int32_t routes, const void* input, float* gate_output,
                                                 float* up_output, void* hidden, void* stream, char* error,
                                                 size_t capacity);
    int32_t(TYLOINFER_PLUGIN_CALL* down_cuda)(int32_t type, const uint64_t* addresses, uint64_t stride, int32_t experts,
                                              int32_t rows, int32_t columns, const int64_t* ids, const void* groups,
                                              int32_t tokens, int32_t routes, const void* input, float* output,
                                              int32_t preserve_missing, void* stream, char* error, size_t capacity);
    /* Optional extension; older plugins retain the Core input preparation. */
    int32_t(TYLOINFER_PLUGIN_CALL* residual_prepare_input_cuda)(
        const float* residual, const void* branch, int32_t half_branch, const void* injection, int32_t half_injection,
        const float* norm, int64_t tokens, int64_t hidden, int64_t streams, float eps, float* updated,
        float* normalized, void* native_q8, void* stream, char* error, size_t capacity);
    /* Optional TQ-native GR input stage. Unsupported shapes return zero. */
    int32_t(TYLOINFER_PLUGIN_CALL* tq_residual_input_cuda)(const float* residual, const void* branch,
                                                           int32_t half_branch, const float* prior, const float* norm,
                                                           int32_t tokens, int32_t hidden, int32_t streams, float eps,
                                                           float* updated, float* normalized, void* stream, char* error,
                                                           size_t capacity);
    /* Optional exact FP32 prefill; decoded weights retain their FP16 values. */
    int32_t(TYLOINFER_PLUGIN_CALL* tq_prefill_f32_cuda)(const void* decoded_half, const float* input, float* partial,
                                                        float* output, int32_t rows, int32_t columns, int32_t tokens,
                                                        int32_t output_stride, void* stream, char* error,
                                                        size_t capacity);
    /* Optional exact singleton TQ column-scaled Q8 projection. */
    int32_t(TYLOINFER_PLUGIN_CALL* tq_decode_f32_cuda)(const uint32_t* words, const uint64_t* descriptors,
                                                       const void* scales, const float* bias, int32_t rows,
                                                       int32_t columns, const float* input, uint32_t* scratch,
                                                       float* output, void* stream, char* error, size_t capacity);
    /* Optional fixed TQ experts. Tables are Core TrellisProjectionView, whose
       64-byte layout is checked by both sides before use; eight F16 routes. */
    int32_t(TYLOINFER_PLUGIN_CALL* tq_fixed_cuda)(const void* gate, const void* up, const void* down,
                                                  int32_t view_bytes, const void* ids, int32_t id_bytes,
                                                  const void* input, const float* weights, void* hidden, void* output,
                                                  int32_t experts, float limit, void* stream, char* error,
                                                  size_t capacity);
    /* Optional Qwen4 singleton 256-expert normalized softmax top-8. */
    int32_t(TYLOINFER_PLUGIN_CALL* topk256_cuda)(const void* logits, int32_t half_input, int32_t* ids, float* weights,
                                                 float scale, void* stream, char* error, size_t capacity);
    /* Optional K=2048 column-scaled singleton TQ group, host view array. */
    int32_t(TYLOINFER_PLUGIN_CALL* tq_wide_cuda)(const void* host_views, int32_t view_bytes, int32_t count,
                                                 const float* input, uint32_t* scratch, float* output, void* stream,
                                                 char* error, size_t capacity);
    /* Optional singleton shared gate and GR Up, preserving stage roundings. */
    int32_t(TYLOINFER_PLUGIN_CALL* tq_shared_gate_cuda)(const void* input, const void* weight, const void* expert,
                                                        void* output, void* stream, char* error, size_t capacity);
    int32_t(TYLOINFER_PLUGIN_CALL* tq_gr_up_cuda)(const float* input, const float* normalized, const void* weight,
                                                  float* output, void* stream, char* error, size_t capacity);
    /* Optional exact Qwen4 TQ GR Down and owned singleton GDN recurrence. */
    int32_t(TYLOINFER_PLUGIN_CALL* tq_gr_down_cuda)(const float* input, const void* down, const void* injection,
                                                    float* output, float* gates, void* stream, char* error,
                                                    size_t capacity);
    int32_t(TYLOINFER_PLUGIN_CALL* tq_gdn_decode_cuda)(const TyloInferQwen4GdnDecodeV1* args, void* stream, char* error,
                                                       size_t capacity);
    /* Optional exact scaled FP32 MMQ packet, including the zero guard. */
    int32_t(TYLOINFER_PLUGIN_CALL* mmq_scaled_cuda)(const float* input, void* packet, int32_t* exponents,
                                                    int32_t layout, int64_t rows, int64_t columns, void* stream,
                                                    char* error, size_t capacity);
    /* Optional exact batched TQ wide Down. Host/device arrays describe the
       same immutable Core jobs; unsupported layouts keep the old path. */
    int32_t(TYLOINFER_PLUGIN_CALL* tq_indexed_down_cuda)(const void* host_jobs, const void* device_jobs,
                                                         uint32_t job_bytes, const void* input, void* output,
                                                         int32_t count, int32_t rows, void* stream, char* error,
                                                         size_t capacity);
    /* Optional exact 1..4-token TQ Gate/Up and Down. The host/device arrays
       retain Core job construction, offsets and launch ordering. */
    int32_t(TYLOINFER_PLUGIN_CALL* tq_indexed_short_cuda)(const void* host_jobs, const void* device_jobs,
                                                          uint32_t job_bytes, const void* input, void* output,
                                                          int32_t count, int32_t rows, int32_t tile, int32_t pair,
                                                          float limit, void* stream, char* error, size_t capacity);
    int32_t(TYLOINFER_PLUGIN_CALL* residual_activate_mix_q8_half_cuda)(const void* weight, uint64_t stride,
                                                                       int32_t hidden, int32_t rank, int32_t streams,
                                                                       int32_t tokens, const void* down,
                                                                       const void* injection, const void* normalized,
                                                                       void* output, void* gate, void* stream,
                                                                       char* error, size_t capacity);
    /* Optional final residual readout without an injection projection. */
    int32_t(TYLOINFER_PLUGIN_CALL* residual_finalize_q8_cuda)(const void* weight, uint64_t stride, int32_t hidden,
                                                              int32_t rank, int32_t streams, int32_t tokens,
                                                              const float* down, const float* normalized, float* output,
                                                              void* stream, char* error, size_t capacity);
    /* Optional wide route IDs, preserving the original selection arithmetic. */
    int32_t(TYLOINFER_PLUGIN_CALL* topk256_wide_cuda)(const void* logits, int32_t half_input, int64_t* ids,
                                                      float* weights, float scale, void* stream, char* error,
                                                      size_t capacity);
    /* Optional batched softmax routing, one packet of eight choices per row. */
    int32_t(TYLOINFER_PLUGIN_CALL* topk256_rows_cuda)(const void* logits, int32_t half_input, int32_t* ids,
                                                      float* weights, int32_t rows, float scale, void* stream,
                                                      char* error, size_t capacity);
    /* Optional shape queries. Without a query the host uses its generic path.
       The original launch signatures cannot convey dimensions to a kernel. */
    int32_t(TYLOINFER_PLUGIN_CALL* supports_fixed_experts)(int32_t input, int32_t hidden, int32_t output,
                                                           int32_t routes);
    int32_t(TYLOINFER_PLUGIN_CALL* supports_shared_gate)(int32_t width);
    /* Returns required scratch words per projection, or zero if declined.
       count == 1 selects decode, larger counts use the grouped launch. */
    int32_t(TYLOINFER_PLUGIN_CALL* decode_scratch_words)(int32_t rows, int32_t columns, int32_t count);
    int32_t(TYLOINFER_PLUGIN_CALL* supports_prefill)(int32_t rows, int32_t columns, int32_t blas_major,
                                                     int32_t blas_minor, int32_t blas_patch);
} TyloInferQwen4V1;
#ifdef __cplusplus
}
#endif
#endif
