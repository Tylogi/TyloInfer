#pragma once

#include "../numeric_type.h"
#include <cuda_runtime_api.h>
#include <cstdint>

namespace tyloi::cuda::moe_raw {
/** Select the original router kernel after host-side policy resolution. */
enum class RouterKernel { generic, cached, fixed_128, fixed_256, fixed_sqrt_256, fixed_512 };
/** Describe original top-k routing inputs, flags and output buffers. */
struct Router {
    const void* logits;
    const float* bias;
    int32_t* ids;
    float* weights;
    int rows, experts, bias_stride, top_k;
    bool sigmoid, sqrt_softplus, normalize, delayed_softmax;
    float norm_floor, scale;
    NumericType type;
    RouterKernel kernel;
};
/** Launch the original router kernel on the supplied stream. */
void topk(const Router&, cudaStream_t);
/** Compute the original sqrt-softplus weights for selected experts. */
void sqrt_weights(const void* logits, const int32_t* ids, float* weights, int rows, int experts, int top_k, float floor,
                  float scale, NumericType, cudaStream_t);
/** Describe caller-owned route-map workspaces and optional additional tilings. */
struct RouteMap {
    const int32_t* ids;
    int32_t *counts, *cursors, *ids_dst, *expert_bounds, *tile_bounds, *tile_experts;
    int32_t *secondary_bounds, *secondary_experts, *tertiary_bounds, *tertiary_experts;
    int pairs, experts, tile, secondary_tile, tertiary_tile;
};
/** Build the original count, prefix, tile and scatter maps on one stream. */
void build_map(const RouteMap&, cudaStream_t);
/** Reduce route-weighted outputs in their original storage precision. */
void reduce(const void*, const float*, void*, int tokens, int routes, int width, NumericType, cudaStream_t);
// Round host pairs to the input storage type, then accumulate in route order
// with separately rounded FP32 products and additions. The caller joins host
// completion before passing both optional host pointers.
void reduce_rounded_pairs(const void*, const float*, void*, int tokens, int routes, int width, NumericType,
                          cudaStream_t, const float* host_values = nullptr, const std::uint32_t* host_masks = nullptr);
// The caller waits for host completion before writing disjoint CPU route slots.
void merge_host_pairs(void*, const float*, const std::uint32_t*, int tokens, int routes, int width, NumericType,
                      cudaStream_t);
/** Apply the original split SiLU or GELU gate. */
void glu(const void*, void*, int rows, int width, bool gelu, cudaStream_t);
/** Fill the original single- and double-precision sigmoid tables. */
void sigmoid_table(void*, cudaStream_t);
/** Apply the rounded FP16 SwiGLU path using the selected table half. */
void rounded(const void*, const void*, const void*, void*, int64_t count, bool double_table, cudaStream_t);
/** Multiply routing weights in place by selected expert scales. */
void expert_scale(float*, const int32_t*, const float*, int count, cudaStream_t);
/** Add a sigmoid-gated shared output. */
void add_shared(const void*, const void*, const float*, void*, int rows, int width, cudaStream_t);
/** Reduce routed outputs and add a sigmoid-gated shared output. */
void reduce_shared(const void*, const float*, const void*, const float*, void*, int tokens, int routes, int width,
                   cudaStream_t);
} // namespace tyloi::cuda::moe_raw
