#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "plugins/cuda/trellis.h"

#ifdef _WIN32
#define TYLOINFER_TRELLIS_API __declspec(dllexport)
#else
#define TYLOINFER_TRELLIS_API
#endif

// dtype=0: FP16; dtype=1: BF16; dtype=2: FP32 input/output. FP32 accumulation;
// FP16 factors shared scales after partial dots, BF16/FP32 reconstruct FP16
// weights. Workspaces and outputs are supplied by the caller.
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_gemv(TrellisProjectionView weight, const void* x, void* output, int dtype,
                                                 int warps, int rows_per_block, cudaStream_t stream);
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_swiglu(TrellisProjectionView gate, TrellisProjectionView up, const void* x,
                                                   void* hidden, int dtype, int warps, int rows_per_block,
                                                   cudaStream_t stream);
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_ffn(TrellisProjectionView gate, TrellisProjectionView up,
                                                TrellisProjectionView down, const void* x, void* hidden, void* output,
                                                int dtype, cudaStream_t stream);
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_decode_rows(TrellisProjectionView weight, int first, int count,
                                                        void* output, cudaStream_t stream);
int tq_decode_scaled_rows(TrellisProjectionView weight, int first, int count, std::int32_t* exponents, void* output,
                          cudaStream_t stream);

// Device arrays of ordinary projections, with per-row precision dispatch.
// The caller validates views before uploading them. max_rows must cover every
// view.rows. Strides count elements; input_stride=0 shares one input vector.
// This batches computations without introducing a routed weight wire format.
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_gemv_batch(const TrellisProjectionView* weights, const void* x,
                                                       void* output, int count, int max_rows, int input_stride,
                                                       int output_stride, int dtype, int warps, int rows_per_block,
                                                       cudaStream_t stream);
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_swiglu_batch(const TrellisProjectionView* gate,
                                                         const TrellisProjectionView* up, const void* x, void* hidden,
                                                         int count, int max_rows, int input_stride, int output_stride,
                                                         int dtype, int warps, int rows_per_block, cudaStream_t stream);
// Fixed pinned resident views: singleton FP16 routes, native int32/int64 IDs.
// Invalid IDs or missing projection views write zero for the complete route.
extern "C" TYLOINFER_TRELLIS_API int
mfq_tq_fixed_resident_swiglu_f16(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                                 const TrellisProjectionView* down, const void* ids, int id_bytes, const void* input,
                                 void* hidden, int routes, int rows, int experts, float limit, cudaStream_t stream);
extern "C" TYLOINFER_TRELLIS_API int
mfq_tq_fixed_resident_down_f16(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                               const TrellisProjectionView* down, const void* ids, int id_bytes, const void* hidden,
                               void* output, int routes, int rows, int width, int experts, cudaStream_t stream);
// Exactly eight singleton routes; preserves rounded-pair weighted summation.
extern "C" TYLOINFER_TRELLIS_API int
mfq_tq_fixed_resident_down_reduce_f16(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                                      const TrellisProjectionView* down, const void* ids, int id_bytes,
                                      const void* hidden, const float* weights, void* output, int rows, int width,
                                      int experts, cudaStream_t stream);

// Runtime view tables indexed by device expert IDs. Callers publish selected
// immutable views on this stream and retain their images until completion.
// This avoids rebuilding/uploading a selected-view array for every token.
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_routed_swiglu(const TrellisProjectionView* gate,
                                                          const TrellisProjectionView* up, const int64_t* ids,
                                                          const void* x, void* hidden, int routes, int hidden_rows,
                                                          int dtype, float limit, cudaStream_t stream);
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_routed_down(const TrellisProjectionView* down, const int64_t* ids,
                                                        const void* hidden, void* output, int routes, int output_rows,
                                                        int hidden_width, int dtype, cudaStream_t stream);

extern "C" TYLOINFER_TRELLIS_API int mfq_tq_parallel(const TrellisProjectionJob* jobs, int count, int total_blocks,
                                                     const void* x, void* output, int tokens, int input_stride,
                                                     int output_stride, int dtype, cudaStream_t stream);
// Token reuse with projection-major output. Job i writes contiguous
// [tokens, weight.rows] at output + output_offset*tokens. The same static
// row plan is reused; input is contiguous [tokens,input_stride].
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_parallel_tokens(const TrellisProjectionJob* jobs, int count,
                                                            int total_blocks, const void* x, void* output, int tokens,
                                                            int input_stride, int dtype, cudaStream_t stream);

// Short projections with transient Q8 activations (16-element groups).
// The procedural Gaussian book is evaluated as centered 10-bit integers;
// dp2a accumulates their dot with Q8 before FP32 scaling and output.
// Storage stays TQ. Each 512-column input tile stores Q8 token planes,
// followed by paired gain/offset planes. Each input slot needs at least
// tokens*round_up(input_columns,512)*3/2 bytes, aligned to 16.
// The ordinary/grouped API needs groups slots. Parallel needs one shared
// slot when all projections use row scales, or count+1 slots when any
// projection uses column scales. Weights retain their original padding.
// Supports 1..4 input tokens, dtype 0 (FP16) or 2 (FP32); input and output
// must not alias workspace. Native short projections use this path for
// both FP16 and FP32, including a single input token.
// In parallel, joined_count leading projections can write a contiguous
// [tokens, joined_rows] prefix. The caller validates joined_rows equals the
// sum of their row counts; remaining projections stay projection-major.
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_q8_tokens(TrellisProjectionView weight, const void* x, void* output,
                                                      int tokens, int groups, int dtype, void* workspace,
                                                      uint64_t workspace_bytes, cudaStream_t stream);
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_q8_residual_tokens(TrellisProjectionView weight, const float* input,
                                                               const float* normalized, float* output, int rows,
                                                               int streams, bool injection, void* workspace,
                                                               uint64_t workspace_bytes, cudaStream_t stream);
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_q8_residual_down(TrellisProjectionView weight, const float* input,
                                                             const uint16_t* injection, float* output, float* gates,
                                                             int rows, int streams, void* workspace,
                                                             uint64_t workspace_bytes, cudaStream_t stream);
// host_jobs and device_jobs describe identical immutable projections. Small
// batches of host descriptors become kernel parameters, avoiding per-block
// descriptor fetches without limiting the total projection count.
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_q8_parallel_tokens(const TrellisProjectionJob* host_jobs,
                                                               const TrellisProjectionJob* device_jobs, int count,
                                                               int total_blocks, const void* x, void* output,
                                                               int tokens, int input_stride, int dtype, void* workspace,
                                                               uint64_t workspace_bytes, int joined_count,
                                                               int joined_rows, cudaStream_t stream);

namespace tyloi::cuda {
struct RouteGroup;
}
// Convert shared raw image addresses and the shared GPU route groups into
// ordinary indexed jobs. Missing images produce empty jobs. Group size <= 4.
extern "C" TYLOINFER_TRELLIS_API int
mfq_tq_prepare_image_indexed(const std::uint64_t* addresses, const std::int64_t* ids,
                             const tyloi::cuda::RouteGroup* groups, TrellisIndexedProjectionJob* jobs, int slots,
                             int routes, int experts, int input, int output, bool routed_input, cudaStream_t stream);
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_prepare_resident_indexed(
    const TrellisProjectionView* gate, const TrellisProjectionView* up, const TrellisProjectionView* down,
    const int64_t* ids, TrellisIndexedProjectionJob* gate_up, TrellisIndexedProjectionJob* output_jobs, int slots,
    int routes, int experts, int input, int hidden, int output, int tile, cudaStream_t stream,
    const std::uint8_t* ready = nullptr, const std::uint64_t* admission_ready = nullptr);
extern "C" TYLOINFER_TRELLIS_API int
mfq_tq_snapshot_resident_slots(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                               const TrellisProjectionView* down, const uint8_t* ready, const int64_t* ids,
                               TrellisProjectionView* slots, int routes, int experts, cudaStream_t stream,
                               const std::uint64_t* admission_ready);
// Read the integer type of the router output directly. The legacy entry points already take INT64.
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_prepare_resident_indexed_native(
    const TrellisProjectionView* gate, const TrellisProjectionView* up, const TrellisProjectionView* down,
    const void* ids, int id_bytes, TrellisIndexedProjectionJob* gate_up, TrellisIndexedProjectionJob* output_jobs,
    int slots, int routes, int experts, int input, int hidden, int output, int tile, cudaStream_t stream,
    const std::uint8_t* ready = nullptr, const std::uint64_t* admission_ready = nullptr);
extern "C" TYLOINFER_TRELLIS_API int
mfq_tq_snapshot_resident_slots_native(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                                      const TrellisProjectionView* down, const std::uint8_t* ready, const void* ids,
                                      int id_bytes, TrellisProjectionView* slots, int routes, int experts,
                                      cudaStream_t stream, const std::uint64_t* admission_ready = nullptr);
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_resident_slot_swiglu(const TrellisProjectionView* gate,
                                                                 const TrellisProjectionView* up, const void* input,
                                                                 void* hidden, int routes, int rows, int dtype,
                                                                 float limit, cudaStream_t stream);
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_resident_slot_down(const TrellisProjectionView* down, const void* hidden,
                                                               void* output, int routes, int rows, int width, int dtype,
                                                               cudaStream_t stream);
// Two ordinary projections sharing eight inputs. The native planner fills
// complete eight-row jobs, leaving short remainders to the SIMT pair kernel.
struct TrellisIndexedWidePairJob {
    TrellisProjectionView weight, second;
    int64_t input_offsets[8], output_offsets[8];
    int count;
};
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_indexed_wide_swiglu(const TrellisIndexedWidePairJob* jobs, const void* x,
                                                                void* output, int count, int max_rows, int dtype,
                                                                int token_tile, float limit, cudaStream_t stream);
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_indexed_wide(const TrellisIndexedWideProjectionJob* jobs, const void* x,
                                                         void* output, int count, int max_rows, int dtype,
                                                         int token_tile, cudaStream_t stream);
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_indexed(const TrellisIndexedProjectionJob* jobs, const void* x,
                                                    void* output, int count, int max_rows, int dtype, int token_tile,
                                                    cudaStream_t stream);
// Round both projections to dtype before activation. Positive limit clamps
// Gate above limit and Up to [-limit,limit], matching clipped SwiGLU.
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_indexed_swiglu(const TrellisIndexedProjectionJob* jobs, const void* x,
                                                           void* output, int count, int max_rows, int dtype,
                                                           int token_tile, float limit, cudaStream_t stream);

// FP16 prefill plan over ordinary Gate/Up/Down views. Each job owns count
// slots starting at first; slots select flattened [token,route] output pairs.
// The caller validates view geometry, 0<count<=capacity and nonoverlapping
// valid slots, and retains every compressed image until stream completion.
struct TrellisPrefillMoeJob {
    TrellisProjectionView gate, up, down;
    int64_t first;
    int count;
};
// Split arithmetic phases for the shared routed pipeline. GU writes hidden
// into activations; Down consumes that same storage. The caller retains it
// across phases and supplies a phase-specific job table with ready images.
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_prefill_moe_phase(const TrellisPrefillMoeJob* jobs, const int64_t* slots,
                                                              const void* input, void* pairs, int batch, int capacity,
                                                              int input_width, int hidden_width, int routes,
                                                              float limit, void* activations, uint64_t activation_bytes,
                                                              bool down, cudaStream_t stream);
extern "C" TYLOINFER_TRELLIS_API int
mfq_tq_prefill_moe_gemm_phase(const TrellisPrefillMoeJob* jobs, const int64_t* slots, const void* input, void* pairs,
                              int batch, int capacity, int input_width, int hidden_width, int routes, float limit,
                              void* workspace, uint64_t workspace_bytes, void* activations, uint64_t activation_bytes,
                              void* blas, bool down, cudaStream_t stream);
extern "C" TYLOINFER_TRELLIS_API int
mfq_tq_prefill_moe_compact_phase(const TrellisPrefillMoeJob* jobs, const int64_t* slots, const int64_t* bounds,
                                 const void* input, void* pairs, int batch, int capacity, int64_t first_slot,
                                 int64_t rows, int input_width, int hidden_width, int routes, float limit,
                                 void* workspace, uint64_t workspace_bytes, void* activations,
                                 uint64_t activation_bytes, bool down, cudaStream_t stream);
// FP16 WMMA requires SM70; older devices keep ordinary projection kernels.
// Scratch bytes: align16(B*T*max(K,H)*2)+align16(B*T*H*2)+B*T*max(K,H)*2.
// Scratch must not alias input, pairs, plans, slots or compressed images.
// There are no allocations, persistent expanded weights or BLAS dependencies.
// Gate and Up must be ready at launch; Down waits on the supplied event.
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_prefill_moe(const TrellisPrefillMoeJob* jobs, const int64_t* slots,
                                                        const void* input, void* pairs, int batch, int capacity,
                                                        int input_width, int hidden_width, int routes, float limit,
                                                        void* activations, uint64_t activation_bytes,
                                                        cudaEvent_t down_ready, cudaStream_t stream);

// The same plan with bounded decoded FP16 tiles and batched cuBLAS GEMM.
// All FP16 activations/bias semantics match mfq_tq_prefill_moe. The caller
// supplies a per-stream cublasHandle_t. Weight scratch needs B*max(K,H)*2
// bytes for at least one row; activation scratch is align16(B*T*max(K,H)*2)
// +B*T*max(K,2H)*4. Neither buffer may alias inputs, outputs, plans or weights.
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_prefill_moe_gemm(const TrellisPrefillMoeJob* jobs, const int64_t* slots,
                                                             const void* input, void* pairs, int batch, int capacity,
                                                             int input_width, int hidden_width, int routes, float limit,
                                                             void* workspace, uint64_t workspace_bytes,
                                                             void* activations, uint64_t activation_bytes, void* blas,
                                                             cudaEvent_t down_ready, cudaStream_t stream);

// The WMMA launch packs only valid routes. Adjacent bounds delimit each job.
extern "C" TYLOINFER_TRELLIS_API int
mfq_tq_prefill_moe_compact(const TrellisPrefillMoeJob* jobs, const int64_t* slots, const int64_t* bounds,
                           const void* input, void* pairs, int batch, int capacity, int64_t first_slot, int64_t rows,
                           int input_width, int hidden_width, int routes, float limit, void* workspace,
                           uint64_t workspace_bytes, void* activations, uint64_t activation_bytes,
                           cudaEvent_t down_ready, cudaStream_t stream);

extern "C" TYLOINFER_TRELLIS_API int mfq_tq_gemv_tokens(TrellisProjectionView weight, const void* x, void* output,
                                                        int tokens, int dtype, cudaStream_t stream);
// FP16 prefill with bounded temporary decoded rows. Workspace never caches
// expanded weights; it is reused for each row tile and supplied by the caller.
// Bias uses an FP32 tile epilogue so it is added before output rounding.
// blas is the caller's cublasHandle_t; CUDA errors are returned directly,
// CUBLAS errors as 1000+status. No allocations or handles created in the call.
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_gemm(TrellisProjectionView weight, const void* x, void* output, int tokens,
                                                 void* workspace, uint64_t workspace_bytes, void* blas,
                                                 cudaStream_t stream);
// Each input group uses only its corresponding contiguous output-row range.
// Input [tokens,groups,input_columns], output [tokens,weight.rows].
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_grouped_tokens(TrellisProjectionView weight, const void* x, void* output,
                                                           int tokens, int groups, int dtype, cudaStream_t stream);
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_grouped_gemm(TrellisProjectionView weight, const void* x, void* output,
                                                         int tokens, int groups, void* workspace,
                                                         uint64_t workspace_bytes, void* blas, cudaStream_t stream);
// BF16/FP32 prefill, retaining the source activation precision and exact FP16
// weight reconstruction. FP32 GEMM uses pedantic math (no TF32 truncation).
// Transient row/input/output tiles all fit in the supplied workspace.
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_float_gemm(TrellisProjectionView weight, const void* x, void* output,
                                                       int tokens, int groups, int dtype, void* workspace,
                                                       uint64_t workspace_bytes, void* blas, cudaStream_t stream);
// Exact FP32 prefill: decode a larger wave, then run the original minimum-
// workspace GEMM subtiles on independent owned streams/handles. Fan-in is
// enqueued on stream before returning; failures drain all workers.
extern "C" TYLOINFER_TRELLIS_API int
mfq_tq_float_gemm_parallel(TrellisProjectionView weight, const float* x, float* output, int tokens, void* workspace,
                           uint64_t workspace_bytes, int workers, void* const* handles, const cudaStream_t* streams,
                           cudaEvent_t ready, const cudaEvent_t* done, cudaStream_t stream);
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_swiglu_tokens(TrellisProjectionView gate, TrellisProjectionView up,
                                                          const void* x, void* output, int tokens, int dtype,
                                                          cudaStream_t stream);
// Contiguous [tokens, routes, width] expert outputs and FP32 [tokens, routes]
// routing weights. Accumulate in FP32 and round once to the output dtype.
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_weighted_reduce(const void* expert_output, const float* weights,
                                                            void* output, int tokens, int routes, int width, int dtype,
                                                            cudaStream_t stream);
// Null ids decodes consecutive rows; non-null ids is a device int64 array.
// Only selected embedding rows are materialized. Expert projections use GEMV.
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_embedding(TrellisProjectionView weight, const int64_t* ids, int count,
                                                      void* output, int dtype, cudaStream_t stream);
// Each view selects one ordinary TQ row, potentially from different tables.
// Views and compressed payload may reside in a caller-owned mapped packet.
extern "C" TYLOINFER_TRELLIS_API int mfq_tq_embedding_rows(const TrellisProjectionView* rows, int count, int columns,
                                                           void* output, int dtype, cudaStream_t stream);
