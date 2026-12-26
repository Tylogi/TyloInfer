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
#include "engine/plugins/qwen4/bridge.h"
#include "engine/plugins/cuda.h"
#include <atomic>
#include <stdexcept>
#include <string>

namespace tyloi::optimizations::qwen4 {
namespace {
std::atomic<const TyloInferQwen4V1*> active{};
const TyloInferQwen4V1& api() {
    const auto* value = active.load(std::memory_order_acquire);
    if (!value)
        throw std::logic_error("Qwen4 optimization plugin is not loaded");
    return *value;
}
bool checked(int32_t result, const char* error) {
    if (result < 0)
        throw std::runtime_error(std::string("Qwen4 optimization failed: ") + error);
    return result != 0;
}
static_assert(sizeof(cuda::RouteGroup) == sizeof(TyloInferRouteGroupV1));
static_assert(alignof(cuda::RouteGroup) == alignof(TyloInferRouteGroupV1));
static_assert(offsetof(cuda::RouteGroup, count) == offsetof(TyloInferRouteGroupV1, count));
static_assert(offsetof(cuda::RouteGroup, slots) == offsetof(TyloInferRouteGroupV1, slots));
} // namespace
bool available() noexcept {
    try {
        const auto* value = static_cast<const TyloInferQwen4V1*>(
            plugins::cuda_interface("qwen4", TYLOINFER_QWEN4_INTERFACE, TYLOINFER_QWEN4_INTERFACE_VERSION));
        if (!value || value->struct_size < offsetof(TyloInferQwen4V1, residual_prepare_input_cuda) ||
            value->version != TYLOINFER_QWEN4_INTERFACE_VERSION || !value->repeat_hidden_cuda ||
            !value->router_projection_cuda || !value->residual_mix_q8_cuda || !value->residual_activate_mix_q8_cuda ||
            !value->gate_up_cuda || !value->down_cuda)
            return false;
        active.store(value, std::memory_order_release);
        return true;
    } catch (...) {
        return false;
    }
}
bool tq_indexed_short_available() {
    const auto* f = active.load(std::memory_order_acquire);
    return f &&
           f->struct_size >= offsetof(TyloInferQwen4V1, tq_indexed_short_cuda) + sizeof(f->tq_indexed_short_cuda) &&
           f->tq_indexed_short_cuda;
}
bool tq_indexed_short_cuda(const void* host_jobs, const void* device_jobs, std::uint32_t job_size, const void* input,
                           void* output, int count, int rows, int tile, bool pair, float limit, cudaStream_t stream) {
    if (!tq_indexed_short_available())
        return false;
    char error[256]{};
    return checked(api().tq_indexed_short_cuda(host_jobs, device_jobs, job_size, input, output, count, rows, tile,
                                               int(pair), limit, stream, error, sizeof(error)),
                   error);
}
bool tq_indexed_down_available() {
    const auto* f = active.load(std::memory_order_acquire);
    return f && f->struct_size >= offsetof(TyloInferQwen4V1, tq_indexed_down_cuda) + sizeof(f->tq_indexed_down_cuda) &&
           f->tq_indexed_down_cuda;
}
bool tq_indexed_down_cuda(const void* host_jobs, const void* device_jobs, std::uint32_t job_size, const void* input,
                          void* output, int count, int rows, cudaStream_t stream) {
    if (!tq_indexed_down_available())
        return false;
    char error[256]{};
    return checked(api().tq_indexed_down_cuda(host_jobs, device_jobs, job_size, input, output, count, rows, stream,
                                              error, sizeof(error)),
                   error);
}
bool tq_gr_down_available() {
    const auto& f = api();
    return f.struct_size >= offsetof(TyloInferQwen4V1, tq_gr_down_cuda) + sizeof(f.tq_gr_down_cuda) &&
           f.tq_gr_down_cuda;
}
bool tq_gr_down_cuda(const float* input, const void* down, const void* injection, float* output, float* gates,
                     cudaStream_t stream) {
    if (!tq_gr_down_available())
        return false;
    char error[256]{};
    return checked(api().tq_gr_down_cuda(input, down, injection, output, gates, stream, error, sizeof(error)), error);
}
bool mmq_scaled_available() {
    const auto* value = active.load(std::memory_order_acquire);
    return value &&
           value->struct_size >= offsetof(TyloInferQwen4V1, mmq_scaled_cuda) + sizeof(value->mmq_scaled_cuda) &&
           value->mmq_scaled_cuda;
}
bool mmq_scaled_cuda(const float* input, void* packet, std::int32_t* exponents, int layout, std::int64_t rows,
                     std::int64_t columns, cudaStream_t stream) {
    if (!mmq_scaled_available())
        return false;
    char error[256]{};
    return checked(api().mmq_scaled_cuda(input, packet, exponents, layout, rows, columns, stream, error, sizeof(error)),
                   error);
}
bool tq_gdn_decode_available() {
    const auto& f = api();
    return f.struct_size >= offsetof(TyloInferQwen4V1, tq_gdn_decode_cuda) + sizeof(f.tq_gdn_decode_cuda) &&
           f.tq_gdn_decode_cuda;
}
bool tq_gdn_decode_cuda(const TyloInferQwen4GdnDecodeV1& args, cudaStream_t stream) {
    if (!tq_gdn_decode_available())
        return false;
    char error[256]{};
    return checked(api().tq_gdn_decode_cuda(&args, stream, error, sizeof(error)), error);
}
bool tq_shared_gate_available() {
    const auto& f = api();
    return f.struct_size >= offsetof(TyloInferQwen4V1, tq_shared_gate_cuda) + sizeof(f.tq_shared_gate_cuda) &&
           f.tq_shared_gate_cuda;
}
bool tq_shared_gate_cuda(const void* input, const void* weight, const void* expert, void* output, cudaStream_t stream) {
    if (!tq_shared_gate_available())
        return false;
    char error[256]{};
    return checked(api().tq_shared_gate_cuda(input, weight, expert, output, stream, error, sizeof(error)), error);
}
bool tq_gr_up_available() {
    const auto& f = api();
    return f.struct_size >= offsetof(TyloInferQwen4V1, tq_gr_up_cuda) + sizeof(f.tq_gr_up_cuda) && f.tq_gr_up_cuda;
}
bool tq_gr_up_cuda(const float* input, const float* normalized, const void* weight, float* output,
                   cudaStream_t stream) {
    if (!tq_gr_up_available())
        return false;
    char error[256]{};
    return checked(api().tq_gr_up_cuda(input, normalized, weight, output, stream, error, sizeof(error)), error);
}
bool topk256_available() {
    const auto& f = api();
    return f.struct_size >= offsetof(TyloInferQwen4V1, topk256_cuda) + sizeof(f.topk256_cuda) && f.topk256_cuda;
}
bool topk256_cuda(const void* logits, bool half_input, int32_t* ids, float* weights, float scale, cudaStream_t stream) {
    if (!topk256_available())
        return false;
    char error[256]{};
    return checked(api().topk256_cuda(logits, half_input, ids, weights, scale, stream, error, sizeof(error)), error);
}
bool topk256_rows_available() {
    const auto& f = api();
    return f.struct_size >= offsetof(TyloInferQwen4V1, topk256_rows_cuda) + sizeof(f.topk256_rows_cuda) &&
           f.topk256_rows_cuda;
}
bool topk256_rows_cuda(const void* logits, bool half_input, int32_t* ids, float* weights, int rows, float scale,
                       cudaStream_t stream) {
    if (!topk256_rows_available())
        return false;
    char error[256]{};
    return checked(api().topk256_rows_cuda(logits, half_input, ids, weights, rows, scale, stream, error, sizeof(error)),
                   error);
}
bool topk256_wide_available() {
    const auto& f = api();
    return f.struct_size >= offsetof(TyloInferQwen4V1, topk256_wide_cuda) + sizeof(f.topk256_wide_cuda) &&
           f.topk256_wide_cuda;
}
bool topk256_wide_cuda(const void* logits, bool half_input, int64_t* ids, float* weights, float scale,
                       cudaStream_t stream) {
    if (!topk256_wide_available())
        return false;
    char error[256]{};
    return checked(api().topk256_wide_cuda(logits, half_input, ids, weights, scale, stream, error, sizeof(error)),
                   error);
}
int decode_scratch_words(int rows, int columns, int count) {
    const auto* f = active.load(std::memory_order_acquire);
    if (!f || f->struct_size < offsetof(TyloInferQwen4V1, decode_scratch_words) + sizeof(f->decode_scratch_words) ||
        !f->decode_scratch_words)
        return 0;
    return f->decode_scratch_words(rows, columns, count);
}
bool supports_prefill(int rows, int columns, int major, int minor, int patch) {
    const auto* f = active.load(std::memory_order_acquire);
    return f && f->struct_size >= offsetof(TyloInferQwen4V1, supports_prefill) + sizeof(f->supports_prefill) &&
           f->supports_prefill && f->supports_prefill(rows, columns, major, minor, patch) > 0;
}
bool supports_fixed_experts(int input, int hidden, int output, int routes) {
    const auto* f = active.load(std::memory_order_acquire);
    return f &&
           f->struct_size >= offsetof(TyloInferQwen4V1, supports_fixed_experts) + sizeof(f->supports_fixed_experts) &&
           f->supports_fixed_experts && f->supports_fixed_experts(input, hidden, output, routes) > 0;
}
bool supports_shared_gate(int width) {
    const auto* f = active.load(std::memory_order_acquire);
    return f && f->struct_size >= offsetof(TyloInferQwen4V1, supports_shared_gate) + sizeof(f->supports_shared_gate) &&
           f->supports_shared_gate && f->supports_shared_gate(width) > 0;
}
bool tq_fixed_available() {
    const auto& f = api();
    return f.struct_size >= offsetof(TyloInferQwen4V1, tq_fixed_cuda) + sizeof(f.tq_fixed_cuda) && f.tq_fixed_cuda;
}
bool tq_fixed_cuda(const void* gate, const void* up, const void* down, const void* ids, int id_bytes, const void* input,
                   const float* weights, void* hidden, void* output, int experts, float limit, cudaStream_t stream) {
    if (!tq_fixed_available())
        return false;
    char error[256]{};
    return checked(api().tq_fixed_cuda(gate, up, down, sizeof(TrellisProjectionView), ids, id_bytes, input, weights,
                                       hidden, output, experts, limit, stream, error, sizeof(error)),
                   error);
}
bool tq_wide_available() {
    const auto& f = api();
    return f.struct_size >= offsetof(TyloInferQwen4V1, tq_wide_cuda) + sizeof(f.tq_wide_cuda) && f.tq_wide_cuda;
}
bool tq_wide_cuda(const void* views, int count, const float* input, std::uint32_t* scratch, float* output,
                  cudaStream_t stream) {
    if (!tq_wide_available())
        return false;
    char error[256]{};
    return checked(api().tq_wide_cuda(views, sizeof(TrellisProjectionView), count, input, scratch, output, stream,
                                      error, sizeof(error)),
                   error);
}
bool tq_decode_f32_available() {
    const auto& functions = api();
    return functions.struct_size >=
               offsetof(TyloInferQwen4V1, tq_decode_f32_cuda) + sizeof(functions.tq_decode_f32_cuda) &&
           functions.tq_decode_f32_cuda;
}
bool tq_decode_f32_cuda(const std::uint32_t* words, const std::uint64_t* descriptors, const void* scales,
                        const float* bias, int rows, int columns, const float* input, std::uint32_t* scratch,
                        float* output, cudaStream_t stream) {
    if (!tq_decode_f32_available())
        return false;
    char error[256]{};
    return checked(api().tq_decode_f32_cuda(words, descriptors, scales, bias, rows, columns, input, scratch, output,
                                            stream, error, sizeof(error)),
                   error);
}
bool tq_prefill_f32_available() {
    const auto& functions = api();
    return functions.struct_size >=
               offsetof(TyloInferQwen4V1, tq_prefill_f32_cuda) + sizeof(functions.tq_prefill_f32_cuda) &&
           functions.tq_prefill_f32_cuda;
}
bool tq_prefill_f32_cuda(const void* decoded_half, const float* input, float* partial, float* output, int rows,
                         int columns, int tokens, int output_stride, cudaStream_t stream) {
    if (!tq_prefill_f32_available())
        return false;
    char error[256]{};
    return checked(api().tq_prefill_f32_cuda(decoded_half, input, partial, output, rows, columns, tokens, output_stride,
                                             stream, error, sizeof(error)),
                   error);
}
void repeat_hidden_cuda(const void* input, void* output, int64_t count, int64_t width, int64_t streams, bool half_input,
                        cudaStream_t stream) {
    char error[256]{};
    if (!checked(
            api().repeat_hidden_cuda(input, output, count, width, streams, half_input, stream, error, sizeof(error)),
            error))
        throw std::runtime_error("Qwen4 plugin rejected repeat_hidden_cuda");
}
void router_projection_cuda(const void* input, bool half_input, void* prepared_input, const float* weight,
                            float* output, int32_t tokens, int64_t experts, int64_t width, cudaStream_t stream) {
    char error[256]{};
    if (!checked(api().router_projection_cuda(input, half_input, prepared_input, weight, output, tokens, experts, width,
                                              stream, error, sizeof(error)),
                 error))
        throw std::runtime_error("Qwen4 plugin rejected router_projection_cuda");
}
bool residual_mix_q8_cuda(const void* weight, uint64_t stride, int32_t hidden, int32_t rank, int32_t streams,
                          int32_t tokens, const void* activation, const float* normalized, float* output,
                          cudaStream_t stream) {
    char error[256]{};
    return checked(api().residual_mix_q8_cuda(weight, stride, hidden, rank, streams, tokens, activation, normalized,
                                              output, stream, error, sizeof(error)),
                   error);
}
bool residual_prepare_input_cuda(const float* residual, const void* branch, bool half_branch, const void* injection,
                                 bool half_injection, const float* norm, std::int64_t tokens, std::int64_t hidden,
                                 std::int64_t streams, float eps, float* updated, float* normalized, void* native_q8,
                                 cudaStream_t stream) {
    const auto& functions = api();
    if (functions.struct_size <
            offsetof(TyloInferQwen4V1, residual_prepare_input_cuda) + sizeof(functions.residual_prepare_input_cuda) ||
        !functions.residual_prepare_input_cuda)
        return false;
    char error[256]{};
    return checked(functions.residual_prepare_input_cuda(residual, branch, half_branch, injection, half_injection, norm,
                                                         tokens, hidden, streams, eps, updated, normalized, native_q8,
                                                         stream, error, sizeof(error)),
                   error);
}
bool tq_residual_input_cuda(const float* residual, const void* branch, bool half_branch, const float* prior,
                            const float* norm, int tokens, int hidden, int streams, float eps, float* updated,
                            float* normalized, cudaStream_t stream) {
    const auto& functions = api();
    if (functions.struct_size <
            offsetof(TyloInferQwen4V1, tq_residual_input_cuda) + sizeof(functions.tq_residual_input_cuda) ||
        !functions.tq_residual_input_cuda)
        return false;
    char error[256]{};
    return checked(functions.tq_residual_input_cuda(residual, branch, half_branch, prior, norm, tokens, hidden, streams,
                                                    eps, updated, normalized, stream, error, sizeof(error)),
                   error);
}
bool residual_half_available() {
    const auto& functions = api();
    return functions.struct_size >= offsetof(TyloInferQwen4V1, residual_activate_mix_q8_half_cuda) +
                                        sizeof(functions.residual_activate_mix_q8_half_cuda) &&
           functions.residual_activate_mix_q8_half_cuda;
}
bool residual_finalize_available() {
    const auto& functions = api();
    return functions.struct_size >=
               offsetof(TyloInferQwen4V1, residual_finalize_q8_cuda) + sizeof(functions.residual_finalize_q8_cuda) &&
           functions.residual_finalize_q8_cuda;
}
bool residual_finalize_q8_cuda(const void* weight, uint64_t stride, int hidden, int rank, int streams, int tokens,
                               const float* down, const float* normalized, float* output, cudaStream_t stream) {
    if (!residual_finalize_available())
        return false;
    char error[256]{};
    return checked(api().residual_finalize_q8_cuda(weight, stride, hidden, rank, streams, tokens, down, normalized,
                                                   output, stream, error, sizeof(error)),
                   error);
}
bool residual_activate_mix_q8_half_cuda(const void* weight, uint64_t stride, int hidden, int rank, int streams,
                                        int tokens, const void* down, const void* injection, const void* normalized,
                                        void* output, void* gate, cudaStream_t stream) {
    const auto& functions = api();
    if (functions.struct_size < offsetof(TyloInferQwen4V1, residual_activate_mix_q8_half_cuda) +
                                    sizeof(functions.residual_activate_mix_q8_half_cuda) ||
        !functions.residual_activate_mix_q8_half_cuda)
        return false;
    char error[256]{};
    return checked(functions.residual_activate_mix_q8_half_cuda(weight, stride, hidden, rank, streams, tokens, down,
                                                                injection, normalized, output, gate, stream, error,
                                                                sizeof(error)),
                   error);
}
bool residual_activate_mix_q8_cuda(const void* weight, uint64_t stride, int32_t hidden, int32_t rank, int32_t streams,
                                   int32_t tokens, const float* down, const float* injection, const float* normalized,
                                   float* output, float* gate, cudaStream_t stream) {
    char error[256]{};
    return checked(api().residual_activate_mix_q8_cuda(weight, stride, hidden, rank, streams, tokens, down, injection,
                                                       normalized, output, gate, stream, error, sizeof(error)),
                   error);
}
bool gate_up_cuda(ggml_type type, const uint64_t* gate, const uint64_t* up, uint64_t gate_stride, uint64_t up_stride,
                  int32_t experts, int32_t rows, int32_t columns, const int64_t* ids, const cuda::RouteGroup* groups,
                  int32_t tokens, int32_t routes, const void* input, float* gate_output, float* up_output, void* hidden,
                  cudaStream_t stream) {
    char error[256]{};
    return checked(api().gate_up_cuda(type, gate, up, gate_stride, up_stride, experts, rows, columns, ids, groups,
                                      tokens, routes, input, gate_output, up_output, hidden, stream, error,
                                      sizeof(error)),
                   error);
}
bool down_cuda(ggml_type type, const uint64_t* addresses, uint64_t stride, int32_t experts, int32_t rows,
               int32_t columns, const int64_t* ids, const cuda::RouteGroup* groups, int32_t tokens, int32_t routes,
               const void* input, float* output, bool preserve_missing, cudaStream_t stream) {
    char error[256]{};
    return checked(api().down_cuda(type, addresses, stride, experts, rows, columns, ids, groups, tokens, routes, input,
                                   output, preserve_missing, stream, error, sizeof(error)),
                   error);
}
} // namespace tyloi::optimizations::qwen4
