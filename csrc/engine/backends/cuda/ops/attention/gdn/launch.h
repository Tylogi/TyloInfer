#pragma once

#include "backend.h"

#include <cstdint>
#include <array>
#include <span>
#include <vector>

std::vector<tyloi::tensor::DenseTensor> linear_gate_beta_cuda(tyloi::tensor::DenseTensor alpha,
                                                              tyloi::tensor::DenseTensor beta,
                                                              tyloi::tensor::DenseTensor dt_bias,
                                                              tyloi::tensor::DenseTensor a_log,
                                                              bool stable_softplus = false);
std::vector<tyloi::tensor::DenseTensor> gdn_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                 tyloi::tensor::DenseTensor v, tyloi::tensor::DenseTensor g,
                                                 tyloi::tensor::DenseTensor beta,
                                                 MfqOptional<tyloi::tensor::DenseTensor> state);
std::vector<tyloi::tensor::DenseTensor> gdn_transposed_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                            tyloi::tensor::DenseTensor v, tyloi::tensor::DenseTensor g,
                                                            tyloi::tensor::DenseTensor beta,
                                                            MfqOptional<tyloi::tensor::DenseTensor> state);
std::vector<tyloi::tensor::DenseTensor> gdn_tiled_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                       tyloi::tensor::DenseTensor v, tyloi::tensor::DenseTensor g,
                                                       tyloi::tensor::DenseTensor beta,
                                                       MfqOptional<tyloi::tensor::DenseTensor> state);
std::vector<tyloi::tensor::DenseTensor>
gdn_transposed_tiled_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k, tyloi::tensor::DenseTensor v,
                          tyloi::tensor::DenseTensor g, tyloi::tensor::DenseTensor beta,
                          MfqOptional<tyloi::tensor::DenseTensor> state);
std::vector<tyloi::tensor::DenseTensor>
linear_conv_qkv_gate_prefill_cuda(tyloi::tensor::DenseTensor state, tyloi::tensor::DenseTensor qkv,
                                  tyloi::tensor::DenseTensor weight, tyloi::tensor::DenseTensor alpha,
                                  tyloi::tensor::DenseTensor beta, tyloi::tensor::DenseTensor dt_bias,
                                  tyloi::tensor::DenseTensor a_log, int64_t nk, int64_t nv, int64_t width, double eps);
std::vector<tyloi::tensor::DenseTensor> linear_conv_qkv_gate_scaled_prefill_cuda(
    tyloi::tensor::DenseTensor state, tyloi::tensor::DenseTensor product, tyloi::tensor::DenseTensor row_exponents,
    tyloi::tensor::DenseTensor column_exponents, tyloi::tensor::DenseTensor weight, tyloi::tensor::DenseTensor alpha,
    tyloi::tensor::DenseTensor beta, tyloi::tensor::DenseTensor dt_bias, tyloi::tensor::DenseTensor a_log, int64_t nk,
    int64_t nv, int64_t width, double eps, bool stable_softplus);
std::vector<tyloi::tensor::DenseTensor>
linear_conv_qkv_gate_short_cuda(tyloi::tensor::DenseTensor state, tyloi::tensor::DenseTensor qkv,
                                tyloi::tensor::DenseTensor weight, tyloi::tensor::DenseTensor alpha,
                                tyloi::tensor::DenseTensor beta, tyloi::tensor::DenseTensor dt_bias,
                                tyloi::tensor::DenseTensor a_log, int64_t nk, int64_t nv, int64_t width, double eps);
std::vector<tyloi::tensor::DenseTensor> gdn_inplace_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                         tyloi::tensor::DenseTensor v, tyloi::tensor::DenseTensor g,
                                                         tyloi::tensor::DenseTensor beta,
                                                         tyloi::tensor::DenseTensor state);
std::vector<tyloi::tensor::DenseTensor>
gdn_inplace_transposed_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k, tyloi::tensor::DenseTensor v,
                            tyloi::tensor::DenseTensor g, tyloi::tensor::DenseTensor beta,
                            tyloi::tensor::DenseTensor state);
std::vector<tyloi::tensor::DenseTensor>
gdn_inplace_tiled_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k, tyloi::tensor::DenseTensor v,
                       tyloi::tensor::DenseTensor g, tyloi::tensor::DenseTensor beta, tyloi::tensor::DenseTensor state);
std::vector<tyloi::tensor::DenseTensor>
gdn_inplace_transposed_tiled_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                  tyloi::tensor::DenseTensor v, tyloi::tensor::DenseTensor g,
                                  tyloi::tensor::DenseTensor beta, tyloi::tensor::DenseTensor state);
tyloi::tensor::DenseTensor ssm_conv_silu_cuda(tyloi::tensor::DenseTensor conv_input, tyloi::tensor::DenseTensor weight,
                                              tyloi::tensor::DenseTensor bias, int64_t n_tokens);
tyloi::tensor::DenseTensor ssm_conv_silu_decode_cuda(tyloi::tensor::DenseTensor state, tyloi::tensor::DenseTensor x,
                                                     tyloi::tensor::DenseTensor weight,
                                                     tyloi::tensor::DenseTensor bias);
std::vector<tyloi::tensor::DenseTensor> linear_conv_qkv_decode_cuda(tyloi::tensor::DenseTensor state,
                                                                    tyloi::tensor::DenseTensor qk,
                                                                    tyloi::tensor::DenseTensor v,
                                                                    tyloi::tensor::DenseTensor weight,
                                                                    tyloi::tensor::DenseTensor bias, int64_t nk,
                                                                    int64_t nv, int64_t dk, int64_t dv, double eps);
std::vector<tyloi::tensor::DenseTensor> linear_conv_qkv_prefill_cuda(tyloi::tensor::DenseTensor state,
                                                                     tyloi::tensor::DenseTensor qk,
                                                                     tyloi::tensor::DenseTensor v,
                                                                     tyloi::tensor::DenseTensor weight,
                                                                     tyloi::tensor::DenseTensor bias, int64_t nk,
                                                                     int64_t nv, int64_t dk, int64_t dv, double eps);
std::vector<tyloi::tensor::DenseTensor>
linear_conv_qkv_gate_decode_cuda(tyloi::tensor::DenseTensor state, tyloi::tensor::DenseTensor qk,
                                 tyloi::tensor::DenseTensor v, tyloi::tensor::DenseTensor weight,
                                 tyloi::tensor::DenseTensor alpha, tyloi::tensor::DenseTensor beta,
                                 tyloi::tensor::DenseTensor dt_bias, tyloi::tensor::DenseTensor a_log, int64_t nk,
                                 int64_t nv, int64_t dk, int64_t dv, double eps);

// Workspace counters start at zero and reset after each completed decode.
// With inplace_state, every CTA owns disjoint recurrent columns and returns the
// updated input storage. The caller must exclusively own that recurrent state.
// Optional CUDA int64 [B,3] addresses select independently owned convolution,
// recurrent states and counters. This requires inplace_state; convolution is committed
// after every core CTA completes, and the returned state aliases row zero.
int gdn_decode_tiles(int device, std::int64_t batch, std::int64_t value_heads);
tyloi::tensor::DenseTensor
gdn_decode_state_host_addresses(std::span<const std::array<const tyloi::tensor::DenseTensor*, 3>> rows);
tyloi::tensor::DenseTensor
gdn_decode_state_addresses(std::span<const std::array<const tyloi::tensor::DenseTensor*, 3>> rows,
                           tyloi::tensor::Device device);
std::vector<tyloi::tensor::DenseTensor> gdn_decode_core_cuda(
    tyloi::tensor::DenseTensor qkv, tyloi::tensor::DenseTensor output_gate, tyloi::tensor::DenseTensor alpha,
    tyloi::tensor::DenseTensor beta, tyloi::tensor::DenseTensor convolution_state,
    tyloi::tensor::DenseTensor recurrent_state, tyloi::tensor::DenseTensor convolution_weight,
    tyloi::tensor::DenseTensor dt_bias, tyloi::tensor::DenseTensor a_log, tyloi::tensor::DenseTensor norm_weight,
    int64_t key_heads, int64_t value_heads, int64_t width, double convolution_eps, double norm_eps, bool silu_gate,
    bool output_half, bool transposed_state, tyloi::tensor::DenseTensor workspace = {}, bool inplace_state = false,
    tyloi::tensor::DenseTensor state_addresses = {}, bool tiled_heads = false, bool quantize_output = false,
    bool position_major = false, bool (*numeric)(const void*, std::uintptr_t) = nullptr);
// Write speculative prefix snapshots with the producing core; no state-copy launches.
// Batch one speculative sequence (2..8 rows, width128/taps4). The recurrence
// stays in registers; prefix snapshots retain the existing rollback contract.
// Recurrent state is updated in place. Returned convolution state is separate
// and must be committed only after the window kernel completes on its stream.
std::vector<tyloi::tensor::DenseTensor> gdn_decode_window_cuda(
    const tyloi::tensor::DenseTensor& qkv, const tyloi::tensor::DenseTensor& output_gate,
    const tyloi::tensor::DenseTensor& alpha, const tyloi::tensor::DenseTensor& beta,
    const tyloi::tensor::DenseTensor& convolution_state, const tyloi::tensor::DenseTensor& recurrent_state,
    const tyloi::tensor::DenseTensor& convolution_weight, const tyloi::tensor::DenseTensor& dt_bias,
    const tyloi::tensor::DenseTensor& a_log, const tyloi::tensor::DenseTensor& norm_weight, int key_heads,
    int value_heads, int confirmed, double convolution_eps, double norm_eps, bool silu_gate, bool output_half,
    bool transposed_state, const std::vector<tyloi::tensor::DenseTensor>& checkpoint_convolution,
    const std::vector<tyloi::tensor::DenseTensor>& checkpoint_recurrent, bool tiled_heads = false,
    bool quantize_output = false, bool position_major = false, const tyloi::tensor::DenseTensor& state_addresses = {});

std::vector<tyloi::tensor::DenseTensor> gdn_decode_core_checkpoint_cuda(
    tyloi::tensor::DenseTensor qkv, tyloi::tensor::DenseTensor output_gate, tyloi::tensor::DenseTensor alpha,
    tyloi::tensor::DenseTensor beta, tyloi::tensor::DenseTensor convolution_state,
    tyloi::tensor::DenseTensor recurrent_state, tyloi::tensor::DenseTensor convolution_weight,
    tyloi::tensor::DenseTensor dt_bias, tyloi::tensor::DenseTensor a_log, tyloi::tensor::DenseTensor norm_weight,
    int64_t key_heads, int64_t value_heads, int64_t width, double convolution_eps, double norm_eps, bool silu_gate,
    bool output_half, bool transposed_state, tyloi::tensor::DenseTensor workspace, bool inplace_state,
    tyloi::tensor::DenseTensor checkpoint_convolution, tyloi::tensor::DenseTensor checkpoint_recurrent,
    bool tiled_heads = false, bool quantize_output = false, bool position_major = false);
