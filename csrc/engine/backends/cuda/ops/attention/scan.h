#pragma once

#include "backend.h"

#include <vector>

// Selective state scan (SSD recurrence) shared by linear-attention mixers.
// See engine/backends/cuda/kernels/selective_state_scan.cu for the recurrence and for the
// dtype contract: the recurrent state, parameters and outputs are float32,
// while x/dt/B/C may be f32, f16 or bf16 (all four sharing one dtype).

// One decode step, state[B,H,P,N] updated in place; returns y[B,H,P] f32.
// dt[B,H] is the raw (pre-softplus) time step, dt_bias[H]/a_log[H]/D[H] are f32
// parameters and B/C[B,G,N] are the grouped projections (head h uses group
// h / (H/G)). dt_limit_lo/dt_limit_hi clamp softplus(dt + dt_bias).
tyloi::tensor::DenseTensor selective_state_scan_decode_cuda(
    tyloi::tensor::DenseTensor state, tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor dt,
    tyloi::tensor::DenseTensor dt_bias, tyloi::tensor::DenseTensor a_log, tyloi::tensor::DenseTensor b,
    tyloi::tensor::DenseTensor c, tyloi::tensor::DenseTensor d, double dt_limit_lo, double dt_limit_hi);

// Any-length prefill of the same recurrence: x[B,T,H,P], dt[B,T,H],
// B/C[B,T,G,N] and an optional initial_state[B,H,P,N]. Returns
// {y[B,T,H,P], final_state[B,H,P,N]}, both f32; the result equals T decode
// calls up to floating point rounding.
std::vector<tyloi::tensor::DenseTensor> selective_state_scan_prefill_cuda(
    tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor dt, tyloi::tensor::DenseTensor dt_bias,
    tyloi::tensor::DenseTensor a_log, tyloi::tensor::DenseTensor b, tyloi::tensor::DenseTensor c,
    tyloi::tensor::DenseTensor d, tyloi::tensor::DenseTensor initial_state, double dt_limit_lo, double dt_limit_hi);
