#pragma once

#include "engine/ops/ops.h"
#include "engine/state/recurrent/state.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace tyloi::models {

struct LinearInputs {
    tensor::Tensor qk, value, qkv, gate, beta;
    std::int64_t batch = 0, tokens = 0;
    bool split = false;
    tensor::Tensor updates, next_recurrent;
};

struct LinearProjection {
    tensor::Tensor qkv, qk, value, z, alpha, beta;
    std::array<ops::ScaledProjection, 2> scaled;

    // Select tokens from the [1, total, channels] packed projection.
    LinearProjection slice(std::int64_t first, std::int64_t last) const;
    LinearProjection windows(std::int64_t lanes, std::int64_t tokens) const;
};

using LinearView = state::RecurrentView;

struct LinearOutput {
    tensor::Tensor residual, output, normalized;
};

struct LinearAttention {
    std::int64_t key_heads = 0, value_heads = 0, key_dim = 0, value_dim = 0;
    std::int64_t conv_kernel = 0;
    double rms_norm_eps = 1e-6, norm_weight_offset = 1.0;
    tensor::Tensor attn_norm, conv_weight, conv_bias, dt_bias, a_log, linear_norm;
    bool split_in_proj = false, split_dense_zab = false, dense_ab_tail = false;
    bool ab_is_nint = false, dense_out_proj = false, tiled_v_heads = false;
    std::vector<tensor::Tensor> in_proj, qkv_proj, ab_nint_proj;
    tensor::Tensor ab_proj, zab_proj, z_proj, out_proj, out_proj_dense;

    LinearOutput forward(const tensor::Tensor& input, LinearView state, LinearInputs* captured = nullptr,
                         const tensor::Tensor& ffn_norm = {}) const;
    LinearProjection project_inputs(const tensor::Tensor& input, bool capture_recurrent = false,
                                    const tensor::Tensor& ffn_norm = {}) const;
    LinearOutput forward_gated(const tensor::Tensor& input, LinearView state, LinearProjection projection,
                               LinearInputs* captured = nullptr) const;
    LinearOutput forward_verify_rows(const tensor::Tensor& input, LinearView first, LinearProjection projection,
                                     LinearInputs& journal, const tensor::Tensor& addresses) const;
    tensor::Tensor project_output(const tensor::Tensor& gated) const;
    tensor::Tensor prepare_decode_rows(std::span<const LinearView> states) const;
    LinearOutput forward_rows(const tensor::Tensor& input, LinearView first, const tensor::Tensor& addresses) const;
    bool verify_window(std::int64_t batch, std::int64_t tokens) const;
    bool decode_window() const;
    void replay(LinearView state, const LinearInputs& inputs, std::int64_t retained_tokens) const;

  private:
    bool prefill(const tensor::Tensor& input, bool capture_recurrent) const;
    bool prefill_readout(const tensor::Tensor& input, bool capture_recurrent, const tensor::Tensor& ffn_norm) const;
    LinearOutput run(const tensor::Tensor& input, LinearView state, LinearInputs* captured,
                     const tensor::Tensor& ffn_norm, const tensor::Tensor& addresses) const;
    LinearOutput run_projected(const tensor::Tensor& input, LinearView state, LinearProjection projection,
                               LinearInputs* captured, const tensor::Tensor& ffn_norm, const tensor::Tensor& addresses,
                               bool output_projection) const;
};

} // namespace tyloi::models
