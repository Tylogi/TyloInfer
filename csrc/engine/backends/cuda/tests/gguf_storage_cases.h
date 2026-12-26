#pragma once

namespace gguf_storage_test {
int run_iq2_fractional_cpu_reference();
void verify_gguf_native_fused_rms_input();
void verify_gguf_native_fused_residual_input();
void verify_gguf_residual_rms_order();
void verify_gguf_native_fused_hidden_quantization();
void verify_gguf_weight_packet_preferences();
void verify_gguf_corrected_normalized_input();
void run_q2_packed_affine();
void run_quad_compute_storage();
int run_quad_split_activation_checks();
void run_quad_token_vectors();
} // namespace gguf_storage_test
