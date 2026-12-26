#pragma once

namespace tyloi::cuda::test::gguf_runtime_contract {
void verify_partial_batch_retry();
void verify_projection_subsets();
void verify_shared_canonical_rows();
void verify_direct_chain();
void verify_uneven_prefill();
void verify_three_image_coverage();
void verify_aggregate_edges();
void verify_compact_moe();
void verify_hadamard_moe();
void verify_compact_projection();
void verify_hadamard_projection();
void verify_residual_mix();
} // namespace tyloi::cuda::test::gguf_runtime_contract

namespace gguf_input_test {
void check();
} // namespace gguf_input_test

namespace gguf_resident_prepare_test {
void run(int slots, int experts, int tokens);
void check();
} // namespace gguf_resident_prepare_test

namespace gguf_rotation_test {
void check();
} // namespace gguf_rotation_test

namespace gguf_routed_reduce_test {
void run_fused_expert_reduce();
}
