#pragma once

namespace tyloi::cuda {
class Executor;
}

namespace tyloi::cuda::test {
void verify_gguf_loader_contract();
void verify_gguf_mmq_contract(tyloi::cuda::Executor& executor);
void verify_dense_projection_contract();
} // namespace tyloi::cuda::test

namespace gguf_projection_precision_test {
void check_streamed_q6_rows();
void run_scaled_dense_prefill();
void run_streamed_dense_prefill();
void run_all_format_prefill();
void check_prefill_precision();
void check_parallel_projection(tyloi::cuda::Executor& executor);
} // namespace gguf_projection_precision_test

namespace gguf_residual_prepare_test {
void run_gguf_residual_activation();
void run_gguf_q6_group();
void run_gguf_residual_pre_runtime();
} // namespace gguf_residual_prepare_test

namespace tyloi::cuda::test::gguf_shared_projection_contract {
void verify_shared_projection_inputs(int columns = 256);
} // namespace tyloi::cuda::test::gguf_shared_projection_contract

void small_window_rms_checks();
