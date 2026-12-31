#include "runtime_state_cases.h"
#include "tests/support/check.h"
#include "execution_fixture.h"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        return 77;
    TestExecution execution;
    if (argc == 2) {
        const std::string_view option(argv[1]);
        if (option == "--attention-prefix-check")
            return tyloi::cuda::test::runtime_state::check_attention_logical_prefix()
                       ? 0
                       : tyloi::test::skip_test("FP16 MMA requires Volta or newer");
        else if (option == "--tq-tp-check")
            tyloi::cuda::test::runtime_state::check_tq_parallel(execution, devices);
        else if (option == "--kv-expert-loan-check") {
            tyloi::cuda::test::runtime_state::check_kv_expert_loan();
            tyloi::cuda::test::runtime_state::check_kv_projection_loan();
            tyloi::cuda::test::runtime_state::check_reused_projection_observer();
        } else if (option == "--kv-append-check") {
            tyloi::cuda::test::runtime_state::check_exclusive_kv(execution);
            tyloi::cuda::test::runtime_state::check_decode_kv_append();
        } else if (option == "--workspace-loan-check") {
            tyloi::cuda::test::runtime_state::check_workspace_loan();
            tyloi::cuda::test::runtime_state::check_residency_workspace_policy();
            tyloi::cuda::test::runtime_state::check_graph_workspace_reuse();
        } else if (option == "--conditional-compact-sampling-check")
            tyloi::cuda::test::runtime_sampling::check_conditional_compact_sampling();
        else if (option == "--sampling-fallback-check")
            tyloi::cuda::test::runtime_state::check_sampling_fallback();
        else if (option == "--sampling-check")
            tyloi::cuda::test::runtime_sampling::check_sampling_keys();
        else if (option == "--transfer-copy-check")
            tyloi::cuda::test::runtime_transfer_copy::check_transfer_copy();
        else if (option == "--mapped-copy-check")
            tyloi::cuda::test::runtime_mapped_copy::check_mapped_copy();
        else
            throw std::invalid_argument("unknown CUDA runtime state check");
        return 0;
    }
    tyloi::cuda::test::runtime_state::check(argc == 1, "usage: mfq-cuda-engine-state-test [check]");
    tyloi::cuda::test::runtime_state::check_dma_copy_buckets();
    tyloi::cuda::test::runtime_inline_tensor::check_inline_tensors(execution.device);
    tyloi::cuda::test::runtime_state::check_captured_cat();
    tyloi::cuda::test::runtime_state::check_workspace_loan();
    tyloi::cuda::test::runtime_state::check_residency_workspace_policy();
    tyloi::cuda::test::runtime_state::check_kv_memory(execution);
    tyloi::cuda::test::runtime_state::check_exclusive_kv(execution);
    tyloi::cuda::test::runtime_state::check_decode_kv_append();
    tyloi::cuda::test::runtime_state::check_kv_expert_loan();
    tyloi::cuda::test::runtime_state::check_kv_projection_loan();
    tyloi::cuda::test::runtime_state::check_reused_projection_observer();
    tyloi::cuda::test::runtime_state::check_graph_workspace_reuse();
    tyloi::cuda::test::runtime_state::check_gelu_approximations();
    tyloi::cuda::test::runtime_state::check_streamed_graph_segments();
    tyloi::cuda::test::runtime_state::check_streamed_kv_gather(execution);
    tyloi::cuda::test::runtime_state::check_gemma_composition(execution.device);
    tyloi::cuda::test::runtime_state::check_tts_sampling();
    tyloi::cuda::test::runtime_state::check_ffn_branches(execution);
    if (!tyloi::cuda::test::runtime_state::check_attention_logical_prefix())
        std::cout << "Logical-prefix attention skipped: FP16 MMA requires Volta or newer\n";
    tyloi::cuda::test::runtime_state::check_sampling_storage();
    tyloi::cuda::test::runtime_state::check_tq_parallel(execution, devices);
    std::cout << "CUDA runtime state checks passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
