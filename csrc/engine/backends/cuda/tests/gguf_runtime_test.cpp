#include "gguf_aggregate_edge_contract_test.h"
#include "gguf_input_test.h"
#include "gguf_projection_precision_test.h"
#include "gguf_resident_prepare_test.h"
#include "gguf_rotation_test.h"
#include "gguf_routed_reduce_test.h"
#include "gguf_transformed_moe_contract_test.h"
#include "gguf_transformed_projection_contract_test.h"
#include "routed_prefill_sources_test.h"
#include "routed_shared_stream_test.h"
#include "routed_startup_profile_test.h"
#include "routed_transfer_phase_test.h"
#include "routed_unique_coverage_test.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace tyloi;
using namespace tyloi::cuda::test;
namespace contract = tyloi::cuda::test::gguf_runtime_contract;

void default_contracts(cuda::Executor& executor, Device device) {
    gguf_input_test::check();
    gguf_rotation_test::check();
    gguf_resident_prepare_test::check();
    contract::verify_compact_projection();
    contract::verify_compact_moe();
    contract::verify_hadamard_projection();
    contract::verify_hadamard_moe();
    contract::verify_residual_mix();
    gguf_routed_reduce_test::run_fused_expert_reduce();
    // The dedicated parallel projection test skips devices without async allocations.
    if (!cuda::default_context(device.index)->supports_async_allocations())
        gguf_projection_precision_test::check_parallel_projection(executor);
    gguf_projection_precision_test::run_scaled_dense_prefill();
    contract::verify_aggregate_edges();
    verify_routed_startup_profile();
    verify_routed_required_residency(device);
}
} // namespace

int main(int argc, char** argv) {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
            return 77;
        const MfqCudaGuard guard(0);
        cuda::Executor executor({}, 0);
        const auto execution = executor.enter();
        const Device device(kCUDA, 0);
        const std::string command = argc > 1 ? argv[1] : "";
        if (argc > 2)
            throw std::invalid_argument("unexpected arguments for " + command);
        if (argc == 1) {
            default_contracts(executor, device);
        } else if (command == "--streamed-q6-check") {
            gguf_projection_precision_test::check_streamed_q6_rows();
        } else if (command == "--shared-f32-stream-check") {
            verify_routed_shared_stream_cases(0, false, {}, true);
            verify_routed_shared_stream_cases(0, true, {}, true);
        } else if (command == "--expert-image-check") {
            verify_routed_prefill_sources(device);
            verify_routed_unique_coverage(device);
        } else if (command == "--prefill-phase-check") {
            verify_routed_transfer_phases(executor);
        } else {
            throw std::invalid_argument("unknown runtime contract option: " + command);
        }
        executor.drain();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
