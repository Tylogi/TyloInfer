// Compatibility entry point for the maintained public runtime contracts.
#include "dma_copy_contract_test.h"
#include "gguf_aggregate_edge_contract_test.h"
#include "gguf_transformed_projection_contract_test.h"
#include "gguf_transformed_moe_contract_test.h"
#include "gguf_input_test.h"
#include "gguf_rotation_test.h"
#include "gguf_resident_prepare_test.h"
#include "gguf_cpu_activation_test.h"
#include "gguf_cpu_quantize_test.h"
#include "gguf_cpu_expert_contract_test.h"
#include "gguf_gated_input_test.h"
#include "gguf_projection_precision_test.h"
#include "gguf_shared_projection_contract_test.h"
#include "gguf_native_activation_contract_test.h"
#include "gguf_normalized_projection_contract_test.h"
#include "gguf_residual_prepare_test.h"
#include "gguf_quad_storage_test.h"
#include "gguf_iq2_fractional_test.h"
#include "gguf_token_vector_test.h"
#include "gguf_q2_affine_test.h"
#include "gguf_routed_reduce_test.h"
#include "gguf_mmq_contract_test.h"
#include "gguf_mmq_schedule_contract_test.h"
#include "gguf_mmq_swiglu_test.h"
#include "gguf_loader_contract_test.h"
#include "gguf_routed_projection_contract_test.h"
#include "dense_projection_contract_test.h"
#include "row_prefetch_contract_test.h"
#include "recurrent_copy_batch_test.h"
#include "routed_activation_contract_test.h"
#include "routed_host_execution_test.h"
#include "routed_event_retirement_test.h"
#include "routed_failure_lifetime_test.h"
#include "routed_transfer_phase_test.h"
#include "routed_shared_stream_test.h"
#include "routed_prefill_sources_test.h"
#include "routed_prefill_admission_test.h"
#include "routed_unique_coverage_test.h"
#include "routed_decode_budget_test.h"
#include "routed_host_evacuation_test.h"
#include "routed_host_interval_contract_test.h"
#include "routed_image_integration_contract_test.h"
#include "routed_speculative_contract_test.h"
#include "routed_readback_test.h"
#include "routed_startup_profile_test.h"

#include <functional>
#include <map>
#include <string>

void run_gguf_iq_codebooks();
void check_gguf_row_correction(int argc, char** argv);

namespace {
using namespace tyloi;
using namespace tyloi::cuda::test;
namespace contract = tyloi::cuda::test::gguf_runtime_contract;
namespace transfer = tyloi::cuda::test::transfer_primitives;

void dma_contracts() {
    char name[] = "public-dma-contract";
    char* arguments[] = {name};
    if (dma_contract::run(1, arguments) != 0)
        throw std::runtime_error("public DMA byte/fence/queued-update contract failed");
}

void event_contracts(cuda::Executor& executor) {
    verify_routed_transfer_phases(executor);
    verify_routed_event_retirement(executor);
    verify_routed_failure_lifetimes(executor);
}

void image_contracts(cuda::Executor& executor, Device device) {
    verify_routed_prefill_sources(device);
    verify_routed_host_interval_contract(device);
    verify_routed_host_evacuation(device);
    verify_routed_unique_coverage(device);
    verify_routed_image_integration_contract(executor);
}

void admission_contracts(cuda::Executor& executor, Device device) {
    verify_routed_startup_profile();
    verify_routed_required_residency(device);
    verify_routed_prefill_admission(device);
    verify_routed_decode_budget(executor);
    verify_routed_speculative_contract(device);
}

void mmq_schedule() {
    if (!gguf_mmq_schedule_contract::verify_mmq_schedule(mfq_current_cuda_device()))
        std::cout << "MMQ schedule capability unavailable on this device SKIP\n";
}

void ordinary_projection_contracts(cuda::Executor& executor) {
    verify_gguf_loader_contract();
    verify_gguf_routed_projection_contract(executor);
    verify_row_prefetch_contract();
    verify_dense_projection_contract();
    gguf_shared_projection_contract::verify_shared_projection_inputs();
    gguf_projection_precision_test::check_parallel_projection(executor);
    contract::verify_projection_subsets();
    contract::verify_shared_canonical_rows();
}

void default_contracts(cuda::Executor& executor, Device device) {
    // Preserve the original argc==1 prelude as well as the final aggregate.
    gguf_input_test::check();
    gguf_rotation_test::check();
    gguf_resident_prepare_test::check();
    contract::verify_compact_projection();
    contract::verify_compact_moe();
    contract::verify_hadamard_projection();
    contract::verify_hadamard_moe();
    contract::verify_residual_mix();
    gguf_residual_prepare_test::run_gguf_residual_pre_runtime();

    transfer::run_mapped_flag_wait();
    transfer::run_timed_mapped_flag_wait();
    verify_gguf_cpu_auto_balance_contract();
    verify_gguf_mmq_contract(executor);
    mmq_schedule();
    transfer::run_split_expert_copy();
    dma_contracts();
    transfer::run_resident_pool_separation();
    gguf_routed_reduce_test::run_fused_expert_reduce();
    verify_gguf_cpu_expert_contract();
    verify_routed_host_execution(device.index);

    gguf_storage_test::verify_gguf_residual_rms_order();
    ordinary_projection_contracts(executor);
    gguf_storage_test::verify_gguf_weight_packet_preferences();
    gguf_storage_test::verify_gguf_corrected_normalized_input();
    run_gguf_iq_codebooks();
    gguf_dense_pairs_test::run_m1_affine_k();
    gguf_dense_pairs_test::run_aligned_m1();
    gguf_dense_pairs_test::run_dense_format_pairs();
    gguf_dense_pairs_test::run_long_dense_pairs();
    gguf_storage_test::verify_gguf_native_fused_rms_input();
    gguf_storage_test::verify_gguf_native_fused_residual_input();
    gguf_gated_input_test::check();
    gguf_projection_precision_test::run_scaled_dense_prefill();
    gguf_storage_test::verify_gguf_native_fused_hidden_quantization();
    verify_routed_activation_contract();
    verify_gguf_combined_contract(executor);
    contract::verify_partial_batch_retry();
    contract::verify_direct_chain();
    contract::verify_uneven_prefill();
    contract::verify_three_image_coverage();
    image_contracts(executor, device);
    admission_contracts(executor, device);
    event_contracts(executor);
    verify_routed_shared_stream();
    executor.drain();
    std::cout << "Public GGUF math, routed images, transfers, ownership, admission and Graph contracts PASS\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string command = argc > 1 ? argv[1] : "";
        if (argc == 2) {
            if (command == "--cpu-quantize-check") {
                gguf_cpu_quantize_test::check();
                return 0;
            }
            if (command == "--cpu-quantize-bench") {
                gguf_cpu_quantize_test::bench();
                return 0;
            }
            if (command == "--cpu-activation-check") {
                gguf_cpu_activation_test::check();
                return 0;
            }
            if (command == "--cpu-activation-bench") {
                gguf_cpu_activation_test::bench();
                return 0;
            }
            if (command == "--speculative-journal-check") {
                verify_routed_journal_contract();
                return 0;
            }
        }
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
            return 77;
        const MfqCudaGuard guard(0);
        cuda::Executor executor({}, 0);
        const auto execution = executor.enter();
        const Device device(kCUDA, 0);
        if (argc == 1) {
            default_contracts(executor, device);
            return 0;
        }
        if (command == "--row-correction-check") {
            check_gguf_row_correction(argc, argv);
            return 0;
        }
        if (command == "--gguf-file-moe-check" && argc == 3) {
            contract::verify_file_moe(std::filesystem::u8path(argv[2]));
            return 0;
        }
        if (command == "--recurrent-copy-bench" && argc == 5) {
            bench_recurrent_copy_batch(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]));
            return 0;
        }
        if (command == "--residual-activation-bench" && argc == 5) {
            gguf_residual_prepare_test::run_gguf_residual_activation(std::stoi(argv[2]), std::stoi(argv[3]),
                                                                     std::stoi(argv[4]));
            return 0;
        }
        if (command == "--hadamard-fused-bench" && argc == 4) {
            gguf_rotation_test::bench(std::stoi(argv[2]), std::stoi(argv[3]));
            return 0;
        }
        if (command == "--resident-prepare-bench" && argc == 5) {
            gguf_resident_prepare_test::run(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]), true);
            return 0;
        }
        if (command == "--moe-input-bench" && argc == 5) {
            gguf_input_test::bench(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]));
            return 0;
        }
        const std::map<std::string, std::function<void()>> checks{
            {"--row-prefetch-check", [] { verify_row_prefetch_contract(); }},
            {"--q2-packed-affine-check", [] { gguf_storage_test::run_q2_packed_affine(); }},
            {"--quad-token-vector-check", [] { gguf_storage_test::run_quad_token_vectors(); }},
            {"--residual-rms-order-check", [] { gguf_storage_test::verify_gguf_residual_rms_order(); }},
            {"--quad-decode-check", [] { gguf_storage_test::run_quad_decode_views(); }},
            {"--corrected-normalized-input-check", [] { gguf_storage_test::verify_gguf_corrected_normalized_input(); }},
            {"--quad-storage-check",
             [] {
                 gguf_storage_test::run_quad_compute_storage();
                 gguf_storage_test::run_iq2_fractional_cpu_reference();
             }},
            {"--m1-affine-k-check", [] { gguf_dense_pairs_test::run_m1_affine_k(); }},
            {"--aligned-m1-check", [] { gguf_dense_pairs_test::run_aligned_m1(); }},
            {"--dense-format-pair-check", [] { gguf_dense_pairs_test::run_dense_format_pairs(); }},
            {"--streamed-q6-check", [] { gguf_projection_precision_test::check_streamed_q6_rows(); }},
            {"--long-dense-pair-check", [] { gguf_dense_pairs_test::run_long_dense_pairs(); }},
            {"--dense-parallel-projection-check",
             [&] { gguf_projection_precision_test::check_parallel_projection(executor); }},
            {"--parallel-projection-check",
             [&] { gguf_projection_precision_test::check_parallel_projection(executor); }},
            {"--normalized-input-check",
             [] {
                 gguf_storage_test::verify_gguf_native_fused_rms_input();
                 gguf_storage_test::verify_gguf_native_fused_residual_input();
             }},
            {"--cpu-queue-check", [&] { verify_routed_host_execution(device.index); }},
            {"--decode-budget-check", [&] { verify_routed_decode_budget(executor); }},
            {"--unique-coverage-check",
             [&] {
                 contract::verify_three_image_coverage();
                 verify_routed_unique_coverage(device);
             }},
            {"--recurrent-copy-check", [] { check_recurrent_copy_batch(); }},
            {"--iq-codebook-check", [] { run_gguf_iq_codebooks(); }},
            {"--decode-dma-check",
             [&] {
                 dma_contracts();
                 verify_routed_transfer_phases(executor);
             }},
            {"--compact-projection-check", [] { contract::verify_compact_projection(); }},
            {"--residual-pre-check", [] { gguf_residual_prepare_test::run_gguf_residual_pre_runtime(); }},
            {"--gguf-residual-mix-check", [] { contract::verify_residual_mix(); }},
            {"--compact-moe-check", [] { contract::verify_compact_moe(); }},
            {"--hadamard-moe-gpu-check", [] { contract::verify_hadamard_moe(); }},
            {"--hadamard-moe-check", [] { contract::verify_hadamard_moe(); }},
            {"--hadamard-fused-check", [] { gguf_rotation_test::check(); }},
            {"--hadamard-projection-check", [] { contract::verify_hadamard_projection(); }},
            {"--moe-input-check", [] { gguf_input_test::check(); }},
            {"--resident-prepare-check", [] { gguf_resident_prepare_test::check(); }},
            {"--graph-expert-batch-check",
             [&] {
                 verify_routed_image_integration_contract(executor);
                 contract::verify_direct_chain();
             }},
            {"--mmq-swiglu-check", [] { run_mmq_swiglu_quantize(); }},
            {"--mmq-swiglu-bench", [] { run_mmq_swiglu_quantize(true); }},
            {"--resident-predictor-check",
             [&] {
                 verify_routed_prefill_admission(device);
                 verify_routed_decode_budget(executor);
             }},
            {"--projection-batch-check",
             [] {
                 for (int columns : {768, 2560, 2816, 8192, 16640})
                     gguf_shared_projection_contract::verify_shared_projection_inputs(columns);
             }},
            {"--shared-quantization-check", [] { gguf_shared_projection_contract::verify_shared_projection_inputs(); }},
            {"--gated-input-check", [] { gguf_gated_input_test::check(); }},
            {"--small-f32-projection-check", [] { verify_dense_projection_contract(); }},
            {"--projection-subset-check", [] { contract::verify_projection_subsets(); }},
            {"--prefill-stream-check", [] { gguf_projection_precision_test::run_streamed_dense_prefill(); }},
            {"--prefill-precision-check", [] { gguf_projection_precision_test::check_prefill_precision(); }},
            {"--mmq-scatter-check",
             [&] {
                 verify_gguf_mmq_contract(executor);
                 mmq_schedule();
                 contract::verify_uneven_prefill();
             }},
            {"--prefill-metadata-check",
             [&] {
                 verify_routed_image_integration_contract(executor);
                 verify_routed_decode_budget(executor);
                 verify_gguf_combined_contract(executor);
             }},
            {"--trace-routing-check",
             [&] {
                 admission_contracts(executor, device);
                 verify_routed_readback(executor);
                 event_contracts(executor);
             }},
            {"--event-retirement-check", [&] { event_contracts(executor); }},
            {"--prefill-phase-check",
             [&] {
                 verify_routed_transfer_phases(executor);
                 verify_routed_image_integration_contract(executor);
                 mmq_schedule();
             }},
            {"--mmq-schedule-check", [] { mmq_schedule(); }},
            {"--expert-image-check",
             [&] {
                 image_contracts(executor, device);
                 verify_routed_transfer_phases(executor);
                 verify_gguf_mmq_contract(executor);
             }},
            {"--layer-admission-snapshot-check",
             [&] {
                 admission_contracts(executor, device);
                 verify_routed_image_integration_contract(executor);
             }},
            {"--layer-admission-check", [&] { admission_contracts(executor, device); }},
            {"--layer-admission-smoke-check", [&] { verify_routed_prefill_admission(device); }},
            {"--shared-overlap-check", [] { verify_routed_shared_stream(); }},
            {"--shared-stream-check", [] { verify_routed_shared_stream(); }},
            {"--shared-stream-resident-check", [] { verify_routed_shared_stream(); }},
            {"--shared-f32-stream-check",
             [] {
                 verify_routed_shared_stream_cases(0, false, {}, true);
                 verify_routed_shared_stream_cases(0, true, {}, true);
             }},
            {"--cpu-auto-check", [] { verify_gguf_cpu_auto_balance_contract(); }},
            {"--mapped-wait-check",
             [] {
                 transfer::run_mapped_flag_wait();
                 transfer::run_timed_mapped_flag_wait();
             }},
            {"--cpu-experts-check", [] { verify_gguf_cpu_expert_contract(); }}};
        if (const auto found = checks.find(command); found != checks.end()) {
            if (argc != 2)
                throw std::invalid_argument("unexpected arguments for " + command);
            found->second();
            executor.drain();
            return 0;
        }
        if (command.find("-bench") != std::string::npos)
            throw std::runtime_error("legacy benchmark has not been migrated to the public runtime: " + command);
        throw std::invalid_argument("unknown runtime contract option: " + command);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
