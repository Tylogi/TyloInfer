#include "mfq_pipeline_runtime_contract_test.h"
#include "mfq_pipeline_shared_contract_test.h"
#include "mfq_pipeline_prefill_math_test.h"
#include "mfq_pipeline_specialized_math_test.h"
#include "mfq_pipeline_runtime_edges_test.h"
#include "host_expert_graph_test.h"
#include "routed_transfer_phase_test.h"
#include "routed_failure_lifetime_test.h"
#include "routed_prefill_admission_test.h"
#include "routed_speculative_contract_test.h"
#include "routed_image_integration_contract_test.h"

#include <array>
#include <string_view>

namespace tests = tyloi::cuda::test;
namespace math = tests::mfq_pipeline_math;
namespace runtime = tests::mfq_pipeline_runtime;

// Format kernels provide arithmetic oracles. All source ownership, admission,
// transfers and Graph tasks below use the maintained common runtime fixtures.
static void verify_public_lifetimes(TestExecution& execution) {
    tests::verify_routed_prefill_admission(execution.device);
    tests::verify_routed_transfer_phases(execution.executor);
    tests::verify_routed_failure_lifetimes(execution.executor);
    tests::verify_routed_journal_contract();
    tests::verify_routed_speculative_contract(execution.device);
    tests::verify_routed_image_integration_contract(execution.executor);
}

int main(int argc, char** argv) try {
    std::cout.setf(std::ios::unitbuf);
    TestExecution execution;
    if (argc == 2) {
        const std::string_view mode(argv[1]);
        if (mode == "--activation-workspace-reuse-check") { math::verify_activation_workspace_reuse(); return 0; }
        if (mode == "--activation-workspace-binding-check") { math::verify_activation_workspace_binding(); return 0; }
        if (mode == "--activation-workspace-stable-check") { math::verify_activation_workspace_stable_allocation(); return 0; }
    }
    if (argc != 2 && argc != 3) throw std::runtime_error("expected real-shape range fixture directory [mode]");
    const std::filesystem::path root(argv[1]);
    if (argc == 3) {
        const std::string_view mode(argv[2]);
        if (mode == "--public-host-math-check") {
            tests::host_expert_math::verify_mfq(root, execution.device);
            tests::host_expert_math::verify_mfq_graph(root, execution.device);
            return 0;
        }
        if (mode == "--public-host-graph-check") {
            tests::host_expert_math::verify_mfq_graph(root, execution.device); return 0;
        }
        if (mode == "--shared-input-check") { math::verify_shared_input(root); return 0; }
        if (mode == "--nint-dispatch-check") { math::verify_nint_dispatch(root); return 0; }
        if (mode == "--nvq-bank-map-check") { math::verify_nvq_bank_map(root); return 0; }
        if (mode == "--yarn-check") { math::verify_yarn(); return 0; }
        if (mode == "--copy-overlap-check") { math::verify_copy_kernel_overlap(); return 0; }
        if (mode == "--mapped-refill-check") { math::verify_mapped_refill_descriptors(); return 0; }
        if (mode == "--compact-prefill-mma-check") { math::verify_compact_prefill_mma(root); return 0; }
        if (mode == "--nvq-prefill-k-tile-check") { math::verify_nvq_prefill_k_tiles(root); return 0; }
        if (mode == "--nvq-prefill-cohort-check") { math::verify_nvq_prefill_k_tiles(root,true); return 0; }
        if (mode == "--nvq-prefill-cohort-default-check") { math::verify_nvq_prefill_k_tiles(root,true,true); return 0; }
        if (mode == "--weighted-shared-check" || mode == "--default-math-check") {
            tests::mfq_pipeline_shared::verify(root,execution.executor,execution.device); return 0;
        }
        if (mode == "--mfe-shared-short-check") {
            tests::mfq_pipeline_shared::verify(root,execution.executor,execution.device,true); return 0;
        }
        // New focused modes permit verification while the remaining old
        // shared-MFQ bitwise and specialized-math fixtures are being migrated.
        if (mode == "--public-pipeline-oracle-check") { runtime::verify(root, execution.executor, execution.device); return 0; }
        if (mode == "--active-nvq-check") { math::verify_active_nvq(root); return 0; }
        if (mode == "--public-lifetime-check") { verify_public_lifetimes(execution); return 0; }
        if (mode == "--online-budget-check") {
            tests::mfq_pipeline_runtime_edges::verify_online_budget(root,execution.executor,execution.device); return 0;
        }
        if (mode == "--public-temporary-input-check") {
            tests::mfq_pipeline_runtime_edges::verify_temporary_inputs(root,execution.executor,execution.device); return 0;
        }
        if (mode == "--public-prefill-recovery-check") {
            tests::mfq_pipeline_runtime_edges::verify_prefill_failure_recovery(root,execution.executor,execution.device); return 0;
        }
        if (tests::packed_ffn_math::verify_specialized_mode(root,mode)) return 0;
        static constexpr std::array pending{
            std::string_view("--activation-workspace-binding-check"),
            std::string_view("--activation-workspace-reuse-check"),
            std::string_view("--activation-workspace-stable-check"),
            std::string_view("--compact-prefill-mma-check"),
            std::string_view("--copy-overlap-check"),
            std::string_view("--d4-analytic-scale-check"),
            std::string_view("--d4-analytic-scale-memory-check"),
            std::string_view("--d4-bank-map-check"),
            std::string_view("--d4-bank-map-memory-check"),
            std::string_view("--d4-bank-map-stages"),
            std::string_view("--default-math-check"),
            std::string_view("--direct-exchange-check"),
            std::string_view("--e8-narrow-check"),
            std::string_view("--early-no-cpu-ready-check"),
            std::string_view("--indexed-shadow-check"),
            std::string_view("--kv-direct-read-adapt-check"),
            std::string_view("--kv-direct-read-check"),
            std::string_view("--kv-direct-read-serial-check"),
            std::string_view("--mapped-refill-check"),
            std::string_view("--memory-phase-check"),
            std::string_view("--mfe-aligned-compact-check"),
            std::string_view("--mfe-aligned-compact-memory-check"),
            std::string_view("--mfe-aligned-warps-check"),
            std::string_view("--mfe-aligned-warps-memory-check"),
            std::string_view("--mfe-cached-reduce-check"),
            std::string_view("--mfe-gu-group-pipeline-check"),
            std::string_view("--mfe-nonaligned-quad-check"),
            std::string_view("--mfe-nonaligned-quad-memory-check"),
            std::string_view("--mfe-shape-dispatch-check"),
            std::string_view("--mfe-shared-early-check"),
            std::string_view("--mfe-shared-quad-check"),
            std::string_view("--mfe-shared-quad-memory-check"),
            std::string_view("--mfe-shared-short-check"),
            std::string_view("--mfe-shared-split-check"),
            std::string_view("--mfe-shared-split-memory-check"),
            std::string_view("--mfe-shared-stream-check"),
            std::string_view("--mfe-token-group-check"),
            std::string_view("--mfe-token-group-pipeline-check"),
            std::string_view("--mfe-wide-compact-check"),
            std::string_view("--mfe-wide-compact-memory-check"),
            std::string_view("--mfe-wide-legacy-memory-check"),
            std::string_view("--mtp-kv-lru-check"),
            std::string_view("--nint-dispatch-check"),
            std::string_view("--nint-whole-check"),
            std::string_view("--nvq-bank-map-check"),
            std::string_view("--nvq-dense-check"),
            std::string_view("--nvq-dense-default-check"),
            std::string_view("--nvq-prefill-cohort-check"),
            std::string_view("--nvq-prefill-cohort-default-check"),
            std::string_view("--nvq-prefill-k-tile-check"),
            std::string_view("--online-budget-check"),
            std::string_view("--phased-transfer-check"),
            std::string_view("--predictor-exchange-overlap-check"),
            std::string_view("--predictor-residency-check"),
            std::string_view("--prefill-cpu-prefetch-check"),
            std::string_view("--prefill-graph-check"),
            std::string_view("--prefill-group-check"),
            std::string_view("--prefill-group-sparse-check"),
            std::string_view("--prefill-group16-check"),
            std::string_view("--prefill-layer-batch-check"),
            std::string_view("--prefill-layer-exact-check"),
            std::string_view("--prefill-layer-layout-check"),
            std::string_view("--prefill-layer-oracle-check"),
            std::string_view("--prefill-layer-partial-pin-check"),
            std::string_view("--prefill-layer-residency-check"),
            std::string_view("--prefill-quota-recovery-check"),
            std::string_view("--prefill-stream-oracle-check"),
            std::string_view("--residency-copy-bench"),
            std::string_view("--resident-overlap-check"),
            std::string_view("--router-lookahead-input-check"),
            std::string_view("--router-prefetch-check"),
            std::string_view("--shared-input-check"),
            std::string_view("--shared-window-input-views-check"),
            std::string_view("--short-decode-residency-interval-check"),
            std::string_view("--speculative-route-prefix-check"),
            std::string_view("--transfer-comparison-check"),
            std::string_view("--transfer-poll-check"),
            std::string_view("--transfer-promotion-check"),
            std::string_view("--transfer-reservation-check"),
            std::string_view("--warm-residency-check"),
            std::string_view("--warm-residency-dedicated-check"),
            std::string_view("--weighted-shared-check"),
            std::string_view("--window-input-views-check"),
            std::string_view("--yarn-check"),
        };
        if (std::find(pending.begin(), pending.end(), mode) != pending.end())
            throw std::runtime_error(std::string(mode) +
                ": legacy contract migration is not complete; this mode has not passed");
        throw std::runtime_error("unknown MFQ pipeline test mode: " + std::string(mode));
    }
    math::verify_rounded_swiglu();
    math::verify_resident_classification();
    math::verify_active_nvq(root);
    math::verify_shared_input(root);
    math::verify_nint_dispatch(root);
    math::verify_wire_bytes();
    math::verify_phased_wire_bytes();
    runtime::verify(root, execution.executor, execution.device);
    tests::mfq_pipeline_shared::verify(root,execution.executor,execution.device);
    verify_public_lifetimes(execution);
    tests::host_expert_math::verify_mfq(root, execution.device);
    tests::host_expert_math::verify_mfq_graph(root, execution.device);
    execution.executor.drain();
    std::cout << "public MFQ default mathematical and common-runtime contracts PASS; specialized legacy CLI migration is tracked separately\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
