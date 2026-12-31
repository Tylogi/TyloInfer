#pragma once

#include "engine/tensor/types.h"
#include "engine/weights/source/source.h"
#include <stdexcept>

namespace tyloi::cuda::test::gguf_mmq_schedule_contract {
bool verify_mmq_schedule(int device_index);
}

namespace gguf_gated_input_test {
void check();
}

void run_mmq_swiglu_quantize();

namespace tyloi::cuda::test {
void verify_routed_ssd_policy(tensor::Device device, const weights::Source& source);
void verify_row_prefetch_contract();
void verify_prefix_dense_loan();
} // namespace tyloi::cuda::test

namespace tyloi::cuda {
class Executor;
class StreamHandle;
} // namespace tyloi::cuda
namespace gguf_prefill {
inline void require(bool p, const char* message) {
    if (!p)
        throw std::runtime_error(message);
}
void test_routed_ssd_policy();
void test_prefill_uploads();
void test_pinned_startup_priority();
void test_expert_staging_reclaim(int device_index);
void test_mixed_projection_inputs(tyloi::cuda::Executor& executor);
void check_joint_batch_growth();
void test_dense_projection_borrow();
void test_single_row_partition();
void test_resident_snapshot_updates();
void test_resident_slot_exchange();
void test_verification_resident_recency();
void test_shared_mmq_input();
bool test_routed_mmq_prefill();
void test_admitted_decode_residency();
void test_resident_compact_expert_bank();
void test_workspace_loan_lifetime();
void test_tq_prefill_plan_lifetime();
void test_batch_graph_inputs();
void test_row_graph_upload();
void test_residual_inputs(const tyloi::cuda::StreamHandle& stream);
} // namespace gguf_prefill
