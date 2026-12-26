#pragma once

#include "engine/tensor/tensor.h"
#include <memory>

namespace tyloi {
class TqTable;
namespace cuda {
class Executor;

namespace test {
namespace host_expert_math {
void verify_gguf(Device device);
}
void verify_routed_backup_host_copy(Device device);
void verify_routed_decode_budget(cuda::Executor& executor);
void verify_routed_event_retirement(Executor& executor);
void verify_routed_failure_lifetimes(Executor& executor);
void verify_routed_full_resident(const std::shared_ptr<TqTable>& table, Executor& executor);
void verify_routed_host_execution(int device);
void verify_routed_host_interval_contract(Device device);
void verify_routed_host_leases(Device device);
void verify_routed_image_integration_contract(Executor& executor);
void verify_routed_mixed_representations(const std::shared_ptr<TqTable>& table, Executor& executor);
void verify_routed_pinned_publication();
void verify_routed_pinned_reuse(Device device);
void verify_cross_layer_slot_admission();
void verify_routed_prefill_admission(Device device);
void verify_accepted_prompt_exchange(Device device);
void verify_routed_readback(Executor& executor);
void verify_routed_shared_stream_cases(int kind, bool profiling, const std::shared_ptr<TqTable>& table = {},
                                       bool fp32_shared = false, ScalarType route_type = kInt32);
void verify_routed_shared_stream(const std::shared_ptr<TqTable>& table = {});
void verify_routed_transfer_chain(const std::shared_ptr<TqTable>& table, Executor& executor);
} // namespace test
} // namespace cuda
} // namespace tyloi
