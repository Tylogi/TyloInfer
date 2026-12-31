#pragma once

#include "engine/tensor/types.h"
#include <memory>

namespace tyloi {
namespace encoding {
class TqTable;
}
namespace cuda {
class Executor;

namespace test {
namespace host_expert_math {
void verify_gguf(tensor::Device device);
}
void verify_routed_backup_host_copy(tensor::Device device);
void verify_routed_decode_budget(cuda::Executor& executor);
void verify_routed_event_retirement(Executor& executor);
void verify_routed_failure_lifetimes(Executor& executor);
void verify_routed_full_resident(const std::shared_ptr<encoding::TqTable>& table, Executor& executor);
void verify_routed_host_execution(int device);
void verify_routed_host_interval_contract(tensor::Device device);
void verify_routed_host_leases(tensor::Device device);
void verify_routed_image_integration_contract(Executor& executor);
void verify_routed_mixed_representations(const std::shared_ptr<encoding::TqTable>& table, Executor& executor);
void verify_routed_pinned_publication();
void verify_routed_pinned_reuse(tensor::Device device);
void verify_cross_layer_slot_admission();
void verify_routed_prefill_admission(tensor::Device device);
void verify_accepted_prompt_exchange(tensor::Device device);
void verify_routed_readback(Executor& executor);
void verify_routed_shared_stream_cases(int kind, bool profiling, const std::shared_ptr<encoding::TqTable>& table = {},
                                       bool fp32_shared = false, tensor::ScalarType route_type = tensor::kInt32);
void verify_routed_shared_stream(const std::shared_ptr<encoding::TqTable>& table = {});
void verify_routed_transfer_chain(const std::shared_ptr<encoding::TqTable>& table, Executor& executor);
} // namespace test
} // namespace cuda
} // namespace tyloi
