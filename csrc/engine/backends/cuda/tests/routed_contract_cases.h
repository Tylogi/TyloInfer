#pragma once

namespace tyloi {
namespace tensor {
struct Device;
}
namespace cuda {
class Executor;
}
} // namespace tyloi

namespace tyloi::cuda::test {
void verify_routed_activation_contract();
void verify_routed_prefill_sources(tensor::Device device);
void verify_routed_journal_contract();
void verify_routed_speculative_contract(tensor::Device device);
void verify_routed_startup_profile();
void verify_routed_required_residency(tensor::Device device);
void verify_routed_transfer_phases(tyloi::cuda::Executor& executor);
} // namespace tyloi::cuda::test
