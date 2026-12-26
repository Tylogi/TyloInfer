#pragma once

namespace tyloi {
struct Device;
namespace cuda {
class Executor;
}
} // namespace tyloi

namespace tyloi::cuda::test {
void verify_routed_activation_contract();
void verify_routed_prefill_sources(tyloi::Device device);
void verify_routed_journal_contract();
void verify_routed_speculative_contract(tyloi::Device device);
void verify_routed_startup_profile();
void verify_routed_required_residency(tyloi::Device device);
void verify_routed_transfer_phases(tyloi::cuda::Executor& executor);
} // namespace tyloi::cuda::test
