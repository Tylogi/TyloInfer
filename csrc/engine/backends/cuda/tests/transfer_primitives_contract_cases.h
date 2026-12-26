#pragma once

namespace tyloi::cuda::test::transfer_primitives {
void run_resident_pool_separation();
void run_mapped_flag_wait();
void run_timed_mapped_flag_wait();
void run_split_expert_copy();
} // namespace tyloi::cuda::test::transfer_primitives
