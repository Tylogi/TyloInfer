#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class TqCache;
namespace tyloi {
namespace encoding {
class TqTable;
class TqTensor;
} // namespace encoding
namespace cuda {
class Executor;
}
namespace cuda::test::tq_cache_cases {
using Bytes = std::vector<std::uint8_t>;
void check(bool value, const char* message);
double metric(::TqCache& cache, const char* name);
Bytes expert(unsigned salt, unsigned width = 256, unsigned rows = 256);
Bytes column_expert(unsigned salt, unsigned stored = 288, unsigned rows = 256);
std::shared_ptr<encoding::TqTable> test_table(std::vector<Bytes> images, std::int64_t columns);
void verify_prompt_routes();
void warm_refill_replacements();
void warm_refill_variable_roles();
void return_workspace_variable_roles(tyloi::cuda::Executor& executor);
void live_route_selection();
void resident_upload_signal_reuse();
void resident_upload_orders_graph();
void resident_upload_contiguous_ranges();
void compact_pinned_sources();
void role_slot_graph(tyloi::cuda::Executor& executor);
void indexed_job_descriptors(const std::shared_ptr<encoding::TqTable>& table, tyloi::cuda::Executor& executor);
void workspace_budget(const std::shared_ptr<encoding::TqTable>& table, const std::vector<Bytes>& expected,
                      tyloi::cuda::Executor& executor);
void batched_host_sources(const std::shared_ptr<encoding::TqTable>& table, const std::vector<Bytes>& expected,
                          tyloi::cuda::Executor& executor);
void live_admission(const std::shared_ptr<encoding::TqTable>& table, const std::vector<Bytes>& expected,
                    tyloi::cuda::Executor& executor);
void restore_displaced_routes(const std::shared_ptr<encoding::TqTable>& table, tyloi::cuda::Executor& executor);
void restore_displaced_from_checkpoint(const std::shared_ptr<encoding::TqTable>& table,
                                       tyloi::cuda::Executor& executor);
void permanent_expert_storage(const std::shared_ptr<encoding::TqTable>& table, tyloi::cuda::Executor& executor,
                              int devices);
void image_lease_outlives_cache(const std::shared_ptr<encoding::TqTable>& table, const std::vector<Bytes>& expected,
                                tyloi::cuda::Executor& executor);
void residual_epilogues(const tyloi::encoding::TqTensor& weight);
void long_residual_projection(tyloi::cuda::Executor& executor);
void routed_prefill(const std::shared_ptr<encoding::TqTable>& table, tyloi::cuda::Executor& executor);
void asymmetric_prefill_oracle(tyloi::cuda::Executor& executor);
void batch_route_observation(const std::shared_ptr<encoding::TqTable>& table, tyloi::cuda::Executor& executor);
void geglu_route_observation(const std::shared_ptr<encoding::TqTable>& table, tyloi::cuda::Executor& executor);
void two_projection_graph(const std::shared_ptr<encoding::TqTable>& table, tyloi::cuda::Executor& executor);
void rounded_host_reduce();
bool routed_host_tq(const std::shared_ptr<encoding::TqTable>& table, tyloi::cuda::Executor& executor);
void routed_graph(const std::shared_ptr<encoding::TqTable>& table, tyloi::cuda::Executor& executor, bool mixed = false,
                  unsigned permanent_roles = 0, bool public_phases = false);
} // namespace cuda::test::tq_cache_cases
} // namespace tyloi
