#pragma once

#include <memory>

namespace tyloi {
namespace encoding {
class TqTable;
}
namespace cuda {
class Executor;

namespace test {
void verify_gguf_routed_projection_contract(Executor& executor);
void verify_glm5_next_routed_ffn(const std::shared_ptr<encoding::TqTable>& table, Executor& executor);
void verify_projection_input_scope(const std::shared_ptr<encoding::TqTable>& table, Executor& executor);
void verify_target_mlp_loan();
void verify_tq_compact_tail();
void verify_tq_host_projection(Executor& executor);
void verify_tq_native_route_ids(const std::shared_ptr<encoding::TqTable>& table, Executor& executor);
void verify_tq_projection_scratch();
void verify_tq_weight_rebinding(const encoding::TqTable& table, Executor& executor);
} // namespace test
} // namespace cuda
} // namespace tyloi
