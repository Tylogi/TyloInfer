#pragma once

#include "qsa_kv_offload_cases.h"

namespace tyloi::cuda::test::decode_qk {
void qk_prepare_case();
}
namespace tyloi::cuda::test::decode_qsa_prefill {
void qsa_history_prime_case();
}
namespace tyloi::cuda::test::decode_qsa_scores {
void qsa_live_pool_write_case();
void qsa_live_pool_case();
void qsa_live_topk_tile_case();
void qsa_live_scores_case();
} // namespace tyloi::cuda::test::decode_qsa_scores
namespace tyloi::cuda::test::decode_kv_quant {
void kv_quantization_case();
}
namespace tyloi::cuda::test::decode_gdn_q8 {
void gdn_core_q8_case();
}
namespace tyloi::cuda::test::decode_window_gdn {
void gdn_output_case();
void gdn_case(bool model_shape = false);
void gdn_prefix_checkpoint_case();
void gdn_preparation_case();
void gdn_short_preparation_case();
void gdn_prefill_case();
void gdn_core_case();
void gdn_independent_state_case();
} // namespace tyloi::cuda::test::decode_window_gdn
namespace tyloi::cuda::test::decode_window_ple {
void ple_prefix_context_case();
void ple_graph_batch_case();
void ple_hash_lifecycle_case();
} // namespace tyloi::cuda::test::decode_window_ple
namespace tyloi::cuda::test::decode_window_qsa {
void qsa_selection_case();
void qsa_sparse_gate_case();
void qsa_request_projection_graph_case();
} // namespace tyloi::cuda::test::decode_window_qsa
namespace qsa_compact_pool_test {
void check();
}
