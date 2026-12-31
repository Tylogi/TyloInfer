#pragma once

#include "engine/tensor/types.h"
#include <functional>
#include <stdexcept>

namespace tyloi::cuda {
class DecodeWindow;
}

struct TestExecution;

namespace tyloi::cuda::test::runtime_state {
inline void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
void capture_window(DecodeWindow& window, const std::function<void()>& body);
void check_captured_cat();
[[nodiscard]] bool check_attention_logical_prefix();
void check_sampling_fallback();
void check_sampling_storage();
void check_tts_sampling();
void check_gemma_composition(tensor::Device device);
void check_ffn_branches(TestExecution& execution);
void check_tq_parallel(TestExecution& execution, int devices);
void check_kv_memory(TestExecution& execution);
void check_exclusive_kv(TestExecution& execution);
void check_decode_kv_append();
void check_kv_expert_loan();
void check_kv_projection_loan();
void check_reused_projection_observer();
void check_workspace_loan();
void check_residency_workspace_policy();
void check_graph_workspace_reuse();
void check_gelu_approximations();
void check_dma_copy_buckets();
void check_streamed_graph_segments();
void check_streamed_kv_gather(TestExecution& execution);
} // namespace tyloi::cuda::test::runtime_state
namespace tyloi::cuda::test::runtime_mapped_copy {
void check_mapped_copy();
}
namespace tyloi::cuda::test::runtime_sampling {
void check_conditional_compact_sampling();
void check_sampling_keys();
} // namespace tyloi::cuda::test::runtime_sampling
namespace tyloi::cuda::test::runtime_transfer_copy {
void check_transfer_copy();
}
namespace tyloi::cuda::test::runtime_inline_tensor {
void check_inline_tensors(tensor::Device device);
}
