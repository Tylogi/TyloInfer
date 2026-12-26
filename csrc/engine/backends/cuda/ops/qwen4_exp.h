#pragma once
#include "attention/kv/hot_cache.h"

#include "engine/backends/cuda/native/tensor/backend.h"

#include <array>
#include <cstddef>
#include <optional>
#include <vector>

namespace mfq_qwen4_exp {
using ::tyloi::DenseTensor;
void fill_decode_positions(const DenseTensor& cache_positions, const DenseTensor& positions, int64_t start,
                           int64_t delta = 0);

DenseTensor grouped_rms_norm(const DenseTensor&, const DenseTensor&, int64_t group_size, double eps);
DenseTensor gated_residual_bottleneck(const DenseTensor&, int64_t streams);
DenseTensor gated_residual_injection(const DenseTensor&, int64_t streams);
DenseTensor gated_residual_mix(const DenseTensor& projection, const DenseTensor& normalized, int64_t streams);
std::vector<DenseTensor> gated_residual_pre(const DenseTensor&, const DenseTensor&, const DenseTensor&,
                                            const DenseTensor&, const std::optional<DenseTensor>& injection,
                                            int64_t hidden_size, int64_t hc_count, double eps);
DenseTensor gated_residual_post(const DenseTensor&, const DenseTensor&, const DenseTensor&, int64_t hc_count);
// Writes a compatible FP16/FP32 output directly; exact residual aliasing is
// supported. Unsupported views/types/overlap return false without writing.
bool try_gated_residual_post_out(const DenseTensor& branch, const DenseTensor& residual, const DenseTensor& injection,
                                 const DenseTensor& output, int64_t hc_count);
std::vector<DenseTensor> gated_residual_post_norm(const DenseTensor& branch, const DenseTensor& residual,
                                                  const DenseTensor& injection, const DenseTensor& norm,
                                                  int64_t hc_count, double eps);
DenseTensor block_scores(const DenseTensor&, const DenseTensor&);
DenseTensor live_block_scores(const DenseTensor& query, const DenseTensor& pooled, const DenseTensor& cache_positions,
                              int64_t pool);
std::vector<DenseTensor> live_index_pool(const DenseTensor& index, const DenseTensor& positions,
                                         const DenseTensor& cache_positions, int64_t pool, int64_t maximum);
DenseTensor live_topk_blocks(const DenseTensor& scores, const DenseTensor& cache_positions, int64_t pool,
                             int64_t count);
DenseTensor live_topk_selected_tokens(const DenseTensor& scores, const DenseTensor& cache_positions, int64_t pool,
                                      int64_t count, int64_t budget);
// [1,queries,ceil((budget+pool-1)/pool),2] int32 (block ID, token mask).
// Whole-block budgets and pool widths up to 32 are supported.
// Returns the selected block set with causal masks. Order is unspecified;
// equal scores prefer lower block IDs. Attention does not depend on rank order.
DenseTensor live_topk_selected_blocks(const DenseTensor& scores, const DenseTensor& cache_positions, int64_t pool,
                                      int64_t count, int64_t budget, const DenseTensor& output = {});
struct LiveTopkWorkspace {
    std::array<std::size_t, 4> allocations{};
    bool known = true;
    std::size_t bytes() const;
};
// Additional live-candidate allocations, excluding the selected output.
LiveTopkWorkspace live_topk_selected_blocks_workspace(int64_t queries, int64_t pools, int64_t count);
std::vector<DenseTensor> ple_dilated_conv_silu(const DenseTensor&, const DenseTensor&,
                                               const std::optional<DenseTensor>& state, int64_t dilation);
DenseTensor dense_gqa_attention(const DenseTensor&, const DenseTensor&, const DenseTensor&, int64_t offset,
                                tyloi::cuda::HotKvView hot = {});
DenseTensor sparse_gqa_attention(const DenseTensor&, const DenseTensor&, const DenseTensor&, const DenseTensor& indices,
                                 tyloi::cuda::HotKvView hot = {});
DenseTensor sparse_gqa_attention_gate(const DenseTensor&, const DenseTensor&, const DenseTensor&,
                                      const DenseTensor& indices, const DenseTensor& gate, bool half_output,
                                      tyloi::cuda::HotKvView hot = {});
DenseTensor qsa_selected_tokens(const DenseTensor& blocks, const DenseTensor& positions, int64_t pool, int64_t budget);
DenseTensor attention_gate(const DenseTensor& attended, const DenseTensor& gate, bool half_output);
DenseTensor causal_gqa_attention_gate(const DenseTensor&, const DenseTensor&, const DenseTensor&,
                                      const DenseTensor& positions, const DenseTensor& gate, int64_t columns,
                                      bool half_output, tyloi::cuda::HotKvView hot = {});

} // namespace mfq_qwen4_exp
