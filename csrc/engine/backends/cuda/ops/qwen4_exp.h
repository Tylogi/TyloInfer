#pragma once
#include "attention/kv/hot_cache.h"

#include "engine/backends/cuda/native/tensor/backend.h"

#include <array>
#include <cstddef>
#include <optional>
#include <vector>

namespace mfq_qwen4_exp {
using tyloi::tensor::DenseTensor;
void fill_decode_positions(const tyloi::tensor::DenseTensor& cache_positions,
                           const tyloi::tensor::DenseTensor& positions, int64_t start, int64_t delta = 0);

tyloi::tensor::DenseTensor grouped_rms_norm(const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor&,
                                            int64_t group_size, double eps);
tyloi::tensor::DenseTensor gated_residual_bottleneck(const tyloi::tensor::DenseTensor&, int64_t streams);
tyloi::tensor::DenseTensor gated_residual_injection(const tyloi::tensor::DenseTensor&, int64_t streams);
tyloi::tensor::DenseTensor gated_residual_mix(const tyloi::tensor::DenseTensor& projection,
                                              const tyloi::tensor::DenseTensor& normalized, int64_t streams);
std::vector<tyloi::tensor::DenseTensor> gated_residual_pre(const tyloi::tensor::DenseTensor&,
                                                           const tyloi::tensor::DenseTensor&,
                                                           const tyloi::tensor::DenseTensor&,
                                                           const tyloi::tensor::DenseTensor&,
                                                           const std::optional<tyloi::tensor::DenseTensor>& injection,
                                                           int64_t hidden_size, int64_t hc_count, double eps);
tyloi::tensor::DenseTensor gated_residual_post(const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor&,
                                               const tyloi::tensor::DenseTensor&, int64_t hc_count);
// Writes a compatible FP16/FP32 output directly; exact residual aliasing is
// supported. Unsupported views/types/overlap return false without writing.
bool try_gated_residual_post_out(const tyloi::tensor::DenseTensor& branch, const tyloi::tensor::DenseTensor& residual,
                                 const tyloi::tensor::DenseTensor& injection, const tyloi::tensor::DenseTensor& output,
                                 int64_t hc_count);
std::vector<tyloi::tensor::DenseTensor> gated_residual_post_norm(const tyloi::tensor::DenseTensor& branch,
                                                                 const tyloi::tensor::DenseTensor& residual,
                                                                 const tyloi::tensor::DenseTensor& injection,
                                                                 const tyloi::tensor::DenseTensor& norm,
                                                                 int64_t hc_count, double eps);
tyloi::tensor::DenseTensor block_scores(const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor&);
tyloi::tensor::DenseTensor live_block_scores(const tyloi::tensor::DenseTensor& query,
                                             const tyloi::tensor::DenseTensor& pooled,
                                             const tyloi::tensor::DenseTensor& cache_positions, int64_t pool);
std::vector<tyloi::tensor::DenseTensor> live_index_pool(const tyloi::tensor::DenseTensor& index,
                                                        const tyloi::tensor::DenseTensor& positions,
                                                        const tyloi::tensor::DenseTensor& cache_positions, int64_t pool,
                                                        int64_t maximum);
tyloi::tensor::DenseTensor live_topk_blocks(const tyloi::tensor::DenseTensor& scores,
                                            const tyloi::tensor::DenseTensor& cache_positions, int64_t pool,
                                            int64_t count);
tyloi::tensor::DenseTensor live_topk_selected_tokens(const tyloi::tensor::DenseTensor& scores,
                                                     const tyloi::tensor::DenseTensor& cache_positions, int64_t pool,
                                                     int64_t count, int64_t budget);
// [1,queries,ceil((budget+pool-1)/pool),2] int32 (block ID, token mask).
// Whole-block budgets and pool widths up to 32 are supported.
// Returns the selected block set with causal masks. Order is unspecified;
// equal scores prefer lower block IDs. Attention does not depend on rank order.
tyloi::tensor::DenseTensor live_topk_selected_blocks(const tyloi::tensor::DenseTensor& scores,
                                                     const tyloi::tensor::DenseTensor& cache_positions, int64_t pool,
                                                     int64_t count, int64_t budget,
                                                     const tyloi::tensor::DenseTensor& output = {});
struct LiveTopkWorkspace {
    std::array<std::size_t, 4> allocations{};
    bool known = true;
    std::size_t bytes() const;
};
// Additional live-candidate allocations, excluding the selected output.
LiveTopkWorkspace live_topk_selected_blocks_workspace(int64_t queries, int64_t pools, int64_t count);
std::vector<tyloi::tensor::DenseTensor> ple_dilated_conv_silu(const tyloi::tensor::DenseTensor&,
                                                              const tyloi::tensor::DenseTensor&,
                                                              const std::optional<tyloi::tensor::DenseTensor>& state,
                                                              int64_t dilation);
tyloi::tensor::DenseTensor dense_gqa_attention(const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor&,
                                               const tyloi::tensor::DenseTensor&, int64_t offset,
                                               tyloi::cuda::HotKvView hot = {});
tyloi::tensor::DenseTensor sparse_gqa_attention(const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor&,
                                                const tyloi::tensor::DenseTensor&,
                                                const tyloi::tensor::DenseTensor& indices,
                                                tyloi::cuda::HotKvView hot = {});
tyloi::tensor::DenseTensor
sparse_gqa_attention_gate(const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor&,
                          const tyloi::tensor::DenseTensor&, const tyloi::tensor::DenseTensor& indices,
                          const tyloi::tensor::DenseTensor& gate, bool half_output, tyloi::cuda::HotKvView hot = {});
tyloi::tensor::DenseTensor qsa_selected_tokens(const tyloi::tensor::DenseTensor& blocks,
                                               const tyloi::tensor::DenseTensor& positions, int64_t pool,
                                               int64_t budget);
tyloi::tensor::DenseTensor attention_gate(const tyloi::tensor::DenseTensor& attended,
                                          const tyloi::tensor::DenseTensor& gate, bool half_output);
tyloi::tensor::DenseTensor causal_gqa_attention_gate(const tyloi::tensor::DenseTensor&,
                                                     const tyloi::tensor::DenseTensor&,
                                                     const tyloi::tensor::DenseTensor&,
                                                     const tyloi::tensor::DenseTensor& positions,
                                                     const tyloi::tensor::DenseTensor& gate, int64_t columns,
                                                     bool half_output, tyloi::cuda::HotKvView hot = {});

} // namespace mfq_qwen4_exp
