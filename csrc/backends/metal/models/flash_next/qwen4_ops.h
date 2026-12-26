#pragma once

// Qwen4-Exp model semantics implemented with native MLX/Metal primitives.

#include "mlx_tensor.h"

#include <optional>
#include <span>
#include <utility>
#include <mlx/mlx.h>

namespace tyloi::metal {

struct MlxQwen4GatedResidualPre {
    mlx::core::array branch;
    mlx::core::array residual;
    std::optional<mlx::core::array> injection;
};

struct MlxQwen4QsaDecodePrologue {
    mlx::core::array query;
    mlx::core::array output_gate;
    mlx::core::array key;
    mlx::core::array index_query;
    std::optional<mlx::core::array> cache_value;
    std::optional<mlx::core::array> cache_index_key;
};

mlx::core::array qwen4_stream_mean(const mlx::core::array& streams, int hidden, int count);

mlx::core::array qwen4_grouped_rms_norm(const mlx::core::array& value, const mlx::core::array& weight, int group_size,
                                        float eps = 1e-6f);

MlxQwen4GatedResidualPre qwen4_gated_residual_pre(const mlx::core::array& hyper_input,
                                                  const mlx::core::array& norm_weight,
                                                  const mlx::core::array& down_weight,
                                                  const mlx::core::array& up_weight,
                                                  const std::optional<mlx::core::array>& inject_weight, int hidden_size,
                                                  int hc_count, float eps = 1e-6f);

MlxQwen4GatedResidualPre qwen4_gated_residual_pre(const mlx::core::array& hyper_input,
                                                  const mlx::core::array& norm_weight, const MlxLinear& down_weight,
                                                  const MlxLinear& up_weight,
                                                  const std::optional<MlxLinear>& inject_weight, int hidden_size,
                                                  int hc_count, float eps = 1e-6f);

// Apply the preceding branch's gated residual write while normalizing for
// the next hyper-connection. Decode keeps the exact promoted multiply/add
// and RMS reduction order while removing the intervening materialization
// dispatch.
MlxQwen4GatedResidualPre
qwen4_gated_residual_pre_after(const mlx::core::array& previous_branch, const mlx::core::array& previous_residual,
                               const mlx::core::array& previous_injection, const mlx::core::array& norm_weight,
                               const mlx::core::array& down_weight, const mlx::core::array& up_weight,
                               const std::optional<mlx::core::array>& inject_weight, int hidden_size, int hc_count,
                               float eps = 1e-6f);

MlxQwen4GatedResidualPre qwen4_gated_residual_pre_after(const mlx::core::array& previous_branch,
                                                        const mlx::core::array& previous_residual,
                                                        const mlx::core::array& previous_injection,
                                                        const mlx::core::array& norm_weight,
                                                        const MlxLinear& down_weight, const MlxLinear& up_weight,
                                                        const std::optional<MlxLinear>& inject_weight, int hidden_size,
                                                        int hc_count, float eps = 1e-6f);

mlx::core::array qwen4_gated_residual_post(const mlx::core::array& branch, const mlx::core::array& residual,
                                           const mlx::core::array& injection, int hc_count);

mlx::core::array qwen4_qsa_block_scores(const mlx::core::array& query, const mlx::core::array& pooled_keys);

mlx::core::array qwen4_qsa_output_gate(const mlx::core::array& attended, const mlx::core::array& gate,
                                       std::optional<mlx::core::Dtype> output_dtype = std::nullopt);

mlx::core::array qwen4_qsa_pool_index_keys(const mlx::core::array& raw_keys, const mlx::core::array& norm_weight,
                                           const mlx::core::array& positions, int begin, int end, int position_offset,
                                           int rotary_dimension, float rope_theta, float eps);

mlx::core::array qwen4_qsa_select_blocks(const mlx::core::array& query, const mlx::core::array& pooled_keys,
                                         int query_offset, int block_size);

// Decode-only QSA normalization/layout/RoPE prologue. Query, key, and index
// query share one multi-output dispatch; the strided query gate is copied to
// its final contiguous layout in the same pass.
MlxQwen4QsaDecodePrologue
qwen4_qsa_decode_prologue(const mlx::core::array& query_gate, const mlx::core::array& key,
                          const mlx::core::array& index_query_key, const mlx::core::array& query_norm_weight,
                          const mlx::core::array& key_norm_weight, const mlx::core::array& index_query_norm_weight,
                          const mlx::core::array& positions, int query_heads, int key_heads, int index_heads,
                          int head_dimension, int index_dimension, int rotary_dimension, float rope_theta, float eps,
                          const mlx::core::array* cache_value = nullptr, bool half_query = false,
                          const mlx::core::array* separate_gate = nullptr);

// MLX can select two-pass vector SDPA from 1024 keys on larger Apple GPUs.
inline constexpr int kQsaGroupedDecodeMaxKeys = 1023;
// The tree reducer divides a dense history into at most 32 splits.
inline constexpr int kQsaTreeMaxKeys = 2048;
bool qwen4_qsa_tiled_tree_supported(int heads);

mlx::core::array qwen4_dense_gqa_decode_batch(const mlx::core::array& query, const std::vector<mlx::core::array>& keys,
                                              const std::vector<mlx::core::array>& values,
                                              const mlx::core::array* gate = nullptr);

std::pair<mlx::core::array, mlx::core::array> qwen4_qsa_join_half_history(const mlx::core::array& history_key,
                                                                          const mlx::core::array& history_value,
                                                                          const mlx::core::array& proposal_key,
                                                                          const mlx::core::array& proposal_value);

mlx::core::array qwen4_dense_gqa_attention(const mlx::core::array& query, const mlx::core::array& key,
                                           const mlx::core::array& value, int query_offset);

struct MlxQsaTreeAttentionLane {
    mlx::core::array history_keys, history_values, tree_keys, tree_values;
    std::span<const int> parents;
};

mlx::core::array qwen4_qsa_batched_tree_attention(const mlx::core::array& query,
                                                  std::span<const MlxQsaTreeAttentionLane> lanes);
void qwen4_qsa_prepare_batched_tree();

} // namespace tyloi::metal
