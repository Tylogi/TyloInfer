#pragma once
#include "engine/ops/ops.h"

namespace tyloi::ops {
struct PoolIndexConfig {
    std::int64_t group = 0, budget = 0, heads = 0, width = 0;
    bool keep_tail = false;
};
struct PoolAppend {
    Tensor keys, positions;
};
Tensor pool_rotary(const Tensor& input, const Tensor& positions, const RopeTable& rope);
Tensor latent_sigmoid(const Tensor& input);
std::pair<Tensor, Tensor> prepare_latent_weights(const Tensor& key, const Tensor& value);
Tensor latent_query_projection(const Tensor& query, const Tensor& weights, const Tensor& positions,
                               const RopeTable& rope, std::optional<ScalarType> dtype = {});
Tensor prepare_latent_gate(const Tensor& gate);
Tensor latent_value_projection(const Tensor& attended, const Tensor& weights, const Tensor& gate, ScalarType dtype,
                               const Tensor& prepared_gate = {});
void prepare_latent_projection(const Tensor& query_norm, const Tensor& kv_norm, const Tensor& key, const Tensor& value,
                               const RopeTable& rope, std::int64_t rank, double epsilon);
struct LatentAttentionRow {
    Tensor query, cache, groups, positions;
    std::int64_t window;
    Tensor* selections = nullptr;
};
Tensor latent_attention_batch(std::span<const LatentAttentionRow> rows, const Tensor& sinks, std::int64_t group,
                              bool ring, bool keep_tail, std::int64_t value_width, double scale);
Tensor latent_history_indices(const Tensor& selection, std::int64_t position, std::int64_t recent);
std::pair<Tensor, Tensor> latent_history(const Tensor& cache, const Tensor& selection, std::int64_t position,
                                         std::int64_t recent);
Tensor draft_latent_selection(const Tensor& indices, std::int64_t tokens, std::int64_t history);
Tensor engram_lookup(const Tensor& values, const Tensor& weight);
Tensor engram_residual(const Tensor& streams, const Tensor& projected, const Tensor& valid, const Tensor& norm,
                       const Tensor& gate, const Tensor& scale, const Tensor& unit);
std::optional<std::pair<Tensor, Tensor>> normalize_latent_projection(const Tensor& query, const Tensor& kv,
                                                                     const Tensor& query_norm, const Tensor& kv_norm,
                                                                     const Tensor& positions, const RopeTable& rope,
                                                                     std::int64_t rank, double epsilon);
ScalarType pool_record_type();
std::int64_t pool_record_width(std::int64_t width);
PoolAppend pool_append(const Tensor& values, const Tensor& logits, const Tensor& positions, Tensor& pending_values,
                       Tensor& pending_logits, const Tensor& bias, const Tensor& norm, const RopeTable& rope,
                       std::int64_t capacity, double epsilon, std::int64_t start);
void pool_pack(Tensor& records, const PoolAppend& complete);
Tensor pool_select(const Tensor& records, const Tensor& query, const Tensor& learned, const Tensor& positions,
                   PoolIndexConfig config, std::int64_t start);
Tensor latent_indices(const Tensor& query, const Tensor& groups, const Tensor& positions, std::int64_t group,
                      std::int64_t window, std::int64_t ring_capacity, bool keep_tail);
Tensor latent_attention(const Tensor& query, const Tensor& cache, const Tensor& groups, const Tensor& positions,
                        const Tensor& sinks, std::int64_t group, std::int64_t window, bool ring, bool keep_tail,
                        std::int64_t value_width, double scale, Tensor* selections = nullptr);
Tensor selected_latent_attention(const Tensor& query, const Tensor& cache, const Tensor& selection, const Tensor& sinks,
                                 std::int64_t value_width, double scale);
} // namespace tyloi::ops
