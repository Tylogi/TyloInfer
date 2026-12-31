#pragma once
#include "engine/ops/ops.h"

namespace tyloi::ops {
struct PoolIndexConfig {
    std::int64_t group = 0, budget = 0, heads = 0, width = 0;
    bool keep_tail = false;
};
struct PoolAppend {
    tensor::Tensor keys, positions;
};
tensor::Tensor pool_rotary(const tensor::Tensor& input, const tensor::Tensor& positions, const RopeTable& rope);
tensor::Tensor latent_sigmoid(const tensor::Tensor& input);
std::pair<tensor::Tensor, tensor::Tensor> prepare_latent_weights(const tensor::Tensor& key,
                                                                 const tensor::Tensor& value);
tensor::Tensor latent_query_projection(const tensor::Tensor& query, const tensor::Tensor& weights,
                                       const tensor::Tensor& positions, const RopeTable& rope,
                                       std::optional<tensor::ScalarType> dtype = {});
tensor::Tensor prepare_latent_gate(const tensor::Tensor& gate);
tensor::Tensor latent_value_projection(const tensor::Tensor& attended, const tensor::Tensor& weights,
                                       const tensor::Tensor& gate, tensor::ScalarType dtype,
                                       const tensor::Tensor& prepared_gate = {});
void prepare_latent_projection(const tensor::Tensor& query_norm, const tensor::Tensor& kv_norm,
                               const tensor::Tensor& key, const tensor::Tensor& value, const RopeTable& rope,
                               std::int64_t rank, double epsilon);
struct LatentAttentionRow {
    tensor::Tensor query, cache, groups, positions;
    std::int64_t window;
    tensor::Tensor* selections = nullptr;
};
tensor::Tensor latent_attention_batch(std::span<const LatentAttentionRow> rows, const tensor::Tensor& sinks,
                                      std::int64_t group, bool ring, bool keep_tail, std::int64_t value_width,
                                      double scale);
tensor::Tensor latent_history_indices(const tensor::Tensor& selection, std::int64_t position, std::int64_t recent);
std::pair<tensor::Tensor, tensor::Tensor> latent_history(const tensor::Tensor& cache, const tensor::Tensor& selection,
                                                         std::int64_t position, std::int64_t recent);
tensor::Tensor draft_latent_selection(const tensor::Tensor& indices, std::int64_t tokens, std::int64_t history);
tensor::Tensor engram_lookup(const tensor::Tensor& values, const tensor::Tensor& weight);
tensor::Tensor engram_residual(const tensor::Tensor& streams, const tensor::Tensor& projected,
                               const tensor::Tensor& valid, const tensor::Tensor& norm, const tensor::Tensor& gate,
                               const tensor::Tensor& scale, const tensor::Tensor& unit);
std::optional<std::pair<tensor::Tensor, tensor::Tensor>>
normalize_latent_projection(const tensor::Tensor& query, const tensor::Tensor& kv, const tensor::Tensor& query_norm,
                            const tensor::Tensor& kv_norm, const tensor::Tensor& positions, const RopeTable& rope,
                            std::int64_t rank, double epsilon);
tensor::ScalarType pool_record_type();
std::int64_t pool_record_width(std::int64_t width);
PoolAppend pool_append(const tensor::Tensor& values, const tensor::Tensor& logits, const tensor::Tensor& positions,
                       tensor::Tensor& pending_values, tensor::Tensor& pending_logits, const tensor::Tensor& bias,
                       const tensor::Tensor& norm, const RopeTable& rope, std::int64_t capacity, double epsilon,
                       std::int64_t start);
void pool_pack(tensor::Tensor& records, const PoolAppend& complete);
tensor::Tensor pool_select(const tensor::Tensor& records, const tensor::Tensor& query, const tensor::Tensor& learned,
                           const tensor::Tensor& positions, PoolIndexConfig config, std::int64_t start);
tensor::Tensor latent_indices(const tensor::Tensor& query, const tensor::Tensor& groups,
                              const tensor::Tensor& positions, std::int64_t group, std::int64_t window,
                              std::int64_t ring_capacity, bool keep_tail);
tensor::Tensor latent_attention(const tensor::Tensor& query, const tensor::Tensor& cache, const tensor::Tensor& groups,
                                const tensor::Tensor& positions, const tensor::Tensor& sinks, std::int64_t group,
                                std::int64_t window, bool ring, bool keep_tail, std::int64_t value_width, double scale,
                                tensor::Tensor* selections = nullptr);
tensor::Tensor selected_latent_attention(const tensor::Tensor& query, const tensor::Tensor& cache,
                                         const tensor::Tensor& selection, const tensor::Tensor& sinks,
                                         std::int64_t value_width, double scale);
} // namespace tyloi::ops
