#pragma once

#include "backend.h"

#include <cstdint>
#include <vector>

void qsa_pool_rotary_cache_cuda(const tyloi::tensor::DenseTensor& index, const tyloi::tensor::DenseTensor& weight,
                                const tyloi::tensor::DenseTensor& positions,
                                const tyloi::tensor::DenseTensor& cache_positions,
                                const tyloi::tensor::DenseTensor& frequencies, const tyloi::tensor::DenseTensor& axes,
                                const tyloi::tensor::DenseTensor& output, int64_t pool, int64_t maximum,
                                int64_t rotary_maximum, double eps, double attention_factor = 1.0);

// For a single completed pool, positions are the last token's rotary
// coordinates. An optional first position stores three axes and a valid flag.
void qsa_pool_rotary_cuda(const tyloi::tensor::DenseTensor& index, const tyloi::tensor::DenseTensor& weight,
                          const tyloi::tensor::DenseTensor& positions, const tyloi::tensor::DenseTensor& frequencies,
                          const tyloi::tensor::DenseTensor& axes, const tyloi::tensor::DenseTensor& output,
                          int64_t pool, int64_t rotary_maximum, double eps, double attention_factor = 1.0,
                          const tyloi::tensor::DenseTensor& completion_position = {},
                          const tyloi::tensor::DenseTensor& first_position = {}, bool complete_only = false);

tyloi::tensor::DenseTensor rotary_embedding_cached_cuda(tyloi::tensor::DenseTensor input,
                                                        tyloi::tensor::DenseTensor positions,
                                                        tyloi::tensor::DenseTensor frequencies,
                                                        tyloi::tensor::DenseTensor axes, int64_t maximum,
                                                        double attention_factor = 1.0);
tyloi::tensor::DenseTensor rotary_normalized_cached_cuda(
    tyloi::tensor::DenseTensor input, tyloi::tensor::DenseTensor weight, tyloi::tensor::DenseTensor positions,
    tyloi::tensor::DenseTensor frequencies, tyloi::tensor::DenseTensor axes, int64_t maximum, double eps,
    tyloi::tensor::DenseTensor key_cache, tyloi::tensor::DenseTensor cache_positions,
    tyloi::tensor::DenseTensor projected_value, tyloi::tensor::DenseTensor value_cache, double attention_factor = 1.0);

std::vector<tyloi::tensor::DenseTensor> rotary_normalized_grouped_cuda(
    const std::vector<tyloi::tensor::DenseTensor>& inputs, const std::vector<tyloi::tensor::DenseTensor>& weights,
    tyloi::tensor::DenseTensor positions, tyloi::tensor::DenseTensor frequencies, tyloi::tensor::DenseTensor axes,
    int64_t maximum, double eps, int cache_entry, tyloi::tensor::DenseTensor key_cache,
    tyloi::tensor::DenseTensor cache_positions, tyloi::tensor::DenseTensor projected_value,
    tyloi::tensor::DenseTensor value_cache, const std::vector<tyloi::tensor::DenseTensor>& entry_positions = {},
    double attention_factor = 1.0);

tyloi::tensor::DenseTensor
qk_norm_rope_cache_cuda(tyloi::tensor::DenseTensor query, tyloi::tensor::DenseTensor key,
                        tyloi::tensor::DenseTensor value, tyloi::tensor::DenseTensor query_weight,
                        tyloi::tensor::DenseTensor key_weight, tyloi::tensor::DenseTensor positions,
                        tyloi::tensor::DenseTensor write_positions, tyloi::tensor::DenseTensor cosine,
                        tyloi::tensor::DenseTensor sine, tyloi::tensor::DenseTensor key_cache,
                        tyloi::tensor::DenseTensor value_cache, int64_t rotary_dim, double eps, double weight_offset);
tyloi::tensor::DenseTensor qk_norm_rope_paged_cache_cuda(
    tyloi::tensor::DenseTensor query, tyloi::tensor::DenseTensor key, tyloi::tensor::DenseTensor value,
    tyloi::tensor::DenseTensor query_weight, tyloi::tensor::DenseTensor key_weight,
    tyloi::tensor::DenseTensor positions, tyloi::tensor::DenseTensor write_positions, tyloi::tensor::DenseTensor cosine,
    tyloi::tensor::DenseTensor sine, tyloi::tensor::DenseTensor key_chunks, tyloi::tensor::DenseTensor value_chunks,
    tyloi::tensor::DenseTensor pages, int64_t page_size, int64_t pages_per_chunk, int64_t rotary_dim, double eps,
    double weight_offset);
tyloi::tensor::DenseTensor minicpm_qk_norm_rope_cache_write_bf16_cuda(
    tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k, tyloi::tensor::DenseTensor v,
    tyloi::tensor::DenseTensor q_weight, tyloi::tensor::DenseTensor k_weight, tyloi::tensor::DenseTensor rope_pos,
    tyloi::tensor::DenseTensor write_pos, tyloi::tensor::DenseTensor cos, tyloi::tensor::DenseTensor sin,
    tyloi::tensor::DenseTensor k_cache, tyloi::tensor::DenseTensor v_cache, double eps, double weight_offset);
tyloi::tensor::DenseTensor rope_table_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor pos,
                                           tyloi::tensor::DenseTensor cos, tyloi::tensor::DenseTensor sin,
                                           int64_t rotary_dim, tyloi::tensor::DenseTensor sections);
tyloi::tensor::DenseTensor rope_table_bf16_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor pos,
                                                tyloi::tensor::DenseTensor cos, tyloi::tensor::DenseTensor sin,
                                                int64_t rotary_dim);
tyloi::tensor::DenseTensor
minicpm_bf16_rope_cache_write_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                   tyloi::tensor::DenseTensor v, tyloi::tensor::DenseTensor rope_pos,
                                   tyloi::tensor::DenseTensor write_pos, tyloi::tensor::DenseTensor cos,
                                   tyloi::tensor::DenseTensor sin, tyloi::tensor::DenseTensor k_cache,
                                   tyloi::tensor::DenseTensor v_cache, int64_t rotary_dim);
// attention_raw::full assigns one thread per head element in blocks up to 512.
inline constexpr bool attention_cuda_supports_width(int64_t width) { return width > 0 && width <= 512; }
tyloi::tensor::DenseTensor attention_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                          tyloi::tensor::DenseTensor v, double scale, bool causal);
tyloi::tensor::DenseTensor attention_swa_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                              tyloi::tensor::DenseTensor v, double scale, int64_t window);
tyloi::tensor::DenseTensor attention_cache_swa_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k_cache,
                                                    tyloi::tensor::DenseTensor v_cache,
                                                    tyloi::tensor::DenseTensor seq_len, double scale, int64_t window);
tyloi::tensor::DenseTensor attention_cache_swa_planned_cuda(tyloi::tensor::DenseTensor q,
                                                            tyloi::tensor::DenseTensor k_cache,
                                                            tyloi::tensor::DenseTensor v_cache,
                                                            tyloi::tensor::DenseTensor seq_len, double scale,
                                                            int64_t window, int64_t planned_length);
tyloi::tensor::DenseTensor mfq_attention_mma256_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                     tyloi::tensor::DenseTensor v, double scale);
tyloi::tensor::DenseTensor mfq_attention_mma256_prefix_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                            tyloi::tensor::DenseTensor v, double scale);
// Equal-width noncausal tiles available in the MMA kernel table.
inline constexpr int attention_mma_bidirectional_width(int64_t width) {
    if (width < 1 || width > 256)
        return 0;
    if (width <= 64)
        return 64;
    if (width <= 128)
        return int((width + 15) / 16 * 16);
    return 256;
}
tyloi::tensor::DenseTensor attention_mma_bidirectional_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                            tyloi::tensor::DenseTensor v, double scale);
tyloi::tensor::DenseTensor mfq_attention_mma128_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                     tyloi::tensor::DenseTensor v, double scale);
tyloi::tensor::DenseTensor minicpm_flash128_q_cast_cuda(tyloi::tensor::DenseTensor q);
std::vector<tyloi::tensor::DenseTensor> minicpm_flash128_kv_cast_cuda(tyloi::tensor::DenseTensor k,
                                                                      tyloi::tensor::DenseTensor v);
tyloi::tensor::DenseTensor minicpm_flash128_output_cast_cuda(tyloi::tensor::DenseTensor output);
tyloi::tensor::DenseTensor mfq_attention_mma512_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                     tyloi::tensor::DenseTensor v, double scale);
tyloi::tensor::DenseTensor mfq_attention_mma256_swa_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                         tyloi::tensor::DenseTensor v, double scale, int64_t window);
tyloi::tensor::DenseTensor
mfq_attention_mma256_decode_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k_cache,
                                 tyloi::tensor::DenseTensor v_cache, tyloi::tensor::DenseTensor seq_len, double scale,
                                 int64_t planned_len, tyloi::tensor::DenseTensor mask,
                                 tyloi::tensor::DenseTensor kv_max, tyloi::tensor::DenseTensor meta);
tyloi::tensor::DenseTensor
mfq_attention_mma512_decode_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k_cache,
                                 tyloi::tensor::DenseTensor v_cache, tyloi::tensor::DenseTensor seq_len, double scale,
                                 int64_t planned_len, tyloi::tensor::DenseTensor mask,
                                 tyloi::tensor::DenseTensor kv_max, tyloi::tensor::DenseTensor meta);
tyloi::tensor::DenseTensor attention_glm_mla576_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor kv,
                                                     double scale);
tyloi::tensor::DenseTensor attention_glm_mla576_cached_cuda(tyloi::tensor::DenseTensor q,
                                                            tyloi::tensor::DenseTensor kv_cache, int64_t logical_len,
                                                            tyloi::tensor::DenseTensor mask,
                                                            tyloi::tensor::DenseTensor kv_max,
                                                            tyloi::tensor::DenseTensor meta, double scale);
tyloi::tensor::DenseTensor attention_glm_mla576_decode_cuda(tyloi::tensor::DenseTensor q,
                                                            tyloi::tensor::DenseTensor kv_cache,
                                                            tyloi::tensor::DenseTensor seq_len, double scale,
                                                            int64_t planned_len, tyloi::tensor::DenseTensor mask,
                                                            tyloi::tensor::DenseTensor kv_max,
                                                            tyloi::tensor::DenseTensor meta);
tyloi::tensor::DenseTensor glm_interleaved_rope_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor positions,
                                                     tyloi::tensor::DenseTensor cos, tyloi::tensor::DenseTensor sin,
                                                     int64_t rotary_dim);
tyloi::tensor::DenseTensor dsv4_tail_rope_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor positions,
                                               tyloi::tensor::DenseTensor cos, tyloi::tensor::DenseTensor sin,
                                               int64_t rotary_dim);
tyloi::tensor::DenseTensor glm_dsa_indexer_scores_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                       tyloi::tensor::DenseTensor weights, int64_t query_offset,
                                                       int64_t logical_k);
tyloi::tensor::DenseTensor glm_dsa_indexer_scores_decode_cuda(tyloi::tensor::DenseTensor q,
                                                              tyloi::tensor::DenseTensor k,
                                                              tyloi::tensor::DenseTensor weights,
                                                              tyloi::tensor::DenseTensor seq_len, int64_t planned_k);
tyloi::tensor::DenseTensor attention_glm_mla_sparse_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor kv,
                                                         tyloi::tensor::DenseTensor indices,
                                                         tyloi::tensor::DenseTensor meta, double scale);
tyloi::tensor::DenseTensor
mfq_attention_mma256_swa_decode_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k_cache,
                                     tyloi::tensor::DenseTensor v_cache, tyloi::tensor::DenseTensor seq_len,
                                     double scale, int64_t planned_len, tyloi::tensor::DenseTensor mask,
                                     tyloi::tensor::DenseTensor kv_max, tyloi::tensor::DenseTensor meta);
tyloi::tensor::DenseTensor attention_cache_decode_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k_cache,
                                                       tyloi::tensor::DenseTensor v_cache,
                                                       tyloi::tensor::DenseTensor seq_len, double scale);
tyloi::tensor::DenseTensor
attention_cache_decode_split_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k_cache,
                                  tyloi::tensor::DenseTensor v_cache, tyloi::tensor::DenseTensor seq_len, double scale,
                                  tyloi::tensor::DenseTensor partial_o, tyloi::tensor::DenseTensor partial_m,
                                  tyloi::tensor::DenseTensor partial_l, int64_t parts);
tyloi::tensor::DenseTensor attention_cache_decode_dynamic_cuda(
    tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k_cache, tyloi::tensor::DenseTensor v_cache,
    tyloi::tensor::DenseTensor seq_len, double scale, tyloi::tensor::DenseTensor partial_o,
    tyloi::tensor::DenseTensor partial_m, tyloi::tensor::DenseTensor partial_l, int64_t max_parts);

tyloi::tensor::DenseTensor
attention_cache_relative_swa_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k_cache,
                                  tyloi::tensor::DenseTensor v_cache, tyloi::tensor::DenseTensor seq_len,
                                  tyloi::tensor::DenseTensor relative_bias, tyloi::tensor::DenseTensor sinks,
                                  double scale, int64_t window, int64_t planned_length);

tyloi::tensor::DenseTensor attention_mla_latent_selected_cuda(const tyloi::tensor::DenseTensor&,
                                                              const tyloi::tensor::DenseTensor&,
                                                              const tyloi::tensor::DenseTensor&,
                                                              const tyloi::tensor::DenseTensor&, double);
tyloi::tensor::DenseTensor mla_group_token_indices_cuda(const tyloi::tensor::DenseTensor&,
                                                        const tyloi::tensor::DenseTensor&, int64_t, int64_t, int64_t,
                                                        int64_t, int64_t, bool);
