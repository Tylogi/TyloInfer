#pragma once

#include "backend.h"
#include "../../ops/attention/kv/hot_cache.h"

#include <initializer_list>

namespace mfq_selected_attention {
using tyloi::tensor::DenseTensor;

void values(std::initializer_list<const tyloi::tensor::DenseTensor*> tensors);
tyloi::tensor::DenseTensor promoted_matmul(const tyloi::tensor::DenseTensor& left,
                                           const tyloi::tensor::DenseTensor& right);
tyloi::tensor::DenseTensor dots(const tyloi::tensor::DenseTensor& query, const tyloi::tensor::DenseTensor& keys);
std::pair<tyloi::tensor::DenseTensor, tyloi::tensor::DenseTensor>
prepare_indices(const tyloi::tensor::DenseTensor&, int64_t cache_length, int tile, tyloi::cuda::HotKvView hot = {});
tyloi::tensor::DenseTensor dense(const tyloi::tensor::DenseTensor& query, const tyloi::tensor::DenseTensor& key,
                                 const tyloi::tensor::DenseTensor& value, int64_t offset, double scale,
                                 tyloi::cuda::HotKvView hot = {});
tyloi::tensor::DenseTensor sparse(const tyloi::tensor::DenseTensor& query, const tyloi::tensor::DenseTensor& key,
                                  const tyloi::tensor::DenseTensor& value, const tyloi::tensor::DenseTensor& indices,
                                  double scale, bool key_is_cache, tyloi::cuda::HotKvView hot = {});
tyloi::tensor::DenseTensor sparse_gated(const tyloi::tensor::DenseTensor& query, const tyloi::tensor::DenseTensor& key,
                                        const tyloi::tensor::DenseTensor& value,
                                        const tyloi::tensor::DenseTensor& indices,
                                        const tyloi::tensor::DenseTensor& gate, double scale, bool half_output,
                                        tyloi::cuda::HotKvView hot = {});
tyloi::tensor::DenseTensor block_indices_to_tokens(const tyloi::tensor::DenseTensor& blocks,
                                                   const tyloi::tensor::DenseTensor& positions, int64_t pool,
                                                   int64_t budget);
tyloi::tensor::DenseTensor gated(const tyloi::tensor::DenseTensor& attended, const tyloi::tensor::DenseTensor& gate,
                                 bool half_output, bool match_tensor_sigmoid = false);
tyloi::tensor::DenseTensor causal_gated(const tyloi::tensor::DenseTensor& query, const tyloi::tensor::DenseTensor& key,
                                        const tyloi::tensor::DenseTensor& value,
                                        const tyloi::tensor::DenseTensor& positions,
                                        const tyloi::tensor::DenseTensor& gate, int64_t columns, double scale,
                                        bool half_output, bool fused_mma_gate = true, bool fused_mma_prepare = true,
                                        tyloi::cuda::HotKvView hot = {});
tyloi::tensor::DenseTensor mma_reduce_gated(const tyloi::tensor::DenseTensor& partial_output,
                                            const tyloi::tensor::DenseTensor& metadata,
                                            const tyloi::tensor::DenseTensor& gate, bool half_output, int kv_heads,
                                            int total_blocks, int blocks_per_tile, int query_columns, int head_columns);

} // namespace mfq_selected_attention

namespace tyloi::cuda::attention {

// The cache holds both K and the leading V columns. Supply either explicit
// token indices or device positions and a window. Ring positions are logical.
tensor::DenseTensor latent_cache_attention(const tensor::DenseTensor& query, const tensor::DenseTensor& cache,
                                           const tensor::DenseTensor& sinks, std::int64_t value_width, double scale,
                                           const tensor::DenseTensor& choices,
                                           const tensor::DenseTensor& positions = {}, std::int64_t window = 0,
                                           bool ring = false);

} // namespace tyloi::cuda::attention
