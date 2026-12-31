#pragma once

#include "engine/backends/cuda/native/tensor/tensor.h"

namespace tyloi::cuda::hy4_flash {

struct IndexPoolAppend {
    tensor::DenseTensor keys, record_positions;
};

IndexPoolAppend index_pool_append(const tensor::DenseTensor& values, const tensor::DenseTensor& logits,
                                  const tensor::DenseTensor& positions, tensor::DenseTensor& pending_values,
                                  tensor::DenseTensor& pending_logits, const tensor::DenseTensor& position_bias,
                                  const tensor::DenseTensor& norm, const tensor::DenseTensor& cosine,
                                  const tensor::DenseTensor& sine, int capacity, float epsilon);

tensor::DenseTensor latent_indices(const tensor::DenseTensor& query, const tensor::DenseTensor& groups,
                                   const tensor::DenseTensor& positions, std::int64_t group_size, std::int64_t window,
                                   std::int64_t ring_capacity, bool keep_tail);

tensor::DenseTensor latent_attention(const tensor::DenseTensor& queries, const tensor::DenseTensor& cache,
                                     const tensor::DenseTensor& groups, const tensor::DenseTensor& positions,
                                     const tensor::DenseTensor& sinks, std::int64_t group_size, std::int64_t window,
                                     bool ring, bool keep_tail, std::int64_t value_width, double scale,
                                     tensor::DenseTensor* selections = nullptr);

tensor::DenseTensor selected_attention(const tensor::DenseTensor& queries, const tensor::DenseTensor& cache,
                                       const tensor::DenseTensor& selections, const tensor::DenseTensor& sinks,
                                       std::int64_t value_width, double scale);

} // namespace tyloi::cuda::hy4_flash
