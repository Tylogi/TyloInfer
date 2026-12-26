#pragma once

#include "engine/backends/cuda/native/tensor/tensor.h"

namespace tyloi::cuda::hy4_flash {

struct IndexPoolAppend {
    DenseTensor keys, record_positions;
};

IndexPoolAppend index_pool_append(const DenseTensor& values, const DenseTensor& logits, const DenseTensor& positions,
                                  DenseTensor& pending_values, DenseTensor& pending_logits,
                                  const DenseTensor& position_bias, const DenseTensor& norm, const DenseTensor& cosine,
                                  const DenseTensor& sine, int capacity, float epsilon);

DenseTensor latent_indices(const DenseTensor& query, const DenseTensor& groups, const DenseTensor& positions,
                           std::int64_t group_size, std::int64_t window, std::int64_t ring_capacity, bool keep_tail);

DenseTensor latent_attention(const DenseTensor& queries, const DenseTensor& cache, const DenseTensor& groups,
                             const DenseTensor& positions, const DenseTensor& sinks, std::int64_t group_size,
                             std::int64_t window, bool ring, bool keep_tail, std::int64_t value_width, double scale,
                             DenseTensor* selections = nullptr);

DenseTensor selected_attention(const DenseTensor& queries, const DenseTensor& cache, const DenseTensor& selections,
                               const DenseTensor& sinks, std::int64_t value_width, double scale);

} // namespace tyloi::cuda::hy4_flash
