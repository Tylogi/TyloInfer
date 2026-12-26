#pragma once

#include "engine/tensor/tensor.h"

#include <array>
#include <span>

namespace tyloi::cuda::attention {

inline constexpr int max_relative_cache_rows = 32;

struct RelativeCache {
    DenseTensor key, value;
    int window = 0;
};

// INT8 rows store signed values followed by one FP32 per-row scale. The
// remaining bytes align each cache row for vector memory transactions.
int relative_kv_width(int head_width, ScalarType storage);

void append_relative_kv(const DenseTensor& key, const DenseTensor& value, const DenseTensor& lengths,
                        const RelativeCache& cache);

struct ProjectionNormalization {
    DenseTensor input, weights;
    float limit_or_epsilon;
    bool clip, head_major_half, position_scale;
};

// Clip or RMS-normalize up to four contiguous [batch, tokens, heads, width]
// tensors in one launch, optionally packing cache-ready head-major FP16 rows.
std::array<DenseTensor, 4> normalize_attention_projections(std::span<const ProjectionNormalization> projections,
                                                           const DenseTensor& positions, float position_floor,
                                                           float position_alpha);

DenseTensor apply_attention_gate(const DenseTensor& attention, const DenseTensor& gate);

// Q and output are [batch, heads, queries, width]. Cached K and V are
// [batch, kv_heads, capacity, relative_kv_width(width, dtype)]. Distance
// zero denotes the current token.
// The sink contributes to the softmax denominator with a zero value vector.
DenseTensor relative_attention(const DenseTensor& q, const DenseTensor& k, const DenseTensor& v,
                               const DenseTensor& lengths, const DenseTensor& bias, const DenseTensor& sink,
                               std::int64_t window);

// Append each request's new K and V to its own ring before attending.
DenseTensor relative_decode(const DenseTensor& query, const DenseTensor& key, const DenseTensor& value,
                            const DenseTensor& lengths, const DenseTensor& bias, const DenseTensor& sink,
                            std::span<const RelativeCache> caches, std::span<const RelativeCache> staged = {});

} // namespace tyloi::cuda::attention
