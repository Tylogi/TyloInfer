#pragma once

#include "engine/tensor/tensor.h"

#include <span>

namespace tyloi::cuda::inkling2 {

inline constexpr int max_decode_rows = 32;

struct RelativeCache {
    DenseTensor key, value;
    int window;
};

DenseTensor relative_attention(const DenseTensor& q, const DenseTensor& k, const DenseTensor& v,
    const DenseTensor& lengths, const DenseTensor& bias, const DenseTensor& sink, std::int64_t window);

DenseTensor relative_decode(const DenseTensor& query, const DenseTensor& key, const DenseTensor& value,
    const DenseTensor& lengths, const DenseTensor& bias, const DenseTensor& sink,
    std::span<const RelativeCache> caches);

DenseTensor situ_gate_up(const DenseTensor& gate_up, float beta, float linear_beta);

} // namespace tyloi::cuda::inkling2
