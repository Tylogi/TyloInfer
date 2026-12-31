#pragma once

#include "engine/tensor/tensor.h"

#include <cstring>

namespace tyloi::cuda::test {

inline bool same_host_tensor(const tensor::DenseTensor& a, const tensor::DenseTensor& b) {
    if (!a.is_cpu() || !b.is_cpu() || !a.is_contiguous() || !b.is_contiguous() || a.sizes() != b.sizes() ||
        a.scalar_type() != b.scalar_type() || a.nbytes() != b.nbytes())
        return false;
    if (a.nbytes() == 0)
        return true;
    const auto* left = a.data_ptr();
    const auto* right = b.data_ptr();
    return left && right && std::memcmp(left, right, a.nbytes()) == 0;
}

} // namespace tyloi::cuda::test
