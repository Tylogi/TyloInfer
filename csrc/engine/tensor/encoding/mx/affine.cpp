#include "engine/tensor/encoding/mx/affine.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace tyloi::encoding {
namespace {
std::uint64_t product(std::uint64_t left, std::uint64_t right) {
    if (left && right > std::numeric_limits<std::uint64_t>::max() / left)
        throw std::overflow_error("MLX affine tensor extent overflow");
    return left * right;
}
} // namespace

void MlxAffineLayout::validate() {
    if ((shape.size() != 2 && shape.size() != 3) ||
        std::any_of(shape.begin(), shape.end(), [](auto d) { return d < 1; }) ||
        (bits != 2 && bits != 3 && bits != 4 && bits != 5 && bits != 6 && bits != 8) ||
        (group_size != 32 && group_size != 64 && group_size != 128) ||
        (scale_dtype != "BF16" && scale_dtype != "F16" && scale_dtype != "F32"))
        throw std::invalid_argument("unsupported MLX affine tensor layout");
    if (shape.back() % 32 || shape.back() % group_size)
        throw std::invalid_argument("MLX affine row is not group aligned");
    std::uint64_t rows = 1;
    for (std::size_t i = 0; i + 1 < shape.size(); ++i)
        rows = product(rows, shape[i]);
    values_bytes = product(product(rows, shape.back() / 32), bits * 4u);
    scales_bytes = product(product(rows, shape.back() / group_size), scale_dtype == "F32" ? 4u : 2u);
    const auto maximum = std::numeric_limits<std::uint64_t>::max();
    if (prefix_bytes > maximum - values_bytes || scales_bytes > (maximum - prefix_bytes - values_bytes) / 2)
        throw std::overflow_error("MLX affine tensor extent overflow");
}
} // namespace tyloi::encoding
