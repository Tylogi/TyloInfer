#pragma once

#include <stdexcept>
#include <vector>

namespace tyloi {
namespace tensor {
class DenseTensor;
}
namespace cuda::test::native_tensor {
inline void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
std::vector<float> host_values(const tensor::DenseTensor& value);
void check_graph_device_copy();
void check_contiguous_convert();
void check_strided_inner_copy();
} // namespace cuda::test::native_tensor
} // namespace tyloi
