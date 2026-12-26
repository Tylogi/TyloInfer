#pragma once

#include <vector>

namespace tyloi {
class DenseTensor;
namespace cuda::test::native_tensor {
void require(bool condition, const char* message);
std::vector<float> host_values(const DenseTensor& value);
void check_graph_device_copy();
void check_contiguous_convert();
void check_strided_inner_copy();
} // namespace cuda::test::native_tensor
} // namespace tyloi
