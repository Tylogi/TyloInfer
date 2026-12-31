#include "engine/backends/cuda/executor/residency/format.h"

#include <cstring>

namespace tyloi::cuda::quant_format {

tensor::DenseTensor cpu_u8_tensor(const std::vector<uint8_t>& v, std::initializer_list<int64_t> shape) {
    return ::tyloi::cuda::from_blob((void*)v.data(), shape, tensor::TensorOptions().dtype(tensor::kUInt8)).clone();
}

tensor::DenseTensor cpu_i64_tensor(const std::vector<int64_t>& v, std::initializer_list<int64_t> shape) {
    return ::tyloi::cuda::from_blob((void*)v.data(), shape, tensor::TensorOptions().dtype(tensor::kInt64)).clone();
}

tensor::DenseTensor cpu_i32_tensor(const std::vector<int32_t>& v, std::initializer_list<int64_t> shape) {
    return ::tyloi::cuda::from_blob((void*)v.data(), shape, tensor::TensorOptions().dtype(tensor::kInt32)).clone();
}

tensor::DenseTensor cpu_f16_tensor(const std::vector<uint16_t>& v, std::initializer_list<int64_t> shape) {
    return ::tyloi::cuda::from_blob((void*)v.data(), shape, tensor::TensorOptions().dtype(tensor::kFloat16)).clone();
}

tensor::DenseTensor cpu_f16_to_f32_tensor(const std::vector<uint16_t>& v, int64_t n) {
    auto h = ::tyloi::cuda::from_blob((void*)v.data(), {n}, tensor::TensorOptions().dtype(tensor::kFloat16));
    return h.to(tensor::kFloat32).contiguous();
}
tensor::DenseTensor cpu_i8_tensor(const std::vector<int8_t>& v, std::initializer_list<int64_t> shape) {
    return ::tyloi::cuda::from_blob((void*)v.data(), shape, tensor::TensorOptions().dtype(tensor::kInt8)).clone();
}

} // namespace tyloi::cuda::quant_format
