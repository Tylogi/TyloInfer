#include "attention.h"
#include "../ffn/situ.cuh"
#include "engine/backends/cuda/native/tensor/backend.h"

#include <algorithm>
#include <cmath>

namespace tyloi::cuda::inkling2 {
namespace {

template <class T>
__global__ void situ(const T* input, T* output, std::int64_t elements, std::int64_t width, float beta,
                     float linear_beta) {
    const float inverse = 1 / beta, inverse_linear = linear_beta > 0 ? 1 / linear_beta : 0;
    for (auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < elements;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        const auto offset = i + i / width * width;
        const float gate = float(input[offset]), up = float(input[offset + width]);
        output[i] = T(situ_product(gate, up, beta, inverse, linear_beta, inverse_linear));
    }
}

} // namespace

tensor::DenseTensor situ_gate_up(const tensor::DenseTensor& gate_up, float beta, float linear_beta) {
    const auto type = gate_up.scalar_type();
    if (!gate_up.is_cuda() || !gate_up.is_contiguous() || gate_up.dim() < 2 || gate_up.size(-1) <= 0 ||
        gate_up.size(-1) % 2 || (type != tensor::kFloat32 && type != tensor::kFloat16) || beta <= 0 ||
        !std::isfinite(beta) || linear_beta < 0 || !std::isfinite(linear_beta))
        throw std::invalid_argument("invalid Inkling SiTU activation");
    auto shape = gate_up.sizes().vec();
    const auto width = shape.back() /= 2;
    const auto output = empty(shape, gate_up.options());
    const auto elements = output.numel();
    if (!elements)
        return output;
    const auto blocks = int(std::min<std::int64_t>((elements - 1) / 256 + 1, 65535));
    const auto stream = current_stream(gate_up.get_device()).stream();
    if (type == tensor::kFloat32)
        situ<<<blocks, 256, 0, stream>>>(gate_up.data_ptr<float>(), output.data_ptr<float>(), elements, width, beta,
                                         linear_beta);
    else
        situ<<<blocks, 256, 0, stream>>>(gate_up.data_ptr<__half>(), output.data_ptr<__half>(), elements, width, beta,
                                         linear_beta);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

} // namespace tyloi::cuda::inkling2
