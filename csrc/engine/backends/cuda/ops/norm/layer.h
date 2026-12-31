#pragma once

#include "backend.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/ops/ops.h"
#include "engine/weights/loader.h"

#include <memory>
#include <stdexcept>
#include <utility>

namespace tyloi::cuda {

inline tensor::DenseTensor vision_layer_norm(tensor::DenseTensor input, const tensor::DenseTensor& weight,
                                             const tensor::DenseTensor& bias, double epsilon) {
    const auto dtype = input.scalar_type();
    auto output = ::tyloi::cuda::layer_norm(input, {input.size(-1)}, weight.to(dtype), bias.to(dtype), epsilon);
    return output.to(dtype).contiguous();
}

} // namespace tyloi::cuda

namespace tyloi::cuda::ops {
inline tensor::DenseTensor layer_norm(tensor::DenseTensor input, const tensor::DenseTensor& weight,
                                      const tensor::DenseTensor& bias, double epsilon) {
    MfqCudaGuard guard(input.device().index);
    return ::tyloi::cuda::layer_norm(input, {input.size(-1)}, weight, bias, epsilon);
}
} // namespace tyloi::cuda::ops

namespace tyloi::cuda::vision {

using DenseTensor = tensor::DenseTensor;

struct RmsNorm {
    tensor::Tensor weight;
    double epsilon = 1e-6;

    template <class Visitor> void visit_tensors(Visitor visit) const {
        if (weight && weight.defined())
            ::tyloi::weights::fields::tensors(weight, visit);
    }
    void to_device(tensor::Device device) {
        if (weight && weight.defined())
            ::tyloi::weights::fields::to_device(weight, device);
    }

    tensor::Tensor operator()(const tensor::Tensor& input) const {
        if (input.dim() == 0 || !weight || !weight.defined() || input.size(-1) != weight.size(0)) {
            throw std::runtime_error("vision RMSNorm input width mismatch");
        }
        return tyloi::ops::contiguous(
            tyloi::ops::cast(tyloi::ops::rms_norm(input, weight, epsilon, 0.0), input.scalar_type()));
    }
};

} // namespace tyloi::cuda::vision
