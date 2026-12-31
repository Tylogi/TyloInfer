#include "backend.h"
#include "engine/backends/cuda/kernels/elementwise.h"
#include "engine/backends/cuda/kernels/elementwise/activation_raw.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
tyloi::cuda::activation_raw::Type raw_type(tyloi::tensor::ScalarType type) {
    using Type = tyloi::cuda::activation_raw::Type;
    if (type == tyloi::tensor::kFloat32)
        return Type::f32;
    if (type == tyloi::tensor::kFloat16)
        return Type::f16;
    if (type == tyloi::tensor::kBFloat16)
        return Type::bf16;
    throw std::invalid_argument("unsupported activation dtype");
}
} // namespace

tyloi::tensor::DenseTensor staged_swiglu_cuda(const tyloi::tensor::DenseTensor& gate,
                                              const tyloi::tensor::DenseTensor& up, double limit) {
    using namespace tyloi;
    if (!gate.is_cuda() || up.device() != gate.device() || gate.sizes() != up.sizes() ||
        gate.scalar_type() != up.scalar_type() || !gate.is_contiguous() || !up.is_contiguous() ||
        !std::isfinite(limit) || limit < 0)
        throw std::invalid_argument("staged SwiGLU requires matching contiguous CUDA operands and a finite clamp");
    const auto type = raw_type(gate.scalar_type());
    const MfqCudaGuard guard(gate.get_device());
    const auto stream = mfq_get_current_cuda_stream(gate.get_device());
    auto output =
        cuda::empty(gate.sizes(), gate.options().dtype(limit > 0 ? tyloi::tensor::kFloat16 : gate.scalar_type()));
    for (const auto& tensor : {gate, up, output})
        mfq_cuda_record_stream(tensor, stream);
    cuda::activation_raw::staged_swiglu(gate.data_ptr(), up.data_ptr(), type, gate.numel(), limit > 0,
                                        static_cast<float>(std::min(limit, double(std::numeric_limits<float>::max()))),
                                        output.data_ptr(), stream.stream());
    return output;
}

tyloi::tensor::DenseTensor rounded_gate_mul_cuda(const tyloi::tensor::DenseTensor& input,
                                                 const tyloi::tensor::DenseTensor& gate, bool silu) {
    using namespace tyloi;
    if (!input.defined() || !gate.defined())
        return {};
    const bool fp16 = input.scalar_type() == tyloi::tensor::kFloat16;
    if (!input.is_cuda() || input.device() != gate.device() || !input.is_contiguous() || !gate.is_contiguous() ||
        input.sizes() != gate.sizes() || input.scalar_type() != gate.scalar_type() ||
        (!fp16 && input.scalar_type() != tyloi::tensor::kFloat32))
        return {};
    const MfqCudaGuard guard(input.get_device());
    const auto stream = mfq_get_current_cuda_stream(input.get_device());
    auto output = cuda::empty_like(input);
    for (const auto& tensor : {input, gate, output})
        mfq_cuda_record_stream(tensor, stream);
    cuda::activation_raw::gated_input(input.data_ptr(), gate.data_ptr(), fp16, input.numel(), silu, output.data_ptr(),
                                      stream.stream());
    return output;
}

tyloi::tensor::DenseTensor clipped_silu_mul_cuda(tyloi::tensor::DenseTensor gate, tyloi::tensor::DenseTensor up,
                                                 double limit) {
    if (!(gate.is_cuda() && up.device() == gate.device() && gate.scalar_type() == tyloi::tensor::kFloat16 &&
          up.scalar_type() == tyloi::tensor::kFloat16 && gate.sizes() == up.sizes() && gate.is_contiguous() &&
          up.is_contiguous() && limit > 0))
        throw std::runtime_error("clipped SwiGLU requires matching contiguous CUDA FP16 tensors and a positive limit");
    auto output = ::tyloi::cuda::empty(gate.sizes(), gate.options());
    tyloi::cuda::activation_raw::clipped_silu_mul(gate.data_ptr(), up.data_ptr(), output.data_ptr(), gate.numel(),
                                                  float(limit), mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

tyloi::tensor::DenseTensor silu_mul_cuda(tyloi::tensor::DenseTensor gate, tyloi::tensor::DenseTensor up) {
    if (!(gate.is_cuda() && gate.is_contiguous()))
        throw std::runtime_error("silu_mul: gate must be cuda contiguous");
    if (!(up.is_cuda() && up.is_contiguous()))
        throw std::runtime_error("silu_mul: up must be cuda contiguous");
    if (!(gate.sizes() == up.sizes()))
        throw std::runtime_error("silu_mul: gate/up shapes must match");
    if (!(gate.scalar_type() == up.scalar_type()))
        throw std::runtime_error("silu_mul: gate/up dtype must match");
    if (!(gate.scalar_type() == tyloi::tensor::kFloat32 || gate.scalar_type() == tyloi::tensor::kFloat16 ||
          gate.scalar_type() == tyloi::tensor::kBFloat16))
        throw std::runtime_error("silu_mul: dtype must be f32, f16, or bf16");

    auto out = ::tyloi::cuda::empty_like(gate);
    const auto dtype = gate.scalar_type() == tyloi::tensor::kFloat32   ? tyloi::tensor::ScalarType::float32
                       : gate.scalar_type() == tyloi::tensor::kFloat16 ? tyloi::tensor::ScalarType::float16
                                                                       : tyloi::tensor::ScalarType::bfloat16;
    const auto shape = gate.sizes().vec();
    tyloi::cuda::kernels::silu_mul(
        tyloi::tensor::make_contiguous_view(gate.data_ptr(), shape, dtype,
                                            tyloi::tensor::Device{tyloi::tensor::DeviceType::cuda, gate.get_device()}),
        tyloi::tensor::make_contiguous_view(up.data_ptr(), shape, dtype,
                                            tyloi::tensor::Device{tyloi::tensor::DeviceType::cuda, up.get_device()}),
        tyloi::tensor::make_contiguous_view(out.data_ptr(), shape, dtype,
                                            tyloi::tensor::Device{tyloi::tensor::DeviceType::cuda, out.get_device()}),
        mfq_current_cuda_stream());
    return out;
}

tyloi::tensor::DenseTensor gelu_mul_cuda(tyloi::tensor::DenseTensor gate, tyloi::tensor::DenseTensor up) {
    if (!(gate.is_cuda() && gate.is_contiguous()))
        throw std::runtime_error("gelu_mul: gate must be cuda contiguous");
    if (!(up.is_cuda() && up.is_contiguous()))
        throw std::runtime_error("gelu_mul: up must be cuda contiguous");
    if (!(gate.sizes() == up.sizes()))
        throw std::runtime_error("gelu_mul: gate/up shapes must match");
    if (!(gate.scalar_type() == up.scalar_type()))
        throw std::runtime_error("gelu_mul: gate/up dtype must match");
    if (!(gate.scalar_type() == tyloi::tensor::kFloat32 || gate.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("gelu_mul: dtype must be f32 or f16");

    auto out = ::tyloi::cuda::empty_like(gate);
    const auto dtype = gate.scalar_type() == tyloi::tensor::kFloat32 ? tyloi::tensor::ScalarType::float32
                                                                     : tyloi::tensor::ScalarType::float16;
    const auto shape = gate.sizes().vec();
    tyloi::cuda::kernels::gelu_mul(
        tyloi::tensor::make_contiguous_view(gate.data_ptr(), shape, dtype,
                                            tyloi::tensor::Device{tyloi::tensor::DeviceType::cuda, gate.get_device()}),
        tyloi::tensor::make_contiguous_view(up.data_ptr(), shape, dtype,
                                            tyloi::tensor::Device{tyloi::tensor::DeviceType::cuda, up.get_device()}),
        tyloi::tensor::make_contiguous_view(out.data_ptr(), shape, dtype,
                                            tyloi::tensor::Device{tyloi::tensor::DeviceType::cuda, out.get_device()}),
        mfq_current_cuda_stream());
    return out;
}

tyloi::tensor::DenseTensor relu_squared_cuda(tyloi::tensor::DenseTensor input) {
    if (!(input.is_cuda() && input.is_contiguous()))
        throw std::runtime_error("relu_squared: input must be cuda contiguous");
    if (!(input.scalar_type() == tyloi::tensor::kFloat32 || input.scalar_type() == tyloi::tensor::kFloat16 ||
          input.scalar_type() == tyloi::tensor::kBFloat16))
        throw std::runtime_error("relu_squared: dtype must be f32, f16, or bf16");
    auto out = ::tyloi::cuda::empty_like(input);
    if (input.numel() == 0)
        return out;
    tyloi::cuda::activation_raw::relu_squared(input.data_ptr(), out.data_ptr(), input.numel(),
                                              raw_type(input.scalar_type()), mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<tyloi::tensor::DenseTensor> linear_gate_beta_cuda(tyloi::tensor::DenseTensor alpha,
                                                              tyloi::tensor::DenseTensor beta,
                                                              tyloi::tensor::DenseTensor dt_bias,
                                                              tyloi::tensor::DenseTensor a_log, bool stable_softplus) {
    if (!(alpha.is_cuda() && beta.is_cuda()))
        throw std::runtime_error("linear_gate_beta: alpha/beta must be cuda tensors");
    if (!(dt_bias.is_cuda() && a_log.is_cuda()))
        throw std::runtime_error("linear_gate_beta: dt_bias/a_log must be cuda tensors");
    if (!(alpha.dim() == 3 && beta.dim() == 3))
        throw std::runtime_error("linear_gate_beta: alpha/beta must be [B,T,V]");
    if (!(alpha.sizes() == beta.sizes()))
        throw std::runtime_error("linear_gate_beta: alpha/beta shape mismatch");
    if (!(alpha.scalar_type() == beta.scalar_type()))
        throw std::runtime_error("linear_gate_beta: alpha/beta dtype mismatch");
    if (!(alpha.scalar_type() == tyloi::tensor::kFloat32 || alpha.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("linear_gate_beta: alpha/beta dtype must be f32 or f16");
    if (!(dt_bias.is_contiguous() && a_log.is_contiguous()))
        throw std::runtime_error("linear_gate_beta: dt_bias/a_log must be contiguous");
    if (!(dt_bias.scalar_type() == tyloi::tensor::kFloat32 && a_log.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("linear_gate_beta: dt_bias/a_log must be f32");
    int64_t B = alpha.size(0);
    int64_t T = alpha.size(1);
    int64_t V = alpha.size(2);
    if (!(dt_bias.numel() == V && a_log.numel() == V))
        throw std::runtime_error("linear_gate_beta: parameter size mismatch");

    auto opts = tyloi::tensor::TensorOptions().device(alpha.device()).dtype(tyloi::tensor::kFloat32);
    auto gate_t = ::tyloi::cuda::empty({B, V, T}, opts);
    auto beta_t = ::tyloi::cuda::empty({B, V, T}, opts);
    const auto dtype = alpha.scalar_type() == tyloi::tensor::kFloat32 ? tyloi::tensor::ScalarType::float32
                                                                      : tyloi::tensor::ScalarType::float16;
    const auto device = tyloi::tensor::Device{tyloi::tensor::DeviceType::cuda, alpha.get_device()};
    tyloi::tensor::TensorView alpha_view;
    alpha_view.data = alpha.data_ptr();
    alpha_view.rank = 3;
    alpha_view.scalar_type = dtype;
    alpha_view.device = device;
    tyloi::tensor::TensorView beta_view = alpha_view;
    beta_view.data = beta.data_ptr();
    for (int index = 0; index < 3; ++index) {
        alpha_view.sizes[index] = alpha.size(index);
        alpha_view.strides[index] = alpha.stride(index);
        beta_view.sizes[index] = beta.size(index);
        beta_view.strides[index] = beta.stride(index);
    }
    const std::array<std::int64_t, 1> parameter_shape = {V};
    const std::array<std::int64_t, 3> output_shape = {B, V, T};
    tyloi::cuda::kernels::linear_gate_beta(
        alpha_view, beta_view,
        tyloi::tensor::make_contiguous_view(dt_bias.data_ptr(), parameter_shape, tyloi::tensor::ScalarType::float32,
                                            device),
        tyloi::tensor::make_contiguous_view(a_log.data_ptr(), parameter_shape, tyloi::tensor::ScalarType::float32,
                                            device),
        tyloi::tensor::make_contiguous_view(gate_t.data_ptr(), output_shape, tyloi::tensor::ScalarType::float32,
                                            device),
        tyloi::tensor::make_contiguous_view(beta_t.data_ptr(), output_shape, tyloi::tensor::ScalarType::float32,
                                            device),
        mfq_current_cuda_stream(), stable_softplus);
    return {gate_t, beta_t};
}

namespace tyloi::cuda::kernels {
void silu_mul(const tensor::TensorView& gate, const tensor::TensorView& up, const tensor::TensorView& output,
              cudaStream_t stream) {
    if (!gate.is_contiguous() || !up.is_contiguous() || !output.is_contiguous() || gate.numel() != up.numel() ||
        gate.numel() != output.numel() || gate.scalar_type != up.scalar_type || gate.scalar_type != output.scalar_type)
        throw std::invalid_argument("native silu_mul tensor mismatch");
    if (gate.numel() == 0)
        return;
    activation_raw::silu_mul(gate.data, up.data, output.data, gate.numel(), raw_type(gate.scalar_type), stream);
}
void gelu_mul(const tensor::TensorView& gate, const tensor::TensorView& up, const tensor::TensorView& output,
              cudaStream_t stream) {
    if (!gate.is_contiguous() || !up.is_contiguous() || !output.is_contiguous() || gate.numel() != up.numel() ||
        gate.numel() != output.numel() || gate.scalar_type != up.scalar_type || gate.scalar_type != output.scalar_type)
        throw std::invalid_argument("native gelu_mul tensor mismatch");
    if (gate.numel() == 0)
        return;
    activation_raw::gelu_mul(gate.data, up.data, output.data, gate.numel(), raw_type(gate.scalar_type), stream);
}
void linear_gate_beta(const tensor::TensorView& alpha, const tensor::TensorView& beta, const tensor::TensorView& bias,
                      const tensor::TensorView& log, const tensor::TensorView& gate, const tensor::TensorView& beta_out,
                      cudaStream_t stream, bool stable) {
    if (alpha.rank != 3 || beta.rank != 3 || alpha.scalar_type != beta.scalar_type || alpha.sizes != beta.sizes ||
        bias.scalar_type != tensor::ScalarType::float32 || log.scalar_type != tensor::ScalarType::float32 ||
        gate.scalar_type != tensor::ScalarType::float32 || beta_out.scalar_type != tensor::ScalarType::float32)
        throw std::invalid_argument("native linear_gate_beta tensor mismatch");
    const auto B = alpha.sizes[0], T = alpha.sizes[1], V = alpha.sizes[2];
    if (bias.numel() != V || log.numel() != V || gate.numel() != alpha.numel() || beta_out.numel() != alpha.numel())
        throw std::invalid_argument("native linear_gate_beta shape mismatch");
    if (alpha.numel() == 0)
        return;
    activation_raw::linear_gate_beta(alpha.data, beta.data, bias.data_as<float>(), log.data_as<float>(),
                                     gate.data_as<float>(), beta_out.data_as<float>(), B, T, V, alpha.strides.data(),
                                     beta.strides.data(), raw_type(alpha.scalar_type), stable, stream);
}
} // namespace tyloi::cuda::kernels
