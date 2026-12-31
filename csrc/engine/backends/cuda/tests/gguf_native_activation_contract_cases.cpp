#include "gguf_storage_cases.h"
#include "gguf_storage_fixture.h"
#include "engine/backends/cuda/ops/norm/launch.h"

namespace gguf_storage_test {
namespace activation_contract_detail {

using namespace tyloi;
namespace gg = tyloi::cuda::gguf;

void exact(const tyloi::tensor::DenseTensor& actual, const tyloi::tensor::DenseTensor& expected, const char* message) {
    const auto a = actual.cpu().contiguous(), b = expected.cpu().contiguous();
    require(a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() && a.data_ptr() && b.data_ptr() &&
                std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()) == 0,
            message);
}

std::array<tyloi::tensor::DenseTensor, 3> residual_inputs(int rows, int width, tyloi::tensor::ScalarType dtype,
                                                          tyloi::tensor::Device device) {
    const auto cpu = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
    auto residual = cuda::empty({rows, width}, cpu);
    auto projection = cuda::empty_like(residual);
    auto scale = cuda::empty({width}, cpu);
    for (std::int64_t i = 0; i < residual.numel(); ++i) {
        residual.data_ptr<float>()[i] = 2.f * std::sin(float(i) * .173f);
        projection.data_ptr<float>()[i] = .73f * std::cos(float(i) * .31f);
    }
    for (int i = 0; i < width; ++i)
        scale.data_ptr<float>()[i] = .73f * std::cos(float(i) * .27f);
    return {residual.to(device, tyloi::tensor::kFloat16), projection.to(device, dtype), scale.to(device)};
}

struct ResidualOutputs {
    tyloi::tensor::DenseTensor sum, normalized, packet;

    ResidualOutputs(const tyloi::tensor::DenseTensor& residual)
        : sum(cuda::empty_like(residual)), normalized(cuda::empty_like(residual)),
          packet(cuda::empty({std::int64_t(residual.size(0) * gg::q8_row_bytes(residual.size(1)))},
                             residual.options().dtype(tyloi::tensor::kUInt8))) {}
};

} // namespace activation_contract_detail

void verify_gguf_native_fused_rms_input() {
    using namespace activation_contract_detail;
    const Execution execution;
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, mfq_current_cuda_device());
    const auto stream = mfq_current_cuda_stream();
    const auto cpu = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
    for (int rows : {1, 3, 32})
        for (int width : {32, 96, 768, 5120, 16640})
            for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32})
                for (float offset : {0.f, 1.f}) {
                    auto host = cuda::empty({rows, width}, cpu);
                    auto weights = cuda::empty({width}, cpu);
                    for (std::int64_t i = 0; i < host.numel(); ++i)
                        host.data_ptr<float>()[i] = rows > 1 && i < width ? 0.f : 2.f * std::sin(float(i) * .173f);
                    for (int i = 0; i < width; ++i)
                        weights.data_ptr<float>()[i] = .73f * std::cos(float(i) * .31f);
                    const auto input = host.to(device, dtype), norm = weights.to(device);
                    auto normalized = cuda::empty({rows, width}, norm.options());
                    auto actual = cuda::empty({std::int64_t(rows * gg::q8_row_bytes(width))},
                                              input.options().dtype(tyloi::tensor::kUInt8));
                    auto expected = cuda::empty_like(actual);
                    gg::quantize_rms_input(input.data_ptr(), dtype == tyloi::tensor::kFloat16, norm.data_ptr<float>(),
                                           rows, width, 1e-5f, offset, normalized.data_ptr<float>(), actual.data_ptr(),
                                           stream);
                    gg::quantize_input(normalized.data_ptr<float>(), rows, width, expected.data_ptr(), stream);
                    exact(actual, expected, "native RMS/Q8 bytes differ from the normalized activation");

                    const auto rounded = input.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32),
                               output = normalized.cpu();
                    for (int row = 0; row < rows; ++row) {
                        const auto* x = rounded.data_ptr<float>() + row * width;
                        const auto* y = output.data_ptr<float>() + row * width;
                        double square = 0, error = 0, energy = 0;
                        for (int i = 0; i < width; ++i)
                            square += double(x[i]) * x[i];
                        const double inverse = 1. / std::sqrt(square / width + 1e-5);
                        for (int i = 0; i < width; ++i) {
                            const double reference = x[i] * inverse * (weights.data_ptr<float>()[i] + offset);
                            const double difference = y[i] - reference;
                            error += difference * difference;
                            energy += reference * reference;
                        }
                        require(std::isfinite(error) && std::sqrt(error / std::max(energy, 1e-30)) < 1e-6,
                                "native RMS/Q8 normalization differs from its FP64 reference");
                    }
                }
}

void verify_gguf_native_fused_residual_input() {
    using namespace activation_contract_detail;
    const Execution execution;
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, mfq_current_cuda_device());
    const auto stream = mfq_current_cuda_stream();
    for (int rows : {1, 3})
        for (int width : {32, 96, 768, 5120, 16640})
            for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32})
                for (float offset : {0.f, 1.f}) {
                    const auto [residual, projection, norm] = residual_inputs(rows, width, dtype, device);
                    ResidualOutputs fused(residual);
                    gg::quantize_acc_rms_input(residual.data_ptr(), projection.data_ptr(),
                                               dtype == tyloi::tensor::kFloat32, norm.data_ptr<float>(), rows, width,
                                               1e-5f, offset, fused.sum.data_ptr(), fused.normalized.data_ptr(),
                                               fused.packet.data_ptr(), stream);
                    const auto separate = acc_rms_norm_f16_cuda(residual, projection, norm, 1e-5, offset);
                    exact(fused.sum, separate[0], "native residual RMS/Q8 changed FP16 residual rounding");
                    const auto actual_norm = fused.normalized.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
                    const auto expected_norm = separate[1].to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
                    double error = 0, energy = 0;
                    for (std::int64_t i = 0; i < actual_norm.numel(); ++i) {
                        const double reference = expected_norm.data_ptr<float>()[i];
                        const double difference = actual_norm.data_ptr<float>()[i] - reference;
                        error += difference * difference;
                        energy += reference * reference;
                    }
                    require(std::isfinite(error) && std::sqrt(error / std::max(energy, 1e-30)) < 2e-4,
                            "native residual RMS/Q8 normalization differs from the separate operation");
                    auto expected = cuda::empty_like(fused.packet);
                    gg::quantize_input_f16(fused.normalized.data_ptr(), rows, width, expected.data_ptr(), stream);
                    exact(fused.packet, expected, "native residual RMS/Q8 bytes differ from the FP16 activation");
                }
}

void verify_gguf_residual_rms_order() {
    using namespace activation_contract_detail;
    const Execution execution;
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, mfq_current_cuda_device());
    const auto stream = mfq_current_cuda_stream();
    for (int rows : {2, 3, 4, 5, 6, 7, 8})
        for (int width : {96, 768, 2048, 4096, 5120, 6144, 16640})
            for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32})
                for (float offset : {0.f, 1.f}) {
                    auto [residual, projection, norm] = residual_inputs(rows, width, dtype, device);
                    ResidualOutputs actual(residual), reference(residual), dual(residual);
                    const auto row_bytes = std::int64_t(gg::q8_row_bytes(width));
                    const bool short_interleaved = gg::supports_interleaved_activation(GGML_TYPE_IQ4_XS, rows);
                    auto position_major =
                        short_interleaved ? cuda::empty({std::int64_t(gg::interleaved_activation_bytes(rows, width))},
                                                        actual.packet.options())
                                          : tyloi::tensor::DenseTensor{};
                    const auto native = [&](const tyloi::tensor::DenseTensor& a, const tyloi::tensor::DenseTensor& b,
                                            const tyloi::tensor::DenseTensor& sum,
                                            const tyloi::tensor::DenseTensor& normalized,
                                            const tyloi::tensor::DenseTensor& packet) {
                        gg::quantize_acc_rms_input(a.data_ptr(), b.data_ptr(), dtype == tyloi::tensor::kFloat32,
                                                   norm.data_ptr<float>(), a.size(0), width, 1e-5f, offset,
                                                   sum.data_ptr(), normalized.data_ptr(), packet.data_ptr(), stream);
                    };
                    const auto compute = [&] {
                        native(residual, projection, actual.sum, actual.normalized, actual.packet);
                        if (short_interleaved)
                            gg::quantize_acc_rms_input_interleaved(
                                residual.data_ptr(), projection.data_ptr(), dtype == tyloi::tensor::kFloat32,
                                norm.data_ptr<float>(), rows, width, 1e-5f, offset, dual.sum.data_ptr(),
                                dual.normalized.data_ptr(), position_major.data_ptr(), dual.packet.data_ptr(), stream);
                    };
                    const auto compare = [&](const ResidualOutputs& observed) {
                        exact(observed.sum, reference.sum, "batched residual RMS changed M1 residual ordering");
                        exact(observed.normalized, reference.normalized,
                              "batched residual RMS changed M1 normalization");
                        exact(observed.packet, reference.packet, "batched residual RMS changed M1 native Q8 bytes");
                    };
                    const auto verify = [&] {
                        for (int row = 0; row < rows; ++row)
                            native(residual.narrow(0, row, 1), projection.narrow(0, row, 1),
                                   reference.sum.narrow(0, row, 1), reference.normalized.narrow(0, row, 1),
                                   reference.packet.narrow(0, row * row_bytes, row_bytes));
                        compare(actual);
                        if (short_interleaved)
                            compare(dual);
                    };
                    compute();
                    verify();
                    if (width != 5120 || (rows != 3 && rows != 8) || offset != 0.f)
                        continue;
                    cuda::DecodeWindow window(stream);
                    capture_window(window, compute);
                    for (int step = 0; step < 3; ++step) {
                        residual.copy_(residual * -.9f);
                        projection.copy_(projection * 1.03125f);
                        window.run();
                        verify();
                    }
                }
}

void verify_gguf_native_fused_hidden_quantization() {
    using namespace activation_contract_detail;
    const Execution execution;
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, mfq_current_cuda_device());
    const auto stream = mfq_current_cuda_stream();
    const auto cpu = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
    for (int rows : {1, 3, 7})
        for (int width : {32, 96, 640}) {
            auto gate_host = cuda::empty({rows, width}, cpu), up_host = cuda::empty_like(gate_host);
            for (std::int64_t i = 0; i < gate_host.numel(); ++i) {
                gate_host.data_ptr<float>()[i] = i % 13 == 0 ? 1.00048828125f : 20.f * std::sin(float(i) * .17f);
                up_host.data_ptr<float>()[i] = i % 11 == 0 ? -.333251953125f : .73f * std::cos(float(i) * .31f);
            }
            const auto gate = gate_host.to(device), up = up_host.to(device);
            auto expected = cuda::empty({std::int64_t(rows * gg::q8_row_bytes(width))},
                                        gate.options().dtype(tyloi::tensor::kUInt8));
            auto actual = cuda::empty_like(expected);
            for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32})
                for (float limit : {0.f, .01f, 2.f}) {
                    auto g = gate.to(dtype), u = up.to(dtype);
                    if (limit > 0) {
                        g = cuda::clamp_max(g.to(tyloi::tensor::kFloat32), limit);
                        u = cuda::clamp(u.to(tyloi::tensor::kFloat32), -limit, limit);
                    }
                    const auto hidden = ((g * cuda::sigmoid(g)) * u).to(dtype).to(tyloi::tensor::kFloat32).contiguous();
                    gg::quantize_input(hidden.data_ptr<float>(), rows, width, expected.data_ptr(), stream);
                    gg::quantize_moe_hidden(gate.data_ptr<float>(), up.data_ptr<float>(), rows, width,
                                            dtype == tyloi::tensor::kFloat16, limit, actual.data_ptr(), stream);
                    exact(actual, expected, "native SwiGLU/Q8 changed the separate activation rounding or packet");
                }
        }
}

} // namespace gguf_storage_test
