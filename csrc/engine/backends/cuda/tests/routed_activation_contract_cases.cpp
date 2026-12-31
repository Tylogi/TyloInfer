#include "routed_contract_cases.h"
#include "gguf_storage_fixture.h"
#include "engine/backends/cuda/ops/activation.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"
#include <iostream>

namespace tyloi::cuda::test {

void verify_routed_activation_contract() {
    using gguf_storage_test::require;
    const gguf_storage_test::Execution execution;
    const tensor::Device device(tensor::kCUDA, mfq_current_cuda_device());
    const auto options = tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kFloat32);
    bool distinct_rounding = false;
    int cases = 0;
    int current_rows = 0, current_width = 0;
    tensor::ScalarType current_dtype = tensor::kFloat32;
    double current_limit = 0;
    const auto exact = [&](const tensor::DenseTensor& value, const tensor::DenseTensor& reference,
                           const char* message) {
        const auto actual = value.cpu().contiguous(), expected = reference.cpu().contiguous();
        const bool equal = actual.sizes() == expected.sizes() && actual.scalar_type() == expected.scalar_type() &&
                           actual.nbytes() == expected.nbytes() &&
                           !std::memcmp(actual.data_ptr(), expected.data_ptr(), actual.nbytes());
        if (!equal) {
            std::cerr << "routed_activation rows=" << current_rows << " width=" << current_width
                      << " dtype=" << static_cast<int>(current_dtype) << " limit=" << current_limit;
            if (actual.nbytes() == expected.nbytes() && actual.scalar_type() == expected.scalar_type()) {
                const auto bytes = actual.nbytes() / actual.numel();
                const auto a = actual.to(tensor::kFloat32), e = expected.to(tensor::kFloat32);
                for (std::int64_t i = 0; i < actual.numel(); ++i) {
                    if (std::memcmp(static_cast<const std::byte*>(actual.data_ptr()) + i * bytes,
                                    static_cast<const std::byte*>(expected.data_ptr()) + i * bytes, bytes)) {
                        std::cerr << " index=" << i << " actual=" << a.data_ptr<float>()[i]
                                  << " expected=" << e.data_ptr<float>()[i]
                                  << " actual_sign=" << std::signbit(a.data_ptr<float>()[i])
                                  << " expected_sign=" << std::signbit(e.data_ptr<float>()[i]);
                        break;
                    }
                }
            }
            std::cerr << '\n';
        }
        require(equal, message);
    };
    for (int rows : {1, 3, 7})
        for (int width : {32, 96, 640}) {
            auto host = cuda::empty({rows, 2 * width}, options);
            for (int row = 0; row < rows; ++row)
                for (int col = 0; col < width; ++col) {
                    const auto index = row * width + col;
                    host.data_ptr<float>()[row * 2 * width + col] =
                        index % 13 == 0 ? 1.00048828125f : 20.f * std::sin(float(index) * .17f);
                    host.data_ptr<float>()[row * 2 * width + width + col] =
                        index % 11 == 0 ? -.333251953125f : .73f * std::cos(float(index) * .31f);
                }
            for (const auto dtype : {tensor::kFloat16, tensor::kFloat32, tensor::kBFloat16}) {
                current_rows = rows;
                current_width = width;
                current_dtype = dtype;
                const auto packed = host.to(device, dtype);
                const auto gate = packed.narrow(-1, 0, width), up = packed.narrow(-1, width, width);
                // Both views are strided for M>1, matching a joined Gate/Up projection.
                for (double limit : {0., .01, 2., 1e-50, 1e100}) {
                    current_limit = limit;
                    // The contract specifies FP32 transcendental evaluation.
                    // Generic strided unary tensors use FP64 intermediates, so
                    // materialize only the independent reference operands here.
                    // The tested entry still receives the original strided views.
                    auto g = gate.contiguous(), u = up.contiguous();
                    if (limit > 0) {
                        g = cuda::clamp_max(g.to(tensor::kFloat32), limit);
                        u = cuda::clamp(u.to(tensor::kFloat32), -limit, limit);
                    }
                    const auto expected =
                        ((g * cuda::sigmoid(g)) * u).to(limit > 0 ? tensor::kFloat16 : dtype).contiguous();
                    const auto actual = cuda::expert_activation(::tyloi::ops::MlpActivation::silu_gated, gate, up,
                                                                limit, cuda::SwiGluExpression::sigmoid_product);
                    exact(actual, expected, "staged SwiGLU changed a sigmoid/product/clamp dtype boundary");
                    ++cases;
                }
                current_limit = 0;
                const auto ordinary = (up * cuda::silu(gate)).contiguous();
                exact(cuda::expert_activation(::tyloi::ops::MlpActivation::silu_gated, gate, up, 0), ordinary,
                      "default dense activation changed its SiLU-product contract");
                if (dtype != tensor::kBFloat16) {
                    const auto contiguous_gate = gate.contiguous(), contiguous_up = up.contiguous();
                    exact(rounded_gate_mul_cuda(contiguous_up, contiguous_gate, true),
                          (contiguous_up * cuda::silu(contiguous_gate)).contiguous(),
                          "ordinary projection SiLU gate changed its existing rounding contract");
                    exact(rounded_gate_mul_cuda(contiguous_up, contiguous_gate, false),
                          (contiguous_up * cuda::sigmoid(contiguous_gate)).contiguous(),
                          "ordinary sigmoid projection gate changed its existing rounding contract");
                }
                if (dtype == tensor::kFloat16) {
                    const auto staged = ((gate * cuda::sigmoid(gate)) * up).cpu().contiguous();
                    const auto native = ordinary.cpu().contiguous();
                    distinct_rounding |= std::memcmp(staged.data_ptr(), native.data_ptr(), staged.nbytes()) != 0;
                }
            }
        }
    require(distinct_rounding, "activation fixture did not distinguish the two valid FP16 expression trees");
    std::cout
        << "public routed staged SwiGLU exact dtype/clamp boundaries and unchanged dense gate contracts PASS cases="
        << cases << '\n';
}

} // namespace tyloi::cuda::test
