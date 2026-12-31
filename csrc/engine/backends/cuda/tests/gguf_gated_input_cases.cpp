#include "gguf_prefill_fusion_cases.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/ops/norm/launch.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace gguf_gated_input_test {
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

void run_fused_dense_activation() {
    namespace gg = tyloi::cuda::gguf;
    int cases = 0;
    for (int rows : {1, 3, 32})
        for (int width : {32, 96, 16640})
            for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32})
                for (bool silu : {false, true}) {
                    auto host = ::tyloi::cuda::empty(
                        {rows, width},
                        tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
                    auto other = ::tyloi::cuda::empty_like(host);
                    for (int64_t i = 0; i < host.numel(); ++i) {
                        host.data_ptr<float>()[i] = std::sin(float(i) * .173f) * 20.f;
                        other.data_ptr<float>()[i] = std::cos(float(i) * .31f) * .73f;
                    }
                    auto gate = host.to(tyloi::tensor::kCUDA, dtype), up = other.to(tyloi::tensor::kCUDA, dtype);
                    auto hidden = (up * (silu ? ::tyloi::cuda::silu(gate) : ::tyloi::cuda::sigmoid(gate)))
                                      .to(tyloi::tensor::kFloat32)
                                      .contiguous();
                    auto expected = ::tyloi::cuda::empty({int64_t(rows * gg::q8_row_bytes(width))},
                                                         gate.options().dtype(tyloi::tensor::kUInt8)),
                         actual = ::tyloi::cuda::empty_like(expected);
                    gg::quantize_input(hidden.data_ptr<float>(), rows, width, expected.data_ptr(),
                                       mfq_current_cuda_stream());
                    gg::quantize_gated_input(up.data_ptr(), gate.data_ptr(), dtype == tyloi::tensor::kFloat16, rows,
                                             width, silu, actual.data_ptr(), mfq_current_cuda_stream());
                    const auto a = actual.cpu(), b = expected.cpu();
                    require(a.data_ptr() && b.data_ptr() && a.nbytes() == b.nbytes() &&
                                std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()) == 0,
                            "GGUF fused input gate changed ordinary Q8 packet bits");
                    ++cases;
                }
    std::cout << "GGUF fused sigmoid/SiLU product/Q8, FP16/FP32 dtype boundaries: " << cases << " cases PASS\n";
}
void run_fused_rms_activation() {
    namespace gg = tyloi::cuda::gguf;
    int cases = 0;
    for (int batch : {1, 2})
        for (int tokens : {1, 3, 17})
            for (int width : {32, 96, 128, 320})
                for (bool strided : {false, true}) {
                    constexpr int heads = 3;
                    auto host = ::tyloi::cuda::empty(
                        {batch, heads, tokens, width},
                        tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
                    auto gh = ::tyloi::cuda::empty({batch, tokens, heads * width + (strided ? 64 : 0)}, host.options()),
                         wh = ::tyloi::cuda::empty({width}, host.options());
                    for (int64_t i = 0; i < host.numel(); ++i)
                        host.data_ptr<float>()[i] = i < tokens * width ? 0.f : std::sin(float(i) * .173f) * 2.f;
                    for (int64_t i = 0; i < gh.numel(); ++i)
                        gh.data_ptr<float>()[i] = std::cos(float(i) * .31f) * 20.f;
                    for (int i = 0; i < width; ++i)
                        wh.data_ptr<float>()[i] = std::cos(float(i) * .27f) * .73f;
                    auto input = host.to(tyloi::tensor::kCUDA),
                         gate = gh.to(tyloi::tensor::kCUDA).narrow(2, strided ? 16 : 0, heads * width),
                         weight = wh.to(tyloi::tensor::kCUDA);
                    auto normalized = rms_norm_cuda(input.reshape({-1, width}), weight, 1e-5)
                                          .reshape_as(input)
                                          .transpose(1, 2)
                                          .contiguous()
                                          .reshape({batch, tokens, heads * width});
                    auto expected = ::tyloi::cuda::empty({int64_t(batch * tokens * gg::q8_row_bytes(heads * width))},
                                                         input.options().dtype(tyloi::tensor::kUInt8)),
                         actual = ::tyloi::cuda::empty_like(expected);
                    auto contiguous_gate = gate.contiguous();
                    gg::quantize_gated_input(normalized.data_ptr(), contiguous_gate.data_ptr(), false, batch * tokens,
                                             heads * width, true, expected.data_ptr(), mfq_current_cuda_stream());
                    gg::quantize_rms_gated_input(input.data_ptr<float>(), gate.data_ptr<float>(),
                                                 weight.data_ptr<float>(), batch, heads, tokens, width, gate.stride(0),
                                                 gate.stride(1), 1e-5f, actual.data_ptr(), mfq_current_cuda_stream());
                    auto a = actual.cpu(), e = expected.cpu();
                    require(a.data_ptr() && e.data_ptr() && a.nbytes() == e.nbytes() &&
                                std::memcmp(a.data_ptr(), e.data_ptr(), a.nbytes()) == 0,
                            "GGUF fused RMSNorm/SiLU/Q8 changed packed activation bits");
                    ++cases;
                }
    std::cout << "GGUF grouped RMSNorm/SiLU/Q8, including zero heads and strided gates: " << cases
              << " exact cases PASS\n";
}

void check() {
    run_fused_dense_activation();
    run_fused_rms_activation();
}
} // namespace gguf_gated_input_test
