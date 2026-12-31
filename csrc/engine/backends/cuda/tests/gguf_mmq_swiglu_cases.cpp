#include "gguf_prefill_fusion_cases.h"
#include "tensor_comparison.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/projection/gguf/mmq/mmq.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"

#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

void run_mmq_swiglu_quantize() {
    namespace cuda = tyloi::cuda;
    using namespace tyloi;
    namespace mmq = tyloi::cuda::gguf::mmq;
    const auto stream = mfq_current_cuda_stream();
    const auto options = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    const auto same = [](const tyloi::tensor::DenseTensor& a, const tyloi::tensor::DenseTensor& b) {
        const auto x = a.cpu().contiguous(), y = b.cpu().contiguous();
        if (!tyloi::cuda::test::same_host_tensor(x, y))
            throw std::runtime_error("MMQ fused SwiGLU changed Q8 payload/scales/sums/zero guard");
    };
    const auto input = [&](int rows, int width, int salt) {
        std::vector<float> values(size_t(rows) * width * 2);
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = i % 53 == 0 ? 0.f : std::sin(float(i) * .073f + salt) * (i % 47 == 0 ? 90.f : 3.f);
        return cuda::tensor(values).reshape({rows, 2 * width}).to(tyloi::tensor::kCUDA);
    };
    int cases = 0;
    for (auto type : {GGML_TYPE_Q2_0, GGML_TYPE_Q2_K, GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
                      GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
                      GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q5_1})
        for (int width : {256, 640, 768, 1024})
            for (int rows : {1, 3, 17, 129})
                for (float limit : {0.f, 1.5f}) {
                    if (width % ggml_blck_size(type))
                        continue;
                    auto gu = input(rows, width, 701);
                    if (rows == 3)
                        gu.zero_();
                    auto hidden = cuda::empty({rows, width}, options);
                    const auto bytes = mmq::activation_bytes(rows, width);
                    auto expected = cuda::empty({int64_t(bytes)}, options.dtype(tyloi::tensor::kUInt8)),
                         actual = cuda::empty_like(expected);
                    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemsetAsync(expected.data_ptr(), 0xa5, bytes, stream));
                    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemsetAsync(actual.data_ptr(), 0x5a, bytes, stream));
                    mmq::swiglu(gu.data_ptr<float>(), hidden.data_ptr<float>(), rows, width, limit, stream);
                    mmq::quantize(hidden.data_ptr<float>(), nullptr, expected.data_ptr(), int(type), width, rows,
                                  stream);
                    mmq::swiglu_quantize(gu.data_ptr<float>(), actual.data_ptr(), int(type), width, rows, limit,
                                         stream);
                    same(actual, expected);
                    ++cases;
                }
    for (auto type : {GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K})
        for (auto rounding : {mmq::SwigluRounding::fp16, mmq::SwigluRounding::fp16_separate_sigmoid})
            for (float limit : {0.f, 1.5f}) {
                constexpr int rows = 5, width = 256;
                const auto gu = input(rows, width, 703);
                const auto half = gu.to(tyloi::tensor::kFloat16);
                const auto gate = half.narrow(1, 0, width).contiguous();
                const auto up = half.narrow(1, width, width).contiguous();
                const auto hidden = (rounding == mmq::SwigluRounding::fp16_separate_sigmoid && limit == 0.f
                                         ? (gate * cuda::sigmoid(gate)) * up
                                         : cuda::expert_activation(ops::MlpActivation::silu_gated, gate, up, limit))
                                        .to(tyloi::tensor::kFloat32);
                auto expected =
                    cuda::empty({int64_t(mmq::activation_bytes(rows, width))}, options.dtype(tyloi::tensor::kUInt8));
                auto actual = cuda::empty_like(expected);
                mmq::quantize(hidden.data_ptr<float>(), nullptr, expected.data_ptr(), int(type), width, rows, stream);
                mmq::swiglu_quantize(gu.data_ptr<float>(), actual.data_ptr(), int(type), width, rows, limit, stream,
                                     rounding);
                same(actual, expected);
                ++cases;
            }
    {
        constexpr int rows = 5, width = 256;
        const auto type = GGML_TYPE_Q4_K;
        auto gu = input(rows, width, 702), hidden = cuda::empty({rows, width}, options);
        auto output = cuda::empty({int64_t(mmq::activation_bytes(rows, width))}, options.dtype(tyloi::tensor::kUInt8));
        auto expected = cuda::empty_like(output);
        tyloi::cuda::DecodeWindow graph(stream);
        {
            auto capture = graph.begin_capture();
            while (capture->next()) {
                try {
                    mmq::swiglu_quantize(gu.data_ptr<float>(), output.data_ptr(), int(type), width, rows, 1.5f, stream);
                    if (!capture->finish())
                        break;
                } catch (...) {
                    if (!capture->retry(std::current_exception()))
                        throw;
                }
                capture->release_warm_outputs();
                capture->pause();
                capture->resume();
            }
            capture->complete();
        }
        for (int replay = 0; replay < 3; ++replay) {
            gu.copy_(replay == 1 ? cuda::zeros_like(gu) : input(rows, width, 703 + replay));
            graph.run();
            mmq::swiglu(gu.data_ptr<float>(), hidden.data_ptr<float>(), rows, width, 1.5f, stream);
            mmq::quantize(hidden.data_ptr<float>(), nullptr, expected.data_ptr(), int(type), width, rows, stream);
            same(output, expected);
            ++cases;
        }
    }
    std::cout << "MMQ SwiGLU quantize packet/scales/sums/guard/changing graph cases=" << cases << " PASS" << std::endl;
}
