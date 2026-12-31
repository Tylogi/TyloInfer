#include "gguf_prefill_fusion_cases.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/graph.h"
#include "engine/backends/cuda/ops/gguf/prefill_fusion.h"
#include "engine/backends/cuda/ops/ffn/experts/moe.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/ops/ffn.h"
#include "engine/generation/sequence.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include <array>
#include <climits>
#include <cstring>
#include <cmath>
#include <iostream>
#include <stdexcept>

using tyloi::cuda::gguf::GgufPrefillInputScope;
using tyloi::encoding::GgmlQuantizedTensor;
using tyloi::tensor::DenseTensor;
using tyloi::tensor::Tensor;

namespace gguf_prefill {
void test_residual_inputs(const tyloi::cuda::StreamHandle& stream) {
    int residual_cases = 0;
    for (int rows : {17, 33, 128})
        for (int tokens : {3, 17, 512}) {
            const int columns = 128, stride = rows + 7;
            auto host = ::tyloi::cuda::empty(
                {tokens, columns},
                tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kFloat32).device(tyloi::tensor::kCPU));
            auto weights = ::tyloi::cuda::empty({rows, columns}, host.options()),
                 residual = ::tyloi::cuda::empty({tokens, stride}, host.options());
            for (int64_t i = 0; i < host.numel(); ++i)
                host.data_ptr<float>()[i] = float(std::sin(i * .17) * .12);
            for (int64_t i = 0; i < weights.numel(); ++i)
                weights.data_ptr<float>()[i] = float(std::cos(i * .13) * .08);
            for (int64_t i = 0; i < residual.numel(); ++i)
                residual.data_ptr<float>()[i] = float(std::sin(i * .07) * .3);
            auto x = host.to(tyloi::tensor::kFloat16).to(tyloi::tensor::kCUDA),
                 w = weights.to(tyloi::tensor::kFloat16).to(tyloi::tensor::kCUDA),
                 r = residual.to(tyloi::tensor::kFloat16).to(tyloi::tensor::kCUDA);
            auto output = ::tyloi::cuda::empty_like(r);
            output.fill_(.4375);
            auto dot = ::tyloi::cuda::empty_like(r);
            const auto context = tyloi::cuda::default_context(0);
            auto& blas = context->blas(stream.stream());
            tyloi::cuda::gguf::prefill_gemm_f16_accum(x.data_ptr(), w.data_ptr(), nullptr, dot.data_ptr(), true,
                                                      nullptr, nullptr, tokens, rows, columns, stride, blas.get(),
                                                      stream.stream());
            auto baseline = acc_cuda(dot.narrow(1, 0, rows).contiguous(), r.narrow(1, 0, rows).contiguous())
                                .to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
            auto plan = tyloi::cuda::gguf::prepare_prefill_residual_gemm(x.data_ptr(), w.data_ptr(), r.data_ptr(),
                                                                         output.data_ptr(), tokens, rows, columns,
                                                                         stride, stream.stream());
            tyloi::tensor::DenseTensor workspace;
            if (plan.workspace_bytes)
                workspace =
                    ::tyloi::cuda::empty({int64_t(plan.workspace_bytes)}, x.options().dtype(tyloi::tensor::kUInt8));
            tyloi::cuda::gguf::prefill_gemm_f16_residual(
                x.data_ptr(), w.data_ptr(), r.data_ptr(), output.data_ptr(), tokens, rows, columns, stride, plan,
                workspace.defined() ? workspace.data_ptr() : nullptr, workspace.defined() ? workspace.nbytes() : 0,
                blas.get(), stream.stream());
            auto actual = output.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32), original = r.to(tyloi::tensor::kCPU),
                 expected_original = residual.to(tyloi::tensor::kFloat16);
            require(original.data_ptr() && expected_original.data_ptr() &&
                        original.nbytes() == expected_original.nbytes() &&
                        std::memcmp(original.data_ptr(), expected_original.data_ptr(), original.nbytes()) == 0,
                    "residual GEMM changed its immutable C input");
            auto hx = x.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32),
                 hw = w.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32),
                 hr = r.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
            double old_sse = 0, new_sse = 0, energy = 0;
            for (int t = 0; t < tokens; ++t)
                for (int row = 0; row < stride; ++row) {
                    if (row >= rows) {
                        require(actual.data_ptr<float>()[t * stride + row] == .4375f,
                                "residual GEMM wrote beyond its output tile");
                        continue;
                    }
                    double truth = hr.data_ptr<float>()[t * stride + row];
                    for (int k = 0; k < columns; ++k)
                        truth +=
                            double(hx.data_ptr<float>()[t * columns + k]) * hw.data_ptr<float>()[row * columns + k];
                    const double a = actual.data_ptr<float>()[t * stride + row],
                                 b = baseline.data_ptr<float>()[t * rows + row];
                    require(std::isfinite(a), "residual GEMM produced nonfinite output");
                    new_sse += (a - truth) * (a - truth);
                    old_sse += (b - truth) * (b - truth);
                    energy += truth * truth;
                }
            require(new_sse <= old_sse * 1.05 + energy * 1e-7,
                    "residual GEMM worsened error against independent FP64 dot products");
            output.fill_(.4375);
            tyloi::cuda::gguf::prefill_gemm_f16_residual(x.data_ptr(), w.data_ptr(), r.data_ptr(), output.data_ptr(),
                                                         tokens, rows, columns, stride, {}, nullptr, 0, blas.get(),
                                                         stream.stream());
            auto fallback = output.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
            for (int t = 0; t < tokens; ++t)
                for (int row = 0; row < stride; ++row)
                    require(fallback.data_ptr<float>()[t * stride + row] ==
                                (row < rows ? baseline.data_ptr<float>()[t * rows + row] : .4375f),
                            "residual GEMM scratch fallback changed the ordinary result or output tail");
            bool rejected = false;
            try {
                tyloi::cuda::gguf::prepare_prefill_residual_gemm(x.data_ptr(), w.data_ptr(), r.data_ptr(), r.data_ptr(),
                                                                 tokens, rows, columns, stride, stream.stream());
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            require(rejected, "residual GEMM accepted an aliased immutable input");
            if (plan) {
                rejected = false;
                try {
                    tyloi::cuda::gguf::prefill_gemm_f16_residual(
                        x.data_ptr(), w.data_ptr(), r.data_ptr(), output.data_ptr(), tokens + 1, rows, columns, stride,
                        plan, workspace.defined() ? workspace.data_ptr() : nullptr,
                        workspace.defined() ? workspace.nbytes() : 0, blas.get(), stream.stream());
                } catch (const std::invalid_argument&) {
                    rejected = true;
                }
                require(rejected, "residual GEMM accepted a plan for another geometry");
            }
            ++residual_cases;
        }
    {
        const int input_width = 64, hidden = 128, tokens = 512;
        auto make_weight = [&](int rows, int columns, int seed, ggml_type type = GGML_TYPE_Q8_0) {
            auto host = ::tyloi::cuda::empty(
                {rows, columns},
                tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kFloat32).device(tyloi::tensor::kCPU));
            for (int64_t i = 0; i < host.numel(); ++i)
                host.data_ptr<float>()[i] = float(std::sin(i * .031 + seed) * .03);
            const auto row_bytes = ggml_row_size(type, columns);
            auto packed =
                ::tyloi::cuda::empty({int64_t(rows * row_bytes)}, host.options().dtype(tyloi::tensor::kUInt8));
            for (int row = 0; row < rows; ++row) {
                const auto* values = host.data_ptr<float>() + row * columns;
                auto* bytes = packed.data_ptr<uint8_t>() + row * row_bytes;
                if (type == GGML_TYPE_Q4_K)
                    quantize_row_q4_K_ref(values, reinterpret_cast<block_q4_K*>(bytes), columns);
                else
                    quantize_row_q8_0_ref(values, reinterpret_cast<block_q8_0*>(bytes), columns);
            }
            auto result = std::make_shared<tyloi::encoding::GgmlQuantizedTensor>();
            result->type = type;
            result->out = rows;
            result->neuron_len = columns;
            result->row_bytes = row_bytes;
            result->packed = packed.to(tyloi::tensor::kCUDA);
            return result;
        };
        const std::array<tyloi::tensor::Tensor, 2> gate_up{make_weight(hidden, input_width, 1),
                                                           make_weight(hidden, input_width, 2)};
        const auto down = make_weight(input_width, hidden, 3);
        constexpr auto activation = tyloi::ops::MlpActivation::silu_gated;
        auto input = ::tyloi::cuda::empty(
            {tokens, input_width},
            tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kFloat32).device(tyloi::tensor::kCPU));
        for (int64_t i = 0; i < input.numel(); ++i)
            input.data_ptr<float>()[i] = float(std::sin(i * .047) * .4);
        auto gpu = input.to(tyloi::tensor::kFloat16).to(tyloi::tensor::kCUDA),
             residual = (input.to(tyloi::tensor::kCUDA) * .25).to(tyloi::tensor::kFloat16);
        const auto fused = [&](const tyloi::tensor::DenseTensor& x, const tyloi::tensor::DenseTensor& skip) {
            return tyloi::ops::Ffn::residual(x, skip, gate_up, down, activation, 0);
        };
        auto expected = acc_cuda(residual, tyloi::ops::Ffn::dense(gpu, gate_up, down, activation, 0).dense())
                            .to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
        auto result = fused(gpu, residual);
        if (!result)
            throw std::runtime_error("FFN did not select the residual prefill path");
        auto actual = result->dense().to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
        double error = 0, energy = 0;
        for (int64_t i = 0; i < actual.numel(); ++i) {
            const double a = actual.data_ptr<float>()[i], r = expected.data_ptr<float>()[i];
            error += (a - r) * (a - r);
            energy += r * r;
        }
        require(error < energy * 4e-6 + 1e-12, "fused FFN differs excessively from the ordinary quantized FFN");
        require(!fused(gpu.narrow(0, 0, 4), residual.narrow(0, 0, 4)),
                "MTP small M entered prefill residual projection");
        auto side = tyloi::cuda::stream_from_pool(false, 0);
        {
            tyloi::cuda::StreamGuard use(side);
            tyloi::cuda::Graph graph;
            graph.prepare_memory();
            {
                auto warm = fused(gpu, residual);
                require(warm.has_value(), "residual FFN graph warmup missing");
            }
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(side.stream()));
            graph.capture_begin();
            auto replayed = fused(gpu, residual);
            graph.capture_end();
            if (!replayed)
                throw std::runtime_error("residual FFN graph did not capture the fused path");
            for (float value : {.125f, -.75f, 1.5f}) {
                gpu.fill_(value);
                residual.fill_(value * .2f);
                graph.replay();
                auto reference = fused(gpu, residual);
                if (!reference)
                    throw std::runtime_error("residual FFN reference did not dispatch");
                auto a = replayed->dense().cpu(), r = reference->dense().cpu();
                require(std::memcmp(a.data_ptr(), r.data_ptr(), a.nbytes()) == 0,
                        "residual FFN graph kept stale inputs or residuals");
            }
        }
        auto corrected = std::make_shared<tyloi::encoding::GgmlQuantizedTensor>(*down);
        corrected->correction.emplace();
        require(!tyloi::ops::Ffn::residual(gpu, residual, gate_up, corrected, activation, 0),
                "projection correction was applied in the wrong residual order");

        const int decode_hidden = 256;
        const std::array<tyloi::tensor::Tensor, 2> decode_gate_up{make_weight(decode_hidden, input_width, 4),
                                                                  make_weight(decode_hidden, input_width, 5)};
        const tyloi::tensor::Tensor decode_down = make_weight(input_width, decode_hidden, 6, GGML_TYPE_Q4_K);
        auto skip = residual.narrow(0, 0, 1).reshape({1, 1, input_width});
        auto norm = ::tyloi::cuda::empty({input_width}, gpu.options().dtype(tyloi::tensor::kFloat32));
        norm.fill_(.75);
        const auto decode_rms = [&](const tyloi::tensor::DenseTensor& added,
                                    const std::array<tyloi::tensor::Tensor, 2>& weights, double offset) {
            return tyloi::ops::Ffn::residual_rms(skip, added, norm, 1e-5, offset, weights, decode_down, activation, 0);
        };
        const auto reference_rms = [&](const tyloi::tensor::DenseTensor& added, double offset) {
            const auto parts = tyloi::ops::residual_norm(skip, added, norm, 1e-5, offset, false);
            return tyloi::ops::Ffn::residual(tyloi::ops::reshape(parts[1], {1, input_width}),
                                             tyloi::ops::reshape(parts[0], {1, input_width}), decode_gate_up,
                                             decode_down, activation, 0);
        };
        const auto same_rms = [&](const tyloi::tensor::Tensor& fused, const tyloi::tensor::Tensor& separate) {
            const auto actual = fused.dense().cpu();
            const auto expected = separate.dense().cpu();
            require(actual.nbytes() == expected.nbytes() &&
                        std::memcmp(actual.data_ptr(), expected.data_ptr(), actual.nbytes()) == 0,
                    "fused FFN residual RMS changed the rounded result");
        };
        for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32})
            for (double offset : {0., 1.}) {
                auto added = gpu.narrow(0, 0, 1).reshape({1, 1, input_width}).to(dtype);
                const auto fused = decode_rms(added, decode_gate_up, offset);
                const auto separate = reference_rms(added, offset);
                if (!fused || !separate)
                    throw std::runtime_error("single-row FFN residual RMS did not dispatch");
                same_rms(*fused, *separate);
            }
        auto correction = std::make_shared<tyloi::encoding::GgmlQuantizedTensor>(
            *decode_gate_up[0].representation<tyloi::encoding::GgmlQuantizedTensor>());
        correction->correction.emplace();
        require(!decode_rms(skip, {tyloi::tensor::Tensor(correction), decode_gate_up[1]}, 0),
                "fused FFN residual RMS bypassed the original-input weight correction");
        {
            tyloi::cuda::StreamGuard use(side);
            auto added = ::tyloi::cuda::empty({1, 1, input_width}, norm.options());
            added.fill_(.5);
            tyloi::cuda::Graph graph;
            graph.prepare_memory();
            require(decode_rms(added, decode_gate_up, 0).has_value(), "FFN residual RMS graph warmup missing");
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(side.stream()));
            graph.capture_begin();
            auto replayed = decode_rms(added, decode_gate_up, 0);
            graph.capture_end();
            if (!replayed)
                throw std::runtime_error("FFN residual RMS graph did not capture the fused path");
            for (float value : {.125f, -.75f}) {
                added.fill_(value);
                skip.fill_(value * .2f);
                graph.replay();
                const auto separate = reference_rms(added, 0);
                if (!separate)
                    throw std::runtime_error("FFN residual RMS reference did not dispatch");
                same_rms(*replayed, *separate);
            }
        }
    }
    std::cout
        << "Prefill residual GEMM independent FP64 reference PASS cases=" << residual_cases
        << "; immutable input, output tails, scratch fallback, FFN Graph replay and correction/small-M fallback PASS"
        << std::endl;
    int input_cases = 0;
    for (const auto dtype : {tyloi::tensor::kFloat32, tyloi::tensor::kFloat16, tyloi::tensor::kBFloat16})
        for (int width : {17, 257, 2048, 4097, 5120})
            for (double offset : {0., 1.}) {
                const char* phase = "fused RMS preparation";
                try {
                    auto host = ::tyloi::cuda::empty(
                        {2, 257, width},
                        tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kFloat32).device(tyloi::tensor::kCPU));
                    auto weight = ::tyloi::cuda::empty({width}, host.options());
                    for (int64_t i = 0; i < host.numel(); ++i)
                        host.data_ptr<float>()[i] = float(std::sin(i * .013) * 3. + std::cos(i * .017));
                    for (int i = 0; i < width; ++i)
                        weight.data_ptr<float>()[i] = float(.7 + .3 * std::cos(i * .037));
                    auto input = host.to(dtype).to(tyloi::tensor::kCUDA), norm = weight.to(tyloi::tensor::kCUDA);
                    tyloi::tensor::DenseTensor normalized, packed, exponents;
                    auto scope = GgufPrefillInputScope::prepare_rms(input, norm, 1e-6, offset, normalized);
                    if (!tyloi::cuda::gguf::rms_prefill_available(514, width, 0)) {
                        require(!scope && !normalized.defined(), "RMS resource fallback materialized an unused input");
                        continue;
                    }
                    require(bool(scope) && normalized.sizes() == input.sizes(), "prefill RMS input was not prepared");
                    require(GgufPrefillInputScope::lookup(normalized, packed, exponents),
                            "prefill RMS packet was not reused");
                    phase = "standalone RMS and packet";
                    auto reference =
                        rms_norm_offset_cuda(input.reshape({514, width}), norm, 1e-6, offset).reshape_as(input);
                    auto expected_pack = ::tyloi::cuda::empty_like(packed),
                         expected_exp = ::tyloi::cuda::empty_like(exponents);
                    tyloi::cuda::gguf::pack_scaled_f16_unit(reference.data_ptr<float>(), expected_pack.data_ptr(),
                                                            expected_exp.data_ptr<int32_t>(), 514, width,
                                                            stream.stream());
                    for (auto pair : {std::pair{normalized, reference}, std::pair{packed, expected_pack},
                                      std::pair{exponents, expected_exp}}) {
                        auto a = pair.first.to(tyloi::tensor::kCPU), r = pair.second.to(tyloi::tensor::kCPU);
                        require(a.nbytes() == r.nbytes() && std::memcmp(a.data_ptr(), r.data_ptr(), a.nbytes()) == 0,
                                "fused RMS/scaled-F16 packet changed ordinary arithmetic");
                    }
                    phase = "cross-stream packet";
                    auto branch = tyloi::cuda::stream_from_pool(false, 0);
                    {
                        tyloi::cuda::StreamGuard use(branch);
                        tyloi::tensor::DenseTensor shared, scales;
                        require(GgufPrefillInputScope::lookup(normalized, shared, scales),
                                "fused RMS packet could not cross streams");
                        auto a = shared.to(tyloi::tensor::kCPU), r = expected_pack.to(tyloi::tensor::kCPU);
                        require(std::memcmp(a.data_ptr(), r.data_ptr(), a.nbytes()) == 0,
                                "cross-stream RMS packet raced its producer");
                    }
                    scope.reset();
                    require(!GgufPrefillInputScope::lookup(normalized, packed, exponents),
                            "released RMS packet remained visible");
                    ++input_cases;
                } catch (const std::exception& error) {
                    throw std::runtime_error(std::string(phase) + " width=" + std::to_string(width) +
                                             " offset=" + std::to_string(offset) +
                                             " dtype=" + std::to_string(int(dtype)) + ": " + error.what());
                }
            }
    {
        auto input = ::tyloi::cuda::ones(
            {3, 2048}, tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kFloat16).device(tyloi::tensor::kCUDA));
        auto weight = ::tyloi::cuda::ones({2048}, input.options().dtype(tyloi::tensor::kFloat32));
        tyloi::tensor::DenseTensor normalized;
        require(!GgufPrefillInputScope::prepare_rms(input, weight, 1e-6, 0, normalized) && !normalized.defined(),
                "small-M path prepared an unused prefill packet");
        const std::array<tyloi::tensor::Tensor, 1> dense{::tyloi::cuda::ones({3, 2048}, input.options())};
        auto large = ::tyloi::cuda::ones({512, 2048}, input.options());
        tyloi::tensor::Tensor normalized_group;
        require(tyloi::ops::project_group_rms(large, weight, dense, 1e-6, 0, normalized_group).empty() &&
                    !normalized_group,
                "dense projection prepared an unused GGUF packet");
        require(!tyloi::cuda::gguf::rms_prefill_available(512, INT_MAX, 0),
                "impossible RMS shared memory request was accepted");
    }
    {
        auto graph_stream = tyloi::cuda::stream_from_pool(false, 0);
        tyloi::cuda::StreamGuard use(graph_stream);
        auto input = ::tyloi::cuda::ones(
            {512, 257}, tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kFloat32).device(tyloi::tensor::kCUDA));
        auto weight = ::tyloi::cuda::ones({257}, input.options());
        tyloi::tensor::DenseTensor normalized, packed, exponents;
        tyloi::cuda::Graph graph;
        graph.prepare_memory();
        {
            auto warm = GgufPrefillInputScope::prepare_rms(input, weight, 1e-6, 1, normalized);
            require(bool(warm), "graph RMS warmup missing");
        }
        normalized = {};
        auto graph_check = [](cudaError_t e, const char* phase) {
            if (e != cudaSuccess)
                throw std::runtime_error(std::string(phase) + ": " + cudaGetErrorString(e));
        };
        graph_check(cudaStreamSynchronize(graph_stream.stream()), "RMS graph warmup sync");
        graph.capture_begin();
        try {
            auto scope = GgufPrefillInputScope::prepare_rms(input, weight, 1e-6, 1, normalized);
            require(bool(scope) && GgufPrefillInputScope::lookup(normalized, packed, exponents),
                    "graph RMS packet missing");
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("RMS capture producer: ") + e.what());
        }
        graph.capture_end();
        for (float value : {.125f, -.375f, 1.5f}) {
            input.fill_(value);
            graph.replay();
            auto reference = rms_norm_offset_cuda(input, weight, 1e-6, 1);
            auto expected_pack = ::tyloi::cuda::empty_like(packed), expected_exp = ::tyloi::cuda::empty_like(exponents);
            tyloi::cuda::gguf::pack_scaled_f16_unit(reference.data_ptr<float>(), expected_pack.data_ptr(),
                                                    expected_exp.data_ptr<int32_t>(), 512, 257, graph_stream.stream());
            for (auto pair : {std::pair{normalized, reference}, std::pair{packed, expected_pack},
                              std::pair{exponents, expected_exp}}) {
                auto a = pair.first.to(tyloi::tensor::kCPU), r = pair.second.to(tyloi::tensor::kCPU);
                require(std::memcmp(a.data_ptr(), r.data_ptr(), a.nbytes()) == 0,
                        "RMS Graph replay kept stale input data or scales");
            }
        }
    }
    std::cout << "Prefill RMS/scaled input exact checks PASS cases=" << input_cases
              << "; cross-stream reuse and small-M fallback PASS" << std::endl;
    std::cout << "Prefill RMS changing-input Graph replay, dense projection fallback and resource checks PASS"
              << std::endl;
}
} // namespace gguf_prefill
