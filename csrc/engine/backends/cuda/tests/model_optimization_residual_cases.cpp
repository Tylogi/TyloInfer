#include "model_optimization_cases.h"
#include "engine/models/qwen4/factory.h"
#include "engine/models/qwen4_exp/factory.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "capture_fixture.h"
#include "plugins/cuda/qwen4/residual.h"
#include "tests/packed_tq_fixture.h"
#include "engine/backends/cuda/kernels/projection/gguf/residual/residual.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"

#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>

namespace model_optimization {
void test_residual_input() {
    for (int streams : {1, 2, 3, 4})
        for (int hidden : {32, 64, 128, 256, 2048, 3072})
            for (int tokens : {1, 2, 3, 4, 8}) {
                auto residual = random_values({tokens, streams * hidden}, tyloi::tensor::kFloat32, 41);
                auto norm = random_values({streams * hidden}, tyloi::tensor::kFloat32, 67);
                auto updated = cuda::empty_like(residual.dense()),
                     expected_updated = cuda::empty_like(residual.dense());
                auto normalized = cuda::empty_like(residual.dense()),
                     expected_normalized = cuda::empty_like(residual.dense());
                auto q8 = cuda::empty({std::int64_t(tokens * cuda::gguf::q8_row_bytes(streams * hidden))},
                                      residual.options().dtype(tyloi::tensor::kUInt8));
                auto expected_q8 = cuda::empty_like(q8);
                const auto stream = mfq_current_cuda_stream();
                for (int mode = 0; mode < 5; ++mode) {
                    tyloi::tensor::Tensor branch, gate;
                    if (mode) {
                        branch = random_values({tokens, hidden},
                                               mode & 1 ? tyloi::tensor::kFloat16 : tyloi::tensor::kFloat32, 25);
                        gate = random_values({tokens, streams},
                                             mode & 2 ? tyloi::tensor::kFloat16 : tyloi::tensor::kFloat32, 31);
                    }
                    const auto run = [&](bool optimized) {
                        auto* b = branch.defined() ? branch.dense().data_ptr() : nullptr;
                        auto* g = gate.defined() ? gate.dense().data_ptr() : nullptr;
                        if (optimized)
                            require(optimizations::qwen4::residual_prepare_input_cuda(
                                        residual.dense().data_ptr<float>(), b, mode & 1, g, mode & 2,
                                        norm.dense().data_ptr<float>(), tokens, hidden, streams, 1e-6f,
                                        updated.data_ptr<float>(), normalized.data_ptr<float>(), q8.data_ptr(), stream),
                                    "GR input preparation was rejected");
                        else
                            cuda::gguf::prepare_residual_input(residual.dense().data_ptr<float>(), b, mode & 1, g,
                                                               mode & 2, norm.dense().data_ptr<float>(), tokens, hidden,
                                                               streams, 1e-6f, expected_updated.data_ptr<float>(),
                                                               expected_normalized.data_ptr<float>(),
                                                               expected_q8.data_ptr(), stream);
                    };
                    run(false);
                    run(true);
                    same(normalized, expected_normalized);
                    same(q8, expected_q8);
                    if (mode)
                        same(updated, expected_updated);
                }
            }
}

void test_residual_mix() {
    for (int streams : {1, 2, 4})
        for (int rank : {64, 256, 512})
            for (int tokens : {1, 2, 3, 4, 5, 6, 7, 8}) {
                const int hidden = streams == 4 ? 2048 : 71;
                const int stride = rank / 32 * sizeof(block_q8_0);
                constexpr int copies = 1;
                auto weight =
                    random_values({int64_t(hidden) * streams, rank}, tyloi::tensor::kFloat32, 42).dense().cpu();
                auto host = cuda::empty(
                    {int64_t(hidden) * streams * stride},
                    tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kUInt8));
                quantize_row_q8_0_ref(weight.data_ptr<float>(), static_cast<block_q8_0*>(host.data_ptr()),
                                      weight.numel());
                auto packed = cuda::empty({copies, host.numel()}, host.options().device(tyloi::tensor::kCUDA));
                for (int i = 0; i < copies; ++i)
                    packed.select(0, i).copy_(host);
                auto source = random_values({tokens, rank}, tyloi::tensor::kFloat32, 31);
                auto normalized = random_values({tokens, hidden * streams}, tyloi::tensor::kFloat32, 93);
                auto activation = cuda::empty({int64_t(tokens * cuda::gguf::q8_row_bytes(rank))},
                                              host.options().device(tyloi::tensor::kCUDA));
                auto output = cuda::empty({tokens, hidden}, source.options()), expected = cuda::empty_like(output);
                const auto stream = mfq_current_cuda_stream();
                cuda::gguf::quantize_input(source.dense().data_ptr<float>(), tokens, rank, activation.data_ptr(),
                                           stream);
                const auto baseline = [&](int i) {
                    for (int first = 0; first < tokens; first += 4) {
                        const auto count = std::min(tokens - first, 4);
                        cuda::gguf::residual_mix(GGML_TYPE_Q8_0, packed.select(0, i % copies).data_ptr(), stride,
                                                 hidden * streams, rank,
                                                 static_cast<const unsigned char*>(activation.data_ptr()) +
                                                     first * cuda::gguf::q8_row_bytes(rank),
                                                 count, normalized.dense().data_ptr<float>() + first * hidden * streams,
                                                 streams, expected.data_ptr<float>() + first * hidden, stream);
                    }
                };
                const auto optimized = [&](int i) {
                    require(optimizations::qwen4::residual_mix_q8_cuda(
                                packed.select(0, i % copies).data_ptr(), stride, hidden, rank, streams, tokens,
                                activation.data_ptr(), normalized.dense().data_ptr<float>(), output.data_ptr<float>(),
                                stream),
                            "supported residual geometry was rejected");
                    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
                };
                // The tiled reference retains the narrow window's fragment reduction;
                // the full operator test checks wide windows against their exact path.
                const auto compare = [&] {
                    if (tokens <= 4)
                        same(output, expected);
                    else
                        close(output, expected);
                };
                baseline(0);
                optimized(0);
                compare();
                auto injection = random_values({tokens, streams}, tyloi::tensor::kFloat32, 38);
                auto gates = cuda::empty({tokens, streams}, source.options()), expected_gates = cuda::empty_like(gates);
                const auto prepare = [&] {
                    cuda::gguf::prepare_residual_activation(
                        source.dense().data_ptr<float>(), injection.dense().data_ptr<float>(), tokens, rank, streams,
                        activation.data_ptr(), expected_gates.data_ptr<float>(), stream);
                };
                const auto composed = [&](int i) {
                    prepare();
                    baseline(i);
                };
                const auto fused = [&](int i) {
                    require(optimizations::qwen4::residual_activate_mix_q8_cuda(
                                packed.select(0, i % copies).data_ptr(), stride, hidden, rank, streams, tokens,
                                source.dense().data_ptr<float>(), injection.dense().data_ptr<float>(),
                                normalized.dense().data_ptr<float>(), output.data_ptr<float>(), gates.data_ptr<float>(),
                                stream),
                            "supported fused residual geometry was rejected");
                    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
                };
                composed(0);
                fused(0);
                compare();
                same(gates, expected_gates);
            }
}

void test_router_projection(const models::qwen4::Layer& optimized_layer) {
    models::qwen4::Layer original_layer;
    ops::ExpertSpec original_experts;
    original_layer.configure_experts(original_experts);
    require(!original_experts.gate_up, "generic expert kernels changed");
    for (int width : {37, 2048, 3073})
        for (int experts : {17, 256})
            for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32}) {
                auto input = random_values({rows, width}, tyloi::tensor::kFloat16, 13 + rows);
                auto weight = random_values({experts, width}, tyloi::tensor::kFloat32, 37 + experts);
                const auto expected = original_layer.router_logits(input, weight);
                const auto actual = optimized_layer.router_logits(input, weight);
                same(actual, expected);
                const ops::MoeRouting routing{ops::RouterActivation::softmax, true};
                const auto before = ops::topk(expected, 8, routing), after = ops::topk(actual, 8, routing);
                same(after.ids, before.ids);
                close(after.weights, before.weights);
                models::Moe weights;
                weights.router = weight;
                weights.gate_up = {weight};
                auto full_input = random_values({1, rows, width}, tyloi::tensor::kFloat32, 71 + rows);
                const auto prepared = optimized_layer.prepare_routing(full_input, weights);
                const auto reference = original_layer.prepare_routing(full_input, weights);
                same(prepared.source, reference.source);
                same(prepared.logits, reference.logits);
                if (rows == 4) {
                    auto strided = ops::transpose(random_values({width, rows}, tyloi::tensor::kFloat16, 12), 0, 1);
                    same(optimized_layer.router_logits(strided, weight), original_layer.router_logits(strided, weight));
                }
                same(optimized_layer.router_logits(input, weight, 1), original_layer.router_logits(input, weight, 1));
                for (auto dtype : {tyloi::tensor::kFloat32, tyloi::tensor::kBFloat16}) {
                    auto fallback = ops::cast(input, dtype);
                    same(optimized_layer.router_logits(fallback, weight),
                         original_layer.router_logits(fallback, weight));
                }
            }
    std::cout << "Qwen4 router projection, input preparation and fallback PASS\n";
}
} // namespace model_optimization
