#include "gguf_runtime_cases.h"
#include "model_optimization_cases.h"
#include "engine/models/qwen4/factory.h"
#include "engine/models/qwen4_exp/factory.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "capture_fixture.h"
#include "plugins/cuda/qwen4/mmq_prepare.h"
#include "engine/backends/cuda/ops/gguf/prefill_fusion.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/projection/input_scope.h"
#include "engine/backends/cuda/kernels/projection/gguf/mmq/mmq.h"
#include "tests/packed_tq_fixture.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/tensor/encoding/ggml/tensor.h"

#include <cmath>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>

namespace model_optimization {
static int mmq_scope_calls = 0;
static bool decline_mmq_preparation(const float*, void*, int32_t*, int, int64_t, int64_t, cudaStream_t) {
    ++mmq_scope_calls;
    return false;
}

void test_gguf_mmq_preparation() {
    auto small = random_values({9, 256}, tyloi::tensor::kFloat32, 33);
    const auto fallback = [&] {
        return cuda::gguf::GgufPrefillInputScope::prepare_mmq(small.dense().clone(), GGML_TYPE_Q8_0);
    };
    mmq_scope_calls = 0;
    {
        cuda::gguf::GgufMmqPreparationScope outer(decline_mmq_preparation);
        fallback();
        require(mmq_scope_calls == 1, "MMQ scope was not installed");
        {
            cuda::gguf::GgufMmqPreparationScope inner(nullptr);
            fallback();
        }
        require(mmq_scope_calls == 1, "MMQ nested empty scope was not isolated");
        fallback();
        require(mmq_scope_calls == 2, "MMQ parent scope was not restored");
    }
    fallback();
    require(mmq_scope_calls == 2, "MMQ scope leaked into ordinary projection");
    if (!optimizations::qwen4::mmq_scaled_available()) {
        std::cout << "MMQ scoped override and absent optional tail fallback PASS\n";
        return;
    }
    const auto stream = mfq_current_cuda_stream();
    for (int rows : {9, 128, 512})
        for (int columns : {256, 2048, 4096, 8192})
            for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q2_K}) {
                auto input = random_values({rows, columns}, tyloi::tensor::kFloat32, 29);
                auto scaled = ops::empty({rows, columns}, input.options());
                const auto bytes = int64_t(cuda::gguf::mmq::activation_bytes(rows, columns));
                auto expected = ops::empty({bytes}, input.options().dtype(tyloi::tensor::kUInt8));
                auto actual = ops::empty({bytes}, input.options().dtype(tyloi::tensor::kUInt8));
                auto exponents = ops::empty({rows}, input.options().dtype(tyloi::tensor::kInt32));
                auto expected_exponents = ops::empty({rows}, input.options().dtype(tyloi::tensor::kInt32));
                TYLOINFER_CUDA_CHECK(cudaMemsetAsync(expected.dense().data_ptr(), 0xa5, bytes, stream));
                TYLOINFER_CUDA_CHECK(cudaMemsetAsync(actual.dense().data_ptr(), 0xa5, bytes, stream));
                const auto baseline = [&] {
                    cuda::gguf::pack_scaled_f32(input.dense().data_ptr<float>(), scaled.dense().data_ptr<float>(),
                                                expected_exponents.dense().data_ptr<int32_t>(), rows, columns, stream);
                    cuda::gguf::mmq::quantize(scaled.dense().data_ptr<float>(), nullptr, expected.dense().data_ptr(),
                                              type, columns, rows, stream);
                };
                const auto candidate = [&] {
                    require(optimizations::qwen4::mmq_scaled_cuda(
                                input.dense().data_ptr<float>(), actual.dense().data_ptr(),
                                exponents.dense().data_ptr<int32_t>(), cuda::gguf::mmq::activation_layout(type), rows,
                                columns, stream),
                            "MMQ preparation rejected supported geometry");
                };
                baseline();
                candidate();
                same(actual, expected);
                same(exponents, expected_exponents);
                cuda::DecodeWindow graph(stream);
                cuda::test::capture_test_window(graph, candidate, [] {}, [] {});
                require(graph.valid(), "scaled MMQ did not capture");
                for (int changed = 0; changed < 7; ++changed) {
                    auto next = random_values({rows, columns}, tyloi::tensor::kFloat32, 31 + changed);
                    input.dense().copy_(next.dense());
                    graph.run();
                    baseline();
                    same(actual, expected);
                    same(exponents, expected_exponents);
                }
                require(!optimizations::qwen4::mmq_scaled_cuda(
                            input.dense().data_ptr<float>(), actual.dense().data_ptr(),
                            exponents.dense().data_ptr<int32_t>(), 0, 1, columns, stream),
                        "MMQ preparation captured decode");
            }
    std::cout << "Scaled MMQ preparation: 36 geometries, three layouts, guard, seven changed graph replays and scope "
                 "restoration PASS\n";
}

static int residual_admission_calls = 0;
static tyloi::tensor::Tensor (*residual_reuse_function)(const tyloi::tensor::Tensor&,
                                                        const tyloi::tensor::Tensor&) = nullptr;
static int residual_reuse_calls = 0, residual_reuse_hits = 0;
static tyloi::tensor::Tensor residual_reuse_probe(const tyloi::tensor::Tensor& input,
                                                  const tyloi::tensor::Tensor& weight) {
    const auto rows = input.numel() / input.size(-1);
    if (input.size(-1) != 8192 || rows != 128)
        return residual_reuse_function(input, weight);
    require(cuda::ProjectionInputScope::accepts(input.dense()), "wide normalized residual input has no reuse scope");
    cuda::ProjectionInputScope inspect(input.dense());
    const auto before = inspect.packets();
    auto output = residual_reuse_function(input, weight);
    require(output && inspect.packets() == 1, "wide residual projection did not publish exactly one packet");
    ++residual_reuse_calls;
    if (before == 1)
        ++residual_reuse_hits;
    return output;
}
void test_gguf_dense_direct() {
    if (!optimizations::qwen4::mmq_scaled_available())
        return;
    int cases = 0;
    for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K})
        for (auto shape : {std::array{256, 8192}, std::array{8192, 256}, std::array{2048, 2048}, std::array{4, 8192},
                           std::array{132, 256}, std::array{128, 512}, std::array{256, 1024}}) {
            auto weight = quantized_residual_weight(shape[0], shape[1], type, 17);
            const auto& packed = *weight.representation<tyloi::encoding::GgmlQuantizedTensor>();
            for (int rows : {128, 512}) {
                auto input = random_values({rows, shape[1]}, tyloi::tensor::kFloat32, 37);
                const auto run = [&](bool direct) {
                    const cuda::gguf::GgufMmqPreparationScope scope(optimizations::qwen4::mmq_scaled_cuda, direct);
                    return tyloi::tensor::Tensor{cuda::gguf::project(packed, input.dense())};
                };
                same(run(true), run(false));
                auto changed = random_values({rows, shape[1]}, tyloi::tensor::kFloat32, 73);
                input.dense().copy_(changed.dense());
                same(run(true), run(false));
                {
                    const cuda::gguf::GgufMmqPreparationScope outer(optimizations::qwen4::mmq_scaled_cuda, true);
                    {
                        const cuda::gguf::GgufMmqPreparationScope inner(nullptr, false);
                        same(tyloi::tensor::Tensor{cuda::gguf::project(packed, input.dense())}, run(false));
                    }
                    same(tyloi::tensor::Tensor{cuda::gguf::project(packed, input.dense())}, run(true));
                }
                ++cases;
            }
        }
    require(cases == 56, "dense direct MMQ shape coverage incomplete");
    require(!cuda::gguf::mmq::direct_fits(GGML_TYPE_Q8_0, 4, 8192, 0), "partial row tile admitted direct weights");
    require(!cuda::gguf::mmq::direct_fits(GGML_TYPE_Q8_0, 128, 288, 0), "partial K tile admitted direct weights");
    std::cout << "GGUF dense direct: 56 geometries, four formats, changed inputs, partial-tile fallback and nested "
                 "scope restoration PASS\n";
}
static ops::ResidualResult residual_admission_probe(const ops::ResidualWeights&, std::int64_t, double,
                                                    const tyloi::tensor::Tensor&, const tyloi::tensor::Tensor&,
                                                    const tyloi::tensor::Tensor&) {
    ++residual_admission_calls;
    return {};
}
void test_residual_admission() {
    ops::ResidualWeights weights{random_values({32}, tyloi::tensor::kFloat32, 31), {}, {}, {}};
    ops::ResidualConfig config{32, 1, 1e-6, false, tyloi::tensor::Device(tyloi::tensor::kCUDA)};
    ops::Residual baseline(weights, config);
    for (int limit : {0, 1, 8}) {
        config.prepare = residual_admission_probe;
        config.prepare_max_tokens = limit;
        ops::Residual candidate(weights, config);
        for (int tokens : {1, 2, 8, 9, 128}) {
            auto input = random_values({1, tokens, 32}, tyloi::tensor::kFloat32, 23);
            auto branch = random_values({1, tokens, 32}, tyloi::tensor::kFloat32, 19);
            auto gate = random_values({1, tokens, 1}, tyloi::tensor::kFloat32, 7);
            residual_admission_calls = 0;
            same(candidate.pre(input).mixed, baseline.pre(input).mixed);
            same(candidate.pre_after(branch, input, gate).mixed, baseline.pre_after(branch, input, gate).mixed);
            const bool admitted = limit == 0 || tokens <= limit;
            require(admitted ? residual_admission_calls > 0 : residual_admission_calls == 0,
                    "residual callback token admission did not preserve configured scope");
        }
    }
    std::cout << "Residual callback admission: wide pre/pre_after skips and default unlimited behavior PASS\n";
}
void test_moe_hc_chain(const models::qwen4::Layer& layer) {
    gguf_routed_reduce_test::run_fused_expert_reduce();
    std::cout << "F32 shared reduce: original F16 rounding, mapped CPU masks and tails PASS\n";
    constexpr int hidden = 2048, streams = 4, width = 8192, rank = 256;
    ops::ResidualWeights weights{random_values({width}, tyloi::tensor::kFloat32, 6),
                                 quantized_residual_weight(rank, width, GGML_TYPE_Q8_0),
                                 quantized_residual_weight(width, rank, GGML_TYPE_Q8_0),
                                 quantized_residual_weight(streams, width, GGML_TYPE_Q8_0)};
    ops::ResidualConfig config{hidden, streams, 1e-6, false, tyloi::tensor::Device(tyloi::tensor::kCUDA)};
    ops::Residual generic(weights, config);
    layer.configure_residual(config);
    ops::Residual candidate(weights, config);
    for (int tokens : {1, 2, 3, 4, 8, 9, 16, 32, 33, 128}) {
        auto input = random_values({1, tokens, width}, tyloi::tensor::kFloat32, 93);
        require(!generic.can_chain(input), "generic HC changed chaining admission");
        require(candidate.can_chain(input) == (tokens <= config.prepare_max_tokens),
                "package HC window admission differs");
        require(!candidate.can_chain(input.dense().to(tyloi::tensor::kFloat16)),
                "Half residual changed chaining admission");
    }
    auto input = random_values({1, 1, width}, tyloi::tensor::kFloat32, 93);
    auto wrong = config;
    wrong.final = true; // Model config never installs final callbacks.
    wrong.prepare = nullptr;
    require(!ops::Residual(weights, wrong).can_chain(input), "missing prepare callback admitted chaining");
    auto mixed = weights;
    mixed.up = random_values({width, rank}, tyloi::tensor::kBFloat16, 18);
    require(!ops::Residual(mixed, config).can_chain(input), "mixed BF16 Up admitted chaining");
    auto partial = weights;
    partial.up = quantized_residual_weight(width, rank, GGML_TYPE_Q5_K);
    require(!ops::Residual(partial, config).can_chain(input), "unverified HC format admitted chaining");
    require(!candidate.can_chain(ops::reshape(input, {1, 8192, 1})), "wrong residual feature width admitted chaining");
    require(!candidate.can_chain(random_values({1, 8192, 2}, tyloi::tensor::kFloat32, 9).dense().select(2, 0)),
            "strided residual admitted chaining");
    for (bool projections : {false, true}) {
        auto policy = cuda::Executor::current().options();
        if (projections)
            policy.residual.fused_projections = false;
        else
            policy.residual.fused_post_norm = false;
        cuda::Executor disabled(policy, 0);
        auto scope = disabled.enter();
        require(!candidate.can_chain(input), "disabled residual fusion admitted chaining");
    }
    const auto compare = [](const auto& a, const auto& b) {
        same(a.mixed, b.mixed);
        same(a.residual, b.residual);
        same(a.gate, b.gate);
    };
    int replays = 0;
    for (int rows : {1, 2, 3, 4, 8, 12, 16, 32})
        for (auto branch_type : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32})
            for (auto gate_type : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32}) {
                input = random_values({1, rows, width}, tyloi::tensor::kFloat32, 93);
                auto branch = random_values({1, rows, hidden}, branch_type, 24),
                     gate = random_values({1, rows, streams}, gate_type, 71);
                ops::ResidualResult actual;
                cuda::DecodeWindow graph(mfq_current_cuda_stream());
                cuda::test::capture_test_window(
                    graph, [&] { actual = candidate.pre_after(branch, input, gate); }, [] {}, [&] { actual = {}; });
                require(graph.valid(), "chained HC did not capture");
                ops::ResidualResult original;
                cuda::DecodeWindow original_graph(mfq_current_cuda_stream());
                cuda::test::capture_test_window(
                    original_graph, [&] { original = candidate.pre(candidate.post(branch, input, gate)); }, [] {},
                    [&] { original = {}; });
                require(original_graph.valid() && original_graph.nodes() == graph.nodes() + 1,
                        "chained HC graph did not remove exactly the separate post node");
                for (int replay = 0; replay < 8; ++replay) {
                    input.dense().copy_(random_values({1, rows, width}, tyloi::tensor::kFloat32, 94 + replay).dense());
                    branch.dense().copy_(random_values({1, rows, hidden}, branch_type, 25 + replay).dense());
                    gate.dense().copy_(random_values({1, rows, streams}, gate_type, 72 + replay).dense());
                    if (replay == 4)
                        branch.dense().fill_(0);
                    if (replay == 5)
                        input.dense().fill_(1000);
                    // The oracle materializes the previous post before pre, exactly
                    // as the old non-chaining model path did, including mixed dtypes.
                    auto expected = candidate.pre(candidate.post(branch, input, gate));
                    original_graph.run();
                    graph.run();
                    compare(actual, expected);
                    compare(actual, original);
                    ++replays;
                }
            }
    std::cout << "HC chaining: " << replays
              << " changed-input graph replays, mixed branch/gate dtypes, exact residual/mixed/gate and guarded "
                 "fallback PASS\n";
}

void test_residual_operator(const models::qwen4::Layer& layer) {
    for (int streams : {1, 3, 4})
        for (int hidden : {256, 2048})
            for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q5_K})
                for (int rank : {256, 2048}) {
                    if (rank == 2048 && (streams != 4 || hidden != 256 || type != GGML_TYPE_Q8_0))
                        continue;
                    const int width = hidden * streams;
                    ops::ResidualWeights weights{random_values({width}, tyloi::tensor::kFloat32, 6),
                                                 quantized_residual_weight(rank, width, type),
                                                 quantized_residual_weight(width, rank, type),
                                                 quantized_residual_weight(streams, width, type)};
                    ops::ResidualConfig config{hidden, streams, 1e-6, false,
                                               tyloi::tensor::Device(tyloi::tensor::kCUDA)};
                    ops::Residual baseline(weights, config);
                    layer.configure_residual(config);
                    if (config.reuse_projection_input) {
                        residual_reuse_function = config.projection;
                        config.projection = residual_reuse_probe;
                    }
                    ops::Residual optimized(weights, config);
                    for (int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9, 128, 512}) {
                        if (tokens > 9 && !(streams == 4 && hidden == 2048 && rank == 256))
                            continue;
                        residual_reuse_calls = residual_reuse_hits = 0;
                        auto input = random_values({1, tokens, width}, tyloi::tensor::kFloat32, 93);
                        const auto compare = [&](const auto& a, const auto& b) {
                            try {
                                same(a.mixed, b.mixed);
                                same(a.residual, b.residual);
                                same(a.gate, b.gate);
                            } catch (...) {
                                std::cerr << "GR mismatch streams=" << streams << " hidden=" << hidden
                                          << " rank=" << rank << " format=" << type << " M=" << tokens << '\n';
                                for (const auto& pair : {std::pair{a.mixed, b.mixed}, std::pair{a.residual, b.residual},
                                                         std::pair{a.gate, b.gate}}) {
                                    tyloi::tensor::DenseTensor
                                        x = pair.first.dense().to(tyloi::tensor::kFloat32).cpu(),
                                        y = pair.second.dense().to(tyloi::tensor::kFloat32).cpu();
                                    float error = 0;
                                    for (std::int64_t i = 0; i < x.numel(); ++i)
                                        error =
                                            std::max(error, std::abs(x.data_ptr<float>()[i] - y.data_ptr<float>()[i]));
                                    std::cerr << "max_abs_error=" << error << '\n';
                                }
                                throw;
                            }
                        };
                        compare(optimized.pre(input), baseline.pre(input));
                        for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32}) {
                            auto branch = random_values({1, tokens, hidden}, dtype, 24);
                            auto gate = random_values({1, tokens, streams}, dtype, 71);
                            compare(optimized.pre_after(branch, input, gate), baseline.pre_after(branch, input, gate));
                        }
                        if (tokens == 128 && config.reuse_projection_input)
                            require(residual_reuse_calls == 6 && residual_reuse_hits == 3,
                                    "wide residual did not reuse the down packet for injection");
                        // Ordinary wide prefill retains Core's uncaptured weight-ready
                        // events. Keep the original whole-operator graph range; the new
                        // packet kernel has independent changed-input graph tests above.
                        if (tokens > 9)
                            continue;
                        cuda::DecodeWindow graph(mfq_current_cuda_stream());
                        ops::ResidualResult actual;
                        cuda::test::capture_test_window(
                            graph, [&] { actual = optimized.pre(input); }, [] {}, [&] { actual = {}; });
                        require(graph.valid(), "optimized residual operator did not capture");
                        graph.run();
                        compare(actual, baseline.pre(input));
                    }
                }
}

void test_verification_residual(const models::qwen4::Layer& layer) {
    for (int streams : {1, 2, 4})
        for (int hidden : {256, 2048})
            for (int rank : {64, 256, 512, 2048}) {
                if (hidden == 2048 && (streams != 4 || rank != 256))
                    continue;
                const int width = hidden * streams;
                ops::ResidualWeights weights{random_values({width}, tyloi::tensor::kFloat32, 6),
                                             quantized_residual_weight(rank, width, GGML_TYPE_Q8_0),
                                             quantized_residual_weight(width, rank, GGML_TYPE_Q8_0),
                                             quantized_residual_weight(streams, width, GGML_TYPE_Q8_0)};
                ops::ResidualConfig config{hidden, streams, 1e-6, false, tyloi::tensor::Device(tyloi::tensor::kCUDA)};
                ops::Residual baseline(weights, config);
                layer.configure_residual(config);
                ops::Residual optimized(weights, config);
                for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32})
                    for (int tokens : {2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 20, 24, 28, 31, 32, 33}) {
                        auto input = random_values({1, tokens, width}, dtype, 93);
                        auto branch = random_values({1, tokens, hidden}, dtype, 24);
                        auto prior = random_values({1, tokens, streams}, dtype, 71);
                        const auto compare = [&](const ops::ResidualResult& actual,
                                                 const ops::ResidualResult& expected) {
                            try {
                                same(actual.mixed, expected.mixed);
                                same(actual.residual, expected.residual);
                                same(actual.gate, expected.gate);
                            } catch (...) {
                                std::cerr << "verification GR mismatch dtype=" << int(dtype) << " M=" << tokens
                                          << " streams=" << streams << " hidden=" << hidden << " rank=" << rank << '\n';
                                for (const auto& p : {std::pair{actual.mixed, expected.mixed},
                                                      std::pair{actual.residual, expected.residual},
                                                      std::pair{actual.gate, expected.gate}}) {
                                    auto a = p.first.dense().to(tyloi::tensor::kFloat32).cpu(),
                                         b = p.second.dense().to(tyloi::tensor::kFloat32).cpu();
                                    float max_error = 0;
                                    int differences = 0;
                                    std::int64_t first = -1;
                                    for (std::int64_t i = 0; i < a.numel(); ++i)
                                        if (a.data_ptr<float>()[i] != b.data_ptr<float>()[i]) {
                                            if (first < 0)
                                                first = i;
                                            ++differences;
                                            max_error = std::max(
                                                max_error, std::abs(a.data_ptr<float>()[i] - b.data_ptr<float>()[i]));
                                        }
                                    std::cerr << "differences=" << differences << " first=" << first
                                              << " max_error=" << max_error << '\n';
                                }
                                throw;
                            }
                        };
                        compare(optimized.pre(input), baseline.pre(input));
                        compare(optimized.pre_after(branch, input, prior), baseline.pre_after(branch, input, prior));
                        if (tokens == 33)
                            continue;
                        cuda::DecodeWindow graph(mfq_current_cuda_stream());
                        ops::ResidualResult actual;
                        cuda::test::capture_test_window(
                            graph, [&] { actual = optimized.pre_after(branch, input, prior); }, [] {},
                            [&] { actual = {}; });
                        require(graph.valid(), "verification GR did not capture");
                        for (int replay = 0; replay < 3; ++replay) {
                            input.dense().copy_(random_values({1, tokens, width}, dtype, 101 + replay).dense());
                            branch.dense().copy_(random_values({1, tokens, hidden}, dtype, 41 + replay).dense());
                            prior.dense().copy_(random_values({1, tokens, streams}, dtype, 81 + replay).dense());
                            graph.run();
                            compare(actual, baseline.pre_after(branch, input, prior));
                        }
                    }
            }
    std::cout << "Verification GR: half/float, mixed/gate/residual equality, changing-input graph replays and wide "
                 "fallback PASS\n";
}

static tyloi::tensor::Tensor residual_no_reuse_probe(const tyloi::tensor::Tensor& input,
                                                     const tyloi::tensor::Tensor& weight) {
    if (input.size(-1) == 8192 && input.numel() / input.size(-1) == 128) {
        require(!cuda::ProjectionInputScope::accepts(input.dense()),
                "mixed-format residual unexpectedly enabled packet reuse");
        ++residual_reuse_calls;
    }
    return residual_reuse_function(input, weight);
}

void test_residual_dense_up(const models::qwen4::Layer& layer) {
    // Qwen4 may mix Q8 Down/injection with a BF16 Up. Exercise the packet
    // admission boundary independently from the all-GGUF residual fixture.
    const int hidden = 2048, streams = 4, width = hidden * streams, rank = 256;
    ops::ResidualWeights weights{random_values({width}, tyloi::tensor::kFloat32, 6),
                                 quantized_residual_weight(rank, width, GGML_TYPE_Q8_0),
                                 random_values({width, rank}, tyloi::tensor::kBFloat16, 31),
                                 quantized_residual_weight(streams, width, GGML_TYPE_Q8_0)};
    ops::ResidualConfig config{hidden, streams, 1e-6, false, tyloi::tensor::Device(tyloi::tensor::kCUDA)};
    ops::Residual baseline(weights, config);
    layer.configure_residual(config);
    if (config.reuse_projection_input) {
        residual_reuse_function = config.projection;
        config.projection = residual_no_reuse_probe;
    }
    ops::Residual optimized(weights, config);
    for (int tokens : {9, 33, 128, 512})
        for (int seed : {93, 19, 412}) {
            auto input = random_values({1, tokens, width}, tyloi::tensor::kFloat32, seed);
            auto branch = random_values({1, tokens, hidden}, tyloi::tensor::kFloat16, seed + 1);
            auto gate = random_values({1, tokens, streams}, tyloi::tensor::kFloat32, seed + 2);
            const auto compare = [&](const auto& a, const auto& b) {
                same(a.mixed, b.mixed);
                same(a.residual, b.residual);
                same(a.gate, b.gate);
            };
            residual_reuse_calls = residual_reuse_hits = 0;
            compare(optimized.pre(input), baseline.pre(input));
            compare(optimized.pre_after(branch, input, gate), baseline.pre_after(branch, input, gate));
            if (tokens == 128 && config.reuse_projection_input)
                require(residual_reuse_calls == 4 && residual_reuse_hits == 0,
                        "mixed BF16 Up residual unexpectedly retained an input packet");
        }
    std::cout
        << "GGUF mixed BF16 Up: 12 changing inputs, pre/pre_after, exact outputs and mixed-format fallback PASS\n";
}
} // namespace model_optimization
