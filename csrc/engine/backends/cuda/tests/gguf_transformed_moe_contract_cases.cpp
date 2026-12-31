#include "gguf_runtime_cases.h"
#include "gguf_runtime_contract_fixture.h"
#include "gguf_storage_fixture.h"
#include "engine/backends/cuda/kernels/projection/gguf/mmq/mmq.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/weights/moe/spec.h"
#include "engine/ops/ffn.h"
#include "engine/weights/tables/rows.h"
#include <iostream>

namespace tyloi::cuda::test::gguf_runtime_contract {
using gguf_storage_test::require;
namespace gg = tyloi::cuda::gguf;
void verify_compact_moe() {
    // This oracle compares the historical GPU reduction. Host experts use a
    // separate FP32 oracle in gguf_cpu_expert_contract_cases.cpp.
    int cases = 0;
    for (int format = GGML_TYPE_PTQ1_0; format <= GGML_TYPE_TQK4 + 1; ++format) {
        Source source;
        source.enable_batches();
        const auto gate_type = ggml_type(format <= GGML_TYPE_TQK4 ? format : GGML_TYPE_PTQ1_0);
        const auto up_type = ggml_type(format <= GGML_TYPE_TQK4 ? format : GGML_TYPE_TQK6);
        const auto down_type = ggml_type(format <= GGML_TYPE_TQK4 ? format : GGML_TYPE_TQP6);
        source.add("gate", {3, 256, 256}, gate_type);
        source.full_compact_codes("gate", gate_type);
        source.add("up", {3, 256, 256}, up_type);
        source.full_compact_codes("up", up_type);
        source.add("down", {3, 256, 256}, down_type);
        source.full_compact_codes("down", down_type);
        Layer banks(source);
        for (int rows : {1, 2, 4})
            for (auto dtype : {tensor::kFloat16, tensor::kFloat32}) {
                auto x = input(rows, 3, false).to(dtype), ids = routes(rows, 0);
                auto weights = ::tyloi::cuda::full({rows, 3}, .13, x.options().dtype(tensor::kFloat32));
                check_moe(banks.forward(x, ids, weights, .2f), banks, x, ids, weights, .2f);
                ++cases;
            }
        for (auto dtype : {tensor::kFloat16, tensor::kFloat32}) {
            auto x = input(4, 3, false).to(dtype), ids = routes(4, 0);
            auto weights = ::tyloi::cuda::full({4, 3}, .13, x.options().dtype(tensor::kFloat32));
            tensor::DenseTensor actual;
            tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
            gguf_storage_test::capture_window(
                graph, [&] { actual = banks.forward(x, ids, weights, .2f); }, [&] { actual = {}; });
            for (auto& [_, stage] : RoutedGraphRegistry::of(graph).layers)
                stage->pcie_fraction = 1.0;
            for (int rotation : {1, 2}) {
                ids.copy_(routes(4, rotation));
                weights.fill_(.1 * rotation);
                graph.run();
                check_moe(actual, banks, x, ids, weights, .2f);
                ++cases;
            }
        }
        {
            auto x = input(4, 3, false).to(tensor::kFloat16), ids = routes(4, 0);
            auto scores = ::tyloi::cuda::full({4, 3}, .13, x.options().dtype(tensor::kFloat32));
            const tensor::Tensor zero(::tyloi::cuda::zeros({256, 256}, x.options()));
            const std::array<tensor::Tensor, 2> shared{zero, zero};
            const tensor::Tensor scalar(::tyloi::cuda::zeros({1, 256}, x.options()));
            tensor::DenseTensor actual;
            tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
            const auto forward = [&] {
                weights::ExpertBatch batch(banks.gate_up, banks.down, tensor::Tensor(ids.to(tensor::kInt32)), 0, 4,
                                           ::tyloi::ops::MlpActivation::silu_gated, false);
                actual = ::tyloi::ops::Ffn::routed_shared(tensor::Tensor(x), tensor::Tensor(scores), batch, shared,
                                                          zero, tensor::Tensor(x), scalar, {})
                             .dense();
            };
            gguf_storage_test::capture_window(graph, forward, [&] { actual = {}; });
            for (auto& [_, stage] : RoutedGraphRegistry::of(graph).layers)
                stage->pcie_fraction = 1.0;
            for (int rotation : {1, 2}) {
                ids.copy_(routes(4, rotation));
                scores.fill_(.1 * rotation);
                graph.run();
                check_moe(actual, banks, x, ids, scores);
                ++cases;
            }
        }
    }
    std::cout << "Compact9 MoE streaming/mixed-format/GateUpDown/M1-2-4/FP16-FP32/changing-graph cases=" << cases
              << " PASS\n";
}

void verify_hadamard_moe() {
    int cases = 0;
    for (int kind = 0; kind < 3; ++kind)
        for (int basis = 0; basis < 4; ++basis)
            for (bool resident : {false, true}) {
                Source source;
                source.enable_batches();
                const std::string prefix = resident ? "predictor.test." : "";
                const auto gate_type = kind == 0 ? GGML_TYPE_Q4_0 : kind == 1 ? GGML_TYPE_PTQ1_0 : GGML_TYPE_IQ3_S;
                const auto up_type = kind == 1 ? GGML_TYPE_TQK6 : gate_type;
                const auto down_type = kind == 1 ? GGML_TYPE_TQP6 : kind == 2 ? GGML_TYPE_IQ4_NL : GGML_TYPE_Q4_0;
                for (const auto& [name, type] :
                     {std::pair{"gate", gate_type}, std::pair{"up", up_type}, std::pair{"down", down_type}}) {
                    source.add(prefix + name, {3, 256, 256}, type);
                    if (type >= GGML_TYPE_PTQ1_0)
                        source.full_compact_codes(prefix + name, type);
                    else if (type == GGML_TYPE_IQ3_S)
                        source.full_iq3_codes(prefix + name);
                }
                const int block = basis == 3 ? 256 : 128;
                if (basis != 2)
                    source.add_hadamard(prefix + "gate", block);
                source.add_hadamard(prefix + "up", block, false, basis == 1 ? 2 : 0);
                source.add_hadamard(prefix + "down", block, false, 1);
                Layer banks(source, prefix, resident);
                require(gg::same_input_basis(banks.image(0), banks.image(1)) == (basis == 0 || basis == 3),
                        "Rotation fixture did not exercise the requested input bases");
                for (int rows : {1, 2, 4})
                    for (auto dtype : {tensor::kFloat16, tensor::kFloat32, tensor::kBFloat16}) {
                        auto x = input(rows, 3, false).to(dtype), ids = routes(rows, 0);
                        auto weights = ::tyloi::cuda::full({rows, 3}, .13, x.options().dtype(tensor::kFloat32));
                        try {
                            check_moe(banks.forward(x, ids, weights, .2f), banks, x, ids, weights, .2f);
                            ++cases;
                        } catch (const std::exception&) {
                            std::cerr << "Hadamard routed kind=" << kind << " basis=" << basis
                                      << " resident=" << resident << " rows=" << rows << " dtype=" << int(dtype)
                                      << '\n';
                            throw;
                        }
                    }
                auto x = input(4, 3, false).to(tensor::kFloat16), ids = routes(4, 0);
                auto weights = ::tyloi::cuda::full({4, 3}, .13, x.options().dtype(tensor::kFloat32));
                tensor::DenseTensor actual;
                tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
                gguf_storage_test::capture_window(
                    graph, [&] { actual = banks.forward(x, ids, weights, .2f); }, [&] { actual = {}; });
                for (auto& [_, stage] : RoutedGraphRegistry::of(graph).layers)
                    stage->pcie_fraction = 1.0;
                for (int next : {1, 2}) {
                    x.copy_(x * -.5f);
                    ids.copy_(routes(4, next));
                    graph.run();
                    check_moe(actual, banks, x, ids, weights, .2f);
                    ++cases;
                }
                auto px = input(64, 3, false).to(tensor::kFloat16), pi = routes(64, 0);
                auto pw = ::tyloi::cuda::full({64, 3}, .13, px.options().dtype(tensor::kFloat32));
                const auto result = banks.forward(px, pi, pw, .2f);
                if (kind < 2)
                    check_moe(result, banks, px, pi, pw, .2f);
                else {
                    // A separate expert-by-expert MMQ pipeline verifies the cache,
                    // grouped activation permutation and each rotation boundary.
                    // Avoid a floating GEMM surrogate: tiny projection roundoff can
                    // cross the next Q8 threshold, especially after a wide transform.
                    namespace mmq = tyloi::cuda::gguf::mmq;
                    const auto stream = mfq_current_cuda_stream();
                    const auto project = [&](const std::string& name, ggml_type type, int expert,
                                             tensor::DenseTensor x) {
                        const auto raw = source.read(prefix + name);
                        const auto bytes = 256 * encoding::ggml::row_bytes(type, 256),
                                   guard = 128 * ggml_type_size(type);
                        auto host =
                            ::tyloi::cuda::zeros({int64_t(bytes + guard)},
                                                 tensor::TensorOptions().device(tensor::kCPU).dtype(tensor::kUInt8));
                        std::memcpy(host.data_ptr(), raw.data() + expert * bytes, bytes);
                        auto packed = host.to(tensor::kCUDA);
                        auto activation =
                            ::tyloi::cuda::empty({int64_t(mmq::activation_bytes(64, 256))}, packed.options());
                        auto result = ::tyloi::cuda::empty({64, 256}, x.options().dtype(tensor::kFloat32));
                        mmq::quantize(x.to(tensor::kFloat32).data_ptr<float>(), nullptr, activation.data_ptr(),
                                      int(type), 256, 64, stream);
                        mmq::Context context;
                        context.run({packed.data_ptr(), int(type), 256, 256, bytes, 1, activation.data_ptr(), nullptr,
                                     nullptr, 64, 64, result.data_ptr<float>(), 256},
                                    stream);
                        return result;
                    };
                    auto gx = banks.image(0).rotation ? gg::apply_rotation(*banks.image(0).rotation, px) : px;
                    const auto ux = gg::apply_rotation(*banks.image(1).rotation, px);
                    auto expected = ::tyloi::cuda::zeros({64, 256}, px.options().dtype(tensor::kFloat32));
                    for (int e = 0; e < 3; ++e) {
                        auto g = project("gate", gate_type, e, gx), u = project("up", up_type, e, ux);
                        auto gu = ::tyloi::cuda::cat({g, u}, -1), hidden = ::tyloi::cuda::empty_like(g);
                        mmq::swiglu(gu.data_ptr<float>(), hidden.data_ptr<float>(), 64, 256, .2f, stream);
                        gg::apply_rotation_inplace(*banks.image(2).rotation, hidden);
                        auto y = project("down", down_type, e, hidden).to(tensor::kFloat16).to(tensor::kFloat32);
                        expected = expected + y * ((pi == e).to(tensor::kFloat32) * pw).sum(1, true);
                    }
                    const auto error =
                        (result.to(tensor::kFloat32) - expected.to(tensor::kFloat16).to(tensor::kFloat32)).abs();
                    const auto normalized = (error / (expected.abs() * .001f + 1e-6f)).max().item<float>();
                    if (!(std::isfinite(normalized) && normalized <= 1.f))
                        std::cerr << "Rotated PP kind=" << kind << " basis=" << basis << " resident=" << resident
                                  << " normalized_error=" << normalized << " max=" << expected.abs().max().item<float>()
                                  << '\n';
                    require(std::isfinite(normalized) && normalized <= 1.f,
                            "Rotated MMQ prefill changed the input/hidden basis or expert grouping");
                }
                ++cases;
            }
    std::printf("Hadamard MoE shared/different/absent bases, register/shared fallback, streaming/resident, MMQ/GEMM PP "
                "and changing graphs cases=%d PASS\n",
                cases);
    std::fflush(stdout);
}
} // namespace tyloi::cuda::test::gguf_runtime_contract
