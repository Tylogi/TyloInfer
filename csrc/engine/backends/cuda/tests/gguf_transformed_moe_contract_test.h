#pragma once

#include "gguf_runtime_contract_fixture.h"
#include "engine/backends/cuda/kernels/projection/gguf/mmq/mmq.h"
#include "engine/models/source/gguf_source.h"

namespace tyloi::cuda::test::gguf_runtime_contract {
inline void verify_compact_moe() {
    // This oracle compares the historical GPU reduction. Host experts use a
    // separate FP32 oracle in gguf_cpu_expert_contract_test.h.
    Settings settings;
    settings.set("TYLOINFER_MOE_RAM_PCIE_FRACTION", "1");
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
            for (auto dtype : {::tyloi::kFloat16, ::tyloi::kFloat32}) {
                auto x = input(rows, 3, false).to(dtype), ids = routes(rows, 0);
                auto weights = ::tyloi::cuda::full({rows, 3}, .13, x.options().dtype(::tyloi::kFloat32));
                check_moe(banks.forward(x, ids, weights, .2f), banks, x, ids, weights, .2f);
                ++cases;
            }
        for (auto dtype : {::tyloi::kFloat16, ::tyloi::kFloat32}) {
            auto x = input(4, 3, false).to(dtype), ids = routes(4, 0);
            auto weights = ::tyloi::cuda::full({4, 3}, .13, x.options().dtype(::tyloi::kFloat32));
            ::tyloi::DenseTensor actual;
            tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
            gguf_storage_test::capture_window(
                graph, [&] { actual = banks.forward(x, ids, weights, .2f); }, [&] { actual = {}; });
            for (int rotation : {1, 2}) {
                ids.copy_(routes(4, rotation));
                weights.fill_(.1 * rotation);
                graph.run();
                check_moe(actual, banks, x, ids, weights, .2f);
                ++cases;
            }
        }
        {
            auto x = input(4, 3, false).to(::tyloi::kFloat16), ids = routes(4, 0);
            auto scores = ::tyloi::cuda::full({4, 3}, .13, x.options().dtype(::tyloi::kFloat32));
            const Tensor zero(::tyloi::cuda::zeros({256, 256}, x.options()));
            const std::array<Tensor, 2> shared{zero, zero};
            const Tensor scalar(::tyloi::cuda::zeros({1, 256}, x.options()));
            ::tyloi::DenseTensor actual;
            tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
            const auto forward = [&] {
                weights::ExpertBatch batch(banks.gate_up, banks.down, Tensor(ids.to(kInt32)), 0, 4,
                                           ::tyloi::ops::MlpActivation::silu_gated, false);
                actual = ::tyloi::ops::Ffn::routed_shared(Tensor(x), Tensor(scores), batch, shared, zero, Tensor(x),
                                                          scalar, {})
                             .dense();
            };
            gguf_storage_test::capture_window(graph, forward, [&] { actual = {}; });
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

inline void verify_file_moe(const std::filesystem::path& path) {
    Settings settings;
    settings.set("TYLOINFER_MOE_RAM_PCIE_FRACTION", "1");
    models::GgufSource source(path);
    std::string prefix;
    bool found = false;
    constexpr std::string_view suffix = "mlp.experts.gate.weight";
    for (const auto& tensor : source.tensors())
        if (tensor.name.ends_with(suffix)) {
            prefix = tensor.name.substr(0, tensor.name.size() - suffix.size());
            found = true;
            break;
        }
    require(found, "GGUF file has no canonical expert bank");
    Layer banks(source, prefix, false, {"mlp.experts.gate.weight", "mlp.experts.up.weight", "mlp.experts.down.weight"});
    const auto routes = std::min(std::int64_t(3), banks.experts);
    for (int rows : {1, 2, 4, 64})
        for (const auto dtype : {kFloat16, kFloat32}) {
            auto host = cuda::empty({rows, banks.width}, TensorOptions{}.device(kCPU).dtype(kFloat32));
            for (std::int64_t i = 0; i < host.numel(); ++i)
                host.data_ptr<float>()[i] = std::sin(float(i) * .173f + .41f) * .1f;
            auto x = host.to(kCUDA, dtype);
            auto ids =
                cuda::arange(rows * routes, x.options().dtype(kInt64)).remainder(banks.experts).reshape({rows, routes});
            const auto scores = cuda::full({rows, routes}, 1. / routes, x.options().dtype(kFloat32));
            check_moe(banks.forward(x, ids, scores, .2f), banks, x, ids, scores, .2f);
            if (rows != 4)
                continue;
            DenseTensor actual;
            DecodeWindow window(mfq_current_cuda_stream());
            gguf_storage_test::capture_window(
                window, [&] { actual = banks.forward(x, ids, scores, .2f); }, [&] { actual = {}; });
            for (int replay = 0; replay < 3; ++replay) {
                x.copy_(x * -.7f);
                ids.copy_((ids + 1).remainder(banks.experts));
                window.run();
                check_moe(actual, banks, x, ids, scores, .2f);
            }
        }
    std::cout << "Public file-backed GGUF metadata/rotation/streaming/decode/PP/changing Graph PASS\n";
}

inline void verify_hadamard_moe() {
    Settings settings;
    settings.set("TYLOINFER_MOE_RAM_PCIE_FRACTION", "1");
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
                    for (auto dtype : {::tyloi::kFloat16, ::tyloi::kFloat32, ::tyloi::kBFloat16}) {
                        auto x = input(rows, 3, false).to(dtype), ids = routes(rows, 0);
                        auto weights = ::tyloi::cuda::full({rows, 3}, .13, x.options().dtype(::tyloi::kFloat32));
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
                auto x = input(4, 3, false).to(::tyloi::kFloat16), ids = routes(4, 0);
                auto weights = ::tyloi::cuda::full({4, 3}, .13, x.options().dtype(::tyloi::kFloat32));
                ::tyloi::DenseTensor actual;
                tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
                gguf_storage_test::capture_window(
                    graph, [&] { actual = banks.forward(x, ids, weights, .2f); }, [&] { actual = {}; });
                for (int next : {1, 2}) {
                    x.copy_(x * -.5f);
                    ids.copy_(routes(4, next));
                    graph.run();
                    check_moe(actual, banks, x, ids, weights, .2f);
                    ++cases;
                }
                auto px = input(64, 3, false).to(::tyloi::kFloat16), pi = routes(64, 0);
                auto pw = ::tyloi::cuda::full({64, 3}, .13, px.options().dtype(::tyloi::kFloat32));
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
                                             ::tyloi::DenseTensor x) {
                        const auto raw = source.read(prefix + name);
                        const auto bytes = 256 * tyloi::gguf::row_bytes(type, 256), guard = 128 * ggml_type_size(type);
                        auto host =
                            ::tyloi::cuda::zeros({int64_t(bytes + guard)},
                                                 ::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kUInt8));
                        std::memcpy(host.data_ptr(), raw.data() + expert * bytes, bytes);
                        auto packed = host.to(::tyloi::kCUDA);
                        auto activation =
                            ::tyloi::cuda::empty({int64_t(mmq::activation_bytes(64, 256))}, packed.options());
                        auto result = ::tyloi::cuda::empty({64, 256}, x.options().dtype(::tyloi::kFloat32));
                        mmq::quantize(x.to(::tyloi::kFloat32).data_ptr<float>(), nullptr, activation.data_ptr(),
                                      int(type), 256, 64, stream);
                        mmq::Context context;
                        context.run({packed.data_ptr(), int(type), 256, 256, bytes, 1, activation.data_ptr(), nullptr,
                                     nullptr, 64, 64, result.data_ptr<float>(), 256},
                                    stream);
                        return result;
                    };
                    auto gx = banks.image(0).rotation ? gg::apply_rotation(*banks.image(0).rotation, px) : px;
                    const auto ux = gg::apply_rotation(*banks.image(1).rotation, px);
                    auto expected = ::tyloi::cuda::zeros({64, 256}, px.options().dtype(::tyloi::kFloat32));
                    for (int e = 0; e < 3; ++e) {
                        auto g = project("gate", gate_type, e, gx), u = project("up", up_type, e, ux);
                        auto gu = ::tyloi::cuda::cat({g, u}, -1), hidden = ::tyloi::cuda::empty_like(g);
                        mmq::swiglu(gu.data_ptr<float>(), hidden.data_ptr<float>(), 64, 256, .2f, stream);
                        gg::apply_rotation_inplace(*banks.image(2).rotation, hidden);
                        auto y = project("down", down_type, e, hidden).to(::tyloi::kFloat16).to(::tyloi::kFloat32);
                        expected = expected + y * ((pi == e).to(::tyloi::kFloat32) * pw).sum(1, true);
                    }
                    const auto error =
                        (result.to(::tyloi::kFloat32) - expected.to(::tyloi::kFloat16).to(::tyloi::kFloat32)).abs();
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
