#pragma once

#include "components/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/kernels/projection/gguf/residual/residual.h"
#include "engine/backends/cuda/native/graph.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/ops/gguf/residual.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/ops/residual.h"
#include "engine/weights/encoding/gguf/decode.h"
#include "engine/weights/encoding/gguf_quant.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gguf_residual_prepare_test {
inline void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <class Forward, class Release = void (*)()>
inline void capture_window(tyloi::cuda::DecodeWindow& window, Forward&& forward, Release release = +[] {}) {
    auto recording = window.begin_capture();
    while (recording->next()) {
        bool warm;
        try {
            forward();
            warm = recording->finish();
        } catch (...) {
            if (!recording->retry(std::current_exception()))
                throw;
            warm = true;
        }
        if (!warm)
            break;
        release();
        recording->release_warm_outputs();
        recording->pause();
        recording->resume();
    }
    recording->complete();
}

struct Weight {
    tyloi::DenseTensor canonical;
    std::shared_ptr<tyloi::GgmlQuantizedTensor> encoded;
};

// Preserve the byte patterns of the original Source fixture, including all
// compact code values and signed/zero Q6 block scales.
inline Weight weight(ggml_type type, int rows, int columns, bool full_q6 = false) {
    const auto stride = tyloi::gguf::row_bytes(type, columns);
    auto bytes = tyloi::cuda::empty({std::int64_t(rows * stride)},
                                    tyloi::TensorOptions().device(tyloi::kCPU).dtype(tyloi::kUInt8));
    auto* data = bytes.data_ptr<std::uint8_t>();
    const bool compact = type >= GGML_TYPE_PTQ1_0 && type <= GGML_TYPE_TQK4;
    for (std::size_t i = 0; i < bytes.nbytes(); ++i)
        data[i] = full_q6 || compact ? std::uint8_t(i * 29 + i / 7 + 17) : std::uint8_t((i * 29 + i / 11 + 7) & 63);
    if (full_q6) {
        require(type == GGML_TYPE_Q6_K, "signed Q6 fixture used a different weight type");
        const float scales[] = {0.f, 1.f / 1024, -1.f / 512, 1.f / 2048};
        for (std::size_t i = 0; i < bytes.nbytes(); i += sizeof(block_q6_K)) {
            const auto scale = ggml_fp32_to_fp16(scales[(i / sizeof(block_q6_K)) % 4]);
            std::memcpy(data + i + offsetof(block_q6_K, d), &scale, sizeof(scale));
        }
    } else if (compact) {
        const std::uint16_t scale = 0x3000;
        for (std::size_t i = 0; i < bytes.nbytes(); i += ggml_type_size(type))
            std::memcpy(data + i + (type == GGML_TYPE_PTQ1_0 ? 26 : 0), &scale, sizeof(scale));
    }
    auto encoded = std::make_shared<tyloi::GgmlQuantizedTensor>();
    encoded->packed = bytes.to(tyloi::Device(tyloi::kCUDA, mfq_current_cuda_device()));
    encoded->type = type;
    encoded->out = rows;
    encoded->neuron_len = columns;
    encoded->row_bytes = stride;
    return {std::move(bytes), std::move(encoded)};
}

inline tyloi::DenseTensor decode(const Weight& image) {
    const auto& weight = *image.encoded;
    auto result = tyloi::cuda::empty({weight.out, weight.neuron_len}, image.canonical.options().dtype(tyloi::kFloat32));
    for (std::int64_t row = 0; row < weight.out; ++row)
        tyloi::gguf::decode_row(weight.type, image.canonical.data_ptr<std::uint8_t>() + row * weight.row_bytes,
                                result.data_ptr<float>() + row * weight.neuron_len, weight.neuron_len);
    return result;
}

inline void run_gguf_residual_activation(int bench_tokens = 0, int bench_columns = 0, int bench_streams = 0) {
    namespace gg = tyloi::cuda::gguf;
    const bool benchmark = bench_tokens > 0;
    if (benchmark && (bench_columns <= 0 || bench_columns % 32 || bench_streams <= 0))
        throw std::invalid_argument("Residual activation benchmark needs positive Q8 dimensions");
    const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
    const auto stream = mfq_current_cuda_stream();
    int cases = 0, changed = 0;
    const auto pool = tyloi::cuda::GraphPoolLease::acquire(context, stream);
    for (int tokens : benchmark ? std::vector<int>{bench_tokens} : std::vector<int>{1, 2, 3, 4})
        for (int columns : benchmark ? std::vector<int>{bench_columns} : std::vector<int>{32, 96, 320, 544})
            for (int streams : benchmark ? std::vector<int>{bench_streams} : std::vector<int>{1, 2, 3, 5}) {
                auto host = ::tyloi::cuda::empty(
                    {tokens, columns}, ::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kFloat32));
                auto ihost = ::tyloi::cuda::empty({tokens, streams}, host.options());
                for (int64_t i = 0; i < host.numel(); ++i)
                    host.data_ptr<float>()[i] = i % 7 == 0 ? 0.f : float(streams) * 20.f * std::sin(float(i) * .173f);
                for (int64_t i = 0; i < ihost.numel(); ++i)
                    ihost.data_ptr<float>()[i] = float(streams) * 12.f * std::cos(float(i) * .371f);
                auto down = host.to(::tyloi::kCUDA), injection = ihost.to(::tyloi::kCUDA);
                const auto bytes = tokens * gg::q8_row_bytes(columns);
                auto actual = ::tyloi::cuda::full({int64_t(bytes + 16)}, 165, down.options().dtype(::tyloi::kUInt8));
                auto gates = ::tyloi::cuda::full({int64_t(tokens * streams + 2)}, 42.5, down.options());
                auto expected = ::tyloi::cuda::empty({int64_t(bytes)}, actual.options());
                ::tyloi::DenseTensor low, wanted_gates;
                const auto reference = [&] {
                    low = mfq_qwen4_exp::gated_residual_bottleneck(down, streams);
                    wanted_gates = mfq_qwen4_exp::gated_residual_injection(injection, streams);
                    gg::quantize_input(low.data_ptr<float>(), tokens, columns, expected.data_ptr(), stream);
                };
                const auto fused = [&] {
                    gg::prepare_residual_activation(down.data_ptr<float>(), injection.data_ptr<float>(), tokens,
                                                    columns, streams, actual.data_ptr<uint8_t>() + 8,
                                                    gates.data_ptr<float>() + 1, stream);
                };
                const auto verify = [&] {
                    reference();
                    const auto a = actual.cpu(), e = expected.cpu(), g = gates.cpu(), w = wanted_gates.cpu();
                    require(std::memcmp(a.data_ptr<uint8_t>() + 8, e.data_ptr(), bytes) == 0,
                            "Fused GR bottleneck changed Q8 packet bytes");
                    require(std::memcmp(g.data_ptr<float>() + 1, w.data_ptr(), w.nbytes()) == 0,
                            "Fused GR injection changed float rounding");
                    for (int i = 0; i < 8; ++i)
                        require(a.data_ptr<uint8_t>()[i] == 165 && a.data_ptr<uint8_t>()[bytes + 8 + i] == 165,
                                "Fused GR activation overwrote Q8 guard");
                    require(g.data_ptr<float>()[0] == 42.5f && g.data_ptr<float>()[tokens * streams + 1] == 42.5f,
                            "Fused GR activation overwrote injection guard");
                };
                fused();
                verify();
                ++cases;
                if (benchmark || (tokens == 3 && columns == 320 && streams == 3)) {
                    tyloi::cuda::Graph graphs[2];
                    for (int mode = 0; mode < 2; ++mode) {
                        {
                            tyloi::cuda::GraphWarmupScope warm(context, stream);
                            if (mode)
                                fused();
                            else
                                reference();
                        }
                        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                        low = {};
                        wanted_gates = {};
                        graphs[mode].capture_begin_shared();
                        if (mode)
                            fused();
                        else
                            reference();
                        graphs[mode].capture_end();
                    }
                    for (float factor : {0.f, .5f, -1.5f}) {
                        down.copy_(host.to(::tyloi::kCUDA) * factor);
                        injection.copy_(ihost.to(::tyloi::kCUDA) * factor);
                        graphs[1].replay();
                        verify();
                        ++changed;
                    }
                    if (benchmark) {
                        for (int i = 0; i < 256; ++i) {
                            graphs[0].replay();
                            graphs[1].replay();
                        }
                        std::vector<float> times[2];
                        for (int trial = 0; trial < 7; ++trial)
                            for (int order = 0; order < 2; ++order) {
                                const int mode = (trial + order) % 2;
                                tyloi::cuda::Event begin(0), end(0);
                                begin.record(stream);
                                for (int i = 0; i < 512; ++i)
                                    graphs[mode].replay();
                                end.record(stream);
                                end.synchronize();
                                float ms = 0;
                                TYLOINFER_CUDA_CHECK(cudaEventElapsedTime(&ms, begin.get(), end.get()));
                                times[mode].push_back(ms * 1000 / 512);
                            }
                        for (auto& values : times)
                            std::sort(values.begin(), values.end());
                        std::printf("gguf_residual_activation M=%d columns=%d streams=%d separate_us=%.6f "
                                    "fused_us=%.6f ratio=%.6f launches=3_to_1 bitexact=1\n",
                                    tokens, columns, streams, times[0][3], times[1][3], times[1][3] / times[0][3]);
                    }
                }
            }
    std::printf("GGUF fused residual activation/Q8/injection cases=%d changing_graph=%d exact/guards PASS\n", cases,
                changed);
}

inline void run_gguf_q6_group() {
    namespace gg = tyloi::cuda::gguf;
    const auto stream = mfq_current_cuda_stream();
    int cases = 0, graphs = 0;
    for (int columns : {256, 768, 4096, 10240, 16640})
        for (int rows : {1, 7, 33, 321}) {
            const auto down_image = weight(GGML_TYPE_Q6_K, rows, columns, true);
            const auto inject_image = weight(GGML_TYPE_Q6_K, 3, columns, true);
            const auto& down = *down_image.encoded;
            const auto& inject = *inject_image.encoded;
            const ::tyloi::DenseTensor decoded[] = {decode(down_image), decode(inject_image)};
            for (int tokens : {1, 2, 3, 4})
                for (bool half : {false, true}) {
                    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
                    auto host = ::tyloi::cuda::empty({tokens, columns}, options.device(::tyloi::kCPU));
                    for (int64_t i = 0; i < host.numel(); ++i)
                        host.data_ptr<float>()[i] = .3f * std::sin(float(i) * .173f);
                    auto x = host.to(::tyloi::kCUDA),
                         q = ::tyloi::cuda::empty({int64_t(tokens * gg::q8_row_bytes(columns))},
                                                  options.dtype(::tyloi::kUInt8));
                    const auto dtype = half ? ::tyloi::kFloat16 : ::tyloi::kFloat32;
                    auto a = ::tyloi::cuda::full({tokens * rows + 2}, -12344.f, options.dtype(dtype));
                    auto b = ::tyloi::cuda::full({tokens * 3 + 2}, -12344.f, options.dtype(dtype));
                    auto out = a.narrow(0, 1, tokens * rows), aux = b.narrow(0, 1, tokens * 3);
                    const gg::DenseProjection projections[] = {
                        {down.packed.data_ptr(), down.row_bytes, rows, out.data_ptr(), GGML_TYPE_Q6_K},
                        {nullptr, 0, 0, nullptr, GGML_TYPE_Q6_K},
                        {inject.packed.data_ptr(), inject.row_bytes, 3, aux.data_ptr(), GGML_TYPE_Q6_K}};
                    const auto compute = [&] {
                        gg::quantize_input(x.data_ptr<float>(), tokens, columns, q.data_ptr(), stream);
                        gg::matvec_group(projections, 3, columns, q.data_ptr(), nullptr, tokens, half, stream);
                    };
                    const auto verify = [&] {
                        const auto packed = q.cpu();
                        const auto* input = static_cast<const block_q8_1*>(packed.data_ptr());
                        const ::tyloi::DenseTensor actual[] = {a.to(::tyloi::kCPU, ::tyloi::kFloat32),
                                                               b.to(::tyloi::kCPU, ::tyloi::kFloat32)};
                        for (int matrix = 0; matrix < 2; ++matrix) {
                            const int n = matrix ? 3 : rows;
                            const auto* values = actual[matrix].data_ptr<float>();
                            require(values[0] == -12344.f && values[tokens * n + 1] == -12344.f,
                                    "Q6 group overwrote an output boundary");
                            for (int i = 0; i < tokens * n; ++i)
                                require(std::isfinite(values[i + 1]), "Q6 group returned nonfinite output");
                            for (int row : {0, n / 2, n - 1})
                                for (int token = 0; token < tokens; ++token) {
                                    double reference = 0, magnitude = 0;
                                    for (int k = 0; k < columns; ++k) {
                                        const auto& block = input[token * (columns / 32) + k / 32];
                                        float scale;
                                        ggml_fp16_to_fp32_row(&block.d, &scale, 1);
                                        const double term =
                                            double(decoded[matrix].data_ptr<float>()[row * columns + k]) * scale *
                                            block.qs[k % 32];
                                        reference += term;
                                        magnitude += std::abs(term);
                                    }
                                    const double error = std::abs(values[1 + token * n + row] - reference);
                                    const double allowance =
                                        2.e-6 * magnitude + 1.e-7 + (half ? .001 * std::abs(reference) + 1.e-6 : 0);
                                    require(error <= allowance,
                                            "Q6 group differs from independent FP64 canonical weight/Q8 reference");
                                }
                        }
                    };
                    compute();
                    verify();
                    ++cases;
                    if (columns == 10240 && rows == 33 && tokens >= 3 && !half) {
                        tyloi::cuda::DecodeWindow graph(stream);
                        capture_window(graph, compute);
                        for (float amplitude : {0.f, -.3f, 2.f}) {
                            x.copy_(host.to(::tyloi::kCUDA) * amplitude);
                            graph.run();
                            verify();
                            ++graphs;
                        }
                    }
                }
        }
    std::cout << "Q6 grouped projections M1..4 FP16/FP32, signed/zero scales, empty member, tails, guards, independent "
                 "FP64 cases="
              << cases << " changing_graph=" << graphs << " PASS\n";
}

inline void run_gguf_residual_pre_runtime() {
    // The old aggregate also invokes this helper without an active public executor.
    std::unique_ptr<tyloi::cuda::Executor> owner;
    std::unique_ptr<tyloi::Executor::Scope> execution;
    if (!tyloi::cuda::Executor::active()) {
        owner = std::make_unique<tyloi::cuda::Executor>(tyloi::cuda::Executor::Options{}, mfq_current_cuda_device());
        execution = owner->enter();
    }
    run_gguf_residual_activation();
    const auto stream = mfq_current_cuda_stream();
    run_gguf_q6_group();
    auto project = tyloi::cuda::Executor::current().projector(tyloi::cuda::Executor::current_ffn());
    int cases = 0, graphs = 0, fallbacks = 0;
    const auto check_type = [&](ggml_type type) {
        for (int streams : {1, 3, 5}) {
            const int hidden = 256, width = hidden * streams, rank = 96;
            const auto down = weight(type, rank, width);
            const auto up = weight(GGML_TYPE_Q8_0, width, rank);
            const auto inject = weight(GGML_TYPE_Q6_K, streams, width);
            const tyloi::Tensor down_weight = down.encoded, up_weight = up.encoded, injection_weight = inject.encoded;
            auto norm =
                ::tyloi::cuda::zeros({width}, ::tyloi::TensorOptions().dtype(::tyloi::kFloat32).device(::tyloi::kCUDA));
            const tyloi::ops::Residual layer({norm, down_weight, up_weight, injection_weight},
                                             {hidden, streams, 1e-6, false, norm.device()});
            for (int rows : {1, 2, 3, 4})
                for (bool after : {false, true}) {
                    auto x = ::tyloi::cuda::full({1, rows, width}, .03125f, norm.options());
                    auto branch =
                        after ? ::tyloi::cuda::full({1, rows, hidden}, .125f, norm.options()) : ::tyloi::DenseTensor{};
                    auto prior =
                        after ? ::tyloi::cuda::full({1, rows, streams}, .75f, norm.options()) : ::tyloi::DenseTensor{};
                    const auto reference = [&] {
                        auto updated = x, normalized = ::tyloi::DenseTensor{};
                        if (after) {
                            auto p = mfq_qwen4_exp::gated_residual_post_norm(branch, x, prior, norm, streams, 1e-6);
                            updated = p[0];
                            normalized = p[1];
                        } else
                            normalized = mfq_qwen4_exp::grouped_rms_norm(x, norm, hidden, 1e-6);
                        // Separate public projections and mathematical stages keep this
                        // reference independent from grouped/prepared GR execution.
                        auto low =
                            mfq_qwen4_exp::gated_residual_bottleneck(project.run(down_weight, normalized), streams);
                        auto mixed =
                            mfq_qwen4_exp::gated_residual_mix(project.run(up_weight, low), normalized, streams);
                        auto injection =
                            mfq_qwen4_exp::gated_residual_injection(project.run(injection_weight, normalized), streams);
                        return std::vector<::tyloi::DenseTensor>{mixed, updated, injection};
                    };
                    const auto compute = [&] {
                        auto result = after ? layer.pre_after(branch, x, prior) : layer.pre(x);
                        return std::vector<::tyloi::DenseTensor>{std::move(result.mixed.dense()),
                                                                 std::move(result.residual.dense()),
                                                                 std::move(result.gate.dense())};
                    };
                    const auto verify = [&](const auto& actual) {
                        const auto expected = reference();
                        require(actual.size() == expected.size(), "GGUF GR prepared tuple missing");
                        for (int i = 0; i < 3; ++i) {
                            require(actual[i].sizes() == expected[i].sizes() &&
                                        actual[i].scalar_type() == expected[i].scalar_type(),
                                    "GGUF GR prepared shape/dtype changed");
                            const auto a = actual[i].cpu().contiguous(), b = expected[i].cpu().contiguous();
                            for (int64_t k = 0; k < a.numel(); ++k)
                                require(
                                    std::isfinite(a.template data_ptr<float>()[k]) &&
                                        std::abs(a.template data_ptr<float>()[k] - b.template data_ptr<float>()[k]) <=
                                            4e-6f * (1.f + std::abs(b.template data_ptr<float>()[k])),
                                    "GGUF GR prepared differs from sequential projection reference");
                        }
                    };
                    const auto fast = tyloi::cuda::gguf::gated_residual_pre(
                        x, norm, *down.encoded, *up.encoded, *inject.encoded, streams, 1e-6, branch, prior);
                    if (tyloi::cuda::gguf::original_input(*down.encoded)) {
                        require(fast.empty(), "Original-input GGUF GR unexpectedly quantized activations");
                        ++fallbacks;
                    } else {
                        require(fast.size() == 3, "GGUF GR rejected an eligible prepared tuple");
                        verify(fast);
                    }
                    // Also exercise the normal Residual entry, including original-input fallback.
                    verify(compute());
                    ++cases;
                    if (type == GGML_TYPE_Q6_K && streams == 3 && rows == 3 && after) {
                        std::vector<::tyloi::DenseTensor> actual;
                        tyloi::cuda::DecodeWindow graph(stream);
                        capture_window(graph, [&] { actual = compute(); }, [&] { actual.clear(); });
                        for (float value : {0.f, .0625f, -.125f}) {
                            x.fill_(value);
                            branch.fill_(value + .1f);
                            graph.run();
                            verify(actual);
                            ++graphs;
                        }
                    }
                    require(tyloi::cuda::gguf::gated_residual_pre(x.to(::tyloi::kFloat16), norm, *down.encoded,
                                                                  *up.encoded, *inject.encoded, streams, 1e-6)
                                .empty(),
                            "GGUF GR changed FP16 rounding path");
                }
        }
    };
#define CHECK_GR_PREPARED(name) check_type(GGML_TYPE_##name);
    TYLOINFER_GGUF_FORMATS(CHECK_GR_PREPARED)
#undef CHECK_GR_PREPARED
    std::cout << "GGUF GR prepared Down+injection/shared Q8/original compressed weights M1..4 streams1,3,5 cases="
              << cases << " changing_graph=" << graphs << " original_input_fallbacks=" << fallbacks
              << " fallback/reference PASS\n";
}
} // namespace gguf_residual_prepare_test
