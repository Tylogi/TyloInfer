#include "dflash2_cases.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/attention/dflash2/attention.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <climits>
#include <cstring>
#include <iostream>

namespace dflash2_test {
float bf16(float value) {
    auto bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fff + ((bits >> 16) & 1);
    return std::bit_cast<float>(bits & 0xffff0000u);
}
void check_pointwise_q8() {
    using namespace tyloi::cuda::dflash2;
    const auto context = tyloi::cuda::default_context();
    const auto stream = mfq_current_cuda_stream();
    const auto bits = [](const tyloi::tensor::DenseTensor& a, const tyloi::tensor::DenseTensor& b) {
        const auto x = a.cpu(), y = b.cpu();
        return x.nbytes() == y.nbytes() && !std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes());
    };
    for (int rows : {1, 3, 8})
        for (int width : {32, 96, 512, 2560}) {
            const int padded = (width + 511) / 512 * 512, group = 16;
            auto x = pattern({rows, width}).to(tyloi::tensor::kCUDA),
                 up = pattern({rows, width}, .7f).to(tyloi::tensor::kCUDA);
            auto dynamic = pattern({rows, 4 * (width / group)}, .2f).to(tyloi::tensor::kCUDA),
                 base = pattern({4 * width}, .9f).to(tyloi::tensor::kCUDA);
            auto residual = pattern({rows, width}, .3f).to(tyloi::tensor::kCUDA);
            auto expected = ::tyloi::cuda::empty_like(x), actual = ::tyloi::cuda::empty_like(x);
            auto expected_codes = ::tyloi::cuda::empty({8 * padded}, x.options().dtype(tyloi::tensor::kUInt8)),
                 codes = ::tyloi::cuda::empty_like(expected_codes);
            auto expected_scales = ::tyloi::cuda::empty({8 * (padded / 32)}, x.options()),
                 scales = ::tyloi::cuda::empty_like(expected_scales);
            const auto compare = [&] {
                q8_quantize(expected.data_ptr<float>(), expected_codes.data_ptr(), expected_scales.data_ptr<float>(),
                            rows, width, stream);
                require(bits(actual, expected) && bits(codes, expected_codes) && bits(scales, expected_scales),
                        "DFlash2 pointwise/Q8 fusion changed BF16 values, quantization or padded lanes");
            };
            swiglu_float(x.data_ptr<float>(), up.data_ptr<float>(), expected.data_ptr<float>(), x.numel(), stream);
            swiglu_float_q8(x.data_ptr<float>(), up.data_ptr<float>(), actual.data_ptr<float>(), codes.data_ptr(),
                            scales.data_ptr<float>(), rows, width, stream);
            compare();
            for (bool finish : {false, true}) {
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t executable = nullptr;
                TYLOINFER_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                convolution_q8(x.data_ptr<float>(), dynamic.data_ptr<float>(), base.data_ptr<float>(),
                               finish ? residual.data_ptr<float>() : nullptr, actual.data_ptr<float>(),
                               codes.data_ptr(), scales.data_ptr<float>(), rows, width, group, finish, stream);
                TYLOINFER_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                TYLOINFER_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
                for (float scale : {0.f, .3f, 1.f}) {
                    x.copy_(pattern({rows, width}, scale).to(tyloi::tensor::kCUDA) * scale);
                    TYLOINFER_CUDA_CHECK(cudaGraphLaunch(executable, stream));
                    convolution(x.data_ptr<float>(), dynamic.data_ptr<float>(), base.data_ptr<float>(),
                                finish ? residual.data_ptr<float>() : nullptr, expected.data_ptr<float>(), rows, width,
                                group, finish, stream);
                    compare();
                }
                TYLOINFER_CUDA_CHECK(cudaGraphExecDestroy(executable));
                TYLOINFER_CUDA_CHECK(cudaGraphDestroy(graph));
            }
        }
    std::cout << "DFlash2 fused convolution/SwiGLU Q8 exact values/codes/scales/padding + changing graphs PASS\n";
}
void check_rotary_table() {
    using namespace tyloi::cuda::dflash2;
    const auto context = tyloi::cuda::default_context();
    const auto stream = mfq_current_cuda_stream();
    int cases = 0;
    for (int dimension : {6, 64, 128, 512})
        for (int rows : {1, 4, 8})
            for (int heads : {1, 8, 32}) {
                auto x = pattern({rows, heads, dimension}, .3f).to(tyloi::tensor::kCUDA);
                auto norm = pattern({dimension}, .7f).to(tyloi::tensor::kCUDA) + 1;
                auto positions =
                    ::tyloi::cuda::arange(rows, tyloi::tensor::TensorOptions().dtype(tyloi::tensor::kInt64))
                        .to(tyloi::tensor::kCUDA) +
                    131071;
                auto table = ::tyloi::cuda::empty({rows, dimension}, x.options()),
                     actual = ::tyloi::cuda::empty_like(x), expected = ::tyloi::cuda::empty_like(x);
                for (float theta : {10000.f, 1000000.f}) {
                    norm_rope(x.data_ptr<float>(), norm.data_ptr<float>(), positions.data_ptr<int64_t>(),
                              expected.data_ptr<float>(), rows, heads, dimension, theta, 1e-6f, stream);
                    rotary_table(positions.data_ptr<int64_t>(), table.data_ptr<float>(), rows, dimension, theta,
                                 stream);
                    norm_rope_tabled(x.data_ptr<float>(), norm.data_ptr<float>(), table.data_ptr<float>(),
                                     actual.data_ptr<float>(), rows, heads, dimension, 1e-6f, stream);
                    const auto a = actual.cpu(), e = expected.cpu();
                    require(!std::memcmp(a.data_ptr(), e.data_ptr(), a.nbytes()),
                            "DFlash2 shared rotary table changed BF16 output bits");
                    ++cases;
                }
            }
    std::cout << "DFlash2 shared rotary table cases=" << cases << " exact BF16 bits PASS\n";
}
void check_bf16_context() {
    using namespace tyloi::cuda;
    using namespace tyloi::cuda::dflash2;
    const auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    int checked = 0;
    for (bool compact : {false, true})
        for (int rows : {1, 3, 8})
            for (int heads : {1, 3})
                for (int dimension : {6, 64, 128, 512}) {
                    constexpr int window = 17;
                    auto key = pattern({rows, heads, dimension}, .1f).to(tyloi::tensor::kCUDA),
                         value = pattern({rows, heads, dimension}, .7f).to(tyloi::tensor::kCUDA);
                    auto norm = pattern({dimension}, 1.1f).to(tyloi::tensor::kCUDA),
                         rotated = ::tyloi::cuda::empty_like(key);
                    auto positions = ::tyloi::cuda::arange(rows, key.options().dtype(tyloi::tensor::kInt64));
                    auto table = ::tyloi::cuda::empty({rows, dimension}, key.options());
                    auto actual_k = ::tyloi::cuda::empty(
                             {window, heads, dimension},
                             key.options().dtype(compact ? tyloi::tensor::kBFloat16 : tyloi::tensor::kFloat32)),
                         actual_v = ::tyloi::cuda::empty_like(actual_k);
                    auto expected_k = ::tyloi::cuda::empty_like(actual_k),
                         expected_v = ::tyloi::cuda::empty_like(actual_k);
                    Graph graph;
                    graph.capture_begin();
                    store_context(key.data_ptr<float>(), value.data_ptr<float>(), norm.data_ptr<float>(),
                                  table.data_ptr<float>(), positions.data_ptr<int64_t>(), actual_k.data_ptr(),
                                  actual_v.data_ptr(), rows, heads, dimension, window, 1e-6f, stream, compact);
                    graph.capture_end();
                    for (int64_t start : {int64_t(0), int64_t(137), int64_t(131071)})
                        for (int live = 0; live <= rows; ++live) {
                            positions.fill_(-1);
                            if (live)
                                positions.narrow(0, 0, live)
                                    .copy_(::tyloi::cuda::arange(start, start + live, positions.options()));
                            rotary_table(positions.data_ptr<int64_t>(), table.data_ptr<float>(), rows, dimension,
                                         10000.f, stream);
                            norm_rope_tabled(key.data_ptr<float>(), norm.data_ptr<float>(), table.data_ptr<float>(),
                                             rotated.data_ptr<float>(), rows, heads, dimension, 1e-6f, stream);
                            const auto slots =
                                positions.narrow(0, 0, live).remainder(double(window)).to(tyloi::tensor::kInt64);
                            expected_k.fill_(.25);
                            expected_v.fill_(-.5);
                            actual_k.copy_(expected_k);
                            actual_v.copy_(expected_v);
                            if (live) {
                                expected_k.index_copy_(0, slots, rotated.narrow(0, 0, live).to(actual_k.scalar_type()));
                                expected_v.index_copy_(0, slots, value.narrow(0, 0, live).to(actual_v.scalar_type()));
                            }
                            graph.replay();
                            for (const auto& pair :
                                 {std::pair{actual_k, expected_k}, std::pair{actual_v, expected_v}}) {
                                const auto a = pair.first.cpu(), b = pair.second.cpu();
                                require(!std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()),
                                        "Fused BF16 context changed RoPE, values or untouched ring cells");
                            }
                            ++checked;
                        }
                }
    std::cout << "DFlash2 fused F32/BF16 context exact changing graph cases=" << checked << " PASS\n";
}
void check_tiled_attention() {
    using namespace tyloi::cuda::dflash2;
    const auto context = tyloi::cuda::default_context();
    int cases = 0;
    float max_error = 0;
    for (bool compact : {false, true})
        for (int dimension : {6, 64, 128, 256})
            for (int gqa : {1, 3, 4, 9})
                for (int rows : {1, 4, 8}) {
                    constexpr int kv_heads = 2, window = 129;
                    const int heads = kv_heads * gqa;
                    auto q = pattern({rows, heads, dimension}, .1f), k = pattern({window, kv_heads, dimension}, .3f),
                         v = pattern(k.sizes().vec(), .7f);
                    auto bk = pattern({rows, kv_heads, dimension}, .5f), bv = pattern(bk.sizes().vec(), .9f);
                    if (compact) {
                        k = k.to(tyloi::tensor::kBFloat16).to(tyloi::tensor::kFloat32);
                        v = v.to(tyloi::tensor::kBFloat16).to(tyloi::tensor::kFloat32);
                    }
                    auto
                        gq = q.to(tyloi::tensor::kCUDA),
                        gk =
                            k.to(compact ? tyloi::tensor::kBFloat16 : tyloi::tensor::kFloat32).to(tyloi::tensor::kCUDA),
                        gv =
                            v.to(compact ? tyloi::tensor::kBFloat16 : tyloi::tensor::kFloat32).to(tyloi::tensor::kCUDA),
                        gbk = bk.to(tyloi::tensor::kCUDA), gbv = bv.to(tyloi::tensor::kCUDA);
                    auto output = ::tyloi::cuda::empty_like(gq),
                         partial = ::tyloi::cuda::empty({(window - 1 + rows + 127) / 128, rows, heads, dimension + 2},
                                                        gq.options());
                    for (bool causal : {false, true})
                        for (int64_t position : {int64_t(1), int64_t(137), int64_t(300)}) {
                            attention(gq.data_ptr<float>(), gk.data_ptr(), gv.data_ptr(), gbk.data_ptr<float>(),
                                      gbv.data_ptr<float>(), partial.data_ptr<float>(), output.data_ptr<float>(), rows,
                                      heads, kv_heads, dimension, window, position, mfq_current_cuda_stream(), nullptr,
                                      compact, causal);
                            const auto actual = output.cpu();
                            if (compact) {
                                auto float_k = gk.to(tyloi::tensor::kFloat32), float_v = gv.to(tyloi::tensor::kFloat32),
                                     reference = ::tyloi::cuda::empty_like(output);
                                attention(gq.data_ptr<float>(), float_k.data_ptr(), float_v.data_ptr(),
                                          gbk.data_ptr<float>(), gbv.data_ptr<float>(), partial.data_ptr<float>(),
                                          reference.data_ptr<float>(), rows, heads, kv_heads, dimension, window,
                                          position, mfq_current_cuda_stream(), nullptr, false, causal);
                                const auto host = reference.cpu();
                                if (std::memcmp(actual.data_ptr(), host.data_ptr(), actual.nbytes())) {
                                    float max_delta = 0;
                                    int first = -1;
                                    for (int64_t i = 0; i < actual.numel(); ++i) {
                                        max_delta = std::max(max_delta, std::abs(actual.data_ptr<float>()[i] -
                                                                                 host.data_ptr<float>()[i]));
                                        if (first < 0 && actual.data_ptr<float>()[i] != host.data_ptr<float>()[i])
                                            first = int(i);
                                    }
                                    std::cerr << "BF16 KV mismatch dimension=" << dimension << " gqa=" << gqa
                                              << " rows=" << rows << " pos=" << position << " index=" << first
                                              << " max_delta=" << max_delta
                                              << " actual=" << actual.data_ptr<float>()[first]
                                              << " expected=" << host.data_ptr<float>()[first] << '\n';
                                    throw std::runtime_error("BF16 attention differs from same-valued F32 history");
                                }
                            }
                            for (int row = 0; row < rows; ++row)
                                for (int head = 0; head < heads; ++head) {
                                    std::vector<double> sum(dimension, 0);
                                    double mass = 0;
                                    const int kv = head / gqa;
                                    const auto add = [&](const float* key, const float* value) {
                                        double score = 0;
                                        for (int d = 0; d < dimension; ++d)
                                            score += double(q.data_ptr<float>()[(row * heads + head) * dimension + d]) *
                                                     key[d];
                                        const double p = std::exp(score / std::sqrt(double(dimension)));
                                        mass += p;
                                        for (int d = 0; d < dimension; ++d)
                                            sum[d] += p * value[d];
                                    };
                                    for (int64_t cell = std::max(int64_t(0), position + row - window + 1);
                                         cell < position; ++cell) {
                                        const auto base = ((cell % window) * kv_heads + kv) * dimension;
                                        add(k.data_ptr<float>() + base, v.data_ptr<float>() + base);
                                    }
                                    for (int cell = 0; cell < (causal ? row + 1 : rows); ++cell) {
                                        const auto base = (cell * kv_heads + kv) * dimension;
                                        add(bk.data_ptr<float>() + base, bv.data_ptr<float>() + base);
                                    }
                                    for (int d = 0; d < dimension; ++d) {
                                        const float expected = bf16(float(sum[d] / mass)),
                                                    value =
                                                        actual.data_ptr<float>()[(row * heads + head) * dimension + d];
                                        const float error = std::abs(value - expected);
                                        max_error = std::max(max_error, error);
                                        require(std::isfinite(value) && error < 1e-5f + .008f * std::abs(expected),
                                                "DFlash2 tiled attention differs from independent FP64 sliding-window "
                                                "reference");
                                    }
                                }
                            ++cases;
                        }
                }
    std::cout << "DFlash2 tiled attention CPU reference cases=" << cases << " max_error=" << max_error
              << " GQA/tails/ring-wrap PASS\n";
}
void check_rms_q8() {
    using namespace tyloi::cuda::dflash2;
    for (int width : {32, 64, 544, 2560})
        for (int rows : {1, 2, 3, 4, 8}) {
            const int padded = (width + 511) / 512 * 512;
            auto x = pattern({rows, width}, .4f), weight = pattern({width}, .7f);
            auto gx = x.to(tyloi::tensor::kCUDA), gw = weight.to(tyloi::tensor::kCUDA),
                 normalized = ::tyloi::cuda::empty_like(gx);
            auto codes = ::tyloi::cuda::empty({8 * padded}, gx.options().dtype(tyloi::tensor::kUInt8)),
                 scales = ::tyloi::cuda::empty({8 * (padded / 32)}, gx.options());
            rms_norm_q8(gx.data_ptr<float>(), gw.data_ptr<float>(), normalized.data_ptr<float>(), codes.data_ptr(),
                        scales.data_ptr<float>(), rows, width, 1e-6f, mfq_current_cuda_stream());
            const auto values = normalized.cpu(), q = codes.cpu(), d = scales.cpu();
            for (int row = 0; row < rows; ++row) {
                double squares = 0;
                for (int c = 0; c < width; ++c)
                    squares += double(x.data_ptr<float>()[row * width + c]) * x.data_ptr<float>()[row * width + c];
                const double inverse = 1 / std::sqrt(squares / width + 1e-6);
                for (int c = 0; c < width; ++c) {
                    const float expected =
                        bf16(float(x.data_ptr<float>()[row * width + c] * inverse * weight.data_ptr<float>()[c]));
                    require(std::abs(values.data_ptr<float>()[row * width + c] - expected) <
                                1e-5f + .008f * std::abs(expected),
                            "DFlash2 fused block RMS differs from FP64 CPU normalization");
                }
            }
            for (int row = 0; row < 8; ++row)
                for (int block = 0; block < padded / 32; ++block) {
                    float maximum = 0;
                    for (int lane = 0; lane < 32; ++lane)
                        if (row < rows && block * 32 + lane < width)
                            maximum =
                                std::max(maximum, std::abs(values.data_ptr<float>()[row * width + block * 32 + lane]));
                    require(std::abs(d.data_ptr<float>()[row * (padded / 32) + block] - maximum / 127.f) < 1e-9f,
                            "DFlash2 fused RMS/Q8 changed quant scales or padding");
                    for (int lane = 0; lane < 32; ++lane) {
                        const float v = row < rows && block * 32 + lane < width
                                            ? values.data_ptr<float>()[row * width + block * 32 + lane]
                                            : 0.f;
                        const int expected = int(std::nearbyint(v * (maximum > 0.f ? 127.f / maximum : 0.f)));
                        require(static_cast<signed char>(q.data_ptr<uint8_t>()[row * padded + block * 32 + lane]) ==
                                    expected,
                                "DFlash2 fused RMS/Q8 changed activation codes or padding");
                    }
                }
        }
    std::cout << "DFlash2 fused RMS FP64 reference/Q8 codes/scales/tails M1..8 PASS\n";
}
void check_tiled_gemm() {
    using namespace tyloi::cuda::dflash2;
    const auto host = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU);
    for (const auto [columns, rows] :
         {std::pair{32, 1}, std::pair{544, 33}, std::pair{2560, 64}, std::pair{7680, 96}}) {
        const int pk = (columns + 511) / 512 * 512, pn = (rows + 31) / 32 * 32;
        auto source = pattern({rows, columns}, .9f);
        auto packed = ::tyloi::cuda::empty({int64_t(rows) * (columns / 32) * 34}, host.dtype(tyloi::tensor::kUInt8));
        quantize_row_q8_0_ref(source.data_ptr<float>(), static_cast<block_q8_0*>(packed.data_ptr()),
                              int64_t(rows) * columns);
        auto weights = packed.to(tyloi::tensor::kCUDA),
             tiles = ::tyloi::cuda::empty({int64_t(pn) * (pk / 32) * 34}, weights.options());
        auto restored = ::tyloi::cuda::empty_like(weights);
        q8_tile(weights.data_ptr(), tiles.data_ptr(), rows, columns, mfq_current_cuda_stream());
        q8_untile(tiles.data_ptr(), restored.data_ptr(), rows, columns, mfq_current_cuda_stream());
        auto bytes = restored.cpu();
        require(std::memcmp(bytes.data_ptr(), packed.data_ptr(), packed.nbytes()) == 0,
                "DFlash2 Q8_0 tiling changed a weight code, scale, or unaligned tail");
        for (int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 35}) {
            auto input = pattern({tokens, columns}, .4f), x = input.to(tyloi::tensor::kCUDA);
            const int padded_tokens = (tokens + 7) / 8 * 8;
            auto codes = ::tyloi::cuda::empty({int64_t(padded_tokens) * pk}, weights.options()),
                 scales = ::tyloi::cuda::empty({int64_t(padded_tokens) * (pk / 32)}, x.options());
            q8_quantize(x.data_ptr<float>(), codes.data_ptr(), scales.data_ptr<float>(), tokens, columns,
                        mfq_current_cuda_stream());
            auto cq = codes.cpu(), cs = scales.cpu();
            for (int t = 0; t < padded_tokens; ++t)
                for (int block = 0; block < pk / 32; ++block) {
                    float maximum = 0;
                    for (int i = 0; i < 32; ++i)
                        if (t < tokens && block * 32 + i < columns)
                            maximum =
                                std::max(maximum, std::abs(input.data_ptr<float>()[t * columns + block * 32 + i]));
                    require(std::abs(cs.data_ptr<float>()[t * (pk / 32) + block] - maximum / 127.f) <= 1e-9f,
                            "DFlash2 Q8 activation scale or padded row differs");
                    for (int i = 0; i < 32; ++i) {
                        const auto value = t < tokens && block * 32 + i < columns
                                               ? input.data_ptr<float>()[t * columns + block * 32 + i]
                                               : 0.f;
                        const int expected = int(std::nearbyint(value * (maximum > 0 ? 127.f / maximum : 0.f)));
                        require(static_cast<signed char>(cq.data_ptr<std::uint8_t>()[t * pk + block * 32 + i]) ==
                                    expected,
                                "DFlash2 Q8 activation code or padding differs");
                    }
                }
            std::vector<tyloi::tensor::DenseTensor> outputs;
            Q8TiledMatrix matrices[3];
            for (int i = 0; i < 3; ++i) {
                outputs.push_back(::tyloi::cuda::empty({tokens, rows}, x.options()));
                matrices[i] = {tiles.data_ptr(), outputs.back().data_ptr<float>(), rows, pn};
            }
            q8_gemm(matrices, 3, codes.data_ptr(), scales.data_ptr<float>(), tokens, columns,
                    mfq_current_cuda_stream());
            const auto actual = outputs.front().cpu();
            for (int i = 1; i < 3; ++i)
                require((outputs[i] - outputs[0]).abs().max().item<float>() == 0.f,
                        "DFlash2 grouped Q8 matrices used another segment's rows");
            const auto* blocks = static_cast<const block_q8_0*>(packed.data_ptr());
            for (int t = 0; t < tokens; ++t)
                for (int row = 0; row < rows; ++row) {
                    float lanes[32]{};
                    for (int step = 0; step < pk / 512; ++step)
                        for (int lane = 0; lane < 32; ++lane) {
                            const int block = step * 16 + lane / 2;
                            if (block >= columns / 32)
                                continue;
                            const auto& w = blocks[row * (columns / 32) + block];
                            int sum = 0;
                            for (int i = 0; i < 16; ++i)
                                sum += int(w.qs[lane % 2 * 16 + i]) *
                                       int(static_cast<signed char>(
                                           cq.data_ptr<std::uint8_t>()[t * pk + block * 32 + lane % 2 * 16 + i]));
                            const float scale = ggml_fp16_to_fp32(w.d) * cs.data_ptr<float>()[t * (pk / 32) + block];
                            lanes[lane] = std::fma(scale, float(sum), lanes[lane]);
                        }
                    for (int offset = 16; offset; offset >>= 1) {
                        float next[32];
                        for (int lane = 0; lane < 32; ++lane)
                            next[lane] = lanes[lane] + lanes[lane ^ offset];
                        std::copy_n(next, 32, lanes);
                    }
                    const auto expected = bf16(lanes[0]);
                    require(actual.data_ptr<float>()[t * rows + row] == expected,
                            "DFlash2 tiled GEMM differs from quantized CPU dot and BF16 rounding");
                }
        }
    }
}
void check_kernels() {
    for (int width : {37, 128}) {
        auto gate = pattern({5, width}, .3f).to(tyloi::tensor::kCUDA).to(tyloi::tensor::kFloat16);
        auto up = pattern({5, width}, .7f).to(tyloi::tensor::kCUDA).to(tyloi::tensor::kFloat16);
        const auto joined = ::tyloi::cuda::cat({gate, up}, -1);
        auto a = ::tyloi::cuda::empty_like(gate), b = ::tyloi::cuda::empty_like(gate);
        tyloi::cuda::dflash2::swiglu(gate.data_ptr(), up.data_ptr(), a.data_ptr(), a.numel(),
                                     mfq_current_cuda_stream());
        tyloi::cuda::dflash2::swiglu_joined(joined.data_ptr(), b.data_ptr(), b.numel(), width,
                                            mfq_current_cuda_stream());
        require((a.to(tyloi::tensor::kFloat32) - b.to(tyloi::tensor::kFloat32)).abs().max().item<float>() == 0.f,
                "DFlash2 joined Gate/Up changed BF16 activation rounding");
    }
    using namespace tyloi::cuda::dflash2;
    for (int width : {37, 2560}) {
        auto x = pattern({7, width}), weight = pattern({width}, .3f);
        auto gx = x.to(tyloi::tensor::kCUDA), gw = weight.to(tyloi::tensor::kCUDA),
             result = ::tyloi::cuda::empty_like(gx);
        rms_norm(gx.data_ptr<float>(), gw.data_ptr<float>(), result.data_ptr<float>(), 7, width, 1e-6f,
                 mfq_current_cuda_stream());
        auto actual = result.cpu();
        for (int row = 0; row < 7; ++row) {
            double sum = 0;
            for (int k = 0; k < width; ++k)
                sum += double(x.data_ptr<float>()[row * width + k]) * x.data_ptr<float>()[row * width + k];
            const float inverse = float(1 / std::sqrt(sum / width + 1e-6));
            for (int k = 0; k < width; ++k) {
                const float expected =
                    bf16(x.data_ptr<float>()[row * width + k] * inverse * weight.data_ptr<float>()[k]);
                const float value = actual.data_ptr<float>()[row * width + k];
                require(value == bf16(value) && std::abs(value - expected) < .008f * std::max(.01f, std::abs(expected)),
                        "DFlash2 fused RMS changed its BF16 rounding or row reduction");
            }
        }
    }
    {
        auto gate = pattern({35}, .2f).to(tyloi::tensor::kFloat16), up = pattern({35}, .7f).to(tyloi::tensor::kFloat16);
        auto gg = gate.to(tyloi::tensor::kCUDA), gu = up.to(tyloi::tensor::kCUDA), out = ::tyloi::cuda::empty_like(gg);
        swiglu(gg.data_ptr(), gu.data_ptr(), out.data_ptr(), 35, mfq_current_cuda_stream());
        auto expected = ::tyloi::cuda::empty({35}, gate.options().dtype(tyloi::tensor::kFloat32));
        auto g = gate.to(tyloi::tensor::kFloat32), u = up.to(tyloi::tensor::kFloat32);
        for (int i = 0; i < 35; ++i)
            expected.data_ptr<float>()[i] =
                bf16((g.data_ptr<float>()[i] / (1 + std::exp(-g.data_ptr<float>()[i]))) * u.data_ptr<float>()[i]);
        const auto actual = out.to(tyloi::tensor::kFloat32).cpu(),
                   reference = expected.to(tyloi::tensor::kFloat16).to(tyloi::tensor::kFloat32);
        for (int i = 0; i < 35; ++i)
            require(std::abs(actual.data_ptr<float>()[i] - reference.data_ptr<float>()[i]) < .0005f,
                    "DFlash2 fused SwiGLU changed BF16-to-FP16 rounding or its tail");
    }
    constexpr int rows = 4, width = 80, group = 16, heads = 6, kv_heads = 2, dimension = 96, window = 129;
    constexpr int64_t position = 300;
    auto x = pattern({rows, width}), dynamic = pattern({rows, width / group * 4}, .3f), base = pattern({4, width}, .8f);
    auto residual = pattern({rows, width}, 1.2f);
    auto gx = x.to(tyloi::tensor::kCUDA), gd = dynamic.to(tyloi::tensor::kCUDA), gb = base.to(tyloi::tensor::kCUDA),
         gr = residual.to(tyloi::tensor::kCUDA);
    auto output = ::tyloi::cuda::empty_like(gx);
    for (bool finish : {false, true}) {
        convolution(gx.data_ptr<float>(), gd.data_ptr<float>(), gb.data_ptr<float>(), gr.data_ptr<float>(),
                    output.data_ptr<float>(), rows, width, group, finish, mfq_current_cuda_stream());
        const auto actual = output.cpu();
        for (int row = 0; row < rows; ++row)
            for (int channel = 0; channel < width; ++channel) {
                const int d = row * (width / group) * 4 + int(finish) * (width / group) * 2 + channel / group;
                const int b = int(finish) * width * 2 + channel;
                float expected = x.data_ptr<float>()[row * width + channel] *
                                 (base.data_ptr<float>()[b] + dynamic.data_ptr<float>()[d]);
                if (row)
                    expected += x.data_ptr<float>()[(row - 1) * width + channel] *
                                (base.data_ptr<float>()[b + width] + dynamic.data_ptr<float>()[d + width / group]);
                if (finish)
                    expected += residual.data_ptr<float>()[row * width + channel];
                require(std::abs(actual.data_ptr<float>()[row * width + channel] - bf16(expected)) < .004f,
                        "DFlash2 grouped convolution differs from CPU arithmetic");
            }
    }
    auto q = pattern({rows, heads, dimension}), k = pattern({window, kv_heads, dimension}, .7f),
         v = pattern({window, kv_heads, dimension}, 1.3f);
    auto bk = pattern({rows, kv_heads, dimension}, .4f), bv = pattern({rows, kv_heads, dimension}, .9f);
    auto gq = q.to(tyloi::tensor::kCUDA), gk = k.to(tyloi::tensor::kCUDA), gv = v.to(tyloi::tensor::kCUDA),
         g_bk = bk.to(tyloi::tensor::kCUDA), g_bv = bv.to(tyloi::tensor::kCUDA);
    auto partial = ::tyloi::cuda::empty({(window - 1 + rows + 127) / 128, rows, heads, dimension + 2}, gq.options());
    output = ::tyloi::cuda::empty_like(gq);
    attention(gq.data_ptr<float>(), gk.data_ptr<float>(), gv.data_ptr<float>(), g_bk.data_ptr<float>(),
              g_bv.data_ptr<float>(), partial.data_ptr<float>(), output.data_ptr<float>(), rows, heads, kv_heads,
              dimension, window, position, mfq_current_cuda_stream());
    auto actual = output.cpu();
    for (int row = 0; row < rows; ++row)
        for (int head = 0; head < heads; ++head) {
            std::vector<double> sum(dimension, 0);
            double mass = 0;
            const int kv = head / (heads / kv_heads);
            const auto add = [&](const float* key, const float* value) {
                double score = 0;
                for (int d = 0; d < dimension; ++d)
                    score += double(q.data_ptr<float>()[(row * heads + head) * dimension + d]) * key[d];
                const auto probability = std::exp(score / std::sqrt(double(dimension)));
                mass += probability;
                for (int d = 0; d < dimension; ++d)
                    sum[d] += probability * value[d];
            };
            for (int64_t token = position + row - window + 1; token < position; ++token) {
                const auto offset = ((token % window) * kv_heads + kv) * dimension;
                add(k.data_ptr<float>() + offset, v.data_ptr<float>() + offset);
            }
            for (int token = 0; token < rows; ++token) {
                const auto offset = (token * kv_heads + kv) * dimension;
                add(bk.data_ptr<float>() + offset, bv.data_ptr<float>() + offset);
            }
            for (int d = 0; d < dimension; ++d)
                require(std::abs(actual.data_ptr<float>()[(row * heads + head) * dimension + d] -
                                 bf16(float(sum[d] / mass))) < .002f,
                        "DFlash2 ring/block attention differs from CPU softmax");
        }
    // A single captured drafter must read the updated position after every
    // committed window, including the first partial ring and wraparound.
    auto device_position = ::tyloi::cuda::full({1}, position, gq.options().dtype(tyloi::tensor::kInt64));
    auto captured_output = ::tyloi::cuda::empty_like(gq);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    TYLOINFER_CUDA_CHECK(cudaStreamBeginCapture(mfq_current_cuda_stream(), cudaStreamCaptureModeThreadLocal));
    attention(gq.data_ptr<float>(), gk.data_ptr<float>(), gv.data_ptr<float>(), g_bk.data_ptr<float>(),
              g_bv.data_ptr<float>(), partial.data_ptr<float>(), captured_output.data_ptr<float>(), rows, heads,
              kv_heads, dimension, window, 0, mfq_current_cuda_stream(), device_position.data_ptr<int64_t>());
    TYLOINFER_CUDA_CHECK(cudaStreamEndCapture(mfq_current_cuda_stream(), &graph));
    TYLOINFER_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
    for (const int64_t next_position : {int64_t(1), int64_t(129), int64_t(300), int64_t(511)}) {
        device_position.fill_(next_position);
        TYLOINFER_CUDA_CHECK(cudaGraphLaunch(executable, mfq_current_cuda_stream()));
        attention(gq.data_ptr<float>(), gk.data_ptr<float>(), gv.data_ptr<float>(), g_bk.data_ptr<float>(),
                  g_bv.data_ptr<float>(), partial.data_ptr<float>(), output.data_ptr<float>(), rows, heads, kv_heads,
                  dimension, window, next_position, mfq_current_cuda_stream());
        require((captured_output - output).abs().max().item<float>() == 0.f,
                "DFlash2 graph retained a previous window position");
    }
    TYLOINFER_CUDA_CHECK(cudaGraphExecDestroy(executable));
    TYLOINFER_CUDA_CHECK(cudaGraphDestroy(graph));
    auto norm = pattern({dimension}, .2f);
    for (int d = 0; d < dimension; ++d)
        norm.data_ptr<float>()[d] += 1.f;
    auto positions =
        ::tyloi::cuda::arange(1000000, 1000000 + rows,
                              tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kInt64));
    auto gn = norm.to(tyloi::tensor::kCUDA), gp = positions.to(tyloi::tensor::kCUDA);
    norm_rope(gq.data_ptr<float>(), gn.data_ptr<float>(), gp.data_ptr<int64_t>(), output.data_ptr<float>(), rows, heads,
              dimension, 10000.f, 1e-6f, mfq_current_cuda_stream());
    actual = output.cpu();
    for (int row = 0; row < rows; ++row)
        for (int head = 0; head < heads; ++head) {
            const auto* values = q.data_ptr<float>() + (row * heads + head) * dimension;
            double square = 0;
            for (int d = 0; d < dimension; ++d)
                square += double(values[d]) * values[d];
            const float inverse = float(1 / std::sqrt(square / dimension + 1e-6));
            for (int d = 0; d < dimension; ++d) {
                const int partner = d < dimension / 2 ? d + dimension / 2 : d - dimension / 2;
                const double angle = double(positions.data_ptr<int64_t>()[row]) *
                                     std::pow(10000., -2. * (d % (dimension / 2)) / dimension);
                const float direct = bf16(values[d] * inverse * norm.data_ptr<float>()[d]);
                const float other = bf16(values[partner] * inverse * norm.data_ptr<float>()[partner]);
                const auto expected = bf16(direct * float(std::cos(angle)) +
                                           (d < dimension / 2 ? -other : other) * float(std::sin(angle)));
                require(std::abs(actual.data_ptr<float>()[(row * heads + head) * dimension + d] - expected) < .02f,
                        "DFlash2 RMS/RoPE differs from CPU arithmetic");
            }
        }
}
} // namespace dflash2_test
