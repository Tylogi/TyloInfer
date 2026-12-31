#include "qsa_tq_cache_cases.h"
#include "qsa_capture_fixture.h"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>

namespace qsa_tq_cache_runtime {

namespace {
std::string cache_directory;
}

void set_directory(const std::string& path) { cache_directory = path; }
void check(int heads, int width, bool gated, bool half, bool ssd) {
    constexpr int kv_heads = 2, index_width = 13;
    const auto options = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    tyloi::cuda::QsaTqCache cache(64, heads, kv_heads, width, 3, index_width, 32, options, ssd, {},
                                  ssd ? cache_directory : std::string{});
    std::vector<float> source(20 * kv_heads * width);
    for (std::size_t i = 0; i < source.size(); ++i)
        source[i] = std::sin(float(i) * .13f) * .04f;
    auto values = ::tyloi::cuda::tensor(source, options).reshape({1, 20, kv_heads, width});
    if (half) {
        auto strided = ::tyloi::cuda::zeros({1, 20, kv_heads, 2 * width}, options.dtype(tyloi::tensor::kFloat16))
                           .narrow(3, width, width);
        strided.copy_(values);
        values = strided;
    }
    const auto append = [&](int start, int count) {
        auto q = ::tyloi::cuda::zeros({1, heads, count, width},
                                      options.dtype(half ? tyloi::tensor::kFloat16 : tyloi::tensor::kFloat32));
        auto v = values.narrow(1, start, count);
        auto raw = ::tyloi::cuda::zeros({1, count, index_width}, options),
             iq = ::tyloi::cuda::zeros({1, count, 3, index_width}, options);
        auto positions =
            ::tyloi::cuda::arange(start, start + count, options.dtype(tyloi::tensor::kInt64)).reshape({1, count});
        auto gate = gated ? ::tyloi::cuda::full({1, count, heads, 2 * width}, 1.5,
                                                options.dtype(half ? tyloi::tensor::kFloat16 : tyloi::tensor::kFloat32))
                                .narrow(3, width, width)
                          : tyloi::tensor::DenseTensor{};
        auto destination = ::tyloi::cuda::empty(
            {1, count, heads * width}, options.dtype(half ? tyloi::tensor::kFloat16 : tyloi::tensor::kFloat32));
        auto output = cache
                          .forward(
                              q, v, v, iq, raw, positions,
                              [&](const auto& x, const auto&) {
                                  return ::tyloi::cuda::zeros({1, x.size(1) / 4, index_width}, options);
                              },
                              false, gate, destination)
                          .to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32)
                          .contiguous();
        double error_energy = 0, source_energy = 0;
        for (int row = 0; row < count; ++row)
            for (int h = 0; h < heads; ++h)
                for (int d = 0; d < width; ++d) {
                    double expected = 0, energy = 0;
                    for (int token = 0; token <= start + row; ++token) {
                        const double x = source[(token * kv_heads + h / (heads / kv_heads)) * width + d];
                        expected += x;
                        energy += x * x;
                    }
                    expected /= start + row + 1;
                    energy /= start + row + 1;
                    if (gated) {
                        const auto scale = 1. / (1. + std::exp(-1.5));
                        expected *= scale;
                        energy *= scale * scale;
                    }
                    const auto actual = output.data_ptr<float>()[(row * heads + h) * width + d];
                    const double difference = actual - expected;
                    error_energy += difference * difference;
                    source_energy += energy;
                    // Affine8 is approximate. Check its aggregate error and bound
                    // outliers while independently checking token/head/causal layout.
                    if (!std::isfinite(actual) || std::abs(difference) > 1e-3) {
                        std::cerr << "reference mismatch width=" << width << " append=" << start << '+' << count
                                  << " row=" << row << " head=" << h << " channel=" << d << " expected=" << expected
                                  << " actual=" << actual << '\n';
                        throw std::runtime_error("adaptive QSA differs from causal uniform-attention reference");
                    }
                }
        // Normalize by input energy: a uniform mean can nearly cancel while
        // its Affine8 reconstruction still has the expected quantization noise.
        if (error_energy > 1e-4 * std::max(source_energy, 1e-30))
            throw std::runtime_error("adaptive QSA uniform-attention NMSE exceeds the Affine8 tolerance");
        if (cache.position() != start + count)
            throw std::runtime_error("adaptive QSA append position mismatch");
    };
    append(0, 5);
    append(5, 6);
    // This restores part of an older, completed block from its SSD original.
    cache.truncate(3);
    append(3, 4);
    cache.reset();
    append(0, 3);
    append(3, 1);
    cache.wait();
    std::cout << "adaptive QSA causal attention, pending block, SSD partial rollback and reset PASS heads=" << heads
              << " width=" << width << " gated=" << gated << " fp16_strided=" << half << '\n';
}
void check_pending_graph(int heads, int width, bool ssd, bool wrap, bool nonzero) {
    constexpr int kh = 2, iw = 13;
    const auto options = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    const auto half = options.dtype(tyloi::tensor::kFloat16);
    const int length = wrap ? 160 : 20;
    tyloi::cuda::QsaTqCache cache(wrap ? 256 : 64, heads, kh, width, 3, iw, wrap ? 256 : 32, options, ssd, {},
                                  ssd ? cache_directory : std::string{});
    std::vector<float> source(length * kh * width);
    for (std::size_t i = 0; i < source.size(); ++i)
        source[i] = std::sin(float(i) * .13f) * .04f;
    auto values = ::tyloi::cuda::tensor(source, options).reshape({1, length, kh, width});
    auto q = ::tyloi::cuda::zeros({1, heads, 1, width}, half);
    std::vector<float> query(heads * width, 0.f);
    if (nonzero) {
        for (int i = 0; i < int(query.size()); ++i)
            query[i] = 4.f * std::sin(float(i) * .283f + .7f);
        q.copy_(::tyloi::cuda::tensor(query, options).reshape({1, heads, 1, width}));
        auto rounded = q.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32).contiguous();
        std::copy_n(rounded.data_ptr<float>(), query.size(), query.begin());
    }
    auto v = ::tyloi::cuda::zeros({1, 1, kh, 2 * width}, half).narrow(3, width, width);
    auto raw = ::tyloi::cuda::zeros({1, 1, iw}, options), iq = ::tyloi::cuda::zeros({1, 1, 3, iw}, options);
    auto positions = ::tyloi::cuda::zeros({1, 1}, options.dtype(tyloi::tensor::kInt64));
    auto gate = ::tyloi::cuda::full({1, 1, heads, 2 * width}, 1.5, half).narrow(3, width, width);
    auto destination = ::tyloi::cuda::empty({1, 1, heads * width}, half);
    const auto pool = [&](const auto& x, const auto&) { return ::tyloi::cuda::zeros({1, x.size(1) / 4, iw}, options); };
    tyloi::cuda::DecodeWindow window(mfq_current_cuda_stream());
    int replays = 0;
    const auto append = [&](int start, int count) {
        for (int token = start; token < start + count; ++token) {
            v.copy_(values.narrow(1, token, 1));
            positions.copy_(::tyloi::cuda::tensor(std::vector<int64_t>{token}, options.dtype(tyloi::tensor::kInt64))
                                .reshape({1, 1}));
            if (auto kind = cache.device_graph_kind(1)) {
                if (kind != 1)
                    throw std::runtime_error("QSA block completion changed the single-token graph kind");
                cache.prepare_decode(true);
                if (!window.valid())
                    qsa_test::capture(window, [&] {
                        cache.forward_pending_graph(q, v, v, iq, raw, positions, gate, destination, pool);
                    });
                if (window.segments() != 1)
                    throw std::runtime_error("pending QSA graph retained a host boundary");
                window.run();
                cache.advance_graph(1);
                ++replays;
            } else {
                cache.forward(q, v, v, iq, raw, positions, pool, false, gate, destination);
            }
            auto actual = destination.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32).contiguous();
            double error = 0, energy = 0;
            const double scale = 1. / (1. + std::exp(-1.5));
            for (int h = 0; h < heads; ++h) {
                std::vector<double> weights(token + 1, 1.);
                double denominator = token + 1;
                if (nonzero) {
                    double peak = -1e100;
                    for (int t = 0; t <= token; ++t) {
                        double score = 0;
                        for (int d = 0; d < width; ++d)
                            score += query[h * width + d] * source[(t * kh + h / (heads / kh)) * width + d];
                        weights[t] = score / std::sqrt(double(width));
                        peak = std::max(peak, weights[t]);
                    }
                    denominator = 0;
                    for (auto& weight : weights) {
                        weight = std::exp(weight - peak);
                        denominator += weight;
                    }
                }
                for (int d = 0; d < width; ++d) {
                    double expected = 0;
                    for (int t = 0; t <= token; ++t) {
                        const double x = source[(t * kh + h / (heads / kh)) * width + d];
                        expected += weights[t] * x;
                        energy += weights[t] * x * x * scale * scale / denominator;
                    }
                    expected *= scale / denominator;
                    const double difference = actual.data_ptr<float>()[h * width + d] - expected;
                    error += difference * difference;
                    if (!std::isfinite(difference) || std::abs(difference) > 1e-3)
                        throw std::runtime_error("pending QSA graph differs from causal reference at token " +
                                                 std::to_string(token));
                }
            }
            if (error > 1e-4 * std::max(energy, 1e-30) || cache.position() != token + 1)
                throw std::runtime_error("pending QSA graph changed tail precision or position");
        }
    };
    // One graph handles every phase, including completed blocks and warmups.
    append(0, 11);
    cache.truncate(5);
    append(5, 7);
    // Verification can resize its own small-row arena while this graph is
    // retained. The next ordinary decode must keep its captured addresses.
    cache.reset();
    auto many_q = ::tyloi::cuda::zeros({1, heads, 6, width}, half);
    auto many_raw = ::tyloi::cuda::zeros({1, 6, iw}, options), many_iq = ::tyloi::cuda::zeros({1, 6, 3, iw}, options);
    cache.forward(many_q, values.narrow(1, 0, 6), values.narrow(1, 0, 6), many_iq, many_raw,
                  ::tyloi::cuda::arange(0, 6, positions.options()).reshape({1, 6}), pool);
    append(6, 6);
    cache.reset();
    append(0, 8);
    if (wrap) {
        append(8, 132);
        cache.truncate(129);
        append(129, 7);
    }
    cache.wait();
    std::cerr << "adaptive QSA single-segment graph reuse, archive boundaries, rollback and reset PASS heads=" << heads
              << " width=" << width << " replays=" << replays << '\n';
}
void check_batch_graph(int heads, int width, int bits) {
    constexpr int maximum = 512, kh = 2, iw = 13;
    const auto f = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32),
               h = f.dtype(tyloi::tensor::kFloat16);
    tyloi::cuda::QsaTqCache cache(maximum, heads, kh, width, 3, iw, 64, f, false, bits),
        reference(maximum, heads, kh, width, 3, iw, 64, f, false, bits);
    struct Inputs {
        tyloi::tensor::DenseTensor q, k, v, iq, raw, positions, absolute, gate, out;
    };
    std::map<int, Inputs> inputs;
    std::map<std::pair<int, int>, std::unique_ptr<tyloi::cuda::DecodeWindow>> windows;
    const auto pool = [&](const auto& x, const auto& starts) {
        if (starts.dim() != 3 || starts.size(0) != 3)
            throw std::runtime_error("QSA archive discarded MRoPE axes");
        auto shift = starts.to(tyloi::tensor::kFloat32).sum(0).reshape({1, starts.size(-1), 1}) * .0001;
        return x.reshape({1, x.size(1) / 4, 4, iw}).mean(2) + shift;
    };
    for (int n = 1; n <= 8; ++n) {
        auto& x = inputs[n];
        x.q = ::tyloi::cuda::zeros({1, heads, n, width}, h);
        x.k = ::tyloi::cuda::zeros({1, n, kh, width}, h);
        x.v = ::tyloi::cuda::zeros_like(x.k);
        x.iq = ::tyloi::cuda::zeros({1, n, 3, iw}, f);
        x.raw = ::tyloi::cuda::zeros({1, n, iw}, f);
        x.positions = ::tyloi::cuda::zeros({1, n}, f.dtype(tyloi::tensor::kInt64));
        x.absolute = ::tyloi::cuda::zeros({3, 1, n}, f.dtype(tyloi::tensor::kInt64));
        x.gate = ::tyloi::cuda::full({1, n, heads, width}, .7, h);
        x.out = ::tyloi::cuda::empty({1, n, heads * width}, h);
    }
    int position = 0, replays = 0;
    const auto append = [&](int n, int iteration, bool graph) {
        auto& x = inputs.at(n);
        std::vector<float> k(n * kh * width), v(k.size()), q(n * heads * width), raw(n * iw), iq(n * 3 * iw);
        for (std::size_t i = 0; i < k.size(); ++i) {
            k[i] = .1f * std::sin(float(i + position * kh * width) * .13f + iteration * .07f);
            v[i] = .1f * std::cos(float(i + position * kh * width) * .17f + iteration * .11f);
        }
        for (std::size_t i = 0; i < q.size(); ++i)
            q[i] = std::sin(float(i) * .023f + iteration * .07f);
        for (std::size_t i = 0; i < raw.size(); ++i)
            raw[i] = std::sin(float(i) * .071f + position * .13f);
        for (std::size_t i = 0; i < iq.size(); ++i)
            iq[i] = std::cos(float(i) * .093f + position * .17f);
        x.k.copy_(::tyloi::cuda::tensor(k, f).reshape(x.k.sizes()));
        x.v.copy_(::tyloi::cuda::tensor(v, f).reshape(x.v.sizes()));
        x.q.copy_(::tyloi::cuda::tensor(q, f).reshape(x.q.sizes()));
        x.raw.copy_(::tyloi::cuda::tensor(raw, f).reshape(x.raw.sizes()));
        x.iq.copy_(::tyloi::cuda::tensor(iq, f).reshape(x.iq.sizes()));
        x.positions.copy_(::tyloi::cuda::arange(position, position + n, x.positions.options()).reshape({1, n}));
        for (int axis = 0; axis < 3; ++axis)
            x.absolute.narrow(0, axis, 1).copy_((x.positions + axis * 7).reshape({1, 1, n}));
        auto expected = reference.forward(x.q, x.k, x.v, x.iq, x.raw, x.absolute, pool, false, x.gate)
                            .to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32)
                            .contiguous();
        if (graph && iteration == 6) {
            cache.prepare_decode_tokens(n, true);
            cache.forward_pending_graph(x.q, x.k, x.v, x.iq, x.raw, x.positions, x.gate, x.out, pool, x.absolute);
            graph = false; // Abandon a warmup that already crossed block boundaries.
        }
        if (graph) {
            const int kind = cache.device_graph_kind(n);
            if (!kind)
                throw std::runtime_error("RAM batch graph dispatch was not enabled");
            cache.prepare_decode_tokens(n, true);
            auto& window = windows[{n, kind}];
            if (!window)
                window = std::make_unique<tyloi::cuda::DecodeWindow>(mfq_current_cuda_stream());
            if (!window->valid())
                qsa_test::capture(*window, [&] {
                    cache.forward_pending_graph(x.q, x.k, x.v, x.iq, x.raw, x.positions, x.gate, x.out, pool,
                                                x.absolute);
                });
            if (window->segments() != 1)
                throw std::runtime_error("RAM batch graph retained a CPU boundary");
            window->run();
            cache.advance_graph(n);
            ++replays;
        } else
            cache.forward(x.q, x.k, x.v, x.iq, x.raw, x.absolute, pool, false, x.gate, x.out);
        auto actual = x.out.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32).contiguous();
        double error = 0, energy = 0, maximum_error = 0;
        for (int64_t i = 0; i < actual.numel(); ++i) {
            const double a = actual.data_ptr<float>()[i], b = expected.data_ptr<float>()[i], d = a - b;
            error += d * d;
            energy += b * b;
            maximum_error = std::max(maximum_error, std::abs(d));
        }
        if (!std::isfinite(error) || maximum_error > .002 || error > 5e-4 * std::max(energy, 1e-30))
            throw std::runtime_error("RAM batch graph parity failure: M=" + std::to_string(n) +
                                     " position=" + std::to_string(position) + " max=" + std::to_string(maximum_error) +
                                     " nmse=" + std::to_string(error / std::max(energy, 1e-30)));
        position += n;
        if (cache.position() != position)
            throw std::runtime_error("RAM batch graph changed the token timeline");
    };
    append(3, 0, false);
    for (int i = 0; i < 48; ++i) {
        if (i == 17) {
            position -= 5;
            cache.truncate(position);
            reference.truncate(position);
        }
        if (i == 32) {
            position = 0;
            cache.reset();
            reference.reset();
        }
        append(i % 8 + 1, i + 1, true);
    }
    while (position < maximum)
        append(std::min(8, maximum - position), 49 + position, true);
    if (cache.device_graph_kind(1))
        throw std::runtime_error("RAM graph exceeded its final context position");
    cache.wait();
    reference.wait();
    std::cerr << "adaptive QSA M1..8 single-segment graph parity/phase/warmup/rollback/reset PASS heads=" << heads
              << " width=" << width << " bits=" << bits << " replays=" << replays << '\n';
}

void check_canonical_parity() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    namespace tq = tyloinfer::qsa;
    constexpr int heads = 2, index_width = 13;
    const auto f = tyloi::tensor::TensorOptions{}
                       .device(tyloi::tensor::Device{tyloi::tensor::kCUDA, mfq_current_cuda_device()})
                       .dtype(tyloi::tensor::kFloat32);
    const auto h = f.dtype(tyloi::tensor::kFloat16), bytes = f.dtype(tyloi::tensor::kUInt8);
    const auto checked = [](int error) {
        if (error)
            throw std::runtime_error(cudaGetErrorString(cudaError_t(error)));
    };
    struct FloatDifference {
        int64_t bits = 0;
        double maximum = 0;
    };
    const auto float_difference = [](const float* a, const float* b, int64_t count) {
        FloatDifference result;
        for (int64_t i = 0; i < count; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
                throw std::runtime_error("Nonfinite value in QSA canonical parity measurement");
            uint32_t x, y;
            std::memcpy(&x, a + i, sizeof(x));
            std::memcpy(&y, b + i, sizeof(y));
            result.bits += x != y;
            result.maximum = std::max(result.maximum, std::abs(double(a[i]) - double(b[i])));
        }
        return result;
    };
    int cases = 0;
    int64_t differing_image_pairs = 0, raw_mode_differences = 0;
    const std::array<const char*, 3> labels{"A_m1_finalize", "B_fused_affine8", "C_batch_modes_finalize"};
    std::cout << std::setprecision(9) << "QSA canonical parity input=FP16 canonical=Affine8 heads=" << heads << '\n';
    for (const int width : {128, 256, 257, 512, 1024})
        for (int pattern = 0; pattern < 2; ++pattern) {
            const int padded = width <= 256 ? 256 : width <= 512 ? 512 : 1024, rows = heads * 4 * (padded / 256);
            const int meta = (3 * rows + 3) & ~3, image_bytes = meta + 256 * rows;
            const int64_t elements = int64_t(rows) * 256;
            std::vector<float> input(4 * heads * width), signs(padded);
            for (std::size_t i = 0; i < input.size(); ++i) {
                const float amplitude = pattern ? std::ldexp(1.f, int((i * 7) % 25) - 12) : .37f;
                input[i] = amplitude * std::sin(float(i) * .137f + .31f);
            }
            const auto keys = gpu::tensor(input, f).to(h).reshape({4, heads, width});
            for (std::size_t i = 0; i < input.size(); ++i) {
                const float amplitude = pattern ? std::ldexp(1.f, int((i * 11 + 3) % 25) - 12) : .43f;
                input[i] = amplitude * std::cos(float(i) * .193f + .17f);
            }
            const auto values = gpu::tensor(input, f).to(h).reshape({4, heads, width});
            // The batch append stages FP16 model operands in FP32 without further
            // rounding. Every encoder below sees these same logical input values.
            const auto raw_keys = keys.to(f), raw_values = values.to(f);
            for (int d = 0; d < padded; ++d)
                signs[d] = d % 3 ? 1.f : -1.f;
            const auto ks = gpu::tensor(signs, f);
            for (int d = 0; d < padded; ++d)
                signs[d] = d % 5 ? -1.f : 1.f;
            const auto vs = gpu::tensor(signs, f);
            const auto positions = gpu::arange(4, f.dtype(tyloi::tensor::kInt64));
            for (int phase = 0; phase < 4; ++phase) {
                const auto context = "width=" + std::to_string(width) + " padded=" + std::to_string(padded) +
                                     " pattern=" + (pattern ? "mixed_exponent" : "smooth") +
                                     " seed=" + (phase ? "restored" : "continuous") + " phase=" + std::to_string(phase);
                std::array<tyloi::tensor::DenseTensor, 3> images, destinations;
                for (int i = 0; i < 3; ++i) {
                    images[i] = gpu::zeros({2 * image_bytes}, bytes);
                    destinations[i] = gpu::empty({int64_t(sizeof(tq::TqBlockView))}, bytes);
                    checked(tq::tq_initialize_destinations(images[i].data_ptr<uint8_t>(),
                                                           destinations[i].data_ptr<tq::TqBlockView>(), image_bytes, 1,
                                                           mfq_current_cuda_stream()));
                }
                auto tail_k = gpu::zeros({4, heads, width}, f), tail_v = gpu::zeros_like(tail_k);
                auto tail_i = gpu::zeros({4, index_width}, f);
                auto rotated_k = gpu::zeros({4, heads, padded}, f), rotated_v = gpu::zeros_like(rotated_k);
                auto a_k = gpu::empty({elements}, f), a_v = gpu::empty_like(a_k);
                auto c_k = gpu::empty_like(a_k), c_v = gpu::empty_like(a_k);
                auto pending_k = gpu::empty({elements}, h), pending_v = gpu::empty_like(pending_k);
                auto live_views = gpu::empty({int64_t(sizeof(tq::TqBlockView))}, bytes);
                auto archive = gpu::empty({2 * image_bytes + 8 * index_width}, bytes);
                if (phase) {
                    // Match restore_session: raw FP32 tails cross the host boundary,
                    // then prepare_modes reconstructs the saved token rotations.
                    tail_k.narrow(0, 0, phase).copy_(raw_keys.narrow(0, 0, phase).to(tyloi::tensor::kCPU));
                    tail_v.narrow(0, 0, phase).copy_(raw_values.narrow(0, 0, phase).to(tyloi::tensor::kCPU));
                    checked(tq::tq_prepare_modes(tail_k.data_ptr(), tail_v.data_ptr(), false, ks.data_ptr<float>(),
                                                 vs.data_ptr<float>(), a_k.data_ptr<float>(), a_v.data_ptr<float>(),
                                                 pending_k.data_ptr<uint16_t>(), pending_v.data_ptr<uint16_t>(), phase,
                                                 heads, width, padded, mfq_current_cuda_stream(),
                                                 rotated_k.data_ptr<float>(), rotated_v.data_ptr<float>()));
                }
                for (int token = phase; token < 4; ++token) {
                    checked(tq::tq_append_pending(
                        keys.data_ptr<uint16_t>() + int64_t(token) * heads * width,
                        values.data_ptr<uint16_t>() + int64_t(token) * heads * width,
                        tail_i.data_ptr<float>() + token * index_width, true, true, false,
                        positions.data_ptr<int64_t>() + token, tail_k.data_ptr<float>(), tail_v.data_ptr<float>(),
                        tail_i.data_ptr<float>(), rotated_k.data_ptr<float>(), rotated_v.data_ptr<float>(),
                        ks.data_ptr<float>(), vs.data_ptr<float>(), pending_k.data_ptr<uint16_t>(),
                        pending_v.data_ptr<uint16_t>(), live_views.data_ptr<tq::TqBlockView>(), heads, width, padded,
                        index_width, width, width, mfq_current_cuda_stream(), a_k.data_ptr<float>(),
                        a_v.data_ptr<float>()));
                }
                const auto finalize = [&](const tyloi::tensor::DenseTensor& k, const tyloi::tensor::DenseTensor& v,
                                          int path) {
                    checked(tq::tq_finalize_pending(k.data_ptr<float>(), v.data_ptr<float>(), tail_i.data_ptr<float>(),
                                                    destinations[path].data_ptr<tq::TqBlockView>(),
                                                    live_views.data_ptr<tq::TqBlockView>(),
                                                    positions.data_ptr<int64_t>() + 3, archive.data_ptr<uint8_t>(),
                                                    rows, index_width, 1, mfq_current_cuda_stream(), true));
                };
                finalize(a_k, a_v, 0);
                checked(tq::tq_prepare_affine8(raw_keys.data_ptr(), raw_values.data_ptr(), false, ks.data_ptr<float>(),
                                               vs.data_ptr<float>(), images[1].data_ptr<uint8_t>(),
                                               images[1].data_ptr<uint8_t>() + image_bytes, 4, heads, width, padded,
                                               mfq_current_cuda_stream()));
                checked(tq::tq_prepare_modes(raw_keys.data_ptr(), raw_values.data_ptr(), false, ks.data_ptr<float>(),
                                             vs.data_ptr<float>(), c_k.data_ptr<float>(), c_v.data_ptr<float>(),
                                             nullptr, nullptr, 4, heads, width, padded, mfq_current_cuda_stream()));
                finalize(c_k, c_v, 2);

                auto view_host = gpu::empty({int64_t(3 * sizeof(tq::TqBlockView))}, bytes.device(tyloi::tensor::kCPU));
                for (int i = 0; i < 3; ++i)
                    view_host.data_ptr<tq::TqBlockView>()[i] = {images[i].data_ptr<uint8_t>(),
                                                                images[i].data_ptr<uint8_t>() + image_bytes, 254, 254};
                const auto views = view_host.to(bytes), relative = gpu::zeros({1}, h);
                auto decoded_k = gpu::empty({3, elements}, f), decoded_v = gpu::empty_like(decoded_k);
                checked(tq::tq_decode_modes(views.data_ptr<tq::TqBlockView>(), decoded_k.data_ptr<float>(),
                                            decoded_v.data_ptr<float>(), relative.data_ptr<uint16_t>(), 3, heads,
                                            padded, mfq_current_cuda_stream()));
                const auto decoded_k_host = decoded_k.to(tyloi::tensor::kCPU),
                           decoded_v_host = decoded_v.to(tyloi::tensor::kCPU);
                const std::array<tyloi::tensor::DenseTensor, 2> a_modes{a_k.to(tyloi::tensor::kCPU),
                                                                        a_v.to(tyloi::tensor::kCPU)},
                    c_modes{c_k.to(tyloi::tensor::kCPU), c_v.to(tyloi::tensor::kCPU)};
                const std::array<tyloi::tensor::DenseTensor, 3> encoded{images[0].to(tyloi::tensor::kCPU),
                                                                        images[1].to(tyloi::tensor::kCPU),
                                                                        images[2].to(tyloi::tensor::kCPU)};
                for (int kind = 0; kind < 2; ++kind) {
                    const auto raw =
                        float_difference(a_modes[kind].data_ptr<float>(), c_modes[kind].data_ptr<float>(), elements);
                    raw_mode_differences += raw.bits;
                    if (raw.bits)
                        std::cout << "canonical_raw_modes " << context << " kind=" << (kind ? "V" : "K")
                                  << " pair=A:C elements=" << elements << " differing_float_words=" << raw.bits
                                  << " max_abs=" << raw.maximum << '\n';
                    for (int a = 0; a < 3; ++a)
                        for (int b = a + 1; b < 3; ++b) {
                            const auto* x = encoded[a].data_ptr<uint8_t>() + kind * image_bytes;
                            const auto* y = encoded[b].data_ptr<uint8_t>() + kind * image_bytes;
                            int byte_diff = 0, scale_diff = 0, zero_diff = 0, code_diff = 0, first = -1;
                            for (int at = 0; at < image_bytes; ++at)
                                if (x[at] != y[at]) {
                                    ++byte_diff;
                                    if (first < 0)
                                        first = at;
                                }
                            for (int row = 0; row < rows; ++row) {
                                scale_diff += x[2 * row] != y[2 * row] || x[2 * row + 1] != y[2 * row + 1];
                                zero_diff += x[2 * rows + row] != y[2 * rows + row];
                            }
                            for (int at = meta; at < image_bytes; ++at)
                                code_diff += x[at] != y[at];
                            const auto* decoded = (kind ? decoded_v_host : decoded_k_host).data_ptr<float>();
                            const auto difference =
                                float_difference(decoded + a * elements, decoded + b * elements, elements);
                            differing_image_pairs += byte_diff != 0;
                            if (byte_diff || difference.bits)
                                std::cout << "canonical_images " << context << " kind=" << (kind ? "V" : "K")
                                          << " pair=" << labels[a] << ':' << labels[b] << " bytes=" << image_bytes
                                          << " differing_bytes=" << byte_diff << " scale_rows=" << scale_diff
                                          << " zero_rows=" << zero_diff << " codes=" << code_diff
                                          << " first_byte=" << first
                                          << " decoded_mode_differing_words=" << difference.bits
                                          << " decoded_max_abs=" << difference.maximum << '\n';
                        }
                }
                ++cases;
            }
        }
    if (differing_image_pairs || raw_mode_differences)
        throw std::runtime_error("QSA block encoding depends on append or restore order");
    std::cout << "QSA canonical parity PASS cases=" << cases << '\n';
}

} // namespace qsa_tq_cache_runtime
