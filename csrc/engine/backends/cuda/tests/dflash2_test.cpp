#include "engine/models/dflash2/model.h"
#include "engine/plugins/dflash2/bridge.h"
#include "engine/plugins/loader.h"
#include "engine/models/dflash2/weight_quant.h"
#include "engine/models/common/target_taps.h"
#include "engine/models/causal_model.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/ops/sampling/launch.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/kernels/attention/dflash2/attention.h"
#include "components/ggml/src/ggml-quants.h"
#include "engine/models/source/gguf_source.h"
#include "engine/weights/prepare/gguf_weight.h"
#include "engine/generation/decode.h"
#include "engine/config.h"
#include "engine/memory/budget.h"
#include "engine/state/session/cache.h"
#include "engine/weights/memory.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <bit>
#include <cmath>
#include <climits>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <limits>
#include <nlohmann/json.hpp>

namespace {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <class Body, class Release>
void capture_window(tyloi::cuda::DecodeWindow& window, Body body, Release release) {
    window.prepare_pool();
    auto recording = window.begin_capture();
    while (recording->next()) {
        bool warm = false;
        try {
            body();
            warm = recording->finish();
        } catch (...) {
            const auto failure = std::current_exception();
            if (!recording->retry(failure))
                std::rethrow_exception(failure);
            warm = true;
        }
        if (warm) {
            release();
            recording->release_warm_outputs();
            recording->pause();
            recording->resume();
        }
    }
    recording->complete();
}

void check_draft_inputs() {
    namespace df = tyloi::cuda::dflash2;
    const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
    const auto stream = mfq_current_cuda_stream();
    const auto lease = tyloi::cuda::GraphPoolLease::acquire(context, stream);
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kInt64);
    int cases = 0, replays = 0;
    for (int rows : {1, 3, 8, 33, 257})
        for (int64_t start : {int64_t(-2), int64_t(4096), int64_t(1) << 33}) {
            auto anchor = ::tyloi::cuda::full({1}, int64_t(42), options);
            auto ids = ::tyloi::cuda::full({rows + 2}, int64_t(-7), options),
                 positions = ::tyloi::cuda::full({rows + 2}, int64_t(-9), options);
            const auto run = [&] {
                df::prepare_draft_inputs(anchor.data_ptr<int64_t>(), ids.data_ptr<int64_t>() + 1,
                                         positions.data_ptr<int64_t>() + 1, rows, start, stream);
            };
            const auto compare = [&](int64_t token) {
                auto a = ids.cpu(), b = positions.cpu();
                const auto* x = a.data_ptr<int64_t>();
                const auto* y = b.data_ptr<int64_t>();
                require(x[0] == -7 && x[rows + 1] == -7 && y[0] == -9 && y[rows + 1] == -9,
                        "Draft inputs changed a guard");
                require(x[1] == token, "Draft anchor differs");
                for (int r = 0; r < rows; ++r)
                    require(y[r + 1] == start + r && (r == 0 || x[r + 1] == -7), "Draft positions or mask IDs differ");
            };
            run();
            compare(42);
            ++cases;
            tyloi::cuda::DecodeWindow graph(stream);
            capture_window(graph, run, [] {});
            for (int64_t token : {int64_t(0), int64_t(17), int64_t(248319)}) {
                anchor.copy_(::tyloi::cuda::full({1}, token, options));
                graph.run();
                compare(token);
                ++replays;
            }
        }
    for (int rows : {1, 3, 8, 17})
        for (int width : {1, 31, 32, 257, 5120})
            for (auto type : {::tyloi::kFloat32, ::tyloi::kFloat16, ::tyloi::kBFloat16})
                for (bool masked : {false, true}) {
                    auto host =
                        ::tyloi::cuda::empty({masked ? 1 : rows, width},
                                             ::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kFloat32));
                    for (int64_t i = 0; i < host.numel(); ++i)
                        host.data_ptr<float>()[i] = .31f * std::sin(float(i) * .017f);
                    auto input = host.to(::tyloi::kCUDA, type), saved = input.clone();
                    auto mask = ::tyloi::cuda::empty({width}, host.options());
                    for (int i = 0; i < width; ++i)
                        mask.data_ptr<float>()[i] = .17f * std::cos(float(i) * .021f);
                    mask = mask.to(::tyloi::kCUDA);
                    auto expected = ::tyloi::cuda::empty({rows, width}, mask.options());
                    auto storage = ::tyloi::cuda::full({int64_t(rows) * width + 2}, -12345.f, mask.options());
                    const auto kind = type == ::tyloi::kFloat32   ? df::DraftEmbeddingType::Float32
                                      : type == ::tyloi::kFloat16 ? df::DraftEmbeddingType::Float16
                                                                  : df::DraftEmbeddingType::BFloat16;
                    const auto run = [&] {
                        auto rounded = input.to(::tyloi::kBFloat16).to(::tyloi::kFloat32);
                        if (masked) {
                            expected.narrow(0, 0, 1).copy_(rounded);
                            if (rows > 1)
                                expected.narrow(0, 1, rows - 1)
                                    .copy_(mask.reshape({1, width}).expand({rows - 1, width}));
                        } else
                            expected.copy_(rounded);
                        df::prepare_draft_hidden(input.data_ptr(), kind, masked ? mask.data_ptr<float>() : nullptr,
                                                 storage.data_ptr<float>() + 1, rows, width, stream);
                    };
                    const auto compare = [&] {
                        auto ref = expected.cpu(), out = storage.cpu();
                        const auto* x = out.data_ptr<float>();
                        require(x[0] == -12345.f && x[out.numel() - 1] == -12345.f,
                                "Draft hidden changed an output guard");
                        require(!std::memcmp(ref.data_ptr(), x + 1, ref.nbytes()),
                                "Draft hidden differs from BF16 conversion and mask override");
                    };
                    run();
                    compare();
                    ++cases;
                    if (rows == 8 && width == 257) {
                        tyloi::cuda::DecodeWindow graph(stream);
                        capture_window(graph, run, [] {});
                        for (float factor : {.91f, -.37f, 0.f}) {
                            input.copy_(saved * factor);
                            graph.run();
                            compare();
                            ++replays;
                        }
                    }
                }
    bool rejected = false;
    try {
        df::prepare_draft_inputs(nullptr, nullptr, nullptr, 0, INT64_MAX, stream);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Draft inputs accepted invalid pointers/geometry");
    std::cout << "Draft preparation tails/types/guards cases=" << cases << " changing graph replays=" << replays
              << " PASS\n";
}
void check_dense_target_hidden() {
    using tyloi::models::TargetTaps;
    const tyloi::Device device(tyloi::kCUDA, mfq_current_cuda_device());
    const std::array<std::int64_t, 3> layers{1, 4, 7};
    int cases = 0;
    for (int rows : {1, 3, 17})
        for (auto dtype : {::tyloi::kFloat16, ::tyloi::kFloat32}) {
            const auto options = ::tyloi::TensorOptions().device(device).dtype(::tyloi::kFloat32);
            auto hidden = ::tyloi::cuda::arange(rows * 32, options).reshape({1, rows, 32}).to(dtype);
            require(TargetTaps({}, 1, device).finish(hidden).dense().data_ptr() == hidden.data_ptr(),
                    "Dense target without external draft changed its raw hidden state");
            for (int pass = 0; pass < 2; ++pass) {
                TargetTaps taps(layers, 1, device);
                std::vector<::tyloi::DenseTensor> expected;
                for (int layer = 0; layer < 8; ++layer) {
                    auto value = (hidden.to(::tyloi::kFloat32) + float(layer + pass * 10)).to(dtype);
                    taps.capture(layer, value);
                    if (layer == 1 || layer == 4 || layer == 7)
                        expected.push_back(value.to(::tyloi::kFloat32));
                }
                const auto actual = taps.finish(hidden).dense(), reference = ::tyloi::cuda::cat(expected, -1);
                const auto actual_host = actual.cpu(), reference_host = reference.cpu();
                require(actual.sizes().vec() == std::vector<int64_t>({1, rows, 96}) &&
                            actual.scalar_type() == ::tyloi::kFloat32 &&
                            !std::memcmp(actual_host.data_ptr(), reference_host.data_ptr(), actual.nbytes()),
                        "Dense DFlash2 taps changed layer order, dtype, token rows or request contents");
                ++cases;
            }
            TargetTaps incomplete(layers, 1, device);
            incomplete.capture(1, hidden);
            bool rejected = false;
            try {
                (void)incomplete.finish(hidden);
            } catch (const std::exception&) {
                rejected = true;
            }
            require(rejected, "Dense DFlash2 accepted missing target layers");
            ++cases;
        }
    const auto options = tyloi::TensorOptions().device(device).dtype(tyloi::kFloat32);
    const std::array<std::int64_t, 4> offsets{0, 6, 8, 13};
    const std::array<std::uint8_t, 3> selected{1, 0, 1};
    const auto hidden = tyloi::cuda::arange(13 * 16, options).reshape({1, 13, 16});
    for (std::int64_t tail : {0, 3}) {
        tyloi::models::PackedTargetTaps packed(layers, 2, device, offsets, tail, selected);
        for (const auto layer : layers)
            packed.capture(layer, hidden + float(layer));
        const auto result = packed.finish();
        for (std::size_t lane = 0; lane < selected.size(); ++lane) {
            const auto actual = packed.row(result, lane);
            if (tail && !selected[lane]) {
                require(!actual, "target taps retained an ordinary prompt");
                continue;
            }
            const auto end = offsets[lane + 1];
            const auto count = tail ? std::min(tail, end - offsets[lane]) : end - offsets[lane];
            auto view = hidden.narrow(1, end - count, count).reshape({1, count, 2, 8});
            const auto average = (view.select(2, 0) + view.select(2, 1)) * 0.5;
            std::vector<tyloi::DenseTensor> expected;
            for (const auto layer : layers)
                expected.push_back(average + float(layer));
            const auto reference = tyloi::cuda::cat(expected, -1);
            require(actual.size(1) == count && (actual.dense() - reference).abs().max().item<float>() == 0.f,
                    "packed target taps changed layer features or crossed request boundaries");
        }
        ++cases;
    }
    std::cout << "Dense DFlash2 target taps order/dtype/multiple requests/disabled/missing layers cases=" << cases
              << " PASS\n";
}
void check_weight_quantization() {
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kFloat32);
    int checked = 0;
    const int threads = mfq_get_num_threads();
    for (int columns : {32, 96, 512, 1536})
        for (int rows : {1, 7, 33, 129})
            for (auto dtype : {::tyloi::kFloat32, ::tyloi::kFloat16, ::tyloi::kBFloat16}) {
                auto raw = ::tyloi::cuda::empty({rows, columns}, options);
                for (int i = 0; i < raw.numel(); ++i)
                    raw.data_ptr<float>()[i] = i % 37 == 0 ? 0.f : std::sin(i * .17f) * .2f;
                auto input = raw.to(dtype);
                const auto reference = input.to(::tyloi::kFloat32).contiguous();
                auto expected = ::tyloi::cuda::empty({rows * int64_t(tyloi::gguf::row_bytes(GGML_TYPE_Q8_0, columns))},
                                                     options.dtype(::tyloi::kUInt8));
                quantize_row_q8_0_ref(reference.data_ptr<float>(), static_cast<block_q8_0*>(expected.data_ptr()),
                                      rows * columns);
                for (int count : {1, threads}) {
                    mfq_set_num_threads(count);
                    const auto actual = tyloi::cuda::dflash2::pack_q8_weight_cpu(input);
                    require(actual.nbytes() == expected.nbytes() &&
                                !std::memcmp(actual.data_ptr(), expected.data_ptr(), expected.nbytes()),
                            "Direct row conversion changed standard Q8_0 weight bytes");
                    ++checked;
                }
            }
    mfq_set_num_threads(threads);
    std::cout << "DFlash2 CPU F32/F16/BF16 weight packing independent reference, row tails and thread overrides cases="
              << checked << " PASS\n";
}
void benchmark_weight_quantization(int rows, int columns) {
    require(rows > 0 && columns > 0 && columns % 32 == 0, "weight benchmark geometry differs");
    auto input =
        ::tyloi::cuda::empty({rows, columns}, ::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kBFloat16));
    auto* bits = static_cast<std::uint16_t*>(input.data_ptr());
    for (int64_t i = 0; i < input.numel(); ++i)
        bits[i] = std::uint16_t(0x3d00 + (i % 127));
    const auto before = std::chrono::steady_clock::now();
    const auto floats = input.to(::tyloi::kFloat32).contiguous();
    auto expected = ::tyloi::cuda::empty({rows * int64_t(tyloi::gguf::row_bytes(GGML_TYPE_Q8_0, columns))},
                                         input.options().dtype(::tyloi::kUInt8));
    quantize_row_q8_0_ref(floats.data_ptr<float>(), static_cast<block_q8_0*>(expected.data_ptr()),
                          int64_t(rows) * columns);
    const auto middle = std::chrono::steady_clock::now();
    const auto actual = tyloi::cuda::dflash2::pack_q8_weight_cpu(input);
    const auto after = std::chrono::steady_clock::now();
    require(!std::memcmp(actual.data_ptr(), expected.data_ptr(), actual.nbytes()),
            "Weight benchmark differs from reference bytes");
    std::cout << "dflash_weight_pack rows=" << rows << " K=" << columns << " threads=" << mfq_get_num_threads()
              << " original_ms=" << std::chrono::duration<double, std::milli>(middle - before).count()
              << " row_parallel_ms=" << std::chrono::duration<double, std::milli>(after - middle).count()
              << " byte_exact=1\n";
}
void check_greedy_probability() {
    int cases = 0;
    const auto cpu = ::tyloi::TensorOptions().dtype(::tyloi::kFloat32).device(::tyloi::kCPU);
    for (auto dtype : {::tyloi::kFloat32, ::tyloi::kFloat16, ::tyloi::kBFloat16})
        for (int vocabulary : {1, 17, 4097, 248321}) {
            auto input = ::tyloi::cuda::empty({3, vocabulary}, cpu);
            for (int pass = 0; pass < 3; ++pass) {
                for (int row = 0; row < 3; ++row)
                    for (int token = 0; token < vocabulary; ++token) {
                        float value = pass == 0 ? .2f * std::sin(float(token + row) * .07f) : 0.f;
                        if (pass == 2)
                            value = row == 0 ? -INFINITY : row == 1 ? (token % 3 == 0 ? INFINITY : -2.f) : NAN;
                        input.data_ptr<float>()[int64_t(row) * vocabulary + token] = value;
                    }
                auto device = input.to(dtype).to(::tyloi::kCUDA);
                const auto rounded = device.to(::tyloi::kCPU).to(::tyloi::kFloat32).contiguous();
                const auto result = sample_greedy_probability_cuda(device).cpu().contiguous();
                const auto disabled = ::tyloi::cuda::zeros({1}, device.options().dtype(::tyloi::kInt32));
                const auto ids_only =
                    sample_greedy_probability_cuda(device, {}, disabled.data_ptr<int32_t>()).cpu().contiguous();
                for (int row = 0; row < 3; ++row) {
                    const auto* values = rounded.data_ptr<float>() + int64_t(row) * vocabulary;
                    float maximum = -INFINITY;
                    int best = 0;
                    for (int token = 0; token < vocabulary; ++token)
                        if (values[token] > maximum) {
                            maximum = values[token];
                            best = token;
                        }
                    double mass = 0.;
                    if (maximum == INFINITY)
                        for (int token = 0; token < vocabulary; ++token)
                            mass += values[token] == INFINITY;
                    else if (std::isfinite(maximum))
                        for (int token = 0; token < vocabulary; ++token)
                            if (!std::isnan(values[token]))
                                mass += std::exp(double(values[token]) - maximum);
                    const float expected = mass > 0. ? float(1. / mass) : 0.f;
                    const auto packet = uint64_t(result.data_ptr<int64_t>()[row]);
                    require(int(uint32_t(packet)) == best,
                            "GPU full-softmax greedy probability chose a different token");
                    const auto without_probability = uint64_t(ids_only.data_ptr<int64_t>()[row]);
                    require(
                        uint32_t(without_probability) == uint32_t(packet) &&
                            std::bit_cast<float>(uint32_t(without_probability >> 32)) == -1.f,
                        "conditional greedy probability changed the selected token or missing-probability sentinel");
                    require(std::abs(std::bit_cast<float>(uint32_t(packet >> 32)) - expected) < 2e-6f,
                            "GPU full-softmax greedy probability differs from CPU reference");
                    ++cases;
                }
            }
        }
    std::cout << "GPU greedy token/full-softmax probability dtype/tails/ties/infinities cases=" << cases << " PASS\n";
}
void check_combined_sampling_packet() {
    const auto cpu = ::tyloi::TensorOptions().dtype(::tyloi::kFloat32).device(::tyloi::kCPU);
    constexpr int vocabulary = 4097, k = 64;
    auto host = ::tyloi::cuda::empty({1, vocabulary}, cpu), logits = host.to(::tyloi::kCUDA);
    auto packet = ::tyloi::cuda::full({k + 3}, -12345, logits.options().dtype(::tyloi::kInt64));
    auto output = ::tyloi::cuda::empty({k + 3}, cpu.dtype(::tyloi::kInt64).pinned_memory(true));
    void* packet_output = nullptr;
    TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&packet_output, output.data_ptr(), 0));
    tyloi::cuda::HostBuffer control(2 * sizeof(std::int32_t), true);
    void* mapped = nullptr;
    TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&mapped, control.data(), 0));
    auto* enabled = static_cast<volatile std::int32_t*>(control.data());
    *enabled = 0;
    enabled[1] = 1;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    const auto stream = mfq_current_cuda_stream();
    TYLOINFER_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    (void)sample_top_k_compact_if_cuda(logits, k, static_cast<const volatile std::int32_t*>(mapped),
                                       packet.narrow(0, 1, k).reshape({1, k}));
    (void)sample_greedy_probability_cuda(logits, packet.narrow(0, k + 1, 1),
                                         static_cast<const volatile std::int32_t*>(mapped) + 1);
    sample_publish_packets_cuda(packet, static_cast<int64_t*>(packet_output));
    TYLOINFER_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    TYLOINFER_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
    for (int pass = 0; pass < 4; ++pass) {
        *enabled = pass % 2;
        enabled[1] = (pass == 0 || pass == 3) ? 1 : 0;
        for (int i = 0; i < vocabulary; ++i)
            host.data_ptr<float>()[i] = std::sin(float(i + pass * 37) * .17f);
        logits.copy_(host);
        TYLOINFER_CUDA_CHECK(cudaGraphLaunch(executable, stream));
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto expected = sample_greedy_probability_cuda(logits).cpu();
        const auto actual = uint64_t(output.data_ptr<int64_t>()[k + 1]),
                   reference = uint64_t(expected.data_ptr<int64_t>()[0]);
        require(uint32_t(actual) == uint32_t(reference) &&
                    (enabled[1] ? actual == reference : std::bit_cast<float>(uint32_t(actual >> 32)) == -1.f),
                "Captured greedy packet changed probability or token");
        require(output.data_ptr<int64_t>()[0] == -12345 && output.data_ptr<int64_t>()[k + 2] == -12345,
                "Captured sampling packet wrote outside output views");
        if (*enabled) {
            const auto compact = sample_top_k_compact_cuda(logits, k).cpu();
            require(std::memcmp(output.data_ptr<int64_t>() + 1, compact.data_ptr(), compact.nbytes()) == 0,
                    "Captured compact packet differs from separate top-k");
        } else if (pass == 0)
            require(output.data_ptr<int64_t>()[1] == -12345, "Disabled compact selector overwrote its packet");
    }
    TYLOINFER_CUDA_CHECK(cudaGraphExecDestroy(executable));
    TYLOINFER_CUDA_CHECK(cudaGraphDestroy(graph));
    std::cout << "Combined captured sampling packet/output views/replay controls PASS\n";
}
void check_greedy_packet_export() {
    const auto cpu = ::tyloi::TensorOptions().dtype(::tyloi::kInt64).device(::tyloi::kCPU);
    int cases = 0;
    for (int count : {1, 3, 33, 65, 257}) {
        auto host = ::tyloi::cuda::empty({count}, cpu), packets = host.to(::tyloi::kCUDA);
        auto ids = ::tyloi::cuda::full({count + 2}, -99, packets.options()),
             unmapped = ::tyloi::cuda::empty({count}, packets.options());
        auto published = ::tyloi::cuda::full({count + 2}, -99, cpu.dtype(::tyloi::kInt32).pinned_memory(true));
        auto raw = ::tyloi::cuda::full({count + 2}, -99, cpu.pinned_memory(true));
        void* mapped = nullptr;
        TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&mapped, published.data_ptr(), 0));
        void* raw_mapped = nullptr;
        TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&raw_mapped, raw.data_ptr(), 0));
        const auto stream = mfq_current_cuda_stream();
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t executable = nullptr;
        TYLOINFER_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        sample_export_greedy_ids_cuda(packets, ids.narrow(0, 1, count), static_cast<int32_t*>(mapped) + 1);
        sample_export_greedy_ids_cuda(packets, unmapped);
        sample_publish_packets_cuda(packets, static_cast<int64_t*>(raw_mapped) + 1);
        TYLOINFER_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        TYLOINFER_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
        for (int pass = 0; pass < 4; ++pass) {
            for (int i = 0; i < count; ++i) {
                const auto token = i % 3 == 0 ? 0 : i % 3 == 1 ? 248319 : int32_t(17 + pass + i);
                host.data_ptr<int64_t>()[i] = int64_t((uint64_t(0xff123456u + pass) << 32) | uint32_t(token));
            }
            packets.copy_(host);
            std::fill_n(published.data_ptr<int32_t>(), count + 2, int32_t(-99));
            TYLOINFER_CUDA_CHECK(cudaGraphLaunch(executable, stream));
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto output = ids.cpu(), other = unmapped.cpu();
            require(raw.data_ptr<int64_t>()[0] == -99 && raw.data_ptr<int64_t>()[count + 1] == -99,
                    "mapped raw packet publication wrote outside its view");
            require(output.data_ptr<int64_t>()[0] == -99 && output.data_ptr<int64_t>()[count + 1] == -99 &&
                        published.data_ptr<int32_t>()[0] == -99 && published.data_ptr<int32_t>()[count + 1] == -99,
                    "greedy packet export wrote outside output views");
            for (int i = 0; i < count; ++i) {
                const auto expected = int64_t(uint32_t(host.data_ptr<int64_t>()[i]));
                require(output.data_ptr<int64_t>()[i + 1] == expected && other.data_ptr<int64_t>()[i] == expected &&
                            published.data_ptr<int32_t>()[i + 1] == expected,
                        "greedy packet export changed token or publication");
                require(raw.data_ptr<int64_t>()[i + 1] == host.data_ptr<int64_t>()[i],
                        "mapped packet publication changed the original64bit payload");
                ++cases;
            }
        }
        TYLOINFER_CUDA_CHECK(cudaGraphExecDestroy(executable));
        TYLOINFER_CUDA_CHECK(cudaGraphDestroy(graph));
    }
    std::cout << "Greedy device feedback/mapped publication/changed graph replay/canaries cases=" << cases << " PASS\n";
}
void benchmark_greedy_packet(int vocabulary, int rows) {
    require(vocabulary > 0 && rows > 0, "greedy packet benchmark requires positive dimensions");
    auto host = ::tyloi::cuda::empty({rows, vocabulary},
                                     ::tyloi::TensorOptions().dtype(::tyloi::kFloat32).device(::tyloi::kCPU));
    for (int64_t i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = std::sin(float(i) * .17f);
    auto logits = host.to(::tyloi::kCUDA),
         output = ::tyloi::cuda::empty({rows}, logits.options().dtype(::tyloi::kInt64));
    auto flag = ::tyloi::cuda::zeros({1}, logits.options().dtype(::tyloi::kInt32));
    auto control = ::tyloi::cuda::zeros({1}, host.options().dtype(::tyloi::kInt32).pinned_memory(true));
    const auto stream = mfq_current_cuda_stream();
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    cudaEvent_t begin, end;
    TYLOINFER_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    (void)sample_greedy_probability_cuda(logits, output, flag.data_ptr<int32_t>());
    TYLOINFER_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    TYLOINFER_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
    TYLOINFER_CUDA_CHECK(cudaEventCreate(&begin));
    TYLOINFER_CUDA_CHECK(cudaEventCreate(&end));
    for (int enabled : {1, 0}) {
        control.data_ptr<int32_t>()[0] = enabled;
        flag.copy_(control);
        for (int i = 0; i < 8; ++i)
            TYLOINFER_CUDA_CHECK(cudaGraphLaunch(executable, stream));
        TYLOINFER_CUDA_CHECK(cudaEventRecord(begin, stream));
        for (int i = 0; i < 256; ++i)
            TYLOINFER_CUDA_CHECK(cudaGraphLaunch(executable, stream));
        TYLOINFER_CUDA_CHECK(cudaEventRecord(end, stream));
        TYLOINFER_CUDA_CHECK(cudaEventSynchronize(end));
        float elapsed = 0;
        TYLOINFER_CUDA_CHECK(cudaEventElapsedTime(&elapsed, begin, end));
        std::cout << "greedy_packet rows=" << rows << " vocabulary=" << vocabulary << " probability=" << enabled
                  << " ms=" << elapsed / 256 << '\n';
    }
    TYLOINFER_CUDA_CHECK(cudaEventDestroy(begin));
    TYLOINFER_CUDA_CHECK(cudaEventDestroy(end));
    TYLOINFER_CUDA_CHECK(cudaGraphExecDestroy(executable));
    TYLOINFER_CUDA_CHECK(cudaGraphDestroy(graph));
}
void check_greedy_selector_walk() {
    const auto* api = tyloi::optimizations::dflash2::resolve();
    namespace df = tyloi::cuda::dflash2;
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kFloat32);
    constexpr int vocabulary = 1024;
    int cases = 0;
    for (int rank : {1, 33, 256})
        for (int count : {1, 16, 17, 33, 64})
            for (int rows : {1, 3, 7}) {
                auto table = ::tyloi::cuda::empty({2, vocabulary, rank}, options);
                for (int64_t i = 0; i < table.numel(); ++i)
                    table.data_ptr<float>()[i] = .05f * std::sin(float(i) * .17f);
                const auto books = table.to(::tyloi::kBFloat16).to(::tyloi::kCUDA);
                const auto pred = books.select(0, 0), succ = books.select(0, 1);
                auto compact_host = ::tyloi::cuda::empty({rows, count}, options.dtype(::tyloi::kInt64));
                auto compact = compact_host.to(::tyloi::kCUDA);
                auto hidden_host = ::tyloi::cuda::empty({rows, rank}, options), hidden = hidden_host.to(::tyloi::kCUDA);
                auto anchor_host = ::tyloi::cuda::empty({1}, options.dtype(::tyloi::kInt64)),
                     anchor = anchor_host.to(::tyloi::kCUDA);
                auto staged = ::tyloi::cuda::empty({rows, count, rank}, books.options()),
                     selected = ::tyloi::cuda::empty({rows}, anchor.options());
                auto edges = ::tyloi::cuda::empty({1 + (rows - 1) * count, count}, anchor.options());
                auto plugin_edges = ::tyloi::cuda::empty({1 + (rows - 1) * count, count}, anchor.options());
                auto plugin_walk = ::tyloi::cuda::empty({rows}, anchor.options());
                auto window = ::tyloi::cuda::empty({rows + 1}, anchor.options());
                for (bool packed : {false, true})
                    for (bool probability : {false, true}) {
                        cudaGraph_t graph = nullptr;
                        cudaGraphExec_t executable = nullptr;
                        const auto stream = mfq_current_cuda_stream();
                        TYLOINFER_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                        const auto* before = static_cast<const uint16_t*>(pred.data_ptr());
                        const auto* after = static_cast<const uint16_t*>(packed ? staged.data_ptr() : succ.data_ptr());
                        const auto launch = [&](uint32_t mode, int64_t* output) {
                            const TyloInferDFlash2BlockV1 block{compact.data_ptr<int64_t>(),
                                                                anchor.data_ptr<int64_t>(),
                                                                before,
                                                                after,
                                                                hidden.data_ptr<float>(),
                                                                output,
                                                                stream,
                                                                rows,
                                                                count,
                                                                rank,
                                                                vocabulary,
                                                                packed,
                                                                mode};
                            char error[256]{};
                            require(api->select_cuda(&block, error, sizeof(error)) == 1,
                                    "DFlash2 plugin launch rejected");
                        };
                        df::selector_greedy_walk(compact.data_ptr<int64_t>(), rows, count, anchor.data_ptr<int64_t>(),
                                                 before, after, hidden.data_ptr<float>(), selected.data_ptr<int64_t>(),
                                                 rank, vocabulary, stream, packed, probability);
                        df::selector_edges(compact.data_ptr<int64_t>(), rows, count, anchor.data_ptr<int64_t>(), before,
                                           after, hidden.data_ptr<float>(), edges.data_ptr<int64_t>(), rank, vocabulary,
                                           stream, packed);
                        if (api) {
                            launch(TYLOINFER_DFLASH2_CONFIDENCE, plugin_walk.data_ptr<int64_t>());
                            launch(TYLOINFER_DFLASH2_WINDOW, window.data_ptr<int64_t>());
                            launch(TYLOINFER_DFLASH2_EDGES, plugin_edges.data_ptr<int64_t>());
                        }
                        TYLOINFER_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                        TYLOINFER_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
                        for (int pass = 0; pass < 3; ++pass) {
                            anchor_host.data_ptr<int64_t>()[0] = pass == 2 ? vocabulary : 17;
                            for (int64_t i = 0; i < hidden_host.numel(); ++i)
                                hidden_host.data_ptr<float>()[i] = pass == 1 ? 0.f : .1f * std::cos(float(i) * .13f);
                            std::vector<int64_t> ids(rows * count);
                            for (int row = 0; row < rows; ++row)
                                for (int c = 0; c < count; ++c) {
                                    const int token = (c * 13 + row * 17 + 7 + pass * 19) % vocabulary;
                                    const float score = pass == 1 ? 0.f : .2f * std::sin(float(c + row * count) * .37f);
                                    uint32_t bits;
                                    std::memcpy(&bits, &score, sizeof(bits));
                                    const auto at = row * count + c;
                                    compact_host.data_ptr<int64_t>()[at] =
                                        int64_t((uint64_t(bits) << 32) | uint32_t(token));
                                    ids[at] = token;
                                }
                            if (pass == 2)
                                compact_host.data_ptr<int64_t>()[0] = int64_t(uint64_t(0xffffffffu));
                            compact.copy_(compact_host);
                            hidden.copy_(hidden_host);
                            anchor.copy_(anchor_host);
                            if (packed)
                                staged.copy_(succ.index_select(0, ::tyloi::cuda::tensor(
                                                                      ids, anchor.options().device(::tyloi::kCPU))
                                                                      .to(::tyloi::kCUDA))
                                                 .reshape({rows, count, rank}));
                            TYLOINFER_CUDA_CHECK(cudaGraphLaunch(executable, stream));
                            const auto actual = selected.cpu();
                            auto previous = anchor.clone();
                            const auto transitions = edges.cpu();
                            if (api) {
                                const auto optimized = plugin_edges.cpu();
                                require(
                                    !std::memcmp(optimized.data_ptr(), transitions.data_ptr(), transitions.nbytes()),
                                    "DFlash2 plugin changed conditional edge scores");
                                if (probability) {
                                    const auto walk = plugin_walk.cpu();
                                    require(!std::memcmp(walk.data_ptr(), actual.data_ptr(), actual.nbytes()),
                                            "DFlash2 plugin changed greedy confidence");
                                }
                            }
                            const auto ids_with_anchor = api ? window.cpu() : ::tyloi::DenseTensor{};
                            if (api)
                                require(ids_with_anchor.data_ptr<int64_t>()[0] == anchor_host.data_ptr<int64_t>()[0],
                                        "DFlash2 fused window lost its anchor");
                            int edge_row = 0;
                            if (pass == 2)
                                require(transitions.data_ptr<int64_t>()[0] == -1,
                                        "invalid predecessor must invalidate its edges");
                            for (int row = 0; row < rows; ++row) {
                                auto logits = ::tyloi::cuda::full({vocabulary}, -std::numeric_limits<float>::infinity(),
                                                                  hidden.options());
                                df::selector_logits(
                                    compact.data_ptr<int64_t>() + row * count, count, previous.data_ptr<int64_t>(),
                                    static_cast<const uint16_t*>(pred.data_ptr()),
                                    static_cast<const uint16_t*>(packed ? staged.data_ptr() : succ.data_ptr()) +
                                        (packed ? int64_t(row) * count * rank : 0),
                                    hidden.data_ptr<float>() + int64_t(row) * rank, logits.data_ptr<float>(), rank,
                                    vocabulary, stream, packed);
                                const auto scores = logits.cpu();
                                int64_t best = 0;
                                float value = -std::numeric_limits<float>::infinity();
                                for (int token = 0; token < vocabulary; ++token)
                                    if (scores.data_ptr<float>()[token] > value) {
                                        best = token;
                                        value = scores.data_ptr<float>()[token];
                                    }
                                if (api)
                                    require(ids_with_anchor.data_ptr<int64_t>()[row + 1] == best,
                                            "DFlash2 fused window differs from sequential selection");
                                if (pass != 2) {
                                    int next_row = 0;
                                    for (int c = 0; c < count; ++c) {
                                        const auto token = ids[row * count + c];
                                        const auto word =
                                            uint64_t(transitions.data_ptr<int64_t>()[edge_row * count + c]);
                                        require(uint32_t(word) == uint32_t(token) &&
                                                    uint32_t(word >> 32) ==
                                                        std::bit_cast<uint32_t>(scores.data_ptr<float>()[token]),
                                                "conditional candidate differs from sequential selector");
                                        if (token == best)
                                            next_row = 1 + row * count + c;
                                    }
                                    edge_row = next_row;
                                }
                                const auto packet = uint64_t(actual.data_ptr<int64_t>()[row]);
                                require(int64_t(uint32_t(packet)) == best,
                                        "DFlash2 GPU greedy walk differs from sequential dense selector or vocabulary "
                                        "tie rule");
                                if (probability) {
                                    double mass = 0.;
                                    if (std::isfinite(value))
                                        for (int token = 0; token < vocabulary; ++token)
                                            mass += std::exp(double(scores.data_ptr<float>()[token]) - value);
                                    const float expected = mass > 0. ? float(1. / mass) : 0.f;
                                    const float reported = std::bit_cast<float>(uint32_t(packet >> 32));
                                    require(std::abs(reported - expected) < 2e-6f,
                                            "DFlash2 greedy confidence differs from full selector softmax");
                                } else
                                    require(packet == uint64_t(best),
                                            "disabled DFlash2 confidence changed token packet");
                                auto next = ::tyloi::cuda::tensor(std::vector<int64_t>{best}, anchor_host.options());
                                previous.copy_(next);
                            }
                            ++cases;
                        }
                        TYLOINFER_CUDA_CHECK(cudaGraphExecDestroy(executable));
                        TYLOINFER_CUDA_CHECK(cudaGraphDestroy(graph));
                    }
            }
    std::cout << "DFlash2 GPU greedy walk exact sequential reference/ties/invalid IDs/changing graphs cases=" << cases
              << " PASS\n";
}
float bf16(float value) {
    auto bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fff + ((bits >> 16) & 1);
    return std::bit_cast<float>(bits & 0xffff0000u);
}
::tyloi::DenseTensor pattern(std::vector<int64_t> shape, float phase = 0) {
    auto x = ::tyloi::cuda::empty(shape, ::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kFloat32));
    for (int64_t i = 0; i < x.numel(); ++i)
        x.data_ptr<float>()[i] = std::sin(float(i) * .13f + phase) * .35f;
    return x;
}
void check_mapped_selector(bool staged = false) {
    using namespace tyloi::cuda;
    using namespace tyloi::cuda::dflash2;
    int capable = 0;
    if (!staged) {
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&capable, cudaDevAttrCanMapHostMemory, 0));
        if (!capable) {
            std::cout << "DFlash2 mapped selector skipped: host mapping unavailable\n";
            return;
        }
    }
    const auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    int checked = 0;
    for (int rank : {1, 33, 256})
        for (int count : {1, 16, 64}) {
            constexpr int vocab = 1024;
            auto source = pattern({2, vocab, rank}).to(::tyloi::kBFloat16);
            tyloi::DenseTensor pinned;
            void* alias = nullptr;
            if (!staged) {
                pinned = ::tyloi::cuda::empty(source.sizes(), source.options().pinned_memory(true));
                pinned.copy_(source);
                TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&alias, pinned.data_ptr(), 0));
            }
            const auto* mapped = static_cast<const std::uint16_t*>(alias);
            auto resident = source.to(::tyloi::kCUDA), hidden = pattern({rank}, .7f).to(::tyloi::kCUDA);
            auto staged_host = ::tyloi::cuda::empty({count, rank}, source.options()),
                 staged_device = staged_host.to(::tyloi::kCUDA);
            auto compact_host = ::tyloi::cuda::empty({count}, source.options().dtype(::tyloi::kInt64));
            for (int i = 0; i < count; ++i) {
                const auto score = std::bit_cast<std::uint32_t>(float(i) * .01f);
                compact_host.data_ptr<std::int64_t>()[i] =
                    std::int64_t((std::uint64_t(score) << 32) | std::uint32_t((i * 13 + 7) % vocab));
            }
            auto compact = compact_host.to(::tyloi::kCUDA), previous = ::tyloi::cuda::zeros({1}, compact.options());
            auto actual = ::tyloi::cuda::full({vocab}, -INFINITY, hidden.options()),
                 expected = ::tyloi::cuda::empty_like(actual);
            const auto launch = [&](const std::uint16_t* pre, const std::uint16_t* post, tyloi::DenseTensor& out,
                                    bool compact_successor = false) {
                selector_logits(compact.data_ptr<std::int64_t>(), count, previous.data_ptr<std::int64_t>(), pre, post,
                                hidden.data_ptr<float>(), out.data_ptr<float>(), rank, vocab, stream,
                                compact_successor);
            };
            const auto* gpu = static_cast<const std::uint16_t*>(resident.data_ptr());
            Graph graph;
            graph.capture_begin();
            if (staged)
                launch(gpu, static_cast<const std::uint16_t*>(staged_device.data_ptr()), actual, true);
            else
                launch(mapped, mapped + vocab * rank, actual);
            graph.capture_end();
            for (int prev : {0, 17, vocab - 1}) {
                for (int i = 0; i < count; ++i) {
                    const auto score = std::bit_cast<std::uint32_t>(float(i) * .01f);
                    int token = (i * 13 + prev + 7) % vocab;
                    if (staged && prev == 17 && i == 0)
                        token = -1;
                    if (staged && prev == vocab - 1 && i == count - 1)
                        token = vocab;
                    compact_host.data_ptr<int64_t>()[i] = int64_t((uint64_t(score) << 32) | uint32_t(token));
                    auto* row = static_cast<std::uint16_t*>(staged_host.data_ptr()) + i * rank;
                    if (token >= 0 && token < vocab)
                        std::memcpy(row, static_cast<const std::uint16_t*>(source.data_ptr()) + (vocab + token) * rank,
                                    rank * sizeof(std::uint16_t));
                    else
                        std::memset(row, 0, rank * sizeof(std::uint16_t));
                }
                compact.copy_(compact_host);
                if (staged)
                    staged_device.copy_(staged_host);
                previous.fill_(prev);
                actual.fill_(-INFINITY);
                expected.fill_(-INFINITY);
                graph.replay();
                launch(gpu, gpu + vocab * rank, expected);
                const auto a = actual.cpu(), b = expected.cpu();
                require(!std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()),
                        "DFlash2 alternate codebook storage changed selector logits");
                ++checked;
            }
        }
    std::cout << "DFlash2 " << (staged ? "staged" : "mapped") << " selector exact changing graph cases=" << checked
              << " PASS\n";
}
void check_pointwise_q8() {
    using namespace tyloi::cuda::dflash2;
    const auto context = tyloi::cuda::default_context();
    const auto stream = mfq_current_cuda_stream();
    const auto bits = [](const ::tyloi::DenseTensor& a, const ::tyloi::DenseTensor& b) {
        const auto x = a.cpu(), y = b.cpu();
        return x.nbytes() == y.nbytes() && !std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes());
    };
    for (int rows : {1, 3, 8})
        for (int width : {32, 96, 512, 2560}) {
            const int padded = (width + 511) / 512 * 512, group = 16;
            auto x = pattern({rows, width}).to(::tyloi::kCUDA), up = pattern({rows, width}, .7f).to(::tyloi::kCUDA);
            auto dynamic = pattern({rows, 4 * (width / group)}, .2f).to(::tyloi::kCUDA),
                 base = pattern({4 * width}, .9f).to(::tyloi::kCUDA);
            auto residual = pattern({rows, width}, .3f).to(::tyloi::kCUDA);
            auto expected = ::tyloi::cuda::empty_like(x), actual = ::tyloi::cuda::empty_like(x);
            auto expected_codes = ::tyloi::cuda::empty({8 * padded}, x.options().dtype(::tyloi::kUInt8)),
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
                    x.copy_(pattern({rows, width}, scale).to(::tyloi::kCUDA) * scale);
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
void pointwise_benchmark(bool fused) {
    using namespace tyloi::cuda::dflash2;
    constexpr int rows = 8, width = 2560, intermediate = 7680, group = 16, repetitions = 64;
    const auto context = tyloi::cuda::default_context();
    const auto stream = mfq_current_cuda_stream();
    auto x = pattern({rows, width}).to(::tyloi::kCUDA),
         dynamic = pattern({rows, 4 * (width / group)}).to(::tyloi::kCUDA);
    auto base = pattern({4 * width}).to(::tyloi::kCUDA), conv = ::tyloi::cuda::empty_like(x);
    auto gate = pattern({rows, intermediate}).to(::tyloi::kCUDA),
         up = pattern({rows, intermediate}, .3f).to(::tyloi::kCUDA), activated = ::tyloi::cuda::empty_like(gate);
    auto codes = ::tyloi::cuda::empty({8 * intermediate}, x.options().dtype(::tyloi::kUInt8)),
         scales = ::tyloi::cuda::empty({8 * (intermediate / 32)}, x.options());
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    TYLOINFER_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int r = 0; r < repetitions; ++r) {
        for (int i = 0; i < 2; ++i) {
            if (fused)
                convolution_q8(x.data_ptr<float>(), dynamic.data_ptr<float>(), base.data_ptr<float>(), nullptr,
                               conv.data_ptr<float>(), codes.data_ptr(), scales.data_ptr<float>(), rows, width, group,
                               false, stream);
            else {
                convolution(x.data_ptr<float>(), dynamic.data_ptr<float>(), base.data_ptr<float>(), nullptr,
                            conv.data_ptr<float>(), rows, width, group, false, stream);
                q8_quantize(conv.data_ptr<float>(), codes.data_ptr(), scales.data_ptr<float>(), rows, width, stream);
            }
        }
        if (fused)
            swiglu_float_q8(gate.data_ptr<float>(), up.data_ptr<float>(), activated.data_ptr<float>(), codes.data_ptr(),
                            scales.data_ptr<float>(), rows, intermediate, stream);
        else {
            swiglu_float(gate.data_ptr<float>(), up.data_ptr<float>(), activated.data_ptr<float>(), gate.numel(),
                         stream);
            q8_quantize(activated.data_ptr<float>(), codes.data_ptr(), scales.data_ptr<float>(), rows, intermediate,
                        stream);
        }
    }
    TYLOINFER_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    TYLOINFER_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
    for (int warm = 0; warm < 8; ++warm)
        TYLOINFER_CUDA_CHECK(cudaGraphLaunch(executable, stream));
    cudaEvent_t begin, end;
    TYLOINFER_CUDA_CHECK(cudaEventCreate(&begin));
    TYLOINFER_CUDA_CHECK(cudaEventCreate(&end));
    std::vector<float> samples(7);
    for (auto& sample : samples) {
        TYLOINFER_CUDA_CHECK(cudaEventRecord(begin, stream));
        TYLOINFER_CUDA_CHECK(cudaGraphLaunch(executable, stream));
        TYLOINFER_CUDA_CHECK(cudaEventRecord(end, stream));
        TYLOINFER_CUDA_CHECK(cudaEventSynchronize(end));
        TYLOINFER_CUDA_CHECK(cudaEventElapsedTime(&sample, begin, end));
    }
    std::sort(samples.begin(), samples.end());
    std::cout << "DFlash2 pointwise fused=" << fused << " layer_us=" << samples[3] * 1000 / repetitions
              << " median7=1\n";
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    cudaGraphExecDestroy(executable);
    cudaGraphDestroy(graph);
}
void check_device_enqueue() {
    using namespace tyloi::cuda;
    const auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    const auto lease = GraphPoolLease::acquire(context, stream);
    auto input = ::tyloi::cuda::full({32}, 1, ::tyloi::TensorOptions().device(::tyloi::kCUDA));
    ::tyloi::DenseTensor output;
    DecodeWindow pure(stream);
    capture_window(pure, [&] { output = input + 2; }, [&] { output = {}; });
    for (int value : {1, 3, 7}) {
        input.fill_(value);
        require(pure.enqueue_if_device_only(), "pure GPU window did not enqueue asynchronously");
        require(output.cpu().data_ptr<float>()[0] == value + 2,
                "asynchronous graph returned stale activation contents");
    }
    int notifications = 0;
    DecodeWindow host(stream);
    capture_window(
        host,
        [&] {
            output = input + 3;
            host.enroll({&notifications, [] {}, [&] { ++notifications; }, [] {}, [] {}});
        },
        [&] { output = {}; });
    const int before = notifications;
    require(!host.enqueue_if_device_only() && notifications == before,
            "asynchronous enqueue discarded required host tasks");
    host.run();
    require(notifications == before + 1, "host window failed after declining asynchronous enqueue");
    std::cout << "Pure-device graph asynchronous enqueue + host-task fallback PASS\n";
}
void check_rotary_table() {
    using namespace tyloi::cuda::dflash2;
    const auto context = tyloi::cuda::default_context();
    const auto stream = mfq_current_cuda_stream();
    int cases = 0;
    for (int dimension : {6, 64, 128, 512})
        for (int rows : {1, 4, 8})
            for (int heads : {1, 8, 32}) {
                auto x = pattern({rows, heads, dimension}, .3f).to(::tyloi::kCUDA);
                auto norm = pattern({dimension}, .7f).to(::tyloi::kCUDA) + 1;
                auto positions =
                    ::tyloi::cuda::arange(rows, ::tyloi::TensorOptions().dtype(::tyloi::kInt64)).to(::tyloi::kCUDA) +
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
void rotary_benchmark() {
    using namespace tyloi::cuda;
    using namespace tyloi::cuda::dflash2;
    const auto context = default_context();
    constexpr int rows = 8, dimension = 128, layers = 5, replays = 64;
    auto x = pattern({rows, 32, dimension}, .3f).to(::tyloi::kCUDA),
         key = pattern({rows, 8, dimension}, .5f).to(::tyloi::kCUDA);
    auto norm = pattern({dimension}, .7f).to(::tyloi::kCUDA) + 1;
    auto positions =
        ::tyloi::cuda::arange(rows, ::tyloi::TensorOptions().dtype(::tyloi::kInt64)).to(::tyloi::kCUDA) + 4096;
    auto table = ::tyloi::cuda::empty({rows, dimension}, x.options()), output = ::tyloi::cuda::empty_like(x),
         kout = ::tyloi::cuda::empty_like(key);
    const auto stream = mfq_current_cuda_stream();
    context->begin_graph_pool(stream);
    struct Release {
        std::shared_ptr<Context> context;
        cudaStream_t stream;
        ~Release() { context->end_graph_pool(stream); }
    } release{context, stream};
    for (bool tabled : {false, true}) {
        const auto launch = [&] {
            if (tabled)
                rotary_table(positions.data_ptr<int64_t>(), table.data_ptr<float>(), rows, dimension, 10000.f, stream);
            for (int i = 0; i < layers; ++i) {
                if (tabled) {
                    norm_rope_tabled(x.data_ptr<float>(), norm.data_ptr<float>(), table.data_ptr<float>(),
                                     output.data_ptr<float>(), rows, 32, dimension, 1e-6f, stream);
                    norm_rope_tabled(key.data_ptr<float>(), norm.data_ptr<float>(), table.data_ptr<float>(),
                                     kout.data_ptr<float>(), rows, 8, dimension, 1e-6f, stream);
                } else {
                    norm_rope(x.data_ptr<float>(), norm.data_ptr<float>(), positions.data_ptr<int64_t>(),
                              output.data_ptr<float>(), rows, 32, dimension, 10000.f, 1e-6f, stream);
                    norm_rope(key.data_ptr<float>(), norm.data_ptr<float>(), positions.data_ptr<int64_t>(),
                              kout.data_ptr<float>(), rows, 8, dimension, 10000.f, 1e-6f, stream);
                }
            }
        };
        launch();
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
        Graph graph;
        graph.capture_begin_shared();
        launch();
        graph.capture_end();
        for (int i = 0; i < 16; ++i)
            graph.replay();
        Event begin(0), end(0);
        begin.record(stream);
        for (int i = 0; i < replays; ++i)
            graph.replay();
        end.record(stream);
        end.synchronize();
        float ms = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaEventElapsedTime(&ms, begin.get(), end.get()));
        std::cout << "DFlash2 RoPE tabled=" << tabled << " five_layers_us=" << ms * 1000 / replays << " rows=" << rows
                  << "\n";
    }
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
                    auto key = pattern({rows, heads, dimension}, .1f).to(::tyloi::kCUDA),
                         value = pattern({rows, heads, dimension}, .7f).to(::tyloi::kCUDA);
                    auto norm = pattern({dimension}, 1.1f).to(::tyloi::kCUDA), rotated = ::tyloi::cuda::empty_like(key);
                    auto positions = ::tyloi::cuda::arange(rows, key.options().dtype(::tyloi::kInt64));
                    auto table = ::tyloi::cuda::empty({rows, dimension}, key.options());
                    auto actual_k = ::tyloi::cuda::empty(
                             {window, heads, dimension},
                             key.options().dtype(compact ? ::tyloi::kBFloat16 : ::tyloi::kFloat32)),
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
                                positions.narrow(0, 0, live).remainder(double(window)).to(::tyloi::kInt64);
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
                        k = k.to(::tyloi::kBFloat16).to(::tyloi::kFloat32);
                        v = v.to(::tyloi::kBFloat16).to(::tyloi::kFloat32);
                    }
                    auto gq = q.to(::tyloi::kCUDA),
                         gk = k.to(compact ? ::tyloi::kBFloat16 : ::tyloi::kFloat32).to(::tyloi::kCUDA),
                         gv = v.to(compact ? ::tyloi::kBFloat16 : ::tyloi::kFloat32).to(::tyloi::kCUDA),
                         gbk = bk.to(::tyloi::kCUDA), gbv = bv.to(::tyloi::kCUDA);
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
                                auto float_k = gk.to(::tyloi::kFloat32), float_v = gv.to(::tyloi::kFloat32),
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
            auto gx = x.to(::tyloi::kCUDA), gw = weight.to(::tyloi::kCUDA), normalized = ::tyloi::cuda::empty_like(gx);
            auto codes = ::tyloi::cuda::empty({8 * padded}, gx.options().dtype(::tyloi::kUInt8)),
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
void normalization_benchmark(bool fused) {
    using namespace tyloi::cuda;
    using namespace tyloi::cuda::dflash2;
    const auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    context->begin_graph_pool(stream);
    struct Release {
        std::shared_ptr<Context> c;
        cudaStream_t s;
        ~Release() { c->end_graph_pool(s); }
    } release{context, stream};
    for (int rows : {1, 4, 8}) {
        constexpr int width = 2560;
        auto input = pattern({rows, width}, .1f).to(::tyloi::kCUDA);
        auto weight = pattern({width}, .3f).to(::tyloi::kCUDA), output = ::tyloi::cuda::empty_like(input);
        auto codes = ::tyloi::cuda::empty({8 * width}, input.options().dtype(::tyloi::kUInt8)),
             scales = ::tyloi::cuda::empty({8 * (width / 32)}, input.options());
        const auto launch = [&] {
            if (fused)
                rms_norm_q8(input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(),
                            codes.data_ptr(), scales.data_ptr<float>(), rows, width, 1e-6f, stream);
            else {
                rms_norm(input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(), rows, width,
                         1e-6f, stream);
                q8_quantize(output.data_ptr<float>(), codes.data_ptr(), scales.data_ptr<float>(), rows, width, stream);
            }
        };
        launch();
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
        Graph graph;
        graph.capture_begin_shared();
        launch();
        graph.capture_end();
        for (int i = 0; i < 16; ++i)
            graph.replay();
        Event begin(0), end(0);
        begin.record(stream);
        for (int i = 0; i < 128; ++i)
            graph.replay();
        end.record(stream);
        end.synchronize();
        float ms = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaEventElapsedTime(&ms, begin.get(), end.get()));
        std::cout << "DFlash2 RMS+Q8 fused=" << fused << " M=" << rows << " us=" << ms * 1000 / 128
                  << " width=" << width << "\n";
    }
}
void context_attention_benchmark(int mode, int layers, int rows, int committed, int heads, int kv_heads, int dimension,
                                 int window) {
    using namespace tyloi::cuda;
    using namespace tyloi::cuda::dflash2;
    require((mode == 0 || mode == 16 || mode == 32) && layers > 0 && rows > 0 && rows <= 8 && committed > 0 &&
                committed <= window && heads > 0 && kv_heads > 0 && heads % kv_heads == 0 && dimension > 0 &&
                dimension <= 512 && dimension % 2 == 0,
            "Context/attention benchmark geometry invalid");
    const auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    context->begin_graph_pool(stream);
    struct Release {
        std::shared_ptr<Context> c;
        cudaStream_t s;
        ~Release() { c->end_graph_pool(s); }
    } release{context, stream};
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
    auto positions = ::tyloi::cuda::arange(int64_t(4096 - committed), int64_t(4096), options.dtype(::tyloi::kInt64));
    auto slots = positions.remainder(double(window)).to(::tyloi::kInt64),
         table = ::tyloi::cuda::empty({committed, dimension}, options);
    rotary_table(positions.data_ptr<int64_t>(), table.data_ptr<float>(), committed, dimension, 10000.f, stream);
    struct Layer {
        ::tyloi::DenseTensor key, value, query, bk, bv, norm, input_k, input_v, rotated, partial, output, reference;
    };
    std::vector<Layer> blocks;
    for (int l = 0; l < layers; ++l) {
        Layer b;
        const auto dtype = mode == 16 ? ::tyloi::kBFloat16 : ::tyloi::kFloat32;
        b.key = pattern({window, kv_heads, dimension}, l * .1f).to(::tyloi::kBFloat16).to(dtype).to(::tyloi::kCUDA);
        b.value =
            pattern({window, kv_heads, dimension}, .7f + l * .1f).to(::tyloi::kBFloat16).to(dtype).to(::tyloi::kCUDA);
        b.query = pattern({rows, heads, dimension}, .3f + l * .1f).to(::tyloi::kCUDA);
        b.bk = pattern({rows, kv_heads, dimension}, .5f + l * .1f).to(::tyloi::kCUDA);
        b.bv = pattern({rows, kv_heads, dimension}, .9f + l * .1f).to(::tyloi::kCUDA);
        b.norm = pattern({dimension}, 1.1f + l * .1f).to(::tyloi::kCUDA);
        b.input_k = pattern({committed, kv_heads, dimension}, .2f + l * .1f)
                        .to(::tyloi::kBFloat16)
                        .to(::tyloi::kFloat32)
                        .to(::tyloi::kCUDA);
        b.input_v = pattern({committed, kv_heads, dimension}, .8f + l * .1f)
                        .to(::tyloi::kBFloat16)
                        .to(::tyloi::kFloat32)
                        .to(::tyloi::kCUDA);
        b.rotated = ::tyloi::cuda::empty_like(b.input_k);
        b.partial = ::tyloi::cuda::empty({(window - 1 + rows + 127) / 128, rows, heads, dimension + 2}, options);
        b.output = ::tyloi::cuda::empty_like(b.query);
        b.reference = ::tyloi::cuda::empty_like(b.output);
        // Independent existing F32 context path, outside timed execution.
        auto k = b.key.to(::tyloi::kFloat32), v = b.value.to(::tyloi::kFloat32);
        norm_rope_tabled(b.input_k.data_ptr<float>(), b.norm.data_ptr<float>(), table.data_ptr<float>(),
                         b.rotated.data_ptr<float>(), committed, kv_heads, dimension, 1e-6f, stream);
        k.index_copy_(0, slots, b.rotated);
        v.index_copy_(0, slots, b.input_v);
        attention(b.query.data_ptr<float>(), k.data_ptr(), v.data_ptr(), b.bk.data_ptr<float>(), b.bv.data_ptr<float>(),
                  b.partial.data_ptr<float>(), b.reference.data_ptr<float>(), rows, heads, kv_heads, dimension, window,
                  4096, stream);
        blocks.push_back(std::move(b));
    }
    const auto launch = [&] {
        for (auto& b : blocks) {
            if (mode == 0) {
                norm_rope_tabled(b.input_k.data_ptr<float>(), b.norm.data_ptr<float>(), table.data_ptr<float>(),
                                 b.rotated.data_ptr<float>(), committed, kv_heads, dimension, 1e-6f, stream);
                b.key.index_copy_(0, slots, b.rotated);
                b.value.index_copy_(0, slots, b.input_v);
            } else
                store_context(b.input_k.data_ptr<float>(), b.input_v.data_ptr<float>(), b.norm.data_ptr<float>(),
                              table.data_ptr<float>(), positions.data_ptr<int64_t>(), b.key.data_ptr(),
                              b.value.data_ptr(), committed, kv_heads, dimension, window, 1e-6f, stream, mode == 16);
            attention(b.query.data_ptr<float>(), b.key.data_ptr(), b.value.data_ptr(), b.bk.data_ptr<float>(),
                      b.bv.data_ptr<float>(), b.partial.data_ptr<float>(), b.output.data_ptr<float>(), rows, heads,
                      kv_heads, dimension, window, 4096, stream, nullptr, mode == 16);
        }
    };
    launch();
    for (const auto& b : blocks) {
        const auto actual = b.output.cpu(), reference = b.reference.cpu();
        require(!std::memcmp(actual.data_ptr(), reference.data_ptr(), actual.nbytes()),
                "Context/attention benchmark changed output bytes");
    }
    Graph graph;
    graph.capture_begin_shared();
    launch();
    graph.capture_end();
    for (int i = 0; i < 16; ++i)
        graph.replay();
    std::vector<float> samples;
    for (int sample = 0; sample < 5; ++sample) {
        Event begin(0), end(0);
        begin.record(stream);
        for (int r = 0; r < 128; ++r)
            graph.replay();
        end.record(stream);
        end.synchronize();
        float ms = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaEventElapsedTime(&ms, begin.get(), end.get()));
        samples.push_back(ms * 1000 / 128);
    }
    std::sort(samples.begin(), samples.end());
    std::cout << "dflash_context_attention mode=" << mode << " layers=" << layers << " M=" << rows
              << " commit=" << committed << " heads=" << heads << " kv_heads=" << kv_heads << " width=" << dimension
              << " window=" << window << " us=" << samples[2] << " exact=1\n";
}
void attention_benchmark(bool compact = false, int only_rows = 0) {
    using namespace tyloi::cuda;
    using namespace tyloi::cuda::dflash2;
    const auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    context->begin_graph_pool(stream);
    struct Release {
        std::shared_ptr<Context> c;
        cudaStream_t s;
        ~Release() { c->end_graph_pool(s); }
    } release{context, stream};
    for (int rows : {1, 4, 8}) {
        if (only_rows && rows != only_rows)
            continue;
        constexpr int heads = 32, kv_heads = 8, dimension = 128, window = 2048;
        auto query = pattern({rows, heads, dimension}, .1f).to(::tyloi::kCUDA);
        auto key = pattern({window, kv_heads, dimension}, .3f).to(::tyloi::kCUDA),
             value = pattern(key.sizes().vec(), .7f).to(::tyloi::kCUDA);
        if (compact) {
            key = key.to(::tyloi::kBFloat16);
            value = value.to(::tyloi::kBFloat16);
        }
        auto bk = pattern({rows, kv_heads, dimension}, .5f).to(::tyloi::kCUDA),
             bv = pattern(bk.sizes().vec(), .9f).to(::tyloi::kCUDA);
        auto output = ::tyloi::cuda::empty_like(query),
             partial =
                 ::tyloi::cuda::empty({(window - 1 + rows + 127) / 128, rows, heads, dimension + 2}, query.options());
        const auto launch = [&] {
            attention(query.data_ptr<float>(), key.data_ptr(), value.data_ptr(), bk.data_ptr<float>(),
                      bv.data_ptr<float>(), partial.data_ptr<float>(), output.data_ptr<float>(), rows, heads, kv_heads,
                      dimension, window, 4096, stream, nullptr, compact);
        };
        launch();
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
        Graph graph;
        graph.capture_begin_shared();
        launch();
        graph.capture_end();
        for (int i = 0; i < 16; ++i)
            graph.replay();
        Event begin(0), end(0);
        begin.record(stream);
        for (int i = 0; i < 64; ++i)
            graph.replay();
        end.record(stream);
        end.synchronize();
        float ms = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaEventElapsedTime(&ms, begin.get(), end.get()));
        std::cout << "DFlash2 attention rows=" << rows << " us=" << ms * 1000 / 64 << " window=" << window
                  << " kv_bits=" << (compact ? 16 : 32) << "\n";
    }
}
void projection_benchmark(int only_tokens = 0) {
    using namespace tyloi::cuda;
    using namespace tyloi::cuda::dflash2;
    const auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    context->begin_graph_pool(stream);
    struct Release {
        std::shared_ptr<Context> c;
        cudaStream_t s;
        ~Release() { c->end_graph_pool(s); }
    } release{context, stream};
    for (auto [rows, columns] : {std::pair{1024, 2560}, std::pair{2560, 12800}, std::pair{256, 2560}}) {
        const int pk = (columns + 511) / 512 * 512, pn = (rows + 31) / 32 * 32;
        auto fp = pattern({rows, columns}, .3f),
             packed = ::tyloi::cuda::empty({int64_t(rows) * (columns / 32) * 34}, fp.options().dtype(::tyloi::kUInt8));
        quantize_row_q8_0_ref(fp.data_ptr<float>(), static_cast<block_q8_0*>(packed.data_ptr()),
                              int64_t(rows) * columns);
        auto weight = packed.to(::tyloi::kCUDA),
             tiles = ::tyloi::cuda::empty({int64_t(pn) * (pk / 32) * 34}, weight.options());
        q8_tile(weight.data_ptr(), tiles.data_ptr(), rows, columns, stream);
        for (int tokens : {1, 2, 3, 4, 8}) {
            if (only_tokens && tokens != only_tokens)
                continue;
            auto input = pattern({tokens, columns}, .7f).to(::tyloi::kCUDA),
                 output = ::tyloi::cuda::empty({tokens, rows}, input.options());
            auto codes = ::tyloi::cuda::empty({8 * pk}, weight.options()),
                 scales = ::tyloi::cuda::empty({8 * (pk / 32)}, input.options());
            Q8TiledMatrix matrix{tiles.data_ptr(), output.data_ptr<float>(), rows, pn};
            const auto launch = [&] {
                q8_quantize(input.data_ptr<float>(), codes.data_ptr(), scales.data_ptr<float>(), tokens, columns,
                            stream);
                q8_gemm(&matrix, 1, codes.data_ptr(), scales.data_ptr<float>(), tokens, columns, stream);
            };
            launch();
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
            Graph graph;
            graph.capture_begin_shared();
            launch();
            graph.capture_end();
            for (int i = 0; i < 16; ++i)
                graph.replay();
            Event begin(0), end(0);
            begin.record(stream);
            for (int i = 0; i < 64; ++i)
                graph.replay();
            end.record(stream);
            end.synchronize();
            float ms = 0;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaEventElapsedTime(&ms, begin.get(), end.get()));
            std::cout << "DFlash2 Q8 projection M=" << tokens << " N=" << rows << " K=" << columns
                      << " us=" << ms * 1000 / 64 << "\n";
        }
    }
}
void prompt_projection_benchmark(int tokens, int rows, int columns) {
    using namespace tyloi::cuda;
    using namespace tyloi::cuda::dflash2;
    if (tokens < 1 || tokens > INT_MAX - 7 || rows < 1 || rows > INT_MAX - 31 || columns < 1 ||
        columns > INT_MAX - 511 || columns % 32)
        throw std::invalid_argument("DFlash2 prompt projection geometry differs");
    const auto stream = mfq_current_cuda_stream();
    const int pk = (columns + 511) / 512 * 512, pn = (rows + 31) / 32 * 32, pm = (tokens + 7) / 8 * 8;
    const auto fp = pattern({rows, columns}, .3f);
    auto packed = ::tyloi::cuda::empty({int64_t(rows) * (columns / 32) * 34}, fp.options().dtype(::tyloi::kUInt8));
    quantize_row_q8_0_ref(fp.data_ptr<float>(), static_cast<block_q8_0*>(packed.data_ptr()), int64_t(rows) * columns);
    const auto weights = packed.to(::tyloi::kCUDA);
    auto tiles = ::tyloi::cuda::empty({int64_t(pn) * (pk / 32) * 34}, weights.options());
    q8_tile(weights.data_ptr(), tiles.data_ptr(), rows, columns, stream);
    const auto input = pattern({tokens, columns}, .7f).to(::tyloi::kCUDA);
    auto codes = ::tyloi::cuda::empty({int64_t(pm) * pk}, weights.options()),
         scales = ::tyloi::cuda::empty({int64_t(pm) * (pk / 32)}, input.options());
    std::array<::tyloi::DenseTensor, 2> outputs{::tyloi::cuda::full({tokens, rows}, NAN, input.options()),
                                                ::tyloi::cuda::full({tokens, rows}, INFINITY, input.options())};
    const auto launch = [&](int mode) {
        const int step = mode ? tokens : kQ8TileRows;
        for (int first = 0; first < tokens; first += step) {
            const int count = std::min(step, tokens - first);
            Q8TiledMatrix matrix{tiles.data_ptr(), outputs[mode].data_ptr<float>() + int64_t(first) * rows, rows, pn};
            q8_quantize(input.data_ptr<float>() + int64_t(first) * columns, codes.data_ptr(), scales.data_ptr<float>(),
                        count, columns, stream);
            q8_gemm(&matrix, 1, codes.data_ptr(), scales.data_ptr<float>(), count, columns, stream);
        }
    };
    for (int i = 0; i < 3; ++i) {
        launch(0);
        launch(1);
    }
    const auto a = outputs[0].cpu().contiguous(), b = outputs[1].cpu().contiguous();
    for (int64_t i = 0; i < a.numel(); ++i)
        require(std::isfinite(a.data_ptr<float>()[i]) && a.data_ptr<float>()[i] == b.data_ptr<float>()[i],
                "DFlash2 batched prompt projection changed an output or missed a tail");
    std::vector<double> gpu[2], wall[2];
    for (int trial = 0; trial < 7; ++trial)
        for (int order = 0; order < 2; ++order) {
            const int mode = (trial + order) % 2;
            Event begin(0), end(0);
            begin.record(stream);
            const auto start = std::chrono::steady_clock::now();
            launch(mode);
            end.record(stream);
            end.synchronize();
            wall[mode].push_back(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
            float ms = 0;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaEventElapsedTime(&ms, begin.get(), end.get()));
            gpu[mode].push_back(ms * 1000);
        }
    for (int mode = 0; mode < 2; ++mode) {
        std::sort(gpu[mode].begin(), gpu[mode].end());
        std::sort(wall[mode].begin(), wall[mode].end());
        std::cout << "DFlash2 prompt projection M=" << tokens << " N=" << rows << " K=" << columns
                  << " batched=" << mode << " gpu_us=" << gpu[mode][3] << " wall_us=" << wall[mode][3]
                  << " median7=1 output_bit_exact=1 kernel_launches=" << 2 * (mode ? 1 : (tokens + 7) / 8) << '\n';
    }
}
void check_tiled_gemm() {
    using namespace tyloi::cuda::dflash2;
    const auto host = ::tyloi::TensorOptions().device(::tyloi::kCPU);
    for (const auto [columns, rows] :
         {std::pair{32, 1}, std::pair{544, 33}, std::pair{2560, 64}, std::pair{7680, 96}}) {
        const int pk = (columns + 511) / 512 * 512, pn = (rows + 31) / 32 * 32;
        auto source = pattern({rows, columns}, .9f);
        auto packed = ::tyloi::cuda::empty({int64_t(rows) * (columns / 32) * 34}, host.dtype(::tyloi::kUInt8));
        quantize_row_q8_0_ref(source.data_ptr<float>(), static_cast<block_q8_0*>(packed.data_ptr()),
                              int64_t(rows) * columns);
        auto weights = packed.to(::tyloi::kCUDA),
             tiles = ::tyloi::cuda::empty({int64_t(pn) * (pk / 32) * 34}, weights.options());
        auto restored = ::tyloi::cuda::empty_like(weights);
        q8_tile(weights.data_ptr(), tiles.data_ptr(), rows, columns, mfq_current_cuda_stream());
        q8_untile(tiles.data_ptr(), restored.data_ptr(), rows, columns, mfq_current_cuda_stream());
        auto bytes = restored.cpu();
        require(std::memcmp(bytes.data_ptr(), packed.data_ptr(), packed.nbytes()) == 0,
                "DFlash2 Q8_0 tiling changed a weight code, scale, or unaligned tail");
        for (int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 35}) {
            auto input = pattern({tokens, columns}, .4f), x = input.to(::tyloi::kCUDA);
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
            std::vector<::tyloi::DenseTensor> outputs;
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
        auto gate = pattern({5, width}, .3f).to(::tyloi::kCUDA).to(::tyloi::kFloat16);
        auto up = pattern({5, width}, .7f).to(::tyloi::kCUDA).to(::tyloi::kFloat16);
        const auto joined = ::tyloi::cuda::cat({gate, up}, -1);
        auto a = ::tyloi::cuda::empty_like(gate), b = ::tyloi::cuda::empty_like(gate);
        tyloi::cuda::dflash2::swiglu(gate.data_ptr(), up.data_ptr(), a.data_ptr(), a.numel(),
                                     mfq_current_cuda_stream());
        tyloi::cuda::dflash2::swiglu_joined(joined.data_ptr(), b.data_ptr(), b.numel(), width,
                                            mfq_current_cuda_stream());
        require((a.to(::tyloi::kFloat32) - b.to(::tyloi::kFloat32)).abs().max().item<float>() == 0.f,
                "DFlash2 joined Gate/Up changed BF16 activation rounding");
    }
    using namespace tyloi::cuda::dflash2;
    for (int width : {37, 2560}) {
        auto x = pattern({7, width}), weight = pattern({width}, .3f);
        auto gx = x.to(::tyloi::kCUDA), gw = weight.to(::tyloi::kCUDA), result = ::tyloi::cuda::empty_like(gx);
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
        auto gate = pattern({35}, .2f).to(::tyloi::kFloat16), up = pattern({35}, .7f).to(::tyloi::kFloat16);
        auto gg = gate.to(::tyloi::kCUDA), gu = up.to(::tyloi::kCUDA), out = ::tyloi::cuda::empty_like(gg);
        swiglu(gg.data_ptr(), gu.data_ptr(), out.data_ptr(), 35, mfq_current_cuda_stream());
        auto expected = ::tyloi::cuda::empty({35}, gate.options().dtype(::tyloi::kFloat32));
        auto g = gate.to(::tyloi::kFloat32), u = up.to(::tyloi::kFloat32);
        for (int i = 0; i < 35; ++i)
            expected.data_ptr<float>()[i] =
                bf16((g.data_ptr<float>()[i] / (1 + std::exp(-g.data_ptr<float>()[i]))) * u.data_ptr<float>()[i]);
        const auto actual = out.to(::tyloi::kFloat32).cpu(),
                   reference = expected.to(::tyloi::kFloat16).to(::tyloi::kFloat32);
        for (int i = 0; i < 35; ++i)
            require(std::abs(actual.data_ptr<float>()[i] - reference.data_ptr<float>()[i]) < .0005f,
                    "DFlash2 fused SwiGLU changed BF16-to-FP16 rounding or its tail");
    }
    constexpr int rows = 4, width = 80, group = 16, heads = 6, kv_heads = 2, dimension = 96, window = 129;
    constexpr int64_t position = 300;
    auto x = pattern({rows, width}), dynamic = pattern({rows, width / group * 4}, .3f), base = pattern({4, width}, .8f);
    auto residual = pattern({rows, width}, 1.2f);
    auto gx = x.to(::tyloi::kCUDA), gd = dynamic.to(::tyloi::kCUDA), gb = base.to(::tyloi::kCUDA),
         gr = residual.to(::tyloi::kCUDA);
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
    auto gq = q.to(::tyloi::kCUDA), gk = k.to(::tyloi::kCUDA), gv = v.to(::tyloi::kCUDA), g_bk = bk.to(::tyloi::kCUDA),
         g_bv = bv.to(::tyloi::kCUDA);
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
    auto device_position = ::tyloi::cuda::full({1}, position, gq.options().dtype(::tyloi::kInt64));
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
    auto positions = ::tyloi::cuda::arange(1000000, 1000000 + rows,
                                           ::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kInt64));
    auto gn = norm.to(::tyloi::kCUDA), gp = positions.to(::tyloi::kCUDA);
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
void fixture(const std::filesystem::path& directory, int layers = 1, bool attention_sensitive = false) {
    using Json = nlohmann::json;
    std::filesystem::create_directories(directory);
    Json config{{"model_type", "qwen3"},
                {"hidden_size", 64},
                {"vocab_size", 1024},
                {"num_hidden_layers", layers},
                {"intermediate_size", 64},
                {"num_attention_heads", 3},
                {"num_key_value_heads", 1},
                {"head_dim", 64},
                {"sliding_window", 16},
                {"rms_norm_eps", 1e-6},
                {"rope_parameters", {{"rope_theta", 10000}}}};
    config["dflash_config"] = {{"block_size", 8},        {"conv_group_size", 16}, {"conv_kernel_size", 2},
                               {"mask_token_id", 1023},  {"selector_rank", 33},   {"selector_top_k", 16},
                               {"target_layer_ids", {0}}};
    std::ofstream(directory / "config.json") << config;
    Json header = Json::object();
    std::vector<std::uint16_t> bytes;
    const auto add = [&](const std::string& name, const std::vector<int64_t>& shape, float value = 0.f) {
        int64_t count = 1;
        for (auto size : shape)
            count *= size;
        const auto begin = bytes.size() * 2;
        bytes.insert(bytes.end(), count, std::uint16_t(std::bit_cast<std::uint32_t>(value) >> 16));
        if (attention_sensitive &&
            (name == "fc.weight" || (name.find("layers.") == 0 && name.find("norm.weight") == std::string::npos)))
            for (int64_t i = 0; i < count; ++i) {
                const float v = value + .025f * std::sin(float(i) * .17f + float(name.size()));
                bytes[begin / 2 + i] = std::uint16_t(std::bit_cast<std::uint32_t>(v) >> 16);
            }
        header[name] = {{"dtype", "BF16"}, {"shape", shape}, {"data_offsets", {begin, bytes.size() * 2}}};
    };
    add("fc.weight", {64, 64}, .01f);
    add("hidden_norm.weight", {64}, 1);
    add("norm.weight", {64}, 1);
    add("candidate_selector.hidden_projection.weight", {33, 64}, .01f);
    add("candidate_selector.predecessor_codebook", {1024, 33}, 1);
    const auto successor_begin = bytes.size();
    add("candidate_selector.successor_codebook", {1024, 33});
    std::fill_n(bytes.begin() + successor_begin + 777 * 33, 33, std::uint16_t(0x3f80));
    for (int layer = 0; layer < layers; ++layer) {
        const std::string p = "layers." + std::to_string(layer) + ".";
        for (const auto* name : {"input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"})
            add(p + name + ".weight", {64}, 1);
        for (const auto* name : {"attention_conv", "mlp_conv"}) {
            add(p + name + ".base_kernel", {2, 2, 64}, attention_sensitive ? .2f : 0.f);
            add(p + name + ".kernel_projection.weight", {16, 64});
        }
        add(p + "self_attn.q_proj.weight", {192, 64});
        add(p + "self_attn.k_proj.weight", {64, 64}, .02f);
        add(p + "self_attn.v_proj.weight", {64, 64}, .03f);
        add(p + "self_attn.o_proj.weight", {64, 192});
        for (const auto* name : {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"})
            add(p + name + ".weight", {64, 64});
    }
    auto encoded = header.dump();
    const std::uint64_t length = encoded.size();
    std::ofstream output(directory / "model.safetensors", std::ios::binary);
    output.write(reinterpret_cast<const char*>(&length), sizeof(length));
    output.write(encoded.data(), encoded.size());
    output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size() * 2);
}
struct GraphMode {
    bool present;
    std::string old;
    explicit GraphMode(const char* value) : present(tyloi::cuda::env_lookup("TYLOINFER_DFLASH2_GRAPH") != nullptr) {
        if (present)
            old = tyloi::cuda::env_lookup("TYLOINFER_DFLASH2_GRAPH");
        set(value);
    }
    static void set(const char* value) {
#ifdef _WIN32
        _putenv_s("TYLOINFER_DFLASH2_GRAPH", value ? value : "");
#else
        if (value)
            setenv("TYLOINFER_DFLASH2_GRAPH", value, 1);
        else
            unsetenv("TYLOINFER_DFLASH2_GRAPH");
#endif
    }
    ~GraphMode() { set(present ? old.c_str() : nullptr); }
};
struct ContextOverlapMode {
    bool present;
    std::string old;
    explicit ContextOverlapMode(const char* value)
        : present(tyloi::cuda::env_lookup("TYLOINFER_DFLASH2_CONTEXT_OVERLAP") != nullptr) {
        if (present)
            old = tyloi::cuda::env_lookup("TYLOINFER_DFLASH2_CONTEXT_OVERLAP");
        set(value);
    }
    static void set(const char* value) {
#ifdef _WIN32
        _putenv_s("TYLOINFER_DFLASH2_CONTEXT_OVERLAP", value ? value : "");
#else
        if (value)
            setenv("TYLOINFER_DFLASH2_CONTEXT_OVERLAP", value, 1);
        else
            unsetenv("TYLOINFER_DFLASH2_CONTEXT_OVERLAP");
#endif
    }
    ~ContextOverlapMode() { set(present ? old.c_str() : nullptr); }
};

using tyloi::DenseTensor;
using tyloi::Device;
using tyloi::Tensor;
namespace ops = tyloi::ops;
namespace draft_model = tyloi::models::dflash2;

class DraftTarget final : public tyloi::models::CausalModel {
  public:
    Tensor table, head;
    tyloi::models::Info info() const override { return {}; }
    MfqModelCapabilities capabilities() const override { return {}; }
    tyloi::engine::Metrics metrics() const override { return {}; }
    std::unique_ptr<tyloi::models::State> make_state() const override { return {}; }
    tyloi::StepSequence<tyloi::models::Prepared> prepare(const std::vector<std::int64_t>&, const MfqMultimodalInput&,
                                                         tyloi::models::State&) const override {
        return {};
    }
    Tensor embedding(const Tensor& ids, int) const override { return ops::embedding(ids, table); }
    Tensor normalize(const Tensor& hidden, std::int64_t, std::int64_t) const override { return hidden; }
    Tensor softcap(const Tensor& logits) const override { return logits; }
    Tensor logits(const Tensor& hidden, bool, tyloi::models::LogitPrecision) const override {
        return ops::project(hidden, head);
    }
    Tensor forward(tyloi::models::Input, tyloi::models::State&, const tyloi::models::ForwardOptions&) const override {
        throw std::logic_error("Draft fixture only exposes its embedding and output head");
    }
};

struct DraftExecution {
    tyloi::cuda::Executor& executor = tyloi::cuda::Executor::current();
    Device device{tyloi::kCUDA, mfq_current_cuda_device()};
    tyloi::engine::SessionCache sessions{{}, {}};
    tyloi::weights::Memory memory;
    tyloi::weights::Cache weights;
    tyloi::engine::Budget budget{executor, memory, weights, sessions, device};

    DraftExecution() { executor.bind_budget(&budget); }
    ~DraftExecution() { executor.bind_budget(nullptr); }

    template <class T> T run(tyloi::StepSequence<T> job, int& captures, std::size_t& workspace) {
        tyloi::engine::Capture capture(executor, weights, budget, device);
        std::optional<T> result;
        captures = 0;
        workspace = 0;
        while (auto step = job.next()) {
            if (step.graph) {
                captures += step.graph->phase == tyloi::GraphPhase::ready;
                for (const auto& [target, bytes] : step.graph->growth)
                    if (target == device)
                        workspace = std::max(workspace, bytes);
                capture.step(*step.graph);
            }
            if (step.value)
                result = std::move(*step.value);
        }
        capture.finish();
        require(result.has_value(), "Draft produced no numeric result");
        return std::move(*result);
    }
};

class DraftCase {
  public:
    DraftCase(DraftExecution& execution, const DraftTarget& target, const std::filesystem::path& directory,
              int hidden = 64, int vocabulary = 1024, int layers = 1)
        : execution_(execution), target_(target),
          draft_(draft_model::load(target, directory, execution.device, hidden, vocabulary, layers)),
          state_(draft_->make_state()) {
        reset();
    }

    const auto& model() const { return *draft_; }
    std::int64_t position() const { return state_->position(); }
    void seed(const Tensor& hidden, std::int64_t end) { draft_->seed_target_context(*state_, hidden, end); }
    void append(const Tensor& hidden, std::int64_t start) { draft_->append_target_context(*state_, hidden, start); }
    DenseTensor block(const Tensor& anchor, int depth, const Tensor& context = {}) {
        return execution_.run(draft_->draft_block(*state_, anchor, depth, true, context), captures, workspace).dense();
    }
    DenseTensor select(const Tensor& logits, const Tensor& previous) {
        return draft_->draft_next(*state_, logits, previous).dense();
    }
    void check_conditional(const Tensor& anchor) {
        require(tyloi::optimizations::dflash2::selected(*draft_) == bool(tyloi::optimizations::dflash2::resolve()),
                "DFlash2 model did not select the installed package");
        for (bool greedy : {false, true}) {
            (void)block(anchor, 3);
            auto scores = draft_->conditional_scores(*state_, anchor, 3, greedy);
            const auto ids = ops::read_integers(scores);
            if (greedy) {
                require(ids.size() == 3, "conditional greedy draft shape differs");
                for (auto word : ids)
                    require(uint32_t(word) == 777, "conditional greedy choice differs");
            } else {
                const auto k = draft_->config.candidates;
                require(ids.size() == size_t((1 + 2 * k) * k), "conditional edge shape differs");
                require(std::any_of(ids.begin(), ids.begin() + k, [](auto word) { return uint32_t(word) == 777; }),
                        "conditional candidate set differs");
            }
        }
    }
    std::vector<std::int64_t> greedy(const Tensor& anchor, int depth) {
        const auto draft =
            execution_.run(draft_->greedy_draft(target_, {state_.get(), {}, anchor}, depth, {}), captures, workspace);
        return ops::read_integers(ops::slice(draft.ids, 1, 1, depth + 1));
    }
    MtpSessionState snapshot(std::int64_t position, const Tensor& hidden) const {
        return draft_->capture_session_state(*state_, position, hidden);
    }
    MtpSessionState host_snapshot(std::int64_t position, const Tensor& hidden) const {
        return draft_->capture_host_session_state(*state_, position, hidden).value();
    }
    bool supports_prefix() const { return draft_->supports_session_state(*state_); }
    void restore(const MtpSessionState& snapshot) {
        auto restore = state_->prepare_restore(snapshot);
        execution_.budget.reserve(restore->growth());
        restore->stage();
        execution_.executor.submit(restore->storage());
        execution_.executor.drain();
        restore->publish();
    }
    void reset() {
        execution_.budget.reserve(draft_->reset_growth(*state_, 1));
        draft_->reset(*state_, 1);
    }

    int captures = 0;
    std::size_t workspace = 0;

  private:
    DraftExecution& execution_;
    const DraftTarget& target_;
    std::unique_ptr<draft_model::Draft> draft_;
    std::unique_ptr<tyloi::models::MtpState> state_;
};

decltype(auto) rings(auto& snapshot) { return std::get<std::vector<KvSnapshot>>(snapshot.payload); }

void batch_draft_reference(const std::filesystem::path& directory, const std::filesystem::path& real_head = {}) {
    int hidden = 64, vocabulary = 1024, target_layers = 1, features = 64;
    if (real_head.empty())
        fixture(directory, 3, true);
    else {
        std::ifstream input(directory / "config.json");
        nlohmann::json config;
        require(bool(input >> config), "Batch draft config is missing");
        hidden = config.at("hidden_size");
        vocabulary = config.at("vocab_size");
        const auto taps = config.at("dflash_config").at("target_layer_ids").get<std::vector<int>>();
        require(!taps.empty(), "Batch draft target taps are missing");
        target_layers = taps.back() + 1;
        features = hidden * int(taps.size());
    }
    DraftExecution execution;
    DraftTarget target;
    target.table = ::tyloi::cuda::zeros({vocabulary, hidden},
                                        ::tyloi::TensorOptions().device(execution.device).dtype(::tyloi::kFloat16));
    target.table.dense().narrow(0, 0, 32).copy_(pattern({32, hidden}, .3f).to(execution.device).to(::tyloi::kFloat16));
    if (real_head.empty())
        target.head = pattern({vocabulary, hidden}, .7f).to(execution.device);
    else {
        tyloi::models::GgufSource source(real_head);
        auto head = tyloi::weights::load_gguf(source, "model.output.weight", execution.device);
        require(head.out == vocabulary && head.neuron_len == hidden, "Batch draft output head geometry differs");
        target.head = Tensor{std::make_shared<tyloi::GgmlQuantizedTensor>(std::move(head))};
    }
    GraphMode mode("1");
    auto model = draft_model::load(target, directory, execution.device, hidden, vocabulary, target_layers);
    const auto compare = [](const DenseTensor& actual, const DenseTensor& expected) {
        const auto a = actual.cpu().contiguous(), b = expected.cpu().contiguous();
        require(a.sizes() == b.sizes(), "Batched draft readout changed shape");
        for (std::int64_t i = 0; i < a.numel(); ++i) {
            const float x = a.data_ptr<float>()[i], y = b.data_ptr<float>()[i];
            require(x == y || (std::isfinite(x) && std::isfinite(y) && std::abs(x - y) <= 2e-4f * (1.f + std::abs(y))),
                    "Batched draft readout differs from serial requests");
        }
    };
    for (const int count : {2, 4}) {
        std::vector<std::unique_ptr<tyloi::models::MtpState>> serial, batched;
        std::vector<Tensor> anchors;
        for (int row = 0; row < count; ++row) {
            serial.push_back(model->make_state());
            batched.push_back(model->make_state());
            model->reset(*serial.back(), 1);
            model->reset(*batched.back(), 1);
            auto history = pattern({1, 33 + row, features}, .1f + .07f * row).to(execution.device);
            model->seed_target_context(*serial.back(), history, 33 + row);
            model->seed_target_context(*batched.back(), history, 33 + row);
            anchors.emplace_back(::tyloi::cuda::full({1, 1}, 3 + row, history.options().dtype(::tyloi::kInt64)));
        }
        for (int round = 0; round < 4; ++round) {
            if (round == 2)
                for (int row = 0; row < count; ++row) {
                    model->reset(*serial[row], 1);
                    model->reset(*batched[row], 1);
                    auto history = pattern({1, 37 + row, features}, .19f + .08f * row).to(execution.device);
                    model->seed_target_context(*serial[row], history, 37 + row);
                    model->seed_target_context(*batched[row], history, 37 + row);
                }
            if (round % 2) {
                std::vector<tyloi::models::MtpContextRow> context;
                for (int row = 0; row < count; ++row) {
                    auto added = pattern({1, row + 1, features}, .05f + .09f * row).to(execution.device);
                    model->append_target_context(*serial[row], added, serial[row]->position());
                    context.push_back({batched[row].get(), added, batched[row]->position()});
                }
                model->append_target_context_batch(context);
            }
            std::vector<tyloi::models::MtpBlockRow> rows;
            std::vector<DenseTensor> expected, selected;
            int captures = 0;
            std::size_t workspace = 0;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
            const auto serial_started = std::chrono::steady_clock::now();
            for (int row = 0; row < count; ++row) {
                const int depth = round ? 7 : 1 + 2 * row;
                expected.push_back(
                    execution.run(model->draft_block(*serial[row], anchors[row], depth, true, {}), captures, workspace)
                        .dense());
                selected.push_back(
                    model->draft_next(*serial[row], expected.back().narrow(1, 0, 1), anchors[row]).dense());
                rows.push_back({batched[row].get(), anchors[row], depth, {}});
            }
            TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
            const auto batch_started = std::chrono::steady_clock::now();
            const auto actual = execution.run(model->draft_blocks(rows, true), captures, workspace);
            TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
            const auto batch_finished = std::chrono::steady_clock::now();
            if (!real_head.empty())
                std::cout << "batch_draft rows=" << count << " round=" << round << " serial_ms="
                          << std::chrono::duration<double, std::milli>(batch_started - serial_started).count()
                          << " batch_ms="
                          << std::chrono::duration<double, std::milli>(batch_finished - batch_started).count() << '\n';
            if (round == 1) {
                auto invalid = rows;
                invalid.back().ids = ops::cast(invalid.back().ids, ::tyloi::kFloat32);
                bool rejected = false;
                try {
                    execution.run(model->draft_blocks(invalid, true), captures, workspace);
                } catch (const std::invalid_argument&) {
                    rejected = true;
                }
                require(rejected, "Batched draft accepted an invalid anchor after stream submission");
                const auto recovered = execution.run(model->draft_blocks(rows, true), captures, workspace);
                for (std::size_t row = 0; row < recovered.size(); ++row)
                    compare(recovered[row].dense(), expected[row]);
            }
            require(actual.size() == rows.size(), "Batched draft omitted a request");
            if (round)
                require(captures == 0, "Batched readout rebuilt stable draft graphs");
            for (int row = 0; row < count; ++row) {
                compare(actual[row].dense(), expected[row]);
                compare(model->draft_next(*batched[row], ops::slice(actual[row], 1, 0, 1), anchors[row]).dense(),
                        selected[row]);
                require(batched[row]->position() == serial[row]->position(), "Batched draft changed committed history");
                for (int next = 1; next < rows[row].depth; ++next)
                    compare(model->draft_next(*batched[row], ops::slice(actual[row], 1, next, next + 1), anchors[row])
                                .dense(),
                            model->draft_next(*serial[row], expected[row].narrow(1, next, 1), anchors[row]).dense());
            }
            if (real_head.empty() || tyloi::optimizations::dflash2::selected(*model)) {
                (void)execution.run(model->draft_blocks(rows, true), captures, workspace);
                for (int row = 0; row < count; ++row) {
                    const bool greedy = round % 2 != 0;
                    const auto scores = model->conditional_scores(*batched[row], anchors[row], rows[row].depth, greedy);
                    const auto packed = ops::read_integers(scores);
                    if (tyloi::optimizations::dflash2::selected(*model)) {
                        // Replay the exact same candidate set, resetting only the consumed row cursor.
                        auto& state = static_cast<draft_model::State&>(*batched[row]);
                        require(state.row == rows[row].depth, "DFlash2 package did not consume the block");
                        state.row = 0;
                        const auto generic =
                            model->Draft::conditional_scores(state, anchors[row], rows[row].depth, greedy);
                        require(packed == ops::read_integers(generic), "DFlash2 package changed a batched candidate");
                    }
                    if (!real_head.empty())
                        continue;
                    const auto first = selected[row].cpu().contiguous();
                    const auto* logits = first.data_ptr<float>();
                    if (greedy) {
                        const auto best = std::max_element(logits, logits + vocabulary) - logits;
                        require(uint32_t(packed.front()) == best, "Batched greedy draft crossed request boundaries");
                    } else {
                        for (int c = 0; c < model->config.candidates; ++c) {
                            const auto id = uint32_t(packed[c]);
                            require(id < uint32_t(vocabulary) &&
                                        uint32_t(uint64_t(packed[c]) >> 32) == std::bit_cast<uint32_t>(logits[id]),
                                    "Batched candidate score differs from serial draft");
                        }
                    }
                }
            }
        }
    }
    std::cout << "DFlash2 B2/B4 ragged/full drafts, selectors and reused Graph parity PASS\n";
}

void context_overlap_reference(const std::filesystem::path& directory) {
    fixture(directory, 3, true);
    DraftExecution execution;
    DraftTarget target;
    target.table = pattern({1024, 64}, .3f).to(execution.device);
    target.head = pattern({1024, 64}, .7f).to(execution.device);
    GraphMode graphs("0");
    ContextOverlapMode overlap("0");
    auto eager = std::make_unique<DraftCase>(execution, target, directory);
    GraphMode::set("1");
    auto serial = std::make_unique<DraftCase>(execution, target, directory);
    ContextOverlapMode::set("1");
    auto parallel = std::make_unique<DraftCase>(execution, target, directory);
    const auto history = pattern({1, 35, 64}, .1f).to(::tyloi::kCUDA);
    GraphMode::set("0");
    eager->seed(history, 35);
    GraphMode::set("1");
    serial->seed(history, 35);
    parallel->seed(history, 35);
    const auto anchor = ::tyloi::cuda::full({1, 1}, 3, history.options().dtype(::tyloi::kInt64));
    const auto exact = [](const ::tyloi::DenseTensor& a, const ::tyloi::DenseTensor& b, const char* message) {
        const auto x = a.cpu().contiguous(), y = b.cpu().contiguous();
        require(x.scalar_type() == y.scalar_type() && x.sizes() == y.sizes() &&
                    !std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes()),
                message);
    };
    // Prompt splitting must not switch the draft's arithmetic. The same raw
    // features and absolute positions must produce the same committed rings.
    auto partitioned = std::make_unique<DraftCase>(execution, target, directory);
    for (int offset = 0; offset < history.size(1); offset += 8)
        partitioned->append(history.narrow(1, offset, std::min<int64_t>(8, history.size(1) - offset)), offset);
    const auto seed_last = history.narrow(1, history.size(1) - 1, 1);
    const auto bulk_state = serial->snapshot(history.size(1), seed_last);
    const auto split_state = partitioned->snapshot(history.size(1), seed_last);
    for (std::size_t layer = 0; layer < rings(bulk_state).size(); ++layer) {
        exact(rings(bulk_state)[layer].k.dense(), rings(split_state)[layer].k.dense(),
              "DFlash2 prompt splitting changed the committed K ring");
        exact(rings(bulk_state)[layer].v.dense(), rings(split_state)[layer].v.dense(),
              "DFlash2 prompt splitting changed the committed V ring");
    }
    partitioned.reset();
    int64_t position = 35;
    int step = 0;
    for (int rows : {1, 4, 2, 3, 8, 1, 7, 4, 2, 3, 1, 8, 5, 6, 2, 4}) {
        const auto features = pattern({1, rows, 64}, .31f * (++step)).to(::tyloi::kCUDA);
        GraphMode::set("0");
        eager->append(features, position);
        const auto expected = eager->block(anchor, 3).clone();
        GraphMode::set("1");
        ContextOverlapMode::set("0");
        serial->append(features, position);
        const auto baseline = serial->block(anchor, 3).clone();
        ContextOverlapMode::set("1");
        const auto actual = parallel->block(anchor, 3, features).clone();
        const bool graph = tyloi::cuda::default_context()->supports_async_allocations();
        require(parallel->captures == int(graph && (step == 1 || step == 5 || step == 10)),
                "DFlash2 graph reuse did not follow committed ring ownership");
        // No host copy between parallel append and block launch: the event
        // edges themselves must protect its attention reads of the KV rings.
        exact(expected, baseline, "DFlash2 serial graph changed the nonzero-attention eager result");
        exact(expected, actual, "DFlash2 overlapped block read stale or partially updated KV");
        position += rows;
        const auto last = features.narrow(1, rows - 1, 1);
        const auto saved = eager->snapshot(position, last);
        const auto state = parallel->snapshot(position, last);
        for (int layer = 0; layer < 3; ++layer) {
            exact(rings(saved)[layer].k.dense(), rings(state)[layer].k.dense(), "DFlash2 overlapped key ring differs");
            exact(rings(saved)[layer].v.dense(), rings(state)[layer].v.dense(),
                  "DFlash2 overlapped value ring differs");
        }
        if (step == 1) {
            auto empty = saved;
            for (auto& layer : rings(empty)) {
                layer.k = ::tyloi::cuda::zeros(layer.k.dense().sizes(), layer.k.dense().options());
                layer.v = ::tyloi::cuda::zeros(layer.v.dense().sizes(), layer.v.dense().options());
            }
            serial->restore(empty);
            const auto missing = serial->block(anchor, 3);
            require((missing - expected).abs().max().item<float>() > 1e-6f,
                    "DFlash2 overlap fixture failed to make logits depend on committed KV");
            serial->restore(saved);
        }
        if (step == 4 || step == 9) {
            {
                const MfqCudaStreamGuard other(mfq_get_stream_from_pool(false, 0));
                parallel->reset();
                if (step == 4) {
                    const auto host = eager->host_snapshot(position, last);
                    require(host.last_target_hidden.device().is_cpu() && rings(host).front().k.device().is_cpu(),
                            "DFlash2 host snapshot retained accelerator backing");
                    parallel->restore(host);
                } else
                    parallel->restore(saved);
            }
            // Restore writes ran on another stream; the next block must wait
            // for those writes even though its last update used per-layer gates.
            exact(expected, parallel->block(anchor, 3), "DFlash2 cross-stream prefix restore raced draft attention");
        }
        if (step == 7) {
            const auto next = pattern({1, 2, 64}, 1.7f).to(::tyloi::kCUDA);
            for (int row = 0; row < 2; ++row) {
                GraphMode::set("0");
                eager->append(next.narrow(1, row, 1), position + row);
                GraphMode::set("1");
                serial->append(next.narrow(1, row, 1), position + row);
            }
            (void)parallel->block(anchor, 3, next);
            position += 2;
        }
    }
    parallel.reset();
    serial.reset();
    eager.reset();
    std::cout << "DFlash2 three-layer context overlap exact eager/serial logits and KV, ring wraps, consecutive "
                 "commits, cross-stream prefix restore PASS\n";
}
void context_graph_reference(DraftExecution& execution, const DraftTarget& target,
                             const std::filesystem::path& directory) {
    GraphMode mode("0");
    auto eager = std::make_unique<DraftCase>(execution, target, directory);
    auto graphed = std::make_unique<DraftCase>(execution, target, directory);
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
    auto history = ::tyloi::cuda::full({1, 33, 64}, .2, options);
    const auto anchor = tyloi::cuda::full({1, 1}, 3, options.dtype(tyloi::kInt64));
    eager->seed(history, 33);
    graphed->seed(history, 33);
    int64_t position = 33;
    int step = 0;
    for (int rows : {1, 4, 2, 1, 4}) {
        auto features = ::tyloi::cuda::full({1, rows, 64}, (++step % 2) ? .3 : -.4, options);
        GraphMode::set("0");
        eager->append(features, position);
        GraphMode::set("1");
        (void)graphed->block(anchor, 1, features);
        position += rows;
        auto last = features.narrow(1, rows - 1, 1);
        const auto expected = eager->snapshot(position, last), actual = graphed->snapshot(position, last);
        const auto bits = [](const ::tyloi::DenseTensor& a, const ::tyloi::DenseTensor& b) {
            const auto x = a.cpu(), y = b.cpu();
            return x.nbytes() == y.nbytes() && !std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes());
        };
        require(bits(rings(expected)[0].k.dense(), rings(actual)[0].k.dense()) &&
                    bits(rings(expected)[0].v.dense(), rings(actual)[0].v.dense()),
                "DFlash2 context graph changed committed rings or reused stale positions/activations");
        require(rings(actual)[0].v.dense().abs().max().item<float>() > 0,
                "DFlash2 context graph fixture did not exercise nonzero KV writes");
        if (step == 2 || step == 3) {
            const auto expected_keys = rings(expected)[0].k.dense().cpu(),
                       expected_values = rings(expected)[0].v.dense().cpu();
            const tyloi::cuda::StreamGuard other(tyloi::cuda::stream_from_pool());
            const auto snapshot = graphed->snapshot(position, last);
            require(bits(rings(snapshot)[0].k.dense(), expected_keys) &&
                        bits(rings(snapshot)[0].v.dense(), expected_values),
                    "DFlash2 asynchronous context snapshot raced another stream");
            if (step == 3) {
                graphed->reset();
                graphed->restore(expected);
            }
        }
        if (step == 3)
            eager->restore(expected);
    }
    graphed.reset();
    eager.reset();
    std::cout << "DFlash2 changing context graphs M1/2/4 + restored prefix exact KV bytes PASS\n";
}
void model_parity(const std::filesystem::path& directory, const std::filesystem::path& case_path,
                  const std::filesystem::path& real_head = {}, bool benchmark_overlap = false,
                  bool overlap_parity = false) {
    using namespace tyloi::cuda;
    nlohmann::json json;
    std::ifstream config_file(directory / "config.json");
    require(bool(config_file >> json), "DFlash2 parity draft config missing");
    const auto& d = json.at("dflash_config");
    const struct {
        int hidden, vocabulary, block, mask;
        std::vector<std::int64_t> target_layers;
    } config{json.at("hidden_size"), json.at("vocab_size"), d.at("block_size"), d.at("mask_token_id"),
             d.at("target_layer_ids").get<std::vector<std::int64_t>>()};
    require(!config.target_layers.empty() && config.hidden > 0 && config.block > 1 && config.mask >= 0 &&
                config.mask < config.vocabulary,
            "DFlash2 parity draft config differs");
    std::ifstream file(case_path, std::ios::binary);
    int32_t header[4]{};
    require(bool(file.read(reinterpret_cast<char*>(header), sizeof(header))), "DFlash2 parity case header missing");
    const int rows = header[0], anchor = header[1], vocabulary = header[2], width = config.hidden;
    require(rows > 0 && anchor >= 0 && anchor < config.vocabulary && vocabulary > 0 &&
                vocabulary <= config.vocabulary && config.vocabulary >= width,
            "DFlash2 parity case geometry differs");
    std::vector<float> taps(int64_t(rows) * width * config.target_layers.size()), embedding(2 * width),
        reference(config.block * width);
    require(bool(file.read(reinterpret_cast<char*>(taps.data()), taps.size() * sizeof(float))) &&
                bool(file.read(reinterpret_cast<char*>(embedding.data()), embedding.size() * sizeof(float))),
            "DFlash2 parity features missing");
    const int64_t head_bytes = int64_t(vocabulary) * (width / 32) * 34;
    file.seekg(int64_t(vocabulary) * sizeof(int32_t) + head_bytes +
                   (config.block - 1) * (sizeof(int32_t) + sizeof(float)),
               std::ios::cur);
    require(bool(file.read(reinterpret_cast<char*>(reference.data()), reference.size() * sizeof(float))),
            "DFlash2 parity reference rows missing");
    DraftExecution execution;
    DraftTarget target;
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat16);
    target.table = ::tyloi::cuda::zeros({config.vocabulary, width}, options);
    auto embeddings = ::tyloi::cuda::tensor(embedding).reshape({2, width}).to(::tyloi::kCUDA).to(::tyloi::kFloat16);
    target.table.dense().select(0, anchor).copy_(embeddings.select(0, 0));
    target.table.dense().select(0, config.mask).copy_(embeddings.select(0, 1));
    // An identity target head reveals the already normalized draft rows in
    // its first H logits, without adding a production debugging API.
    if (real_head.empty()) {
        target.head = ::tyloi::cuda::zeros({config.vocabulary, width}, options);
        auto identity = ::tyloi::cuda::zeros({width, width}, options.device(::tyloi::kCPU).dtype(::tyloi::kFloat32));
        for (int i = 0; i < width; ++i)
            identity.data_ptr<float>()[int64_t(i) * (width + 1)] = 1.f;
        target.head.dense().narrow(0, 0, width).copy_(identity.to(::tyloi::kCUDA).to(::tyloi::kFloat16));
    } else {
        tyloi::models::GgufSource source(real_head);
        auto head = tyloi::weights::load_gguf(source, "model.output.weight", execution.device);
        require(head.out == config.vocabulary && head.neuron_len == width,
                "DFlash2 parity target head geometry differs");
        if (!benchmark_overlap && !overlap_parity) {
            const auto packed = head.packed.cpu();
            std::ofstream output(case_path.parent_path() / "target-head.bin", std::ios::binary);
            output.write(static_cast<const char*>(packed.data_ptr()), packed.nbytes());
            require(bool(output), "Could not export target head for Strata parity");
        }
        std::cout << "parity_head type=" << int(head.type) << " vocabulary=" << config.vocabulary << '\n';
        target.head = Tensor{std::make_shared<tyloi::GgmlQuantizedTensor>(std::move(head))};
    }
    const auto history =
        ::tyloi::cuda::tensor(taps).reshape({1, rows, width * int64_t(config.target_layers.size())}).to(::tyloi::kCUDA);
    auto id = ::tyloi::cuda::tensor(std::vector<int64_t>{anchor}).reshape({1, 1}).to(::tyloi::kCUDA);
    if (overlap_parity) {
        require(rows >= tyloi::cuda::dflash2::kQ8TileRows, "DFlash2 parity history is too short");
        GraphMode graphs("0");
        ContextOverlapMode overlap("0");
        auto eager = std::make_unique<DraftCase>(execution, target, directory, width, config.vocabulary,
                                                 int(config.target_layers.back() + 1));
        ContextOverlapMode::set("1");
        auto combined = std::make_unique<DraftCase>(execution, target, directory, width, config.vocabulary,
                                                    int(config.target_layers.back() + 1));
        const int64_t start = int64_t(rows) + header[3];
        eager->seed(history, start);
        combined->seed(history, start);
        const auto exact = [](const ::tyloi::DenseTensor& a, const ::tyloi::DenseTensor& b, const char* message) {
            const auto x = a.cpu().contiguous(), y = b.cpu().contiguous();
            require(x.scalar_type() == y.scalar_type() && x.sizes() == y.sizes() &&
                        !std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes()),
                    message);
        };
        for (int step = 0; step < 16; ++step) {
            const int count = 1 + step % tyloi::cuda::dflash2::kQ8TileRows;
            const auto features = history.narrow(1, (step * 13) % (rows - count + 1), count);
            GraphMode::set("0");
            eager->append(features, eager->position());
            const auto expected = eager->block(id, std::min(3, eager->model().maximum_draft_depth())).clone();
            GraphMode::set("1");
            ContextOverlapMode::set("1");
            const auto actual =
                combined->block(id, std::min(3, combined->model().maximum_draft_depth()), features).clone();
            exact(expected, actual, "Real DFlash2 fixed-context graph changed draft logits");
            require(combined->captures == int(step == 0 && default_context()->supports_async_allocations()),
                    "Real DFlash2 commit width caused additional graph preparation");
            const auto last = features.narrow(1, count - 1, 1);
            const auto reference = eager->snapshot(eager->position(), last);
            const auto state = combined->snapshot(combined->position(), last);
            for (std::size_t layer = 0; layer < rings(reference).size(); ++layer) {
                exact(rings(reference)[layer].k.dense(), rings(state)[layer].k.dense(),
                      "Real DFlash2 padded commit changed K or an untouched ring cell");
                exact(rings(reference)[layer].v.dense(), rings(state)[layer].v.dense(),
                      "Real DFlash2 padded commit changed V or an untouched ring cell");
            }
        }
        std::cout << "Real DFlash2 weights fixed-context graph, M1..8 changed commits, exact eager logits and KV, one "
                     "preparation: 16 cases PASS\n";
        return;
    }
    if (benchmark_overlap) {
        require(rows >= 4, "DFlash2 parity history is too short");
        GraphMode graphs("1");
        ContextOverlapMode overlap("0");
        std::array<std::unique_ptr<DraftCase>, 2> drafts;
        drafts[0] = std::make_unique<DraftCase>(execution, target, directory, width, config.vocabulary,
                                                int(config.target_layers.back() + 1));
        ContextOverlapMode::set("1");
        drafts[1] = std::make_unique<DraftCase>(execution, target, directory, width, config.vocabulary,
                                                int(config.target_layers.back() + 1));
        for (auto& draft : drafts)
            draft->seed(history, int64_t(rows) + header[3]);
        const auto stream = mfq_current_cuda_stream();
        std::vector<::tyloi::DenseTensor> expected;
        float median[2]{};
        const auto round = [&](DraftCase& draft, int iteration) {
            const int count = 1 + iteration % 4;
            const auto features = history.narrow(1, (iteration * 13) % (rows - count + 1), count);
            return draft.block(id, 3, features);
        };
        for (int mode = 0; mode < 2; ++mode) {
            ContextOverlapMode::set(mode ? "1" : "0");
            for (int i = 0; i < 16; ++i) {
                const auto logits = round(*drafts[mode], i);
                if (i >= 12) {
                    const auto host = logits.cpu().contiguous();
                    if (!mode)
                        expected.push_back(host.clone());
                    else
                        require(std::memcmp(host.data_ptr(), expected[i - 12].data_ptr(), host.nbytes()) == 0,
                                "Real-weight DFlash2 overlapped context changed draft logits");
                }
            }
            std::vector<float> samples;
            for (int sample = 0; sample < 7; ++sample) {
                Event begin(0), end(0);
                begin.record(stream);
                for (int i = 0; i < 32; ++i)
                    (void)round(*drafts[mode], 16 + sample * 32 + i);
                end.record(stream);
                end.synchronize();
                float ms = 0;
                TYLOINFER_CUDA_CHECK(cudaEventElapsedTime(&ms, begin.get(), end.get()));
                samples.push_back(ms * 1000.f / 32);
            }
            std::sort(samples.begin(), samples.end());
            median[mode] = samples[samples.size() / 2];
            std::cout << "dflash_context_draft_block mode=" << (mode ? "overlap" : "serial")
                      << " commit_rows=1..4 depth=3 median_us=" << median[mode] << " sample_min_us=" << samples.front()
                      << " sample_max_us=" << samples.back() << " real_weights=1 byte_exact=1\n";
        }
        drafts[1].reset();
        drafts[0].reset();
        std::cout << "dflash_context_draft_block_gain percent=" << 100.f * (median[0] - median[1]) / median[0] << '\n';
        return;
    }
    auto draft = std::make_unique<DraftCase>(execution, target, directory, width, config.vocabulary,
                                             int(config.target_layers.back() + 1));
    draft->seed(history, int64_t(rows) + header[3]);
    const auto maximum = draft->model().maximum_draft_depth();
    const int count = real_head.empty() ? std::min(3, maximum) : maximum;
    if (!real_head.empty()) {
        const auto logits = draft->block(id, count).contiguous().cpu();
        const auto tokens = draft->greedy(id, count);
        nlohmann::json report{{"tokens", tokens}, {"position", int64_t(rows) + header[3]}, {"requested", count}};
        std::ofstream(case_path.parent_path() / "native-head.json") << report.dump(2) << '\n';
        std::ofstream output(case_path.parent_path() / "native-head-logits.f32", std::ios::binary);
        output.write(static_cast<const char*>(logits.data_ptr()), logits.nbytes());
        require(bool(output), "Could not export native parity logits");
        std::cout << "DFlash2 real input and target head " << report.dump() << '\n';
        return;
    }
    const auto logits = draft->block(id, count).narrow(-1, 0, width).contiguous().cpu();
    double minimum = 1.;
    for (int row = 0; row < count; ++row) {
        double dot = 0, aa = 0, bb = 0;
        for (int d = 0; d < width; ++d) {
            const double a = logits.data_ptr<float>()[row * width + d], b = reference[(row + 1) * width + d];
            dot += a * b;
            aa += a * a;
            bb += b * b;
        }
        const double cosine = dot / std::sqrt(aa * bb + 1e-30);
        minimum = std::min(minimum, cosine);
        std::cout << "native draft row=" << row + 1 << " cosine=" << cosine
                  << " norm_ratio=" << std::sqrt(aa / (bb + 1e-30)) << '\n';
    }
    require(minimum >= .98, "DFlash2 real-weight block differs from the torch model reference");
    std::cout << "DFlash2 real-weight full block numerical parity PASS\n";
}
void run(const std::filesystem::path& directory, bool shared_pool = false) {
    fixture(directory);
    DraftExecution execution;
    DraftTarget target;
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
    target.table = ::tyloi::cuda::full({1024, 64}, .01, options);
    auto head = ::tyloi::cuda::full({1024, 64}, -1000. / 64, options.device(::tyloi::kCPU));
    for (int rank = 0; rank < 15; ++rank)
        head.select(0, 700 + rank).fill_((15.f - rank) / 64);
    head.select(0, 777).fill_(0);
    target.head = head.to(::tyloi::kCUDA);
    const auto graph_context = tyloi::cuda::default_context();
    const auto pool =
        shared_pool ? tyloi::cuda::GraphPoolLease::acquire(graph_context, mfq_current_cuda_stream()) : nullptr;
    context_graph_reference(execution, target, directory);
    auto draft = std::make_unique<DraftCase>(execution, target, directory);
    require(draft->model().blockwise_drafting(), "DFlash2 block adapter missing");
    auto history = ::tyloi::cuda::zeros({1, 33, 64}, options);
    draft->seed(history, 33);
    require(draft->position() == 33, "DFlash2 prompt tail did not advance");
    bool invalid = false;
    try {
        draft->append(history.narrow(1, 0, 1), 34);
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    require(invalid && draft->position() == 33, "DFlash2 accepted an uncommitted context gap");
    draft->append(history.narrow(1, 0, 1), 33);
    require(draft->supports_prefix(), "DFlash2 disabled prefix reuse");
    const auto saved = draft->snapshot(34, history.narrow(1, 0, 1));
    draft->append(history.narrow(1, 0, 1), 34);
    draft->restore(saved);
    if (draft->model().compact_kv) {
        auto legacy = saved;
        for (auto& layer : rings(legacy)) {
            layer.k = ops::cast(layer.k, tyloi::kFloat32);
            layer.v = ops::cast(layer.v, tyloi::kFloat32);
        }
        draft->restore(legacy);
    }
    auto incompatible = saved;
    for (auto& layer : rings(incompatible)) {
        layer.k = ops::cast(layer.k, tyloi::kFloat16);
        layer.v = ops::cast(layer.v, tyloi::kFloat16);
    }
    bool rejected = false;
    try {
        draft->restore(incompatible);
    } catch (const CudaSessionStateError&) {
        rejected = true;
    }
    require(rejected, "DFlash2 accepted a snapshot with a different KV format");
    const auto restored = draft->snapshot(34, saved.last_target_hidden);
    for (std::size_t i = 0; i < rings(restored).size(); ++i) {
        for (const auto& pair : {std::pair{rings(restored)[i].k.dense(), rings(saved)[i].k.dense()},
                                 std::pair{rings(restored)[i].v.dense(), rings(saved)[i].v.dense()}}) {
            const auto a = pair.first.cpu(), b = pair.second.cpu();
            require(a.scalar_type() == b.scalar_type() && a.nbytes() == b.nbytes() &&
                        !std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()),
                    "DFlash2 failed to restore committed KV");
        }
    }
    require(draft->position() == 34 && saved.bytes > 64 * sizeof(float), "DFlash2 prefix snapshot lost its KV rings");
    auto previous = ::tyloi::cuda::full({1, 1}, 3, options.dtype(::tyloi::kInt64));
    auto logits = draft->block(previous, 3);
    const auto* graph_setting = tyloi::cuda::env_lookup("TYLOINFER_DFLASH2_GRAPH");
    const bool graph_enabled =
        graph_context->supports_async_allocations() && (!graph_setting || graph_setting[0] != '0');
    require(draft->captures == int(graph_enabled) && (draft->workspace > 0) == graph_enabled,
            "DFlash2 capture did not publish its temporary allocation requirement");
    require(logits.sizes().vec() == std::vector<int64_t>({1, 3, 1024}), "DFlash2 draft shape differs");
    for (int row = 0; row < 3; ++row) {
        auto selected = draft->select(logits.narrow(1, row, 1), previous);
        require(sample_greedy_cuda(selected.reshape({1, 1024})).item<int64_t>() == 777,
                "DFlash2 selector ignored the predecessor/successor score");
        previous.fill_(777);
    }
    previous.fill_(3);
    draft->check_conditional(previous);
    (void)draft->block(previous, 3);
    require(draft->captures == 0 && draft->workspace == 0,
            "DFlash2 restored workspace during an unchanged graph replay");
    require(draft->greedy(previous, 3) == std::vector<std::int64_t>({777, 777, 777}),
            "DFlash2 module greedy walk lost the current compact block or anchor");
    for (int depth : {4, 6, 7}) {
        require(draft->block(previous, depth).size(1) == depth,
                "DFlash2 eight-row block truncated a supported draft depth");
        require(draft->greedy(previous, depth) == std::vector<std::int64_t>(depth, 777),
                "DFlash2 wide greedy walk lost a proposal or reused stale rows");
    }
    previous.fill_(777);
    draft->append(history.narrow(1, 0, 1), 34);
    require(draft->block(previous, 1).size(1) == 1, "DFlash2 cached graph failed to change draft depth");
    draft->restore(saved);
    require(draft->block(previous, 2).size(1) == 2, "DFlash2 cached graph lost restored prefix rings");
    draft->reset();
    require(draft->position() == 0, "DFlash2 reset retained context");
    draft->seed(history, 33);
    require(draft->block(previous, 3).size(1) == 3, "DFlash2 cached graph could not restart a fresh request");
    draft.reset();
    require(graph_context->has_graph_pool(mfq_current_cuda_stream()) == shared_pool,
            "DFlash2 released another model's graph pool or retained its own");
    const std::array<std::int64_t, 2> layers{0, 2};
    tyloi::models::TargetTaps capture(layers, 4, execution.device);
    const auto hidden = ::tyloi::cuda::arange(48, options).reshape({1, 2, 24});
    capture.capture(0, hidden);
    capture.capture(2, hidden + 10);
    const auto combined = capture.finish({}).dense();
    require(combined.sizes().vec() == std::vector<int64_t>({1, 2, 12}), "DFlash2 target feature width differs");
    const auto first = hidden.reshape({1, 2, 4, 6}).mean(2);
    require((combined.narrow(-1, 0, 6) - first).abs().max().item<float>() == 0.f &&
                (combined.narrow(-1, 6, 6) - first - 10).abs().max().item<float>() == 0.f,
            "DFlash2 target features are not the mean of the residual streams");
}
} // namespace
int main(int argc, char** argv) {
    // These checks exercise host packing and must work without a CUDA device.
    if (argc >= 2 &&
        (std::string(argv[1]) == "--weight-quant-check" || std::string(argv[1]) == "--weight-quant-bench")) {
        try {
            if (argc == 2 && std::string(argv[1]) == "--weight-quant-check")
                check_weight_quantization();
            else if (argc == 4)
                benchmark_weight_quantization(std::stoi(argv[2]), std::stoi(argv[3]));
            else
                throw std::invalid_argument("weight quantization test arguments differ");
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
        return 77;
    try {
        // Keep the stream owner alive across short, independently allocated
        // fixtures and their graph executables, including instrumented runs.
        tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
        auto execution = executor.enter();
        std::cout << std::unitbuf;
        if (argc == 2 && std::string(argv[1]) == "--draft-input-check") {
            check_draft_inputs();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--dense-target-hidden-check") {
            check_dense_target_hidden();
            return 0;
        }
        if (argc == 4 && std::string(argv[1]) == "--greedy-packet-bench") {
            benchmark_greedy_packet(std::stoi(argv[2]), std::stoi(argv[3]));
            return 0;
        }
        if (argc == 3 && (std::string(argv[1]) == "--package-present" || std::string(argv[1]) == "--package-off")) {
            const bool present = std::string(argv[1]) == "--package-present";
            require(bool(tyloi::optimizations::dflash2::resolve()) == present, "DFlash2 plugin selection differs");
            require(tyloi::plugins::loaded("dflash2") == present, "disabled DFlash2 plugin was mapped");
            if (present) {
                check_greedy_selector_walk();
                auto* api = tyloi::optimizations::dflash2::resolve();
                require(api->struct_size >= sizeof(*api) && api->verification_width, "missing DFlash2 planner");
                const auto certain = std::int64_t(std::uint64_t(std::bit_cast<std::uint32_t>(1.f)) << 32);
                const std::array walk{certain, certain, certain, certain, certain, certain, certain};
                require(api->initial_width && api->initial_width(7, 1) == 7 && api->initial_width(7, 2) == 3 &&
                            api->initial_width(7, 3) == 1 && api->initial_width(3, 8) == 1,
                        "DFlash2 initial draft budget differs");
                require(api->verification_width(walk.data(), 7, 7, 12., 15.) == 7 &&
                            api->verification_width(walk.data(), 7, 3, 12., 15.) == 3 &&
                            api->verification_width(walk.data(), 7, 7, 6., 15.) == 3 &&
                            api->verification_width(nullptr, 7, 7, 12., 15.) == 0,
                        "DFlash2 planner width differs");
                require(api->plan_with_history && api->plan_with_history(walk.data(), 7, 7, 12., 15., 0, 0) == 7 &&
                            api->plan_with_history(walk.data(), 7, 7, 12., 15., 0, 7) == 3 &&
                            api->plan_with_history(walk.data(), 7, 7, 12., 15., 8, 15) == 7 &&
                            api->plan_with_history(walk.data(), 7, 7, 12., 15., 2, 1) == 0,
                        "DFlash2 verification history differs");
            }
            run(argv[2]);
            batch_draft_reference(std::filesystem::path(argv[2]) / "batch");
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--greedy-selector-check") {
            check_greedy_selector_walk();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--greedy-probability-check") {
            check_greedy_probability();
            check_combined_sampling_packet();
            check_greedy_packet_export();
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--batch-draft-check") {
            batch_draft_reference(argv[2]);
            return 0;
        }
        if (argc == 4 && std::string(argv[1]) == "--batch-model-check") {
            batch_draft_reference(argv[2], argv[3]);
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--context-overlap-check") {
            context_overlap_reference(argv[2]);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--bf16-kv-check") {
            check_bf16_context();
            check_tiled_attention();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--mapped-codebook-check") {
            check_mapped_selector();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--staged-codebook-check") {
            check_mapped_selector(true);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--pointwise-check") {
            check_pointwise_q8();
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--pointwise-bench") {
            pointwise_benchmark(std::stoi(argv[2]) != 0);
            return 0;
        }
        if (argc == 4 && std::string(argv[1]) == "--model-parity") {
            model_parity(argv[2], argv[3]);
            return 0;
        }
        if (argc == 4 && std::string(argv[1]) == "--context-overlap-parity") {
            model_parity(argv[2], argv[3], {}, false, true);
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "--model-parity-head") {
            model_parity(argv[2], argv[3], argv[4]);
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "--context-overlap-bench") {
            model_parity(argv[2], argv[3], argv[4], true);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--rotary-bench") {
            rotary_benchmark();
            return 0;
        }
        if (argc >= 2 && std::string(argv[1]) == "--projection-bench") {
            projection_benchmark(argc > 2 ? std::stoi(argv[2]) : 0);
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "--prompt-projection-bench") {
            prompt_projection_benchmark(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]));
            return 0;
        }
        if (argc == 10 && std::string(argv[1]) == "--context-attention-bench") {
            context_attention_benchmark(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]),
                                        std::stoi(argv[6]), std::stoi(argv[7]), std::stoi(argv[8]), std::stoi(argv[9]));
            return 0;
        }
        if (argc >= 2 && std::string(argv[1]) == "--attention-bench") {
            attention_benchmark(argc > 2 && std::stoi(argv[2]) == 16, argc > 3 ? std::stoi(argv[3]) : 0);
            return 0;
        }
        if (argc == 2 && (std::string(argv[1]) == "--normalization-bench" ||
                          std::string(argv[1]) == "--normalization-fused-bench")) {
            normalization_benchmark(std::string(argv[1]) == "--normalization-fused-bench");
            return 0;
        }
        if (argc != 2)
            throw std::invalid_argument("DFlash2 test requires a workspace fixture directory");
        check_draft_inputs();
        check_greedy_selector_walk();
        check_device_enqueue();
        check_mapped_selector();
        check_mapped_selector(true);
        check_bf16_context();
        check_pointwise_q8();
        check_rms_q8();
        check_tiled_attention();
        check_rotary_table();
        check_tiled_gemm();
        check_kernels();
        run(argv[1]);
        run(std::filesystem::path(argv[1]) / "shared-pool", true);
        context_overlap_reference(std::filesystem::path(argv[1]) / "overlap");
        std::cout << "DFlash2 convolution/RMS/RoPE/attention/loader/block draft/selector/ring/target capture passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
