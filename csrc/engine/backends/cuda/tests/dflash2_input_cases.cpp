#include "dflash2_cases.h"
#include "engine/models/dflash2/weight_quant.h"
#include "engine/models/common/target_taps.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/kernels/attention/dflash2/attention.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/tensor/encoding/ggml/quant.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <climits>
#include <cstring>
#include <iostream>

namespace dflash2_test {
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
    const auto options = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kInt64);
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
            for (auto type : {tyloi::tensor::kFloat32, tyloi::tensor::kFloat16, tyloi::tensor::kBFloat16})
                for (bool masked : {false, true}) {
                    auto host = ::tyloi::cuda::empty(
                        {masked ? 1 : rows, width},
                        tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
                    for (int64_t i = 0; i < host.numel(); ++i)
                        host.data_ptr<float>()[i] = .31f * std::sin(float(i) * .017f);
                    auto input = host.to(tyloi::tensor::kCUDA, type), saved = input.clone();
                    auto mask = ::tyloi::cuda::empty({width}, host.options());
                    for (int i = 0; i < width; ++i)
                        mask.data_ptr<float>()[i] = .17f * std::cos(float(i) * .021f);
                    mask = mask.to(tyloi::tensor::kCUDA);
                    auto expected = ::tyloi::cuda::empty({rows, width}, mask.options());
                    auto storage = ::tyloi::cuda::full({int64_t(rows) * width + 2}, -12345.f, mask.options());
                    const auto kind = type == tyloi::tensor::kFloat32   ? df::DraftEmbeddingType::Float32
                                      : type == tyloi::tensor::kFloat16 ? df::DraftEmbeddingType::Float16
                                                                        : df::DraftEmbeddingType::BFloat16;
                    const auto run = [&] {
                        auto rounded = input.to(tyloi::tensor::kBFloat16).to(tyloi::tensor::kFloat32);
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
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, mfq_current_cuda_device());
    const std::array<std::int64_t, 3> layers{1, 4, 7};
    int cases = 0;
    for (int rows : {1, 3, 17})
        for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32}) {
            const auto options = tyloi::tensor::TensorOptions().device(device).dtype(tyloi::tensor::kFloat32);
            auto hidden = ::tyloi::cuda::arange(rows * 32, options).reshape({1, rows, 32}).to(dtype);
            require(TargetTaps({}, 1, device).finish(hidden).dense().data_ptr() == hidden.data_ptr(),
                    "Dense target without external draft changed its raw hidden state");
            for (int pass = 0; pass < 2; ++pass) {
                TargetTaps taps(layers, 1, device);
                std::vector<tyloi::tensor::DenseTensor> expected;
                for (int layer = 0; layer < 8; ++layer) {
                    auto value = (hidden.to(tyloi::tensor::kFloat32) + float(layer + pass * 10)).to(dtype);
                    taps.capture(layer, value);
                    if (layer == 1 || layer == 4 || layer == 7)
                        expected.push_back(value.to(tyloi::tensor::kFloat32));
                }
                const auto actual = taps.finish(hidden).dense(), reference = ::tyloi::cuda::cat(expected, -1);
                const auto actual_host = actual.cpu(), reference_host = reference.cpu();
                require(actual.sizes().vec() == std::vector<int64_t>({1, rows, 96}) &&
                            actual.scalar_type() == tyloi::tensor::kFloat32 &&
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
    const auto options = tyloi::tensor::TensorOptions().device(device).dtype(tyloi::tensor::kFloat32);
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
            std::vector<tyloi::tensor::DenseTensor> expected;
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
    const auto options = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
    int checked = 0;
    const int threads = mfq_get_num_threads();
    for (int columns : {32, 96, 512, 1536})
        for (int rows : {1, 7, 33, 129})
            for (auto dtype : {tyloi::tensor::kFloat32, tyloi::tensor::kFloat16, tyloi::tensor::kBFloat16}) {
                auto raw = ::tyloi::cuda::empty({rows, columns}, options);
                for (int i = 0; i < raw.numel(); ++i)
                    raw.data_ptr<float>()[i] = i % 37 == 0 ? 0.f : std::sin(i * .17f) * .2f;
                auto input = raw.to(dtype);
                const auto reference = input.to(tyloi::tensor::kFloat32).contiguous();
                auto expected =
                    ::tyloi::cuda::empty({rows * int64_t(tyloi::encoding::ggml::row_bytes(GGML_TYPE_Q8_0, columns))},
                                         options.dtype(tyloi::tensor::kUInt8));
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
void check_device_enqueue() {
    using namespace tyloi::cuda;
    const auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    const auto lease = GraphPoolLease::acquire(context, stream);
    auto input = ::tyloi::cuda::full({32}, 1, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA));
    tyloi::tensor::DenseTensor output;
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
} // namespace dflash2_test
