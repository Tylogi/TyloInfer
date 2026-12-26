#pragma once
// Extends paired_ple_test and the existing test_row_graph_upload contract.
// Arithmetic surrounding PLE is synthetic: only submission scale is modeled.
#include "engine/weights/source/source.h"
#include "engine/weights/rows/gguf.h"
#include "engine/models/common/ple.h"
#include "engine/ops/ops.h"
#include "engine/backends/cuda/native/graph.h"
#include "engine/backends/cuda/ops/sampling/launch.h"
#include <cmath>
#include "ggml-quants.h"

namespace tyloi::cuda::test {
using Clock = std::chrono::steady_clock;
inline double us(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}
inline void host_require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
// Same range-reader source contract as RowTableSource in gguf_prefill_fusion_test.
class HostRows final : public source::Source {
  public:
    static constexpr int rows = 65536, width = 128;
    std::shared_ptr<std::vector<std::byte>> data;
    std::shared_ptr<std::atomic<std::size_t>> calls = std::make_shared<std::atomic<std::size_t>>(0);
    std::shared_ptr<std::atomic<std::size_t>> read_bytes = std::make_shared<std::atomic<std::size_t>>(0);
    std::vector<TensorMetadata> records;
    HostRows()
        : data(std::make_shared<std::vector<std::byte>>(rows * ggml_row_size(GGML_TYPE_IQ4_NL, width))),
          records{{"rows", "GGUF_IQ4_NL", "GGUF_IQ4_NL", std::vector<std::int64_t>{rows, width}, data->size()}} {
        // Valid independent IQ4_NL rows. CPU decode is the numerical reference.
        const auto stride = ggml_row_size(GGML_TYPE_IQ4_NL, width);
        for (int row = 0; row < rows; ++row) {
            auto* blocks = reinterpret_cast<block_iq4_nl*>(data->data() + row * stride);
            for (int b = 0; b < width / 32; ++b) {
                blocks[b].d = ggml_fp32_to_fp16(float(1 + row % 31) / 256.f);
                for (int q = 0; q < 16; ++q)
                    blocks[b].qs[q] = std::uint8_t(row * 17 + b * 13 + q * 11);
            }
        }
    }
    const std::vector<std::filesystem::path>& source_paths() const noexcept override {
        static const std::vector<std::filesystem::path> x;
        return x;
    }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override {
        static const std::unordered_map<std::string, std::string> x;
        return x;
    }
    const std::vector<TensorMetadata>& tensors() const noexcept override { return records; }
    const TensorMetadata* find_tensor(std::string_view name) const noexcept override {
        return name == "rows" ? &records[0] : nullptr;
    }
    bool supports_parallel_tensor_reads() const noexcept override { return true; }
    TensorReader tensor_reader(std::string_view) const override {
        return [bytes = data, count = calls, total = read_bytes](std::uint64_t at, std::byte* out, std::size_t n) {
            if (at > bytes->size() || n > bytes->size() - at)
                throw std::out_of_range("host chain fixture range");
            ++*count;
            *total += n;
            std::memcpy(out, bytes->data() + at, n);
        };
    }
    void read_range_into(std::string_view name, std::uint64_t at, std::byte* out, std::size_t n) const override {
        tensor_reader(name)(at, out, n);
    }
    const std::vector<std::string>& assets() const noexcept override {
        static const std::vector<std::string> x;
        return x;
    }
    bool has_asset(std::string_view) const noexcept override { return false; }
    std::vector<std::byte> read_asset(std::string_view) const override { throw std::out_of_range("no asset"); }
};
inline nlohmann::json distribution(const std::vector<double>& values) {
    auto sorted = values;
    std::sort(sorted.begin(), sorted.end());
    return {{"mean", std::accumulate(sorted.begin(), sorted.end(), 0.) / sorted.size()},
            {"p50", sorted[sorted.size() / 2]},
            {"p95", sorted[std::size_t((sorted.size() - 1) * .95)]}};
}
inline void decode_host_case(int iterations, Device device, int padding, bool serviced, bool timing, bool publish,
                             int tokens = 1) {
    HostRows source;
    auto table = std::make_shared<weights::GgufRows>(source, "rows");
    Tensor encoded(std::make_shared<weights::Rows>(table));
    // 16 x 128 = 2048 elements, matching the frozen Q4 PLE lookup geometry.
    std::vector<std::int64_t> offsets(16), vocab(16, 4093);
    for (int i = 0; i < 16; ++i)
        offsets[i] = i * 4096;
    models::common::NgramEmbedding embedding({encoded}, HostRows::rows, 128, 3, 8, 999, {1237, 8713, 16381}, offsets,
                                             vocab);
    models::common::NgramEmbedding::State state;
    auto host_ids = cuda::tensor(std::vector<std::int64_t>(tokens, 43)).reshape({1, tokens});
    auto stage = embedding.graph_stage(state, 1, tokens, device);
    host_require(stage->mapped_rows() == (tokens == 1), "fixture missed mapped/DMA geometry");
    auto scratch = cuda::zeros({8192}, TensorOptions().device(device).dtype(kFloat32));
    auto copy_source = cuda::zeros({294912}, TensorOptions().device(device).dtype(kUInt8));
    auto copy_destination = cuda::empty({294912}, copy_source.options());
    const auto stream = mfq_current_cuda_stream();
    DecodeWindow window(stream);
    std::shared_ptr<DecodeWindow::Signal> signal = window.signal();
    Tensor selected;
    auto published = cuda::empty({1}, TensorOptions().device(kCPU).dtype(kInt64).pinned_memory(true));
    std::map<std::string, double> sample;
    auto issue = [&] {
        auto t = Clock::now();
        embedding.prefetch(state, host_ids);
        sample["prefetch_us"] += us(t, Clock::now());
    };
    auto upload = [&] {
        auto t = Clock::now();
        embedding.upload_graph(state, host_ids, *stage);
        sample["collect_packet_us"] += us(t, Clock::now());
    };
    issue();
    upload();
    stage->decode();
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
    Event start(cudaEventDefault), end(cudaEventDefault);
    const auto boundary = [&](Event& event) {
        cudaStreamCaptureStatus capture;
        TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        TYLOINFER_CUDA_CHECK(cudaEventRecordWithFlags(
            event.get(), stream,
            capture == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault));
    };
    const auto forward = [&] {
        if (timing)
            boundary(start);
        if (serviced)
            window.enroll({stage.get(),
                           [&, signal] {
                               signal->reset();
                               issue();
                           },
                           [&, signal] {
                               auto t = Clock::now();
                               signal->wait_route();
                               sample["route_wait_us"] += us(t, Clock::now());
                               auto scope = window.transfer_scope();
                               upload();
                               t = Clock::now();
                               signal->publish(stage->mapped_rows());
                               sample["publish_us"] += us(t, Clock::now());
                           },
                           {},
                           [signal] { signal->cancel(); }});
        for (int i = 0; i < std::min(padding, 40); ++i)
            scratch.fill_(1.f);
        if (serviced)
            signal->wait_device();
        stage->decode();
        if (padding)
            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(copy_destination.data_ptr(), copy_source.data_ptr(), 294912,
                                                 cudaMemcpyDeviceToDevice, stream));
        for (int i = 40; i < padding; ++i)
            scratch.fill_(1.f);
        auto logits = stage->output().dense().reshape({1, tokens * 2048});
        selected = ::tyloi::ops::sample_greedy(logits);
        if (publish)
            window.publish_readout(selected, published);
        if (timing)
            boundary(end);
    };
    capture_test_window(window, forward, [&] { scratch.zero_(); });
    std::map<std::string, std::vector<double>> samples;
    std::vector<nlohmann::json> raw;
    std::size_t checked = 0, nonfinite = 0, source_calls = 0, source_bytes = 0;
    for (int rep = -5; rep < iterations; ++rep) {
        sample.clear();
        const auto context = embedding.context(state);
        auto* token = host_ids.data_ptr<std::int64_t>();
        for (int i = 0; i < tokens; ++i)
            token[i] = std::int64_t(((rep + 6) * 37 + i * 13) % 997);
        const auto hashes = models::common::ngram_hashes(token, 1, tokens, 3, 8, 999, {1237, 8713, 16381}, offsets,
                                                         vocab, context, true);
        const auto reads_before = source.calls->load(), bytes_before = source.read_bytes->load();
        auto before = window.replay_wall_ns();
        auto t = Clock::now();
        // Batch Q4 stages rows before launch. Legacy served path is a separate sensitivity control.
        issue();
        if (!serviced)
            upload();
        auto t1 = Clock::now();
        window.run();
        auto t2 = Clock::now();
        auto ids = ::tyloi::ops::read_integers(publish ? Tensor(published) : selected);
        auto t3 = Clock::now();
        if (timing) {
            float ms = 0;
            TYLOINFER_CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), end.get()));
            sample["device_graph_span_us"] = ms * 1000.;
        }
        auto after = window.replay_wall_ns();
        const char* labels[] = {"reset_us",  "launch_flush_us", "serve_us",           "completion_wait_us",
                                "finish_us", "observe_us",      "window_accounted_us"};
        for (int i = 0; i < 7; ++i)
            sample[labels[i]] = (after[i] - before[i]) / 1000.;
        sample["prelaunch_us"] = us(t, t1);
        sample["window_wall_us"] = us(t1, t2);
        sample["result_read_publish_us"] = us(t2, t3);
        sample["total_us"] = us(t, t3);
        if (rep >= 0) {
            source_calls += source.calls->load() - reads_before;
            source_bytes += source.read_bytes->load() - bytes_before;
        }
        host_require(ids.size() == 1, "result missing");
        host_require(embedding.context(state).tokens == hashes.next.tokens, "stale ngram context");
        // Excluded from timing: changing packet/output bits and CPU row reference, including finite checks.
        if (rep < 0 || rep % 17 == 0 || rep == iterations - 1) {
            auto actual = stage->output().dense().cpu();
            std::vector<std::uint16_t> expected;
            float best = -INFINITY;
            std::int64_t argmax = 0;
            int index = 0;
            for (auto id : hashes.ids) {
                std::array<float, 128> row;
                table->decode_row(id, row.data());
                for (float f : row) {
                    auto half = ggml_fp32_to_fp16(f);
                    float rounded = ggml_fp16_to_fp32(half);
                    if (!std::isfinite(rounded))
                        ++nonfinite;
                    if (rounded > best) {
                        best = rounded;
                        argmax = index;
                    }
                    ++index;
                    expected.push_back(half);
                }
            }
            host_require(!nonfinite, "nonfinite fixture");
            host_require(!std::memcmp(actual.data_ptr(), expected.data(), expected.size() * 2),
                         "PLE CPU reference mismatch");
            host_require(ids[0] == argmax, "stale or incorrect result publication");
            checked += expected.size();
        }
        if (rep >= 0) {
            for (auto [key, value] : sample)
                samples[key].push_back(value);
            raw.push_back(sample);
        }
    }
    nlohmann::json stats;
    for (auto& [name, values] : samples)
        stats[name] = distribution(values);
    std::cout << nlohmann::json{{"suite", "decode_host_chain"},
                                {"path", serviced ? "legacy_served" : "batch_preloaded"},
                                {"publication", publish ? "captured_publish_readout" : "production_read_integers"},
                                {"timing_events", timing},
                                {"padding_kernels", padding},
                                {"nodes", window.nodes()},
                                {"segments", window.segments()},
                                {"d2d_bytes", padding ? 294912 : 0},
                                {"arithmetic", "synthetic fill kernels plus frozen 294912-byte D2D; not whole model"},
                                {"tokens", tokens},
                                {"rows", 16 * tokens},
                                {"width", 128},
                                {"packet_bytes", 1408 * tokens},
                                {"mapped", stage->mapped_rows()},
                                {"source", "synthetic IQ4_NL host RAM; no SSD or model requests"},
                                {"iterations", iterations},
                                {"source_read_calls", source_calls},
                                {"source_read_bytes", source_bytes},
                                {"checked_half_values", checked},
                                {"nonfinite", nonfinite},
                                {"stats_us", stats},
                                {"samples", raw}}
                     .dump()
              << '\n'
              << std::flush;
}
inline void decode_readout_contract(Device device) {
    int comparisons = 0, failures = 0;
    for (int rows : {1, 2, 8, 64}) {
        Tensor surviving;
        std::vector<std::int64_t> expected(rows);
        {
            auto logits = cuda::zeros({rows, 257}, TensorOptions().device(device).dtype(kFloat32));
            auto host = cuda::empty({rows, 257}, TensorOptions().device(kCPU).dtype(kFloat32));
            DecodeWindow window(mfq_current_cuda_stream());
            auto packet = window.buffer({rows, 1}, TensorOptions().device(kCPU).dtype(kInt64).pinned_memory(true));
            Tensor result;
            bool fail = false;
            capture_test_window(
                window,
                [&] {
                    result = ::tyloi::ops::sample_greedy(logits).dense().reshape({rows, 1});
                    window.publish_readout(result, packet);
                    window.enroll({&fail,
                                   [] {},
                                   [&] {
                                       if (fail)
                                           throw std::runtime_error("injected readout failure");
                                   },
                                   {},
                                   [] {}});
                },
                [] {});
            window.retain_result(result);
            for (int epoch = 0; epoch < 31; ++epoch) {
                std::fill_n(host.data_ptr<float>(), rows * 257, -2.f);
                for (int row = 0; row < rows; ++row) {
                    expected[row] = (epoch * 19 + row * 7) % 257;
                    host.data_ptr<float>()[row * 257 + expected[row]] = 3.f;
                }
                logits.copy_(host);
                window.run();
                host_require(::tyloi::ops::read_integers(packet) == expected, "changed readout packet mismatch");
                host_require(::tyloi::ops::read_integers(result) == expected, "device greedy reference mismatch");
                ++comparisons;
            }
            surviving = packet;
            fail = true;
            bool rejected = false;
            try {
                window.run();
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            host_require(rejected, "service failure was swallowed");
            rejected = false;
            try {
                window.run();
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            host_require(rejected, "failed graph was reused");
            ++failures;
        }
        host_require(::tyloi::ops::read_integers(surviving) == expected, "host owner died before its result");
    }
    std::cout << nlohmann::json{{"suite", "readout_contract"},
                                {"comparisons", comparisons},
                                {"failure_retirement", failures},
                                {"lifetime", "host result survives failed window destruction"},
                                {"status", "PASS"}}
                     .dump()
              << '\n';
}
inline void decode_host_chain(int iterations, Device device, bool reverse = false) {
    host_require(iterations > 0 && iterations <= 2000, "invalid iteration count");
    for (int padding : {0, 1016})
        for (bool serviced : {false, true})
            for (bool publish : {reverse, !reverse})
                decode_host_case(iterations, device, padding, serviced, false, publish);
    for (bool serviced : {false, true})
        for (bool publish : {reverse, !reverse})
            decode_host_case(iterations, device, 0, serviced, false, publish, 16);
    // Two boundary event nodes in a separate control; no per-kernel timestamps.
    for (int padding : {0, 1016})
        decode_host_case(iterations, device, padding, false, true, false);
}
} // namespace tyloi::cuda::test
