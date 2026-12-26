#pragma once
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/ops/sampling/launch.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <thread>

static void check_window_compact_sampling() {
    namespace tb = tyloi::cuda;
    const auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    int checks = 0;
    for (int rows : {1, 4})
        for (auto dtype : {tyloi::kFloat32, tyloi::kFloat16, tyloi::kBFloat16}) {
            const auto options = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(dtype);
            std::array<tyloi::DenseTensor, 3> values, compact_reference, greedy_reference;
            for (int step = 0; step < 3; ++step) {
                auto host = tb::empty({rows, 257}, options.device(tyloi::kCPU).dtype(tyloi::kFloat32));
                for (int row = 0; row < rows; ++row)
                    for (int i = 0; i < 257; ++i)
                        host.data_ptr<float>()[row * 257 + i] = float((i * 13 + step * 37) % 257) * .25f + row * .125f;
                values[step] = host.to(tyloi::kCUDA).to(dtype);
                compact_reference[step] = sample_top_k_compact_cuda(values[step], 64).cpu().contiguous();
                greedy_reference[step] = sample_greedy_cuda(values[step]).cpu().contiguous();
            }
            auto logits = values[0].clone();
            const auto host_options = options.device(tyloi::kCPU).dtype(tyloi::kInt64).pinned_memory(true);
            auto packet = tb::empty({rows * 65}, host_options);
            // Singleton readouts share one allocation; batched readouts may be separate.
            auto greedy = rows == 1 ? packet.narrow(0, 64, 1) : tb::empty({rows}, host_options);
            auto compact = rows == 1 ? packet.narrow(0, 0, 64).reshape({1, 64}) : tb::empty({rows, 64}, host_options);
            auto compact_saved = tb::empty({3, rows, 64}, options.dtype(tyloi::kInt64));
            auto greedy_saved = tb::empty({3, rows}, options.dtype(tyloi::kInt64));
            auto arena = tb::empty({4096}, options.dtype(tyloi::kUInt8));
            tb::DecodeWindow window(stream);
            struct LoanCleanup {
                std::shared_ptr<tb::Context> context;
                bool active = false;
                ~LoanCleanup() {
                    if (active)
                        context->retire_workspace_loan();
                }
            } loan{context};
            context->begin_workspace_loan({{arena.data_ptr(), arena.nbytes()}}, stream, arena.storage());
            loan.active = true;
            window.set_compact_sampling(true, "test", rows);
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
            check(context->workspace_touched_regions().empty(),
                  "persistent sampling control borrowed workspace storage");
            context->end_workspace_loan();
            loan.active = false;
            arena.fill_(0x7f);
            capture_window(window, [&] { (void)window.sample(logits, greedy, compact, rows); });
            window.run();
            const auto nodes = window.nodes();
            const auto* compact_address = compact.data_ptr();
            window.set_compact_sampling(false, "test", rows);
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));

            // Hold the stream before the first replay so all three updates are
            // genuinely queued. A bounded watchdog also releases the gate if a
            // driver submission unexpectedly waits for it on the caller thread.
            tb::HostBuffer gate(128, true);
            auto* host_gate = static_cast<std::uint32_t*>(gate.data());
            std::uint32_t* device_gate = nullptr;
            TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device_gate), gate.data(), 0));
            *host_gate = 1;
            tb::wait_mapped_flag(device_gate, stream);
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
            *host_gate = 0;
            tb::Event queued;
            struct ReleaseGate {
                std::uint32_t* word;
                cudaStream_t stream;
                std::atomic<bool> released{false}, expired{false};
                std::thread watchdog;
                ReleaseGate(std::uint32_t* value, cudaStream_t target)
                    : word(value), stream(target), watchdog([this] {
                          const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
                          while (!released.load(std::memory_order_acquire) &&
                                 std::chrono::steady_clock::now() < deadline)
                              std::this_thread::sleep_for(std::chrono::milliseconds(1));
                          if (!released.load(std::memory_order_acquire)) {
                              expired = true;
                              std::atomic_ref<std::uint32_t>(*word).store(1, std::memory_order_release);
                          }
                      }) {}
                void open() {
                    std::atomic_ref<std::uint32_t>(*word).store(1, std::memory_order_release);
                    released.store(true, std::memory_order_release);
                    if (watchdog.joinable())
                        watchdog.join();
                }
                ~ReleaseGate() {
                    open();
                    (void)cudaStreamSynchronize(stream);
                }
            } release(host_gate, stream);
            tb::wait_mapped_flag(device_gate, stream);
            for (int step = 0; step < 3; ++step) {
                logits.copy_(values[step]);
                window.set_compact_sampling(step != 1, "test", rows);
                check(window.enqueue_if_device_only(), "sampling Graph unexpectedly requires host service");
                if (step == 0) {
                    queued.record(stream);
                    check(!queued.ready(), "sampling toggle did not overlap a queued prior replay");
                }
                TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(compact_saved.data_ptr<int64_t>() + step * rows * 64,
                                                     compact.data_ptr(), compact.nbytes(), cudaMemcpyHostToDevice,
                                                     stream));
                TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(greedy_saved.data_ptr<int64_t>() + step * rows, greedy.data_ptr(),
                                                     greedy.nbytes(), cudaMemcpyHostToDevice, stream));
            }
            release.open();
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
            check(!release.expired, "sampling control update blocked behind its queued prior replay");
            const auto actual = compact_saved.cpu(), actual_greedy = greedy_saved.cpu();
            for (int step = 0; step < 3; ++step) {
                // Disabled compact kernels leave their stable output unchanged;
                // greedy sampling still follows the current logits on every pass.
                const auto& expected = compact_reference[step == 1 ? 0 : step];
                check(
                    !std::memcmp(actual.data_ptr<int64_t>() + step * rows * 64, expected.data_ptr(), expected.nbytes()),
                    "queued window compact sampling lost its true/false/true stream order");
                check(!std::memcmp(actual_greedy.data_ptr<int64_t>() + step * rows, greedy_reference[step].data_ptr(),
                                   greedy_reference[step].nbytes()),
                      "window sampling toggle changed greedy packets");
                ++checks;
            }
            check(window.nodes() == nodes && compact.data_ptr() == compact_address,
                  "sampling toggle rebuilt its Graph or replaced the output");
        }
    std::cout << "Window compact sampling workspace lifetime and queued toggle checks=" << checks << " PASS\n";
}

static void check_verification_readout() {
    for (const int rows : {1, 2, 8, 32}) {
        const auto options = TensorOptions().device(kCUDA).dtype(kFloat32);
        auto logits = tyloi::cuda::zeros({rows, 257}, options);
        DecodeWindow window(mfq_current_cuda_stream(), false);
        window.prepare_verification_readout(rows);
        capture_window(window, [&] { window.record_verification_readout(logits); });
        Tensor retained;
        std::vector<std::int64_t> previous;
        for (const bool enabled : {true, false, true, false, true}) {
            auto values = tyloi::cuda::empty({rows, 257}, options.device(kCPU));
            for (int i = 0; i < rows * 257; ++i)
                values.data_ptr<float>()[i] = float((i * 37 + previous.size()) % 71);
            logits.copy_(values);
            const auto expected = sample_top_k_compact_cuda(logits, 64).cpu();
            VerificationReadout readout(enabled ? rows : 0);
            window.run();
            check(readout.packets().size() == std::size_t(enabled), "verification readout enablement changed");
            if (retained)
                check(!std::memcmp(retained.dense().data_ptr(), previous.data(), retained.nbytes()),
                      "verification replay overwrote an earlier request's packet");
            if (enabled) {
                retained = readout.packets().front();
                check(!retained.dense().options().pinned(), "owned verification results unnecessarily pin host memory");
                check(!std::memcmp(retained.dense().data_ptr(), expected.data_ptr(), expected.nbytes()),
                      "verification graph changed top-k IDs or logit bits");
                const auto* first = retained.dense().data_ptr<std::int64_t>();
                previous.assign(first, first + rows * 64);
            }
        }
    }
    std::cout << "Verification readout replay and ownership PASS\n";
}

static void check_conditional_compact_sampling() {
    check_verification_readout();
    check_window_compact_sampling();
    namespace tb = tyloi::cuda;
    const auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    const auto pool = tyloi::cuda::GraphPoolLease::acquire(context, stream);
    tyloi::cuda::HostBuffer flag(128);
    auto device_flag = tb::zeros({1}, tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kInt32));
    auto* device = device_flag.data_ptr<int32_t>();
    auto* enabled = static_cast<int32_t*>(flag.data());
    const auto publish = [&](int value) {
        *enabled = value;
        TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(device, flag.data(), sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    };
    int checks = 0;
    for (int vocab : {31, 8192, 65536, 248320})
        for (int rows : {1, 2, 4})
            for (auto dtype : {tyloi::kFloat32, tyloi::kFloat16, tyloi::kBFloat16}) {
                const int k = std::min(64, vocab);
                auto host = tb::empty({rows, vocab}, tyloi::TensorOptions().device(tyloi::kCPU).dtype(tyloi::kFloat32));
                auto logits = tb::zeros({rows, vocab}, host.options().device(tyloi::kCUDA).dtype(dtype));
                publish(1);
                tyloi::DenseTensor output;
                const auto body = [&] {
                    output = {};
                    output = sample_top_k_compact_if_cuda(logits, k, device);
                };
                {
                    GraphWarmupScope warmup(context, stream);
                    body();
                }
                TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                output = {};
                Graph graph;
                graph.capture_begin_shared();
                body();
                graph.capture_end();
                for (int step = 0; step < 4; ++step) {
                    for (int i = 0; i < rows * vocab; ++i)
                        host.data_ptr<float>()[i] = step == 0   ? 0.f
                                                    : step == 1 ? float((i * 37) % 113 - 56) * .125f
                                                                : std::sin(float(i) * .037f) * 5.f;
                    if (step >= 2)
                        for (int row = 0; row < rows; ++row) {
                            auto* values = host.data_ptr<float>() + row * vocab;
                            values[0] = std::numeric_limits<float>::quiet_NaN();
                            values[1] = -std::numeric_limits<float>::infinity();
                            values[2] = -0.f;
                            values[vocab - 1] = std::numeric_limits<float>::infinity();
                        }
                    logits.copy_(host.to(tyloi::kCUDA).to(dtype));
                    auto expected = sample_top_k_compact_cuda(logits, k).cpu().contiguous();
                    for (int active : {0, 1, 0, 1}) {
                        output.fill_(-1);
                        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                        publish(active);
                        graph.replay();
                        auto actual = output.cpu().contiguous();
                        if (active)
                            check(!std::memcmp(actual.data_ptr(), expected.data_ptr(), expected.nbytes()),
                                  "conditional compact sampling changed logit bits or IDs");
                        else
                            for (int i = 0; i < rows * k; ++i)
                                check(actual.data_ptr<int64_t>()[i] == -1,
                                      "disabled compact sampling wrote its output");
                        ++checks;
                    }
                }
            }
    for (int rows : {1, 4})
        for (int k : {20, 64})
            for (int mode : {0, 1, 2}) {
                auto logits =
                    tb::ones({rows, 248320}, tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kFloat16));
                publish(mode == 2 ? 0 : 1);
                tyloi::DenseTensor output;
                const auto body = [&] {
                    output = {};
                    output =
                        mode ? sample_top_k_compact_if_cuda(logits, k, device) : sample_top_k_compact_cuda(logits, k);
                };
                {
                    GraphWarmupScope warmup(context, stream);
                    body();
                }
                TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                output = {};
                Graph graph;
                graph.capture_begin_shared();
                body();
                graph.capture_end();
                for (int i = 0; i < 8; ++i)
                    graph.replay();
                cudaEvent_t first, last;
                TYLOINFER_CUDA_CHECK(cudaEventCreate(&first));
                TYLOINFER_CUDA_CHECK(cudaEventCreate(&last));
                TYLOINFER_CUDA_CHECK(cudaEventRecord(first, stream));
                for (int i = 0; i < 128; ++i)
                    graph.replay();
                TYLOINFER_CUDA_CHECK(cudaEventRecord(last, stream));
                TYLOINFER_CUDA_CHECK(cudaEventSynchronize(last));
                float ms = 0;
                TYLOINFER_CUDA_CHECK(cudaEventElapsedTime(&ms, first, last));
                TYLOINFER_CUDA_CHECK(cudaEventDestroy(first));
                TYLOINFER_CUDA_CHECK(cudaEventDestroy(last));
                std::cout << "conditional_compact rows=" << rows << " k=" << k << " mode=" << mode
                          << " us=" << ms * 1000 / 128 << '\n';
            }
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::cout << "Conditional compact sampling graph checks=" << checks << " PASS" << std::endl;
}

static void sampling_key_variant(int variant) {
    const auto set = [](const char* name, const char* value) { tyloi::cuda::env_set(name, value); };
    set("TYLOINFER_SAMPLE_RADIX_TOPK", "1");
    set("TYLOINFER_SAMPLE_RADIX_KEYS", variant ? "1" : "0");
    set("TYLOINFER_SAMPLE_RADIX_ITEMS", variant == 17   ? "1"
                                        : variant == 18 ? "4"
                                        : variant >= 8  ? "8"
                                        : variant == 4  ? "4"
                                                        : "1");
    set("TYLOINFER_SAMPLE_KEY_BITONIC", variant >= 16 ? "1" : "0");
}

static void benchmark_sampling_keys(bool timings = true) {
    namespace tb = tyloi::cuda;
    auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    const auto pool = tyloi::cuda::GraphPoolLease::acquire(context, stream);
    int checks = 0;
    for (int vocab : {7, 31, 255, 256, 257, 1009, 151936, 248320})
        for (int top_k : {1, 2, 20, 64})
            if (top_k <= vocab)
                for (auto dtype : {tyloi::kFloat32, tyloi::kFloat16, tyloi::kBFloat16}) {
                    auto host =
                        tb::empty({1, vocab}, tyloi::TensorOptions().device(tyloi::kCPU).dtype(tyloi::kFloat32));
                    auto logits = tb::zeros({1, vocab}, tyloi::TensorOptions().device(tyloi::kCUDA).dtype(dtype));
                    auto random = tb::zeros({1}, logits.options().dtype(tyloi::kFloat32));
                    for (double p : {0.0, 0.8, 1.0})
                        for (int variant : {1, 4, 8, 16, 17, 18}) {
                            sampling_key_variant(variant);
                            tyloi::DenseTensor actual;
                            const auto body = [&] {
                                actual = {};
                                actual = sample_top_k_top_p_cuda(logits, random, 0.7, top_k, p);
                            };
                            {
                                GraphWarmupScope warmup(context, stream);
                                body();
                            }
                            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                            actual = {};
                            Graph graph;
                            graph.capture_begin_shared();
                            body();
                            graph.capture_end();
                            for (int step = 0; step < 4; ++step) {
                                for (int i = 0; i < vocab; ++i)
                                    host.data_ptr<float>()[i] = step == 0   ? 0.f
                                                                : step == 1 ? float((i * 37) % 113 - 56) * 0.125f
                                                                            : std::sin(float(i) * .037f) * 5.f;
                                if (step == 2) {
                                    host.data_ptr<float>()[0] = std::numeric_limits<float>::quiet_NaN();
                                    host.data_ptr<float>()[1] = -std::numeric_limits<float>::infinity();
                                    host.data_ptr<float>()[2] = -0.f;
                                }
                                if (step == 3)
                                    host.data_ptr<float>()[vocab - 1] = std::numeric_limits<float>::infinity();
                                logits.copy_(host.to(tyloi::kCUDA).to(dtype));
                                random.fill_(step == 0 ? 0.f : step == 1 ? .137f : step == 2 ? .731f : 1.f);
                                sampling_key_variant(0);
                                auto expected = sample_top_k_top_p_cuda(logits, random, 0.7, top_k, p).item<int64_t>();
                                graph.replay();
                                check(actual.item<int64_t>() == expected,
                                      "packed-key sampling changed the sampled token");
                                ++checks;
                            }
                        }
                }
    {
        auto logits = tb::empty({4, 4096}, tyloi::TensorOptions().device(tyloi::kCPU).dtype(tyloi::kFloat32));
        for (int i = 0; i < logits.numel(); ++i)
            logits.data_ptr<float>()[i] = float((i * 37) % 317 - 158) / 53;
        logits = logits.to(tyloi::kCUDA);
        const auto random = tb::tensor({0.031f, 0.217f, 0.561f, 0.921f}, logits.options());
        for (int k : {100, 256, 1024}) {
#ifdef _WIN32
            _putenv_s("TYLOINFER_SAMPLE_RADIX_TOPK", "0");
#else
            setenv("TYLOINFER_SAMPLE_RADIX_TOPK", "0", 1);
#endif
            auto expected = sample_top_k_top_p_cuda(logits, random, 0.7, k, 0.95).cpu().contiguous();
            sampling_key_variant(16);
            auto actual = sample_top_k_top_p_cuda(logits, random, 0.7, k, 0.95).cpu().contiguous();
            check(std::memcmp(actual.data_ptr(), expected.data_ptr(), expected.nbytes()) == 0,
                  "parallel large top-k changed batched nucleus sampling");
            ++checks;
        }
    }
    if (timings)
        for (int vocab : {256, 4096, 32768, 151936, 248320})
            for (int top_k : {20, 64})
                if (top_k == 20 || vocab >= 151936)
                    for (int variant : {0, 16, 17, 18, 0}) {
                        auto host =
                            tb::empty({1, vocab}, tyloi::TensorOptions().device(tyloi::kCPU).dtype(tyloi::kFloat32));
                        for (int i = 0; i < vocab; ++i)
                            host.data_ptr<float>()[i] = std::sin(float(i) * .037f) * 5.f;
                        auto logits = host.to(tyloi::kCUDA), random = tb::full({1}, 0.371, logits.options());
                        sampling_key_variant(variant);
                        tyloi::DenseTensor output;
                        const auto body = [&] {
                            output = {};
                            output = sample_top_k_top_p_cuda(logits, random, 0.7, top_k, 0.8);
                        };
                        {
                            GraphWarmupScope warmup(context, stream);
                            body();
                        }
                        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                        output = {};
                        Graph graph;
                        graph.capture_begin_shared();
                        for (int i = 0; i < 16; ++i)
                            body();
                        graph.capture_end();
                        for (int i = 0; i < 8; ++i)
                            graph.replay();
                        cudaEvent_t begin, end;
                        TYLOINFER_CUDA_CHECK(cudaEventCreate(&begin));
                        TYLOINFER_CUDA_CHECK(cudaEventCreate(&end));
                        TYLOINFER_CUDA_CHECK(cudaEventRecord(begin, stream));
                        for (int i = 0; i < 64; ++i)
                            graph.replay();
                        TYLOINFER_CUDA_CHECK(cudaEventRecord(end, stream));
                        TYLOINFER_CUDA_CHECK(cudaEventSynchronize(end));
                        float ms = 0;
                        TYLOINFER_CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
                        TYLOINFER_CUDA_CHECK(cudaEventDestroy(begin));
                        TYLOINFER_CUDA_CHECK(cudaEventDestroy(end));
                        std::cout << "sampling_keys vocab=" << vocab << " top_k=" << top_k << " variant=" << variant
                                  << " us=" << ms * 1000 / (64 * 16) << std::endl;
                    }
    std::cout << "Sampling packed-key graph cases=" << checks << " PASS" << std::endl;
}
