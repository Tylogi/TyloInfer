#include "runtime_state_cases.h"
#include "execution_fixture.h"
#include "engine/backends/cuda/native/tensor/inline_values.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/native/graph.h"
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

namespace tyloi::cuda::test::runtime_inline_tensor {
using namespace tyloi;
using namespace tyloi::cuda;
static void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

template <class Value> void check_inline_tensor_type(tensor::Device device) {
    constexpr auto capacity = inline_tensor_bytes / sizeof(Value);
    for (const auto count : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{7},
                             capacity - 1, capacity, capacity + 1, capacity * 2}) {
        std::vector<Value> values(count);
        for (std::size_t i = 0; i < count; ++i) {
            if constexpr (std::is_same_v<Value, float>)
                values[i] = float(int(i) - 31) * .125f;
            else if constexpr (std::is_same_v<Value, std::int64_t>)
                values[i] = (std::int64_t(i) << 34) - 71;
            else
                values[i] = Value(int(i) * 13 - 101);
        }
        const auto expected = values;
        auto output = ::tyloi::ops::tensor(std::span<const Value>{values}, device);
        std::fill(values.begin(), values.end(), Value{});
        auto host = output.dense().to(tensor::kCPU);
        check(host.scalar_type() == scalar_type_for<Value>(), "inline tensor dtype changed");
        check(host.numel() == count, "inline tensor shape changed");
        check(!count || std::memcmp(host.data_ptr(), expected.data(), count * sizeof(Value)) == 0,
              "inline tensor did not preserve host values");
    }
}

void check_inline_tensors(tensor::Device device) {
    check_inline_tensor_type<float>(device);
    check_inline_tensor_type<std::int32_t>(device);
    check_inline_tensor_type<std::int64_t>(device);
    check_inline_tensor_type<std::uint8_t>(device);

    std::array<std::int64_t, 2> values{INT64_C(4294967313), -19};
    const auto expected = values;
    auto output = ::tyloi::cuda::empty({2}, tensor::TensorOptions().dtype(tensor::kInt64).device(device));
    const auto pool = GraphPoolLease::acquire(default_context(device.index), current_stream(device.index).stream());
    Graph graph;
    graph.capture_begin_shared();
    copy_inline_values(output, std::as_bytes(std::span{values}));
    graph.capture_end();
    values.fill(0);
    for (int replay = 0; replay < 3; ++replay) {
        output.zero_();
        graph.replay();
        auto host = output.to(tensor::kCPU);
        check(std::memcmp(host.data_ptr(), expected.data(), sizeof(expected)) == 0,
              "inline tensor graph retained a host pointer");
    }

    struct PendingWork {
        std::atomic<bool> release{false};
        std::atomic<bool> expired{false};
    } pending;
    const auto stream = current_stream(device.index).stream();
    TYLOINFER_CUDA_CHECK(cudaLaunchHostFunc(
        stream,
        [](void* address) {
            auto& work = *static_cast<PendingWork*>(address);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!work.release.load(std::memory_order_acquire)) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    work.expired.store(true, std::memory_order_release);
                    break;
                }
                std::this_thread::yield();
            }
        },
        &pending));
    try {
        auto queued = ::tyloi::ops::tensor(std::span<const std::int64_t>{expected}, device);
        pending.release.store(true, std::memory_order_release);
        auto host = queued.dense().to(tensor::kCPU);
        check(!pending.expired.load(std::memory_order_acquire), "inline tensor waited for queued stream work");
        check(std::memcmp(host.data_ptr(), expected.data(), sizeof(expected)) == 0,
              "queued inline tensor changed values");
    } catch (...) {
        pending.release.store(true, std::memory_order_release);
        cudaStreamSynchronize(stream);
        throw;
    }
    std::cout << "inline tensor values, graph replay and asynchronous submission PASS\n";
}

} // namespace tyloi::cuda::test::runtime_inline_tensor
