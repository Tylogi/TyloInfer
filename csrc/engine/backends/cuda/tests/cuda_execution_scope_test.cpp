#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/tensor/backend.h"

#include <barrier>
#include <chrono>
#include <iostream>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#ifdef TYLOINFER_NATIVE_CUDA_RUNTIME
// A reset/drain must wait for work issued on pool streams, not only the
// active one: launch a slow host callback and retire the context set.
static void check_drain() {
    using namespace tyloi::cuda;
    tyloi::cuda::Executor executor({}, 0);
    auto scope = executor.enter();
    auto auxiliary = stream_from_pool(false, 0);
    StreamGuard active(auxiliary);
    Event finished;
    TYLOINFER_CUDA_CHECK(cudaLaunchHostFunc(
        auxiliary.stream(), [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); }, nullptr));
    finished.record(auxiliary.stream());
    executor.contexts().clear();
    if (!finished.ready())
        throw std::runtime_error("reset missed an auxiliary consumer");
}

// Each thread enters its own Executor: contexts, streams, BLAS handles and
// graph captures must stay isolated, and nested guards must not leak streams.
static void check_contexts() {
    using namespace tyloi::cuda;
    using namespace tyloi;
    std::unique_ptr<tyloi::cuda::Executor> executors[2];
    std::shared_ptr<Context> contexts[2];
    std::barrier ready(2);
    std::exception_ptr errors[2];
    std::thread workers[2];
    for (int i = 0; i < 2; ++i)
        workers[i] = std::thread([&, i] {
            try {
                auto& executor = executors[i];
                executor = std::make_unique<tyloi::cuda::Executor>(tyloi::cuda::Executor::Options{}, 0);
                auto scope = executor->enter();
                contexts[i] = default_context(0);
                auto options =
                    tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
                auto input = full({32, 32}, double(i + 1), options);
                auto weight = full({32, 32}, 1.0 / 32.0, options);
                auto own_stream = stream_from_pool(false, 0);
                StreamGuard stream(own_stream);
                contexts[i]->stream().synchronize();
                ready.arrive_and_wait();
                for (int repeat = 0; repeat < 8; ++repeat) {
                    auto output = matmul(input, weight);
                    if (output.sum().item<float>() != 1024.0f * (i + 1))
                        throw std::runtime_error("concurrent matmul changed output");
                }
                Graph graph;
                graph.prepare_memory();
                tyloi::tensor::DenseTensor output;
                for (int warmup = 0; warmup < 2; ++warmup) {
                    output = matmul(input, weight);
                    output = {};
                }
                graph.capture_begin();
                output = matmul(input, weight);
                graph.capture_end();
                for (int replay = 0; replay < 8; ++replay)
                    graph.replay();
                if (output.sum().item<float>() != 1024.0f * (i + 1))
                    throw std::runtime_error("concurrent graph changed output");
            } catch (...) {
                errors[i] = std::current_exception();
                ready.arrive_and_drop();
            }
        });
    for (auto& worker : workers)
        worker.join();
    for (auto error : errors)
        if (error)
            std::rethrow_exception(error);
    if (contexts[0] == contexts[1] || contexts[0]->stream().get() == contexts[1]->stream().get() ||
        contexts[0]->blas().get() == contexts[1]->blas().get() ||
        (contexts[0]->supports_async_allocations() && contexts[0]->memory_pool() == contexts[1]->memory_pool()))
        throw std::runtime_error("Engine native resources are shared");
    {
        auto first = executors[0]->enter();
        auto stream = stream_from_pool(false, 0);
        StreamGuard active(stream);
        {
            auto same = executors[0]->enter();
            if (&tyloi::cuda::Executor::current() != executors[0].get() || current_stream().stream() != stream.stream())
                throw std::runtime_error("same Engine lost its stream override");
        }
        {
            auto second = executors[1]->enter();
            if (&tyloi::cuda::Executor::current() != executors[1].get() || current_stream().stream() == stream.stream())
                throw std::runtime_error("nested Engine inherited a stream override");
        }
        if (&tyloi::cuda::Executor::current() != executors[0].get() || current_stream().stream() != stream.stream())
            throw std::runtime_error("Engine scope did not restore its stream");
    }
    contexts[0].reset();
    executors[0].reset();
    auto survivor = executors[1]->enter();
    auto value = full({4}, 3.0, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA));
    if (value.sum().item<float>() != 12.0f)
        throw std::runtime_error("peer Engine teardown changed survivor");
    Graph previous;
    previous.capture_begin();
    value.fill_(2);
    previous.capture_end();
    Graph next;
    next.capture_begin_shared();
    previous.abort_capture();
    value.fill_(4);
    Graph moved(std::move(next));
    moved.capture_end();
    moved.replay();
    if (value.sum().item<float>() != 16.0f)
        throw std::runtime_error("graph capture ownership changed on the shared stream");
}
#endif

int main() try {
#ifdef TYLOINFER_NATIVE_CUDA_RUNTIME
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    check_contexts();
    check_drain();
#else
    return 77;
#endif
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
