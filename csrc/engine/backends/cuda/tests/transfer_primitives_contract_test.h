#pragma once

#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"

#include <array>
#include <cstring>

#include <cuda.h>
#include <atomic>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace tyloi::cuda::test::transfer_primitives {

inline void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

inline void run_resident_pool_separation() {
#if CUDA_VERSION >= 11030
    const auto context = tyloi::cuda::default_context(0);
    if (!context->supports_async_allocations())
        return;
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kUInt8);
    ::tyloi::DenseTensor permanent, routed, temporary;
    {
        const tyloi::cuda::ResidentAllocationScope scope;
        permanent = ::tyloi::cuda::empty({65536}, options);
    }
    {
        const tyloi::cuda::RoutedWeightAllocationScope scope;
        routed = ::tyloi::cuda::empty({65536}, options);
        {
            const tyloi::cuda::RoutedWeightAllocationScope scratch(false);
            temporary = ::tyloi::cuda::empty({65536}, options);
        }
    }
    const auto pool = [](const ::tyloi::DenseTensor& tensor) {
        CUmemoryPool value = nullptr;
        require(cuPointerGetAttribute(&value, CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE,
                                      CUdeviceptr(reinterpret_cast<std::uintptr_t>(tensor.data_ptr()))) ==
                        CUDA_SUCCESS &&
                    value,
                "CUDA async allocation did not report its pool");
        return value;
    };
    require(pool(permanent) != pool(routed) && pool(routed) != pool(temporary) && pool(permanent) != pool(temporary),
            "Routed weights shared allocator pages with model weights or temporary storage");
#endif
}

inline void run_mapped_flag_wait() {
    const auto owner = mfq_get_stream_from_pool();
    const auto stream = owner.stream();
    tyloi::cuda::HostBuffer buffer(256, true);
    auto* host = static_cast<std::uint32_t*>(buffer.data());
    std::uint32_t* alias = nullptr;
    TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&alias), host, 0));
    auto output = ::tyloi::cuda::zeros({1}, ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kInt32));
    *host = 1;
    tyloi::cuda::wait_mapped_flag(alias, stream);
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    TYLOINFER_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    tyloi::cuda::wait_mapped_flag(alias, stream);
    TYLOINFER_CUDA_CHECK(
        cudaMemcpyAsync(output.data_ptr(), alias + 16, sizeof(std::uint32_t), cudaMemcpyDeviceToDevice, stream));
    TYLOINFER_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    TYLOINFER_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
    size_t count = 0;
    TYLOINFER_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    TYLOINFER_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &count));
    bool memop = false;
    for (auto node : nodes) {
        cudaGraphNodeType type;
        TYLOINFER_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        require(type != cudaGraphNodeTypeHost, "mapped publication inserted a host callback");
        CUgraphNodeType driver_type;
        if (cuGraphNodeGetType(reinterpret_cast<CUgraphNode>(node), &driver_type) == CUDA_SUCCESS)
            memop |= driver_type == CU_GRAPH_NODE_TYPE_BATCH_MEM_OP;
    }
    for (int i = 0; i < 48; ++i) {
        host[0] = 0;
        host[16] = ~std::uint32_t(0);
        TYLOINFER_CUDA_CHECK(cudaGraphLaunch(executable, stream));
        // Match the serving loop's progress query: asynchronous driver command
        // buffering must be submitted before the host waits on mapped data.
        const auto progress = cudaStreamQuery(stream);
        if (progress != cudaErrorNotReady)
            TYLOINFER_CUDA_CHECK(progress);
        // Publish after submission, so a missing wait reads the sentinel.
        std::this_thread::sleep_for(std::chrono::microseconds(100));
        host[16] = std::uint32_t(i * 17 + 3);
        const std::uint32_t ready = i % 3 == 0 ? 1u : i % 3 == 1 ? 2u : 0x80000000u;
        std::atomic_ref<std::uint32_t>(host[0]).store(ready, std::memory_order_release);
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        require(output.cpu().data_ptr<std::int32_t>()[0] == std::int32_t(host[16]),
                "mapped wait passed before data publication");
    }
    TYLOINFER_CUDA_CHECK(cudaGraphExecDestroy(executable));
    TYLOINFER_CUDA_CHECK(cudaGraphDestroy(graph));
    std::cout << "Mapped flag graph replay/data visibility/nonzero flags PASS memop=" << memop << '\n';
}

inline void run_timed_mapped_flag_wait() {
    const auto owner = mfq_get_stream_from_pool();
    const auto stream = owner.stream();
    const tyloi::cuda::StreamGuard selected(owner);
    tyloi::cuda::HostBuffer buffer(256, true);
    auto* host = static_cast<std::uint32_t*>(buffer.data());
    void* mapped = nullptr;
    TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&mapped, host, 0));
    auto* flag = static_cast<std::uint32_t*>(mapped);
    auto* clock = reinterpret_cast<std::uint64_t*>(static_cast<std::uint8_t*>(mapped) + 32);
    auto* observed = reinterpret_cast<volatile std::uint64_t*>(reinterpret_cast<std::uint8_t*>(host) + 32);
    auto* canary = reinterpret_cast<std::uint64_t*>(reinterpret_cast<std::uint8_t*>(host) + 40);
    constexpr auto sentinel = std::uint64_t(0x97abcdef12345678ULL);
    *canary = sentinel;
    *host = 1;
    *observed = sentinel;
    tyloi::cuda::wait_mapped_flag(flag, stream, clock);
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
    require(*observed == 0, "ready CPU flag recorded a blocking wait");
    auto output = ::tyloi::cuda::zeros({1}, ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kInt32));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    TYLOINFER_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    tyloi::cuda::wait_mapped_flag(flag, stream, clock);
    TYLOINFER_CUDA_CHECK(
        cudaMemcpyAsync(output.data_ptr(), flag + 16, sizeof(std::uint32_t), cudaMemcpyDeviceToDevice, stream));
    TYLOINFER_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    TYLOINFER_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
    for (int i = 0; i < 12; ++i) {
        *host = 0;
        *observed = 0;
        host[16] = ~std::uint32_t(0);
        TYLOINFER_CUDA_CHECK(cudaGraphLaunch(executable, stream));
        tyloi::cuda::check_route_submission(stream);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!*observed && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
        const auto entered = *observed;
        // The GPU publishes entry only after observing ready==0. Release real
        // data from that handshake, without a scheduling-sensitive sleep.
        host[16] = std::uint32_t(i * 19 + 7);
        std::atomic_ref<std::uint32_t>(host[0]).store(i % 2 ? 2u : 0x80000000u, std::memory_order_release);
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        require(entered > 0 && *observed >= entered, "CPU wait completion did not use a monotonic GPU clock");
        require(output.cpu().data_ptr<std::int32_t>()[0] == std::int32_t(host[16]),
                "timed wait read output before CPU publication");
        require(*canary == sentinel, "timed CPU wait overwrote its clock canary");
        *observed = sentinel;
        TYLOINFER_CUDA_CHECK(cudaGraphLaunch(executable, stream));
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        require(*observed == 0, "replayed ready CPU flag retained a stale blocked timestamp");
    }
    TYLOINFER_CUDA_CHECK(cudaGraphExecDestroy(executable));
    TYLOINFER_CUDA_CHECK(cudaGraphDestroy(graph));
    std::cout << "Timed CPU flag changed-graph/blocked-ready transitions/canaries PASS\n";

    // Distinct stages retain their own lane clocks even when arithmetic
    // buffers of the same geometry would be shared across the two layers.
    tyloi::cuda::DecodeWindow window(stream);
    std::array signals{window.signal(), window.signal()};
    auto ids = tyloi::cuda::zeros({1}, tyloi::TensorOptions{}.device(tyloi::kCUDA).dtype(tyloi::kInt64));
    tyloi::cuda::HostBuffer mailboxes(128, true);
    auto* routes = static_cast<std::int64_t*>(mailboxes.data());
    void* routes_alias = nullptr;
    TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&routes_alias, routes, 0));
    graph = nullptr;
    executable = nullptr;
    TYLOINFER_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (std::size_t i = 0; i < signals.size(); ++i) {
        auto* times = signals[i]->mapped_timestamps();
        signals[i]->publish_routes(reinterpret_cast<const std::int32_t*>(ids.data_ptr()),
                                   static_cast<std::int32_t*>(routes_alias) + 2 * i, 2, nullptr, nullptr, 0, times);
        tyloi::cuda::wait_mapped_flag(signals[i]->admission_flag(), stream, times + 2, times + 1);
    }
    TYLOINFER_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    TYLOINFER_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
    for (int replay = 0; replay < 4; ++replay) {
        const auto expert = (std::int64_t(1) << 35) + replay + 3;
        ids.fill_(double(expert));
        for (auto& signal : signals)
            signal->reset();
        TYLOINFER_CUDA_CHECK(cudaGraphLaunch(executable, stream));
        tyloi::cuda::check_route_submission(stream);
        std::array<std::uint64_t, 3> first{};
        bool entries = true;
        for (std::size_t i = 0; i < signals.size(); ++i) {
            signals[i]->wait_route();
            if (i)
                first = signals[0]->timestamps();
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!signals[i]->timestamps()[1] && std::chrono::steady_clock::now() < deadline)
                std::this_thread::yield();
            entries = entries && signals[i]->timestamps()[1] != 0;
            // Always release the consumer, including when a timing assertion
            // will fail, so test teardown cannot strand a waiting Graph.
            signals[i]->publish(true);
        }
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto last = signals[1]->timestamps();
        require(entries && first == signals[0]->timestamps() && first[0] && first[1] > first[0] &&
                    first[2] >= first[1] && last[0] >= first[2] && last[1] > last[0] && last[2] >= last[1],
                "public Signal stages lost, reordered or shared their GPU lane clocks");
        require(routes[0] == expert && routes[1] == expert,
                "timed two-word INT64 publication replay truncated or retained stale route IDs");

        for (auto& signal : signals) {
            signal->reset();
            signal->publish(true);
        }
        TYLOINFER_CUDA_CHECK(cudaGraphLaunch(executable, stream));
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (const auto& signal : signals) {
            const auto times = signal->timestamps();
            require(times[0] && times[1] > times[0] && !times[2],
                    "already-ready CPU lane retained a stale wait cost or lost GPU duration");
        }
    }
    TYLOINFER_CUDA_CHECK(cudaGraphExecDestroy(executable));
    TYLOINFER_CUDA_CHECK(cudaGraphDestroy(graph));
    std::cout << "Public Signal independent stage timing and zero-CPU ready replay PASS\n";
    for (auto& signal : signals) {
        const auto read = [&] {
            std::array<std::uint32_t, 2> result{};
            TYLOINFER_CUDA_CHECK(
                cudaMemcpy(result.data(), signal->packet_flag(), sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
            TYLOINFER_CUDA_CHECK(
                cudaMemcpy(result.data() + 1, signal->admission_flag(), sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
            return result;
        };
        signal->reset();
        signal->publish_packet();
        require(read() == std::array<std::uint32_t, 2>{1, 0}, "packet publication changed the final ready flag");
        signal->cancel();
        signal->publish(true);
        require(read() == std::array<std::uint32_t, 2>{1, 2},
                "late cancellation revived final consumers or revoked immutable packet readiness");
        signal->reset();
        signal->cancel();
        signal->publish_packet();
        require(read() == std::array<std::uint32_t, 2>{2, 2},
                "early cancellation did not release both pending signal consumers");
        signal->reset();
        signal->publish(true);
        signal->publish_packet();
        signal->cancel();
        require(read() == std::array<std::uint32_t, 2>{1, 1},
                "cancellation changed an already completed packet or phase");
        signal->reset();
        require(read() == std::array<std::uint32_t, 2>{}, "replay reset retained a packet or final publication flag");
        signal->publish(true);
    }
    std::cout << "Public Signal packet/final cancellation, completed publication and replay reset PASS\n";
}

struct EnvironmentValue {
    const char* name;
    std::optional<std::string> value;
    EnvironmentValue(const char* name, const char* next) : name(name), value(env_value(name)) { env_set(name, next); }
    ~EnvironmentValue() {
        if (value)
            env_set(name, value->c_str());
        else
            env_clear(name);
    }
};

inline void run_split_expert_copy() {
    using namespace tyloi::cuda;
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kUInt8);
    for (const char* range : {"0", "1"}) {
        EnvironmentValue variant("TYLOINFER_MOE_COPY_RANGES", range);
        for (int boundary : {0, 13, 32, 96, 113, 128})
            for (int cancelled : {0, 1})
                for (bool empty : {false, true}) {
                    std::vector<uint64_t> packet(16);
                    packet[0] = empty ? 0 : 3;
                    packet[1] = 128;
                    packet[3] = boundary;
                    std::array<::tyloi::DenseTensor, 3> source, destination, expected;
                    constexpr int sizes[3] = {31, 64, 17}, offsets[3] = {0, 32, 96};
                    for (int field = 0; field < 3; ++field) {
                        auto raw = ::tyloi::cuda::empty({sizes[field] + 5}, options);
                        for (int i = 0; i < raw.numel(); ++i)
                            raw.data_ptr<uint8_t>()[i] = uint8_t(i * 17 + field * 31);
                        source[field] = raw.to(::tyloi::kCUDA);
                        expected[field] = ::tyloi::cuda::full({sizes[field] + 7}, 0xa5, options);
                        destination[field] = expected[field].to(::tyloi::kCUDA);
                        const int first = 4 + field * 4;
                        packet[first] = reinterpret_cast<uint64_t>(destination[field].data_ptr<uint8_t>() + 3);
                        packet[first + 1] = reinterpret_cast<uint64_t>(source[field].data_ptr<uint8_t>() + 1);
                        packet[first + 2] = offsets[field];
                        packet[first + 3] = sizes[field];
                    }
                    auto table = ::tyloi::cuda::empty({int64_t(packet.size() * sizeof(uint64_t))}, options);
                    std::memcpy(table.data_ptr(), packet.data(), table.nbytes());
                    table = table.to(::tyloi::kCUDA);
                    auto snapshot = ::tyloi::cuda::empty_like(table);
                    auto abort = ::tyloi::cuda::full({1}, cancelled, options.dtype(::tyloi::kInt32)).to(::tyloi::kCUDA);
                    tyloi::cuda::gguf::snapshot_direct_plan(
                        table.data_ptr(), reinterpret_cast<const uint32_t*>(abort.data_ptr()), snapshot.data_ptr(), 3,
                        nullptr, nullptr, 0, nullptr, nullptr, 0, mfq_current_cuda_stream());
                    const auto guard = reinterpret_cast<const uint32_t*>(snapshot.data_ptr()) + 4;
                    moe_copy_mapped_phase(snapshot.data_ptr(), guard, 3, 128, 0, mfq_current_cuda_stream());
                    for (int field = 0; field < 3; ++field) {
                        const auto raw = source[field].cpu();
                        if (!empty && !cancelled)
                            for (int i = 0; i < sizes[field]; ++i)
                                if (offsets[field] + i < boundary)
                                    expected[field].data_ptr<uint8_t>()[3 + i] = raw.data_ptr<uint8_t>()[1 + i];
                        const auto actual = destination[field].cpu();
                        require(!std::memcmp(actual.data_ptr(), expected[field].data_ptr(), actual.nbytes()),
                                "Gate/Up copy wrote Down early, changed a guard or missed a split tail");
                    }
                    moe_copy_mapped_phase(snapshot.data_ptr(), guard, 3, 128, 1, mfq_current_cuda_stream());
                    for (int field = 0; field < 3; ++field) {
                        if (!empty && !cancelled) {
                            const auto raw = source[field].cpu();
                            std::memcpy(expected[field].data_ptr<uint8_t>() + 3, raw.data_ptr<uint8_t>() + 1,
                                        sizes[field]);
                        }
                        const auto actual = destination[field].cpu();
                        require(!std::memcmp(actual.data_ptr(), expected[field].data_ptr(), actual.nbytes()),
                                "Down copy missed bytes or copied an empty/cancelled packet");
                    }
                }
    }
    std::cout << "Split Gate/Up+Down copy range variants/partial tails/guards/empty/cancel PASS\n";
}

} // namespace tyloi::cuda::test::transfer_primitives
