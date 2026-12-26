#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/memory.h"
#include "components/error.h"
#include "engine/backends/cuda/native/context.h"

#include <cuda_runtime_api.h>

#include <cassert>
#include <thread>
#include <limits>
#include <cstdint>
#include <memory>
#include <iostream>
#include <string>
#include <stdexcept>

int pinned_recovery_contract_case() {
    using namespace tyloi::cuda;
    const auto require = [](bool value) {
        if (!value)
            throw std::runtime_error("pinned recovery control contract failed");
    };
    const auto maximum = std::numeric_limits<std::size_t>::max();
    require(pinned_headroom_shortage(32, 64, 8, 8) == 0);
    require(pinned_headroom_shortage(48, 64, 16, 8) == 8);
    require(pinned_headroom_shortage(80, 64, 16, 8) == 40);
    require(pinned_headroom_shortage(80, 64, maximum, 8) == maximum);
    require(!pinned_allocation_scope_active());
    {
        const PinnedAllocationScope outer(0, nullptr, [](std::size_t n) { return n; });
        require(pinned_allocation_scope_active());
        {
            const PinnedAllocationScope nested(0, nullptr, [](std::size_t n) { return n * 2; });
            const PinnedReclaimPause pause;
            require(reclaim_pinned_allocation(7) == 0);
        }
        require(pinned_allocation_scope_active());
        bool inherited = true;
        std::thread worker([&] { inherited = pinned_allocation_scope_active(); });
        worker.join();
        require(!inherited);
    }
    require(!pinned_allocation_scope_active());
    std::cout << "pinned recovery overflow/nesting/pause/thread isolation PASS\n";
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--pinned-recovery-contract")
        return pinned_recovery_contract_case();
    int devices = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetDeviceCount(&devices));
    if (devices == 0) {
        return 77;
    }
    auto context = std::make_shared<tyloi::cuda::Context>(0);
    tyloi::cuda::Buffer device(context, sizeof(std::uint32_t) * 4);
    tyloi::cuda::HostBuffer host(sizeof(std::uint32_t) * 4);
    auto* values = static_cast<std::uint32_t*>(host.data());
    values[0] = 1;
    values[1] = 2;
    values[2] = 3;
    values[3] = 4;

    TYLOINFER_NATIVE_CUDA_CHECK(
        cudaMemcpyAsync(device.data(), host.data(), host.size(), cudaMemcpyHostToDevice, context->stream().get()));
    tyloi::cuda::Event copied;
    copied.record(context->stream().get());
    copied.synchronize();
    assert(copied.ready());

    values[0] = 0;
    values[1] = 0;
    values[2] = 0;
    values[3] = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(
        cudaMemcpyAsync(host.data(), device.data(), host.size(), cudaMemcpyDeviceToHost, context->stream().get()));
    context->stream().synchronize();
    assert(values[0] == 1);
    assert(values[1] == 2);
    assert(values[2] == 3);
    assert(values[3] == 4);

    context->trim();
}
