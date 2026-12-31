#include "gguf_runtime_cases.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include <iostream>
#include "engine/backends/cuda/kernels/moe/routed_snapshot.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/ops/ops.h"
#include <stdexcept>

namespace gguf_resident_prepare_test {
using tyloi::cuda::prepare_route_groups;
using tyloi::cuda::RouteGroup;
using tyloi::cuda::snapshot_routed_addresses;
void run(int slots, int experts, int tokens) {
    if (slots < 0 || experts <= 0 || tokens <= 0)
        throw std::invalid_argument("resident preparation test geometry");
    const auto device = mfq_current_cuda_device();
    const auto stream = mfq_get_current_cuda_stream(device).stream();
    const auto options = tyloi::tensor::TensorOptions()
                             .device(tyloi::tensor::Device(tyloi::tensor::kCUDA, device))
                             .dtype(tyloi::tensor::kInt64);
    auto host_ids = ::tyloi::cuda::empty({slots}, options.device(tyloi::tensor::kCPU));
    for (int i = 0; i < slots; ++i)
        host_ids.data_ptr<std::int64_t>()[i] = i % 7 == 0 ? -1 : (i * 7 + i / 3) % (experts + 2);
    auto ids = host_ids.to(tyloi::tensor::Device(tyloi::tensor::kCUDA, device));
    const auto table_bytes = 3 * experts * sizeof(std::uint64_t);
    tyloi::cuda::HostBuffer host(table_bytes + 64, true);
    void* mapped = nullptr;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&mapped, host.data(), 0));
    auto* pointers = static_cast<std::uint64_t*>(host.data());
    for (int i = 0; i < 3 * experts; ++i)
        pointers[i] = (i % 5) ? 0x123400000000ull + i * 256 : 0;
    auto* admission = reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(mapped) + table_bytes);
    *reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(host.data()) + table_bytes) = 1;
    auto* clock = reinterpret_cast<std::uint64_t*>(static_cast<std::uint8_t*>(mapped) + table_bytes + 8);
    auto addresses = ::tyloi::cuda::zeros({3 * experts}, options);
    const int capacity = tyloi::cuda::route_group_capacity(tokens);
    auto groups = tokens > 1 ? ::tyloi::cuda::empty({std::int64_t((slots + 1) * sizeof(RouteGroup))},
                                                    options.dtype(tyloi::tensor::kUInt8))
                             : tyloi::tensor::DenseTensor{};
    auto* grouped = groups.defined() ? static_cast<RouteGroup*>(groups.data_ptr()) : nullptr;
    const auto launch = [&](bool fused) {
        if (fused) {
            if (!tyloi::cuda::try_prepare_resident_routes(
                    static_cast<const std::uint64_t*>(mapped), reinterpret_cast<std::uint64_t*>(addresses.data_ptr()),
                    ids.data_ptr<std::int64_t>(), slots, experts, capacity, grouped, admission, clock, stream))
                return false;
        } else {
            snapshot_routed_addresses(static_cast<const std::uint64_t*>(mapped),
                                      reinterpret_cast<std::uint64_t*>(addresses.data_ptr()),
                                      ids.data_ptr<std::int64_t>(), slots, experts, stream, admission);
            tyloi::cuda::moe_stamp_clock(clock, stream);
            if (grouped)
                tyloi::cuda::prepare_route_groups(ids.data_ptr<std::int64_t>(), slots, tokens, grouped, stream);
        }
        return true;
    };
    const auto read_groups = [&] {
        std::vector<std::vector<std::int64_t>> result;
        if (!grouped)
            return result;
        const auto cpu = groups.cpu();
        const auto* value = static_cast<const RouteGroup*>(cpu.data_ptr());
        for (int i = 1; i <= value[0].count; ++i) {
            std::vector<std::int64_t> group{value[i].expert};
            group.insert(group.end(), value[i].slots, value[i].slots + value[i].count);
            result.push_back(std::move(group));
        }
        std::sort(result.begin(), result.end());
        return result;
    };
    launch(false);
    const auto expected = addresses.cpu();
    const auto expected_groups = read_groups();
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemsetAsync(addresses.data_ptr(), 0, addresses.nbytes(), stream));
    if (!launch(true)) {
        std::cout << "GGUF fused resident preparation SKIP: route count " << slots
                  << " exceeds kernel block-thread capacity\n";
        return;
    }
    const auto actual = addresses.cpu();
    if (std::memcmp(expected.data_ptr(), actual.data_ptr(), actual.nbytes()) || expected_groups != read_groups())
        throw std::runtime_error("fused resident preparation changed pointers or route groups");
}
void check() {
    for (int tokens : {1, 2, 4, 8, 32})
        for (int slots : {1, 7, 33, 130, 320})
            run(slots, 37, tokens);
    if (tyloi::cuda::try_prepare_resident_routes(nullptr, nullptr, nullptr, INT64_MAX, 0, 1, nullptr, nullptr, nullptr,
                                                 mfq_current_cuda_stream()))
        throw std::runtime_error("resident preparation ignored actual block-thread limit");
    std::cout << "GGUF fused resident pointers/groups duplicate/invalid/tail slots PASS\n";
}
} // namespace gguf_resident_prepare_test
