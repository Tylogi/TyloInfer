#pragma once

#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph/routed_profile.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/backends/cuda/native/context.h"

#include <algorithm>

namespace tyloi::cuda {

struct RoutedCopyStream {
    StreamHandle owner;
    std::shared_ptr<void> pool;
    tensor::DenseTensor plan;
    int blocks = 0, threads = 0;

    void initialize(int device) {
        if (owner.stream())
            return;
        auto stream = std::make_shared<Stream>(device);
        owner = StreamHandle(device, stream->get(), stream);
        TYLOINFER_NATIVE_CUDA_CHECK(moe_mapped_copy_launch_geometry(&blocks, &threads));
        int multiprocessors = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
        // Leave execution capacity for the resident expert projections.
        blocks = std::min(blocks, multiprocessors);
        threads = std::min(threads, 128);
    }

    void reserve_plan(const tensor::DenseTensor& ids, std::size_t descriptors) {
        if (!owner.stream())
            return;
        const auto words = static_cast<std::int64_t>(moe_staged_copy_plan_bytes(descriptors) / sizeof(std::uint64_t));
        if (!plan.defined() || plan.numel() < words)
            plan = cuda::empty({words}, ids.options().dtype(tensor::kInt64));
    }
};

struct RoutedCopyPacket {
    std::size_t capacity;
    tensor::DenseTensor packet, device_plan;
    const std::uint64_t* mapped = nullptr;
    Event done;
    std::vector<DmaCopy> copies;

    RoutedCopyPacket(const tensor::TensorOptions& options, std::size_t descriptors) : capacity(descriptors) {
        const auto words = static_cast<std::int64_t>(moe_copy_packet_bytes(capacity) / sizeof(std::uint64_t));
        packet = cuda::empty({words}, options.dtype(tensor::kInt64));
        void* device_pointer = nullptr;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&device_pointer, packet.data_ptr(), 0));
        mapped = static_cast<const std::uint64_t*>(device_pointer);
        copies.reserve(capacity);
    }

    void reset() {
        std::fill_n(packet.data_ptr<std::uint64_t>(), 4, 0);
        copies.clear();
    }

    void append(const void* mapped_source, void* destination, std::size_t bytes, const void* host_source) {
        if (!bytes)
            return;
        auto* header = packet.data_ptr<std::uint64_t>();
        if (header[0] >= capacity)
            throw std::logic_error("routed graph copy plan exceeded its capacity");
        auto* entry = header + 4 + 4 * header[0]++;
        entry[0] = reinterpret_cast<std::uintptr_t>(destination);
        entry[1] = reinterpret_cast<std::uintptr_t>(mapped_source);
        entry[2] = header[1];
        entry[3] = bytes;
        header[1] += (bytes + 15) & ~std::uint64_t(15);
        if (host_source)
            copies.push_back({destination, host_source, bytes});
        if (auto* profile = routed_replay_profile)
            profile->upload_bytes += bytes;
    }

    void launch(int blocks, int threads, cudaStream_t stream) {
        moe_copy_mapped(device_plan.data_ptr(), static_cast<const std::uint32_t*>(device_plan.data_ptr()) + 4, blocks,
                        threads, stream);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
        done.record(stream);
    }

    void record(const DecodeWindow::Signal& ready, const RoutedCopyStream& copy) {
        const auto stream = copy.owner.stream();
        device_plan = copy.plan;
        snapshot_mapped_payload(ready.admission_flag(), mapped, device_plan.data_ptr(), packet.nbytes(), stream);
        launch(copy.blocks, copy.threads, stream);
    }
};

} // namespace tyloi::cuda
