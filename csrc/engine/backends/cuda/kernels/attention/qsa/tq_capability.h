#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>

namespace tyloinfer::qsa::detail {

struct MmaCapability {
    int device = -1;
    bool available = false;
    int resident_blocks = 0, multiprocessors = 0;
};

// Api supplies only the CUDA capability queries. Keep the cache transaction
// here so a failed query cannot permanently disable a kernel on this thread.
template <class Api>
cudaError_t query_mma_capability(MmaCapability& cached, Api& api, const void* function, int dynamic, int minimum_major,
                                 bool occupancy, bool reject_local) {
    int device = 0;
    auto status = api.device(&device);
    if (status != cudaSuccess)
        return status;
    if (cached.device == device)
        return cudaSuccess;
    MmaCapability result;
    result.device = device;
    int major = 0, limit = 0;
    status = api.attribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (status != cudaSuccess)
        return status;
    status = api.attribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (status != cudaSuccess)
        return status;
    status = api.attribute(&result.multiprocessors, cudaDevAttrMultiProcessorCount, device);
    if (status != cudaSuccess)
        return status;
    if (major >= minimum_major) {
        cudaFuncAttributes attributes{};
        status = api.function(&attributes, function);
        if (status == cudaErrorNoKernelImageForDevice || status == cudaErrorInvalidDeviceFunction) {
            // This compiled image cannot run on the device. Unlike allocation
            // or execution errors, this is a stable capability rejection.
            api.clear_unsupported();
        } else {
            if (status != cudaSuccess)
                return status;
            // A newer device can JIT a lower virtual-architecture image whose
            // guarded MMA body was compiled out. Check that image as well.
            result.available = attributes.ptxVersion >= minimum_major * 10 &&
                               std::size_t(dynamic) + attributes.sharedSizeBytes <= std::size_t(limit) &&
                               (!reject_local || !attributes.localSizeBytes);
            if (result.available) {
                status = api.dynamic_shared(function, dynamic);
                if (status != cudaSuccess)
                    return status;
                if (occupancy) {
                    int blocks = 0;
                    status = api.occupancy(&blocks, function, dynamic);
                    if (status != cudaSuccess)
                        return status;
                    result.available = blocks >= 2;
                    if (result.available)
                        result.resident_blocks = blocks;
                }
            }
        }
    }
    cached = result;
    return cudaSuccess;
}

} // namespace tyloinfer::qsa::detail
