// Adapted from Basalt include/basalt/kernels/pdl.hpp at
// e55557b8bc1202c117a9f31dface8167edc6102e.
// Copyright (c) 2026 Jesús Gulfo. MIT; see LICENSES/Basalt-MIT.txt.
#pragma once
#include <cuda_runtime.h>
#include <map>
#include <stdexcept>
#include <utility>

namespace tyloi::cuda {
// All paths must wait before reading mutable inputs or writing any memory.
// Early reads are restricted to immutable weights owned by this launch.
__device__ __forceinline__ void dependent_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void dependent_release() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
inline void dependent_check(cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}
inline bool dependent_kernel_supported(const void* kernel) {
#if CUDART_VERSION >= 12030
    int device = 0;
    dependent_check(cudaGetDevice(&device));
    // Device identity matters when a process loads more than one GPU target.
    thread_local std::map<std::pair<const void*, int>, bool> supported;
    const auto key = std::make_pair(kernel, device);
    if (const auto it = supported.find(key); it != supported.end())
        return it->second;
    int major = 0;
    cudaFuncAttributes attributes{};
    dependent_check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    dependent_check(cudaFuncGetAttributes(&attributes, kernel));
    return supported[key] = major >= 9 && attributes.binaryVersion >= 90 && attributes.ptxVersion >= 90;
#else
    return false;
#endif
}

// Opt-in only: ordinary Core kernels never acquire programmatic dependencies.
// Errors propagate; a launch that may have submitted work is never retried.
template <class... Parameters, class... Arguments>
void launch_dependent(bool enabled, void (*kernel)(Parameters...), dim3 grid, dim3 block, std::size_t shared,
                      cudaStream_t stream, Arguments... arguments) {
#if CUDART_VERSION >= 12030
    if (enabled && dependent_kernel_supported(reinterpret_cast<const void*>(kernel))) {
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attribute.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t config{};
        config.gridDim = grid;
        config.blockDim = block;
        config.dynamicSmemBytes = shared;
        config.stream = stream;
        config.attrs = &attribute;
        config.numAttrs = 1;
        dependent_check(cudaLaunchKernelEx(&config, kernel, arguments...));
        return;
    }
#endif
    kernel<<<grid, block, shared, stream>>>(arguments...);
}
} // namespace tyloi::cuda
