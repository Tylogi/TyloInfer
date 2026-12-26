#pragma once

template <int Bytes>
__device__ __forceinline__ void stage_q8_rows(unsigned char* destination, const unsigned char* source, int valid_bytes,
                                              unsigned long long* barrier) {
    const int tid = threadIdx.x + blockDim.x * threadIdx.y;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (tid == 0) {
        const unsigned b = unsigned(__cvta_generic_to_shared(barrier));
        const unsigned d = unsigned(__cvta_generic_to_shared(destination));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(b) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(valid_bytes) : "memory");
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(d),
                     "l"(source), "r"(valid_bytes), "r"(b)
                     : "memory");
    }
#else
    for (int at = tid * 16; at < valid_bytes; at += 128 * 16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile(
            "cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(unsigned(__cvta_generic_to_shared(destination + at))),
            "l"(source + at)
            : "memory");
#else
        *reinterpret_cast<uint4*>(destination + at) = *reinterpret_cast<const uint4*>(source + at);
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
#endif
}

__device__ __forceinline__ void wait_q8_rows(unsigned long long* barrier) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    const unsigned b = unsigned(__cvta_generic_to_shared(barrier));
    unsigned complete = 0;
    do {
        asm volatile(
            "{ .reg .pred ready; mbarrier.try_wait.parity.shared::cta.b64 ready, [%1], 0; selp.u32 %0, 1, 0, ready; }"
            : "=r"(complete)
            : "r"(b)
            : "memory");
    } while (!complete);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    __syncthreads();
}
