#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

namespace tyloi::optimizations::qwen4 {
bool residual_mix_q8_cuda(const void* weight, std::uint64_t stride, int hidden, int rank,
    int streams, int tokens, const void* activation, const float* normalized,
    float* output, cudaStream_t stream);
}

namespace tyloi::optimizations::qwen4 {
bool residual_activate_mix_q8_cuda(const void* weight,std::uint64_t stride,int hidden,int rank,
    int streams,int tokens,const float* down,const float* injection,const float* normalized,
    float* output,float* gate,cudaStream_t stream);
}
