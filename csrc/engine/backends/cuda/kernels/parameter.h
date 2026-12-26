#pragma once

// CUDA 11.7 introduced grid-constant kernel parameters on SM70+. Addressing
// such a parameter does not create a private local-memory copy per thread.
// Other compilers and older targets retain the ordinary parameter contract.
#if (defined(__NVCC__) || defined(__CUDACC_RTC__)) && defined(__CUDACC_VER_MAJOR__) &&                                 \
    (__CUDACC_VER_MAJOR__ > 11 || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 7)) &&                        \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#define TYLOINFER_CUDA_GRID_CONSTANT __grid_constant__
#define TYLOINFER_CUDA_HAS_GRID_CONSTANT 1
#else
#define TYLOINFER_CUDA_GRID_CONSTANT
#define TYLOINFER_CUDA_HAS_GRID_CONSTANT 0
#endif
