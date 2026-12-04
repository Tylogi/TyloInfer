// Dense and canonical packed embedding lookup helpers.

#include <algorithm>
#include <cstdint>
#include <limits>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "raw.h"


namespace {



template <typename Scalar>
__global__ void dense_embedding_flat_kernel(
        const Scalar * __restrict__ weight,
        const int64_t * __restrict__ token_ids,
        Scalar * __restrict__ output,
        int token_count,
        int width,
        int vocabulary) {
    const size_t total = static_cast<size_t>(token_count) * width;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x +
             threadIdx.x;
         index < total;
         index += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int column = static_cast<int>(index % width);
        const int token_index = static_cast<int>(index / width);
        const int64_t token = token_ids[token_index];
        output[index] = token >= 0 && token < vocabulary
            ? weight[static_cast<size_t>(token) * width + column]
            : Scalar(0);
    }
}


template <typename Scalar>
__global__ void dense_embedding_vector_kernel(
        const Scalar * __restrict__ weight,
        const int64_t * __restrict__ token_ids,
        Scalar * __restrict__ output,
        int token_count,
        int width,
        int vocabulary) {
    constexpr int elements_per_vector = sizeof(uint4) / sizeof(Scalar);
    const int vectors_per_token = width / elements_per_vector;
    const int tiles_per_token =
        (vectors_per_token + blockDim.x - 1) / blockDim.x;
    const size_t total_tiles =
        static_cast<size_t>(token_count) * tiles_per_token;
    for (size_t tile_index = blockIdx.x;
         tile_index < total_tiles;
         tile_index += gridDim.x) {
        const int token_index = static_cast<int>(
            tile_index / tiles_per_token);
        const int tile = static_cast<int>(tile_index % tiles_per_token);
        const int vector_index = tile * blockDim.x + threadIdx.x;
        if (vector_index >= vectors_per_token) {
            continue;
        }
        const int64_t token = token_ids[token_index];
        auto* output_vectors = reinterpret_cast<uint4 *>(output);
        const auto* weight_vectors =
            reinterpret_cast<const uint4 *>(weight);
        const size_t output_index = static_cast<size_t>(token_index) *
            vectors_per_token + vector_index;
        output_vectors[output_index] = token >= 0 && token < vocabulary
            ? weight_vectors[static_cast<size_t>(token) * vectors_per_token +
                vector_index]
            : make_uint4(0, 0, 0, 0);
    }
}



int launch_blocks(size_t elements) {
    constexpr int threads = 256;
    return static_cast<int>(std::min<size_t>(
        (elements + threads - 1) / threads, 4096));
}


}  // namespace

namespace tyloi::cuda::embedding_raw {
template<class T>
void dense_t(const void* weight, const int64_t* ids, void* output, int tokens, int width,
    int vocabulary, cudaStream_t stream) {
    constexpr int threads = 256;
    const auto addresses = reinterpret_cast<std::uintptr_t>(weight) | reinterpret_cast<std::uintptr_t>(output);
    if (tokens >= 64 && (addresses & (alignof(uint4) - 1)) == 0 &&
        (static_cast<size_t>(width) * sizeof(T)) % sizeof(uint4) == 0) {
        constexpr int elements = sizeof(uint4) / sizeof(T);
        const size_t vectors = static_cast<size_t>(width) / elements;
        const size_t tiles = (vectors + threads - 1) / threads;
        dense_embedding_vector_kernel<T><<<launch_blocks(size_t(tokens) * tiles * threads), threads, 0, stream>>>(
            static_cast<const T*>(weight), ids, static_cast<T*>(output), tokens, width, vocabulary);
    } else {
        dense_embedding_flat_kernel<T><<<launch_blocks(size_t(tokens) * width), threads, 0, stream>>>(
            static_cast<const T*>(weight), ids, static_cast<T*>(output), tokens, width, vocabulary);
    }
}
void dense(const void* weight, const int64_t* ids, void* output, int tokens, int width,
    int vocabulary, NumericType type, cudaStream_t stream) {
    if (type == NumericType::f16) dense_t<__half>(weight, ids, output, tokens, width, vocabulary, stream);
    else dense_t<float>(weight, ids, output, tokens, width, vocabulary, stream);
}
}
