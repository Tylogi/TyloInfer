#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace tyloinfer::qsa {
struct ResidentAppend {
    struct Lane {
        const void *keys, *values, *index;
        const std::int64_t* positions;
        std::uint16_t *key_cache, *value_cache;
        std::int16_t* records;
        std::int64_t key_head_pitch, value_head_pitch;
        int tokens, capacity, index_capacity;
    };
    // Keep the entire pointer packet within the CUDA kernel argument limit.
    static constexpr int capacity = 32;
    Lane lanes[capacity];
    std::int64_t kt, kh, vt, vh, index_pitch;
    int heads, width, index_width;
    bool half_keys, half_values, half_index;
};
int append_resident(const ResidentAppend&, int lanes, int tokens, cudaStream_t);
} // namespace tyloinfer::qsa
