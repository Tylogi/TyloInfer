#pragma once

#include "engine/backends/cuda/kernels/moe/pipeline.h"

#include <cstddef>

namespace tyloi::cuda::gguf {

inline constexpr std::size_t expert_copy_capacity = 2;
constexpr std::size_t expert_copy_descriptors(bool direct_sources, std::size_t routes, std::size_t banks) {
    const auto descriptors = routes * banks;
    return direct_sources && descriptors > expert_copy_capacity ? descriptors : expert_copy_capacity;
}
constexpr std::size_t expert_copy_bytes(std::size_t capacity) {
    return 4 * sizeof(std::uint64_t) + capacity * sizeof(MoeMappedCopyDescriptor);
}
inline constexpr std::size_t expert_copy_packet_bytes = expert_copy_bytes(expert_copy_capacity);

} // namespace tyloi::cuda::gguf
