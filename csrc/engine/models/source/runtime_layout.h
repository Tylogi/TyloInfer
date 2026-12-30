#pragma once

#include <cstddef>

namespace tyloi::cuda {
struct QsaCacheLayout {
    int tokens_per_block = 0;
    int quantize_tokens = 0;
    std::size_t gpu_view_bytes = 0;
    std::size_t host_block_metadata_bytes = 0;
    std::size_t shared_vram_cache_bytes = 0;
    std::size_t dense_shared_vram_cache_bytes = 0;
    std::size_t private_vram_cache_bytes_per_layer = 0;
    int graph_query_capacity = 0;
};
QsaCacheLayout qsa_cache_layout();
namespace options {
bool vision_resident();
}
} // namespace tyloi::cuda
