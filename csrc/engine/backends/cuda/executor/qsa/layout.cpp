#include "engine/models/source/runtime_layout.h"
#include "engine/backends/cuda/kernels/attention/qsa/ram.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/state/kv/qsa/session.h"

namespace tyloi::cuda {
namespace qsa_codec = tyloinfer::qsa;

QsaCacheLayout qsa_cache_layout() {
    const auto views = sizeof(qsa_codec::TqBlockView) + sizeof(qsa_codec::RamBlockView) + sizeof(float);
    const auto metadata = qsa_codec::RamKvStore::metadata_bytes_per_block() + sizeof(state::qsa::IndexArchive) +
                          sizeof(std::shared_ptr<state::qsa::IndexArchive>) +
                          sizeof(std::weak_ptr<const qsa_codec::RamKvImage>) +
                          sizeof(std::shared_ptr<const qsa_codec::RamKvBacking>);
    const auto* private_cache = env_lookup("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES");
    const auto shared =
        private_cache && *private_cache ? 0 : env_size("TYLOINFER_QSA_RAM_SHARED_VRAM_CACHE_BYTES", 100ULL << 20);
    return {.tokens_per_block = 4,
            .quantize_tokens = 2048,
            .gpu_view_bytes = views,
            .host_block_metadata_bytes = metadata,
            .shared_vram_cache_bytes = shared,
            .dense_shared_vram_cache_bytes = shared,
            .private_vram_cache_bytes_per_layer = env_size("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", 0),
            .graph_query_capacity = 8};
}

bool options::vision_resident() {
    const auto* value = tyloi::cuda::env_lookup("TYLOINFER_CUDA_VISION_RESIDENT");
    return value && value[0] == '1';
}
} // namespace tyloi::cuda
