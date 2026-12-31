#include "engine/models/source/runtime_layout.h"
#include "engine/backends/cuda/kernels/attention/qsa/ram.h"
#include "engine/state/kv/qsa/session.h"

namespace tyloi::cuda {
namespace qsa_codec = tyloinfer::qsa;

QsaCacheLayout qsa_cache_layout() {
    const auto views = sizeof(qsa_codec::TqBlockView) + sizeof(qsa_codec::RamBlockView) + sizeof(float);
    const auto metadata = qsa_codec::RamKvStore::metadata_bytes_per_block() + sizeof(state::qsa::IndexArchive) +
                          sizeof(std::shared_ptr<state::qsa::IndexArchive>) +
                          sizeof(std::weak_ptr<const encoding::qsa::RamKvImage>) +
                          sizeof(std::shared_ptr<const qsa_codec::RamKvBacking>);
    constexpr std::size_t shared = 100ULL << 20;
    return {.tokens_per_block = 4,
            .quantize_tokens = 2048,
            .gpu_view_bytes = views,
            .host_block_metadata_bytes = metadata,
            .shared_vram_cache_bytes = shared,
            .dense_shared_vram_cache_bytes = shared,
            .private_vram_cache_bytes_per_layer = 0,
            .graph_query_capacity = 8};
}
} // namespace tyloi::cuda
