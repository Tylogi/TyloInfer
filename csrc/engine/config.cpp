#include "config.h"
#include "load.h"

#include <algorithm>
#include <stdexcept>

namespace tyloi::engine {

Config resolve_config(std::int64_t prefill_chunk_size, int continuous_batching) {
    if (prefill_chunk_size < 0 || prefill_chunk_size > 8192)
        throw std::invalid_argument("prefill chunk size must be Auto (0) or in [1, 8192]");
    Config config;
    config.prefill_chunk_auto = prefill_chunk_size == 0;
    const auto chunk_limit = config.prefill_chunk_auto ? std::int64_t(8192) : prefill_chunk_size;
    config.generation.prefill_chunk_size = chunk_limit;
    config.continuous_batch = resolve_batch_config(continuous_batching, chunk_limit);
    return config;
}

Config resolve_config(const EngineOptions& options) {
    const auto capacity = options.continuous_batching == -1
                              ? (options.device.is_cuda() ? default_concurrent_requests : 0)
                              : options.continuous_batching;
    auto config = resolve_config(options.prefill_chunk_size, capacity);
    if (options.prefix_cache.enabled)
        config.prefix_cache.enabled = *options.prefix_cache.enabled;
    if (options.prefix_cache.hot_bytes)
        config.prefix_cache.hot_bytes = *options.prefix_cache.hot_bytes;
    if (options.prefix_cache.block_tokens) {
        const auto tokens = *options.prefix_cache.block_tokens;
        if (!tokens || tokens > 65536)
            throw std::invalid_argument("prefix_cache.block_tokens must be in [1, 65536]");
        config.prefix_cache.block_tokens = tokens;
    }
    if (options.cuda_graph)
        config.decode_graph.enabled = config.continuous_batch.cuda_graph = *options.cuda_graph;
    if (options.packed_prefill)
        config.continuous_batch.packed_prefill = *options.packed_prefill;
    if (options.online_budget)
        config.online_budget = *options.online_budget;
    if (options.resident_budget_bytes)
        config.resident_budget_bytes = *options.resident_budget_bytes;
    if (options.prefix_cache.directory)
        config.prefix_cache.directory = *options.prefix_cache.directory;
    if (options.prefix_cache.disk_bytes)
        config.prefix_cache.disk_bytes = *options.prefix_cache.disk_bytes;
    if (options.prefix_cache.ram_bytes)
        config.prefix_cache.ram_bytes = *options.prefix_cache.ram_bytes;
    return config;
}

ContinuousBatchConfig resolve_batch_config(int capacity, std::int64_t prefill_chunk_size) {
    if (capacity < 0 || capacity > static_cast<int>(memory::max_continuous_batch_sequences))
        throw std::invalid_argument("concurrent request limit must be in [0, 32]");
    if (prefill_chunk_size <= 0)
        throw std::invalid_argument("prefill chunk size must be positive");
    ContinuousBatchConfig config;
    config.max_sequences = static_cast<std::size_t>(capacity);
    config.prefill_token_budget = prefill_chunk_size;
    config.packed_tokens = std::min<std::int64_t>(prefill_chunk_size, 8192);
    return config;
}

} // namespace tyloi::engine
