#include "config.h"
#include "load.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

#if TYLOINFER_HAS_CUDA
#include "engine/backends/cuda/native/env.h"
#endif

namespace tyloi::engine {

const char* environment_value(const char* name) {
#if TYLOINFER_HAS_CUDA
    return tyloi::cuda::env_lookup(name);
#else
    return std::getenv(name);
#endif
}

state::KvPrecisionPolicy kv_precision_policy(std::optional<double> key_bits, std::optional<double> value_bits) {
    const auto* dtype = environment_value("TYLOINFER_KV_DTYPE");
    const auto* bits = environment_value("TYLOINFER_KV_TURBOQUANT_BITS");
    return state::parse_kv_precision(dtype ? dtype : "", bits ? bits : "", key_bits, value_bits);
}

state::KvQuantization kv_quantization() {
    const auto policy = kv_precision_policy();
    return {policy.turboquant_bits.value_or(0)};
}

std::string kv_quantization_tag() { return state::kv_quantization_key(kv_quantization()); }

std::uint64_t environment_uint64(const char* name, std::uint64_t fallback) {
    const char* value = environment_value(name);
    if (value == nullptr || value[0] == '\0')
        return fallback;
    std::uint64_t result = 0;
    const auto length = std::char_traits<char>::length(value);
    const auto [end, error] = std::from_chars(value, value + length, result);
    if (error != std::errc{} || end != value + length) {
        throw std::runtime_error(std::string("invalid ") + name);
    }
    return result;
}

bool environment_enabled(const char* name, bool fallback) {
    const char* value = environment_value(name);
    if (value == nullptr || value[0] == '\0')
        return fallback;
    int parsed = 0;
    const auto end = value + std::char_traits<char>::length(value);
    const auto [last, error] = std::from_chars(value, end, parsed);
    if (error != std::errc{} || last != end)
        throw std::runtime_error(std::string("invalid ") + name);
    return parsed != 0;
}

static std::filesystem::path default_prefix_cache_directory() {
    if (const char* configured = std::getenv("TYLOINFER_RUNTIME_PREFIX_CACHE_DIR")) {
        if (configured[0] != '\0')
            return configured;
    }
#ifdef _WIN32
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    if (home && *home)
        return std::filesystem::path(home) / ".tyloinfer" / "cache";
    return std::filesystem::temp_directory_path() / "tyloinfer-prefix-cache";
}

static std::size_t checked_size(std::uint64_t value, const char* name) {
    if (value > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error(std::string(name) + " exceeds size_t");
    }
    return static_cast<std::size_t>(value);
}

static std::int32_t graph_minimum(const char* name) {
    const auto value = std::max<std::uint64_t>(2, environment_uint64(name, 16));
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::runtime_error(std::string(name) + " exceeds int32");
    return static_cast<std::int32_t>(value);
}

Config resolve_config(std::int64_t prefill_chunk_size, int continuous_batching) {
    if (prefill_chunk_size < 0 || prefill_chunk_size > 8192)
        throw std::invalid_argument("prefill chunk size must be Auto (0) or in [1, 8192]");
    Config config;
    config.prefill_chunk_auto = prefill_chunk_size == 0;
    const auto chunk_limit = config.prefill_chunk_auto ? std::int64_t(8192) : prefill_chunk_size;
    config.generation.prefill_chunk_size = chunk_limit;
    auto& sessions = config.session_cache;
    sessions.snapshots.max_sessions =
        checked_size(environment_uint64("TYLOINFER_RUNTIME_MAX_KV_SESSIONS", sessions.snapshots.max_sessions),
                     "TYLOINFER_RUNTIME_MAX_KV_SESSIONS");
    sessions.snapshots.max_snapshots_per_session =
        checked_size(environment_uint64("TYLOINFER_RUNTIME_MAX_KV_SNAPSHOTS_PER_SESSION",
                                        sessions.snapshots.max_snapshots_per_session),
                     "TYLOINFER_RUNTIME_MAX_KV_SNAPSHOTS_PER_SESSION");
    sessions.snapshots.max_bytes =
        checked_size(environment_uint64("TYLOINFER_RUNTIME_KV_SESSION_BYTES", sessions.snapshots.max_bytes),
                     "TYLOINFER_RUNTIME_KV_SESSION_BYTES");
    sessions.trace = environment_enabled("TYLOINFER_RUNTIME_TRACE_SESSION_CACHE", false);

    auto& prefix = config.prefix_cache;
    prefix.directory = default_prefix_cache_directory();
    prefix.enabled = !environment_enabled("TYLOINFER_RUNTIME_DISABLE_PREFIX_CACHE", false);
    prefix.block_tokens = environment_uint64("TYLOINFER_RUNTIME_PREFIX_CACHE_BLOCK_TOKENS", prefix.block_tokens);
    if (prefix.block_tokens == 0 || prefix.block_tokens > 65536) {
        throw std::runtime_error("TYLOINFER_RUNTIME_PREFIX_CACHE_BLOCK_TOKENS must be in [1, 65536]");
    }
    prefix.disk_bytes = environment_uint64("TYLOINFER_RUNTIME_PREFIX_CACHE_DISK_BYTES", prefix.disk_bytes);
    prefix.hot_bytes = environment_uint64("TYLOINFER_RUNTIME_PREFIX_CACHE_HOT_BYTES", prefix.hot_bytes);
    prefix.ram_bytes = environment_uint64("TYLOINFER_RUNTIME_PREFIX_CACHE_RAM_BYTES", prefix.ram_bytes);
    prefix.pending_writes =
        checked_size(environment_uint64("TYLOINFER_RUNTIME_PREFIX_CACHE_PENDING_WRITES", prefix.pending_writes),
                     "TYLOINFER_RUNTIME_PREFIX_CACHE_PENDING_WRITES");
    prefix.pending_bytes = environment_uint64("TYLOINFER_RUNTIME_PREFIX_CACHE_PENDING_BYTES", prefix.pending_bytes);

    config.continuous_batch = resolve_batch_config(continuous_batching, chunk_limit);
    config.decode_graph.enabled = environment_enabled("TYLOINFER_RUNTIME_CUDA_GRAPH", true);
    config.decode_graph.trace = environment_enabled("TYLOINFER_RUNTIME_TRACE_CUDA_GRAPH", false);
    config.decode_graph.minimum_generation_tokens = graph_minimum("TYLOINFER_RUNTIME_CUDA_GRAPH_MIN_TOKENS");
    config.continuous_batch.greedy = environment_enabled("TYLOINFER_CONTINUOUS_BATCH_GREEDY", true);
    config.continuous_batch.cuda_graph =
        config.decode_graph.enabled && environment_enabled("TYLOINFER_CONTINUOUS_BATCH_CUDA_GRAPH", true);
    config.continuous_batch.paged_kv = environment_enabled("TYLOINFER_CONTINUOUS_PAGED_KV", true);
    config.continuous_batch.cuda_graph_minimum_tokens =
        graph_minimum("TYLOINFER_CONTINUOUS_BATCH_CUDA_GRAPH_MIN_TOKENS");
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
    if (capacity < 0 || capacity > static_cast<int>(max_continuous_batch_sequences))
        throw std::invalid_argument("concurrent request limit must be in [0, 32]");
    if (prefill_chunk_size <= 0)
        throw std::invalid_argument("prefill chunk size must be positive");
    ContinuousBatchConfig config;
    config.max_sequences = static_cast<std::size_t>(capacity);
    const char* packed = std::getenv("TYLOINFER_BATCH_PACKED_PREFILL");
    config.packed_prefill = !packed || packed[0] != '0';
    config.prefill_token_budget = static_cast<std::int64_t>(std::min<std::uint64_t>(
        environment_uint64("TYLOINFER_CONTINUOUS_BATCH_PREFILL_TOKEN_BUDGET", prefill_chunk_size),
        std::numeric_limits<std::int64_t>::max()));
    if (config.prefill_token_budget < 1)
        throw std::invalid_argument("continuous batching prefill token budget must be positive");
    // Packed and single spans share the same workspace admission and retry policy.
    const auto packed_limit = environment_uint64("TYLOINFER_BATCH_PACKED_PREFILL_TOKEN_BUDGET", 8192);
    if (packed_limit < 16 || packed_limit > 8192)
        throw std::runtime_error("invalid TYLOINFER_BATCH_PACKED_PREFILL_TOKEN_BUDGET");
    config.packed_tokens = std::min(config.prefill_token_budget, static_cast<std::int64_t>(packed_limit));
    return config;
}

} // namespace tyloi::engine
