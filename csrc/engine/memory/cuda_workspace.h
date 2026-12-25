#pragma once

#include <cstddef>

namespace tyloi::cuda::workspace {

// Defaults advertised by the native host. Explicit worker settings override
// both floors. Encoded QSA owns its allocations outside the raw KV arena.
inline constexpr std::size_t managed_kv_bytes = std::size_t(4) << 30;
inline constexpr std::size_t staging_bytes = std::size_t(1) << 30;

} // namespace tyloi::cuda::workspace
