#pragma once

#include <cstddef>
#include <memory>

namespace tyloi {

// Optional CPU working-set residency for a complete, nonoverlapping live
// allocation. The caller must release this lease before freeing its memory.
// Windows retains the covered pages with VirtualLock; failure and platforms
// without this optional mechanism return an empty lease. No CUDA dependency.
std::shared_ptr<void> retain_host_working_set(void* allocation, std::size_t bytes) noexcept;

} // namespace tyloi
