#pragma once

#include <cstdint>
#include <span>

namespace tyloi::weights {

std::span<const std::uint16_t> flash_next_expert_profile() noexcept;

} // namespace tyloi::weights
