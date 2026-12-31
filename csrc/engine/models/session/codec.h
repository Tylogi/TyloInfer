#pragma once

#include "engine/models/session/paged.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

struct SessionBlockMagic {
    using Tag = std::array<std::uint8_t, 8>;
    static constexpr Tag full{'M', 'F', 'Q', '-', 'F', 'U', 'L', 'L'};
    static constexpr Tag qwen4_exp{'M', 'F', 'Q', '-', 'Q', 'E', 'X', 'P'};
    static constexpr Tag deepseek{'M', 'F', 'Q', '-', 'D', 'S', 'K', 'P'};
    static constexpr Tag hybrid{'M', 'F', 'Q', '-', 'H', 'Y', 'B', 'R'};
    static constexpr Tag hy4{'M', 'F', 'Q', '-', 'H', 'Y', 'F', 'L'};
    static constexpr Tag qwen4{'M', 'F', 'Q', '-', 'Q', 'W', 'E', 'N'};
};

namespace tyloi {
class ModelSource;
}
namespace tyloi::models {
std::string prefix_cache_compatibility_key(const tyloi::ModelSource&, int64_t, tensor::Device,
                                           std::string_view kv_fingerprint, std::string* legacy_key = nullptr);
}

size_t paged_decodable_blocks(const std::vector<SessionBlockPayload>&, bool predictor = false);
size_t paged_payload_tokens(const SessionBlockPayload&);
