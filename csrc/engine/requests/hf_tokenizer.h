#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace tyloi::engine {

struct HfTokenizerAssets {
    std::vector<std::byte> config;
    std::vector<std::byte> definition;
    std::vector<std::byte> settings;
    std::optional<std::vector<std::byte>> generation;
    std::optional<std::vector<std::byte>> template_source;
};

std::vector<std::uint8_t> hf_tokenizer_gguf(const HfTokenizerAssets& assets);

} // namespace tyloi::engine
