#pragma once

#include "engine/weights/source/source.h"

#include <cstdint>
#include <vector>

namespace tyloi::engine {

bool has_embedded_hf_tokenizer(const source::Source& source) noexcept;
std::vector<std::uint8_t> hf_tokenizer_gguf(const source::Source& source);

} // namespace tyloi::engine