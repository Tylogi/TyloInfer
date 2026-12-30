#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tyloi {
class ModelSource;
}

namespace tyloi::models {

struct TokenizerInspection {
    std::int32_t vocabulary_size = 0;
    bool chat = false;
    bool thinking = false;
    bool tools = false;
};

std::vector<std::uint8_t> embedded_hf_tokenizer_gguf(const ModelSource& source);
TokenizerInspection inspect_tokenizer(const ModelSource& source);
std::string decode_model_tokens(const ModelSource& source, const std::vector<std::int64_t>& token_ids);

} // namespace tyloi::models
