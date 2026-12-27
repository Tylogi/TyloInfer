#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace tyloi {

inline constexpr std::string_view tokenizer_identity_format = "mfq.tokenizer-vocabulary";

template <typename TokenText> std::string tokenizer_identity_bytes(std::int64_t vocabulary, TokenText token_text) {
    if (vocabulary < 1 || vocabulary > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("invalid tokenizer identity vocabulary size");
    }
    std::string bytes(tokenizer_identity_format);
    bytes.push_back('\0');
    const auto append_u32 = [&](std::uint32_t value) {
        for (int shift = 0; shift < 32; shift += 8) {
            bytes.push_back(static_cast<char>((value >> shift) & 0xff));
        }
    };
    append_u32(static_cast<std::uint32_t>(vocabulary));
    for (std::int64_t id = 0; id < vocabulary; ++id) {
        std::string token = token_text(id);
        if (token.empty())
            token = "[EMPTY_" + std::to_string(id) + "]";
        if (token.find('\0') != std::string::npos || token.size() > std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error("invalid tokenizer identity token text");
        }
        append_u32(static_cast<std::uint32_t>(token.size()));
        bytes.append(token);
    }
    return bytes;
}

void validate_tokenizer_identity(std::string_view format, std::string_view reference, std::string_view candidate);

} // namespace tyloi
