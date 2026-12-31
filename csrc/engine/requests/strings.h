#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tyloi::strings {

std::string join(const std::vector<std::string>& values, std::string_view separator);
std::vector<std::string> split(std::string_view value, std::string_view delimiter);
void replace_all(std::string& value, std::string_view search, std::string_view replacement);
std::string regex_escape(const std::string& value);
std::string trim(std::string_view value);
std::string trim_left(std::string_view value);

struct Utf8Step {
    std::uint32_t codepoint = 0;
    std::size_t width = 0;
    bool valid = false;
    bool truncated = false;
};

// Decodes one UTF-8 codepoint at input[offset] using Unicode Table 3-7 ranges,
// rejecting overlong encodings, UTF-16 surrogates, and values past U+10FFFF.
Utf8Step utf8_step(std::string_view input, std::size_t offset);

// Appends value[0, limit) to out as well-formed UTF-8 and returns the bytes
// consumed. A truncated trailing sequence waits unless at_end is true.
std::size_t append_utf8_prefix(std::string_view value, std::size_t limit, bool at_end, std::string& out);

} // namespace tyloi::strings
