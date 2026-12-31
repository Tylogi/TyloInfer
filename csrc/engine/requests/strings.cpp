#include "strings.h"

#include <algorithm>
#include <cctype>
#include <regex>

namespace tyloi::strings {
namespace {

constexpr char kReplacement[] = "\xEF\xBF\xBD";

} // namespace

std::string join(const std::vector<std::string>& values, std::string_view separator) {
    std::string result;
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (index != 0)
            result.append(separator);
        result += values[index];
    }
    return result;
}

std::vector<std::string> split(std::string_view value, std::string_view delimiter) {
    std::vector<std::string> result;
    std::size_t start = 0;
    std::size_t end = value.find(delimiter);
    while (end != std::string_view::npos) {
        result.emplace_back(value.substr(start, end - start));
        start = end + delimiter.size();
        end = value.find(delimiter, start);
    }
    result.emplace_back(value.substr(start));
    return result;
}

void replace_all(std::string& value, std::string_view search, std::string_view replacement) {
    if (search.empty())
        return;
    std::string builder;
    builder.reserve(value.size());
    std::size_t pos = 0;
    std::size_t last = 0;
    while ((pos = value.find(search, last)) != std::string::npos) {
        builder.append(value, last, pos - last);
        builder.append(replacement);
        last = pos + search.size();
    }
    builder.append(value, last, std::string::npos);
    value = std::move(builder);
}

std::string regex_escape(const std::string& value) {
    static const std::regex special_chars("[.^$|()*+?\\[\\]{}\\\\]");
    return std::regex_replace(value, special_chars, "\\$&");
}

std::string trim(std::string_view value) {
    std::size_t start = 0;
    while (start < value.size() && std::isspace(static_cast<unsigned char>(value[start])))
        ++start;
    if (start == value.size())
        return {};
    std::size_t end = value.size() - 1;
    while (end > start && std::isspace(static_cast<unsigned char>(value[end])))
        --end;
    return std::string(value.substr(start, end - start + 1));
}

std::string trim_left(std::string_view value) {
    std::size_t start = 0;
    while (start < value.size() && std::isspace(static_cast<unsigned char>(value[start])))
        ++start;
    return std::string(value.substr(start));
}

Utf8Step utf8_step(std::string_view input, std::size_t offset) {
    if (offset >= input.size())
        return {0, 0, false, true};
    const unsigned char lead = static_cast<unsigned char>(input[offset]);
    if (lead < 0x80u)
        return {lead, 1, true, false};
    std::size_t width = 0;
    unsigned char low = 0x80u;
    unsigned char high = 0xBFu;
    std::uint32_t codepoint = 0;
    if (lead >= 0xC2u && lead <= 0xDFu) {
        width = 2;
        codepoint = lead & 0x1Fu;
    } else if (lead >= 0xE0u && lead <= 0xEFu) {
        width = 3;
        codepoint = lead & 0x0Fu;
        if (lead == 0xE0u)
            low = 0xA0u;
        if (lead == 0xEDu)
            high = 0x9Fu;
    } else if (lead >= 0xF0u && lead <= 0xF4u) {
        width = 4;
        codepoint = lead & 0x07u;
        if (lead == 0xF0u)
            low = 0x90u;
        if (lead == 0xF4u)
            high = 0x8Fu;
    } else {
        return {0, 1, false, false};
    }
    for (std::size_t j = 1; j < width; ++j) {
        if (offset + j >= input.size())
            return {0, j, false, true};
        const unsigned char next = static_cast<unsigned char>(input[offset + j]);
        if (next < (j == 1 ? low : 0x80u) || next > (j == 1 ? high : 0xBFu))
            return {0, j, false, false};
        codepoint = (codepoint << 6) | (next & 0x3Fu);
    }
    return {codepoint, width, true, false};
}

std::size_t append_utf8_prefix(std::string_view value, std::size_t limit, bool at_end, std::string& out) {
    const auto view = value.substr(0, std::min(limit, value.size()));
    std::size_t i = 0;
    while (i < view.size()) {
        const Utf8Step step = utf8_step(view, i);
        if (step.truncated && !at_end)
            break;
        if (step.valid)
            out.append(view.data() + i, step.width);
        else
            out += kReplacement;
        i += step.width;
    }
    return i;
}

} // namespace tyloi::strings
