#include "engram.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tyloi::models {
namespace {

std::uint32_t decode_utf8(std::string_view utf8, std::size_t& offset) {
    const auto lead = static_cast<unsigned char>(utf8[offset]);
    if (!(lead & 0x80u)) {
        ++offset;
        return lead;
    }
    std::size_t width = 0;
    std::uint32_t cp = 0;
    if ((lead & 0xE0u) == 0xC0u) {
        width = 2;
        cp = lead & 0x1Fu;
    } else if ((lead & 0xF0u) == 0xE0u) {
        width = 3;
        cp = lead & 0x0Fu;
    } else if ((lead & 0xF8u) == 0xF0u) {
        width = 4;
        cp = lead & 0x07u;
    } else {
        throw std::invalid_argument("invalid utf8");
    }
    if (offset + width > utf8.size())
        throw std::invalid_argument("truncated utf8");
    for (std::size_t i = 1; i < width; ++i) {
        const auto next = static_cast<unsigned char>(utf8[offset + i]);
        if ((next & 0xC0u) != 0x80u)
            throw std::invalid_argument("invalid utf8 continuation");
        cp = (cp << 6) | (next & 0x3Fu);
    }
    if ((width == 2 && cp < 0x80u) || (width == 3 && (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu))) ||
        (width == 4 && (cp < 0x10000u || cp > 0x10FFFFu)))
        throw std::invalid_argument("overlong or surrogate utf8");
    offset += width;
    return cp;
}

std::vector<std::uint32_t> codepoints_from_utf8(std::string_view utf8) {
    std::vector<std::uint32_t> result;
    result.reserve(utf8.size());
    std::size_t offset = 0;
    while (offset < utf8.size()) {
        try {
            result.push_back(decode_utf8(utf8, offset));
        } catch (const std::invalid_argument&) {
            ++offset;
            result.push_back(0xFFFDu);
        }
    }
    return result;
}

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

int gpt2_codepoint_to_byte(std::uint32_t cp) {
    static const auto table = [] {
        std::array<int, 324> map;
        map.fill(-1);
        for (int ch = 0x21; ch <= 0x7E; ++ch)
            map[ch] = ch;
        for (int ch = 0xA1; ch <= 0xAC; ++ch)
            map[ch] = ch;
        for (int ch = 0xAE; ch <= 0xFF; ++ch)
            map[ch] = ch;
        int next = 256;
        for (int ch = 0; ch < 256; ++ch)
            if (map[ch] < 0)
                map[next++] = ch;
        return map;
    }();
    return cp < table.size() ? table[cp] : -1;
}

bool is_unicode_whitespace(std::uint32_t cp) noexcept {
    static constexpr std::uint32_t kWhitespace[] = {
        0x0009, 0x000A, 0x000B, 0x000C, 0x000D, 0x0020, 0x0085, 0x00A0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003,
        0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000,
    };
    return std::binary_search(std::begin(kWhitespace), std::end(kWhitespace), cp);
}

} // namespace

std::string engram_token_key(const std::string& raw, bool byte_level) {
    std::string decoded;
    if (byte_level) {
        bool ok = true;
        for (auto cp : codepoints_from_utf8(raw)) {
            const int byte = gpt2_codepoint_to_byte(cp);
            if (byte < 0) {
                ok = false;
                break;
            }
            decoded.push_back(static_cast<char>(byte));
        }
        if (!ok)
            decoded = raw; // Added tokens can be outside the byte alphabet.
    } else {
        decoded = raw;
    }

    struct Entry {
        std::uint32_t code;
        const char* normalized;
    };
    static constexpr Entry table[] = {
#include "engram_normalization.inc"
    };
    std::string folded;
    for (auto cp : codepoints_from_utf8(decoded)) {
        if (cp == 0xFFFDu)
            return raw;
        const auto* found =
            std::lower_bound(std::begin(table), std::end(table), cp,
                             [](const Entry& entry, std::uint32_t value) { return entry.code < value; });
        if (found != std::end(table) && found->code == cp)
            folded += found->normalized;
        else
            append_utf8(folded, cp);
    }
    std::string key;
    bool pending_space = false;
    bool only_spaces = !folded.empty();
    for (auto cp : codepoints_from_utf8(folded)) {
        if (cp == ' ' || cp == 9 || cp == 10 || cp == 13) {
            pending_space = true;
            continue;
        }
        only_spaces = false;
        if (pending_space && !key.empty())
            key += ' ';
        pending_space = false;
        append_utf8(key, cp);
    }
    if (only_spaces)
        return " ";
    const auto points = codepoints_from_utf8(key);
    std::size_t begin = 0, end = points.size();
    while (begin < end && is_unicode_whitespace(points[begin]))
        ++begin;
    while (end > begin && is_unicode_whitespace(points[end - 1]))
        --end;
    key.clear();
    for (auto index = begin; index < end; ++index) {
        if (points[index] == 0xE000u)
            key += ' ';
        else
            append_utf8(key, points[index]);
    }
    return key.empty() ? decoded : key;
}

} // namespace tyloi::models
