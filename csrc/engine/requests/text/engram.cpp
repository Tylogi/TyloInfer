#include "../tokenizer.h"
#include "src/unicode.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>

namespace tyloi::engine {

std::string engram_token_key(const std::string& raw, bool byte_level) {
    std::string decoded;
    if (byte_level) {
        try {
            for (auto cp : unicode_cpts_from_utf8(raw))
                decoded += static_cast<char>(unicode_utf8_to_byte(unicode_cpt_to_utf8(cp)));
        } catch (const std::out_of_range&) {
            decoded = raw; // Added tokens can be outside the byte alphabet.
        }
    } else
        decoded = raw;

    struct Entry {
        std::uint32_t code;
        const char* normalized;
    };
    static constexpr Entry table[] = {
#include "engram_normalization.inc"
    };
    std::string folded;
    for (auto cp : unicode_cpts_from_utf8(decoded)) {
        if (cp == 0xfffd)
            return raw;
        const auto* found =
            std::lower_bound(std::begin(table), std::end(table), cp,
                             [](const Entry& entry, std::uint32_t value) { return entry.code < value; });
        if (found != std::end(table) && found->code == cp)
            folded += found->normalized;
        else
            folded += unicode_cpt_to_utf8(cp);
    }
    std::string key;
    bool pending_space = false;
    bool only_spaces = !folded.empty();
    for (auto cp : unicode_cpts_from_utf8(folded)) {
        if (cp == ' ' || cp == 9 || cp == 10 || cp == 13) {
            pending_space = true;
            continue;
        }
        only_spaces = false;
        if (pending_space && !key.empty())
            key += ' ';
        pending_space = false;
        key += unicode_cpt_to_utf8(cp);
    }
    if (only_spaces)
        return " ";
    const auto points = unicode_cpts_from_utf8(key);
    std::size_t begin = 0, end = points.size();
    while (begin < end && unicode_cpt_flags_from_cpt(points[begin]).is_whitespace)
        ++begin;
    while (end > begin && unicode_cpt_flags_from_cpt(points[end - 1]).is_whitespace)
        --end;
    key.clear();
    for (auto index = begin; index < end; ++index)
        key += points[index] == 0xe000 ? " " : unicode_cpt_to_utf8(points[index]);
    return key.empty() ? decoded : key;
}

} // namespace tyloi::engine
