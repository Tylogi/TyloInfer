#include "gbnf.h"

#include "engine/util/log.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::text::grammar {
namespace {

constexpr std::uint64_t kMaxRepetitionThreshold = 2000;

enum class ElementType {
    end = 0,
    alt = 1,
    rule_ref = 2,
    char_match = 3,
    char_not = 4,
    char_rng_upper = 5,
    char_alt = 6,
    char_any = 7,
    token = 8,
    token_not = 9,
};

struct GrammarElement {
    ElementType type;
    std::uint32_t value; // Unicode code point, rule ID, or token ID
};

struct PartialUtf8 {
    std::uint32_t value = 0; // bit value so far (unshifted)
    int n_remain = 0;        // num bytes remaining; -1 indicates invalid sequence
};

struct GrammarCandidate {
    std::size_t index;
    const std::uint32_t* code_points;
    PartialUtf8 partial_utf8;
    TokenId id;
};

using GrammarRule = std::vector<GrammarElement>;
using GrammarStack = std::vector<const GrammarElement*>;
using GrammarRules = std::vector<GrammarRule>;
using GrammarStacks = std::vector<GrammarStack>;
using GrammarCandidates = std::vector<GrammarCandidate>;

struct TriggerPattern {
    std::string pattern;
    std::regex regex;

    std::size_t find(const std::string& input) const {
        auto find_start_pos = [](const std::smatch& match) {
            std::size_t start = std::string::npos;
            for (auto i = 1u; i < match.size(); i++) {
                if (match.length(i) > 0) {
                    start = static_cast<std::size_t>(match.position(i));
                    break;
                }
            }
            if (start == std::string::npos) {
                start = static_cast<std::size_t>(match.position(0));
            }
            return start;
        };

        if (!pattern.empty() && pattern.front() == '^' && pattern.back() == '$') {
            std::smatch match;
            if (std::regex_match(input, match, regex)) {
                return find_start_pos(match);
            }
        }

        std::smatch match;
        if (std::regex_search(input, match, regex)) {
            return find_start_pos(match);
        }

        return std::string::npos;
    }
};

// NOTE: assumes valid utf8 (but checks for overrun)
std::pair<std::uint32_t, const char*> decode_utf8(const char* src) {
    static const int lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    const std::uint8_t first_byte = static_cast<std::uint8_t>(*src);
    const std::uint8_t highbits = first_byte >> 4;
    const int len = lookup[highbits];
    const std::uint8_t mask = static_cast<std::uint8_t>((1 << (8 - len)) - 1);
    std::uint32_t value = first_byte & mask;
    const char* end = src + len;
    const char* pos = src + 1;
    for (; pos < end && *pos; pos++) {
        value = (value << 6) + (static_cast<std::uint8_t>(*pos) & 0x3F);
    }
    return {value, pos};
}

std::pair<std::vector<std::uint32_t>, PartialUtf8> decode_utf8(const std::string& src, PartialUtf8 partial_start) {
    static const int lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4};
    const char* pos = src.c_str();
    std::vector<std::uint32_t> code_points;

    code_points.reserve(src.size() + 1);
    std::uint32_t value = partial_start.value;
    int n_remain = partial_start.n_remain;

    while (*pos != 0 && n_remain > 0) {
        const std::uint8_t next_byte = static_cast<std::uint8_t>(*pos);
        if ((next_byte >> 6) != 2) {
            code_points.push_back(0);
            return {std::move(code_points), PartialUtf8{0, -1}};
        }
        value = (value << 6) + (next_byte & 0x3F);
        ++pos;
        --n_remain;
    }

    if (partial_start.n_remain > 0 && n_remain == 0) {
        code_points.push_back(value);
    }

    while (*pos != 0) {
        const std::uint8_t first_byte = static_cast<std::uint8_t>(*pos);
        const std::uint8_t highbits = first_byte >> 4;
        n_remain = lookup[highbits] - 1;

        if (n_remain < 0) {
            code_points.clear();
            code_points.push_back(0);
            return {std::move(code_points), PartialUtf8{0, n_remain}};
        }

        const std::uint8_t mask = static_cast<std::uint8_t>((1 << (7 - n_remain)) - 1);
        value = first_byte & mask;

        ++pos;
        while (*pos != 0 && n_remain > 0) {
            value = (value << 6) + (static_cast<std::uint8_t>(*pos) & 0x3F);
            ++pos;
            --n_remain;
        }
        if (n_remain == 0) {
            code_points.push_back(value);
        }
    }
    code_points.push_back(0);

    return {std::move(code_points), PartialUtf8{value, n_remain}};
}

bool is_digit_char(char c) { return '0' <= c && c <= '9'; }

bool is_word_char(char c) { return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || c == '-' || is_digit_char(c); }

std::pair<std::uint32_t, const char*> parse_hex(const char* src, int size) {
    const char* pos = src;
    const char* end = src + size;
    std::uint32_t value = 0;
    for (; pos < end && *pos; pos++) {
        value <<= 4;
        const char c = *pos;
        if ('a' <= c && c <= 'f') {
            value += static_cast<std::uint32_t>(c - 'a' + 10);
        } else if ('A' <= c && c <= 'F') {
            value += static_cast<std::uint32_t>(c - 'A' + 10);
        } else if ('0' <= c && c <= '9') {
            value += static_cast<std::uint32_t>(c - '0');
        } else {
            break;
        }
    }
    if (pos != end) {
        throw std::runtime_error("expecting " + std::to_string(size) + " hex chars at " + src);
    }
    return {value, pos};
}

const char* parse_space(const char* src, bool newline_ok) {
    const char* pos = src;
    while (*pos == ' ' || *pos == '\t' || *pos == '#' || (newline_ok && (*pos == '\r' || *pos == '\n'))) {
        if (*pos == '#') {
            while (*pos && *pos != '\r' && *pos != '\n') {
                pos++;
            }
        } else {
            pos++;
        }
    }
    return pos;
}

const char* parse_name(const char* src) {
    const char* pos = src;
    while (is_word_char(*pos)) {
        pos++;
    }
    if (pos == src) {
        throw std::runtime_error(std::string("expecting name at ") + src);
    }
    return pos;
}

const char* parse_int(const char* src) {
    const char* pos = src;
    while (is_digit_char(*pos)) {
        pos++;
    }
    if (pos == src) {
        throw std::runtime_error(std::string("expecting integer at ") + src);
    }
    return pos;
}

std::pair<std::uint32_t, const char*> parse_char(const char* src) {
    if (*src == '\\') {
        switch (src[1]) {
        case 'x':
            return parse_hex(src + 2, 2);
        case 'u':
            return parse_hex(src + 2, 4);
        case 'U':
            return parse_hex(src + 2, 8);
        case 't':
            return {'\t', src + 2};
        case 'r':
            return {'\r', src + 2};
        case 'n':
            return {'\n', src + 2};
        case '\\':
        case '"':
        case '[':
        case ']':
            return {static_cast<std::uint32_t>(static_cast<unsigned char>(src[1])), src + 2};
        default:
            throw std::runtime_error(std::string("unknown escape at ") + src);
        }
    } else if (*src) {
        return decode_utf8(src);
    }
    throw std::runtime_error("unexpected end of input");
}

std::pair<std::uint32_t, const char*> parse_token(const Vocab* vocab, const char* src) {
    const char* pos = src;
    if (*pos != '<') {
        throw std::runtime_error(std::string("expecting '<' at ") + pos);
    }
    pos++;

    // Parse <[id]>
    if (*pos == '[') {
        pos++;
        const char* int_end = parse_int(pos);
        const std::uint32_t token_id = static_cast<std::uint32_t>(std::stoul(std::string(pos, int_end - pos)));
        pos = int_end;
        if (*pos != ']') {
            throw std::runtime_error(std::string("expecting ']' at ") + pos);
        }
        pos++;
        if (*pos != '>') {
            throw std::runtime_error(std::string("expecting '>' at ") + pos);
        }
        pos++;
        return {token_id, pos};
    }

    if (vocab == nullptr) {
        throw std::runtime_error(std::string("no vocab to parse token at ") + src);
    }

    while (*pos != 0 && *pos != '>') {
        pos++;
    }
    if (*pos != '>') {
        throw std::runtime_error(std::string("expecting '>' at ") + pos);
    }
    pos++;

    const auto tokens = vocab->tokenize(std::string(src, pos - src), false, true);
    if (tokens.size() != 1) {
        throw std::runtime_error("invalid token '" + std::string(src, pos - src) + "'");
    }
    return {static_cast<std::uint32_t>(tokens.front()), pos};
}

struct GrammarParser {
    const Vocab* vocab;
    std::map<std::string, std::uint32_t> symbol_ids;
    GrammarRules rules;

    explicit GrammarParser(const Vocab* vocab) : vocab(vocab) {}

    std::uint32_t get_symbol_id(const char* src, std::size_t len) {
        const std::uint32_t next_id = static_cast<std::uint32_t>(symbol_ids.size());
        auto result = symbol_ids.emplace(std::string(src, len), next_id);
        return result.first->second;
    }

    std::uint32_t generate_symbol_id(const std::string& base_name) {
        const std::uint32_t next_id = static_cast<std::uint32_t>(symbol_ids.size());
        symbol_ids[base_name + '_' + std::to_string(next_id)] = next_id;
        return next_id;
    }

    void add_rule(std::uint32_t rule_id, const GrammarRule& rule) {
        if (rules.size() <= rule_id) {
            rules.resize(rule_id + 1);
        }
        rules[rule_id] = rule;
    }

    const char* parse_alternates(const char* src, const std::string& rule_name, std::uint32_t rule_id, bool is_nested) {
        GrammarRule rule;
        const char* pos = parse_sequence(src, rule_name, rule, is_nested);
        while (*pos == '|') {
            rule.push_back({ElementType::alt, 0});
            pos = parse_space(pos + 1, true);
            pos = parse_sequence(pos, rule_name, rule, is_nested);
        }
        rule.push_back({ElementType::end, 0});
        add_rule(rule_id, rule);
        return pos;
    }

    const char* parse_sequence(const char* src, const std::string& rule_name, GrammarRule& rule, bool is_nested) {
        std::size_t last_sym_start = rule.size();
        const char* pos = src;
        std::uint64_t n_prev_rules = 1;

        auto handle_repetitions = [&](std::uint64_t min_times, std::uint64_t max_times) {
            const bool no_max = max_times == UINT64_MAX;
            if (last_sym_start == rule.size()) {
                throw std::runtime_error(std::string("expecting preceding item to */+/?/{ at ") + pos);
            }

            GrammarRule prev_rule(rule.begin() + static_cast<std::ptrdiff_t>(last_sym_start), rule.end());
            std::uint64_t total_rules = 1;
            if (!no_max && max_times > 0) {
                total_rules = max_times;
            } else if (min_times > 0) {
                total_rules = min_times;
            }

            if (n_prev_rules * total_rules > kMaxRepetitionThreshold) {
                throw std::runtime_error(
                    "number of rules that are going to be repeated multiplied by the new repetition exceeds sane "
                    "defaults, please reduce the number of repetitions or rule complexity");
            }

            if (min_times == 0) {
                rule.resize(last_sym_start);
            } else {
                for (std::uint64_t i = 1; i < min_times; i++) {
                    rule.insert(rule.end(), prev_rule.begin(), prev_rule.end());
                }
            }

            std::uint32_t last_rec_rule_id = 0;
            const auto n_opt = no_max ? 1 : max_times - min_times;

            GrammarRule rec_rule(prev_rule);
            for (std::uint64_t i = 0; i < n_opt; i++) {
                rec_rule.resize(prev_rule.size());
                const std::uint32_t rec_rule_id = generate_symbol_id(rule_name);
                if (i > 0 || no_max) {
                    rec_rule.push_back({ElementType::rule_ref, no_max ? rec_rule_id : last_rec_rule_id});
                }
                rec_rule.push_back({ElementType::alt, 0});
                rec_rule.push_back({ElementType::end, 0});
                add_rule(rec_rule_id, rec_rule);
                last_rec_rule_id = rec_rule_id;
            }
            if (n_opt > 0) {
                rule.push_back({ElementType::rule_ref, last_rec_rule_id});
            }
            n_prev_rules *= total_rules;
            GGML_ASSERT(n_prev_rules >= 1);
        };

        while (*pos) {
            if (*pos == '"') {
                pos++;
                last_sym_start = rule.size();
                n_prev_rules = 1;
                while (*pos != '"') {
                    if (!*pos) {
                        throw std::runtime_error("unexpected end of input");
                    }
                    auto char_pair = parse_char(pos);
                    pos = char_pair.second;
                    rule.push_back({ElementType::char_match, char_pair.first});
                }
                pos = parse_space(pos + 1, is_nested);
            } else if (*pos == '[') {
                pos++;
                ElementType start_type = ElementType::char_match;
                if (*pos == '^') {
                    pos++;
                    start_type = ElementType::char_not;
                }
                last_sym_start = rule.size();
                n_prev_rules = 1;
                while (*pos != ']') {
                    if (!*pos) {
                        throw std::runtime_error("unexpected end of input");
                    }
                    auto char_pair = parse_char(pos);
                    pos = char_pair.second;
                    const ElementType type = last_sym_start < rule.size() ? ElementType::char_alt : start_type;

                    rule.push_back({type, char_pair.first});
                    if (pos[0] == '-' && pos[1] != ']') {
                        if (!pos[1]) {
                            throw std::runtime_error("unexpected end of input");
                        }
                        auto endchar_pair = parse_char(pos + 1);
                        pos = endchar_pair.second;
                        rule.push_back({ElementType::char_rng_upper, endchar_pair.first});
                    }
                }
                pos = parse_space(pos + 1, is_nested);
            } else if (*pos == '<' || *pos == '!') {
                ElementType type = ElementType::token;
                if (*pos == '!') {
                    type = ElementType::token_not;
                    pos++;
                }
                auto token_pair = parse_token(vocab, pos);
                const char* token_end = token_pair.second;
                last_sym_start = rule.size();
                n_prev_rules = 1;
                rule.push_back({type, token_pair.first});
                pos = parse_space(token_end, is_nested);
            } else if (is_word_char(*pos)) {
                const char* name_end = parse_name(pos);
                const std::uint32_t ref_rule_id = get_symbol_id(pos, static_cast<std::size_t>(name_end - pos));
                pos = parse_space(name_end, is_nested);
                last_sym_start = rule.size();
                n_prev_rules = 1;
                rule.push_back({ElementType::rule_ref, ref_rule_id});
            } else if (*pos == '(') {
                pos = parse_space(pos + 1, true);
                const std::uint32_t n_rules_before = static_cast<std::uint32_t>(symbol_ids.size());
                const std::uint32_t sub_rule_id = generate_symbol_id(rule_name);
                pos = parse_alternates(pos, rule_name, sub_rule_id, true);
                n_prev_rules = std::max(1u, static_cast<std::uint32_t>(symbol_ids.size()) - n_rules_before);
                last_sym_start = rule.size();
                rule.push_back({ElementType::rule_ref, sub_rule_id});
                if (*pos != ')') {
                    throw std::runtime_error(std::string("expecting ')' at ") + pos);
                }
                pos = parse_space(pos + 1, is_nested);
            } else if (*pos == '.') {
                last_sym_start = rule.size();
                n_prev_rules = 1;
                rule.push_back({ElementType::char_any, 0});
                pos = parse_space(pos + 1, is_nested);
            } else if (*pos == '*') {
                pos = parse_space(pos + 1, is_nested);
                handle_repetitions(0, UINT64_MAX);
            } else if (*pos == '+') {
                pos = parse_space(pos + 1, is_nested);
                handle_repetitions(1, UINT64_MAX);
            } else if (*pos == '?') {
                pos = parse_space(pos + 1, is_nested);
                handle_repetitions(0, 1);
            } else if (*pos == '{') {
                pos = parse_space(pos + 1, is_nested);
                if (!is_digit_char(*pos)) {
                    throw std::runtime_error(std::string("expecting an int at ") + pos);
                }
                const char* int_end = parse_int(pos);
                const std::uint64_t min_times = std::stoull(std::string(pos, int_end - pos));
                pos = parse_space(int_end, is_nested);

                std::uint64_t max_times = UINT64_MAX;
                if (*pos == '}') {
                    max_times = min_times;
                    pos = parse_space(pos + 1, is_nested);
                } else if (*pos == ',') {
                    pos = parse_space(pos + 1, is_nested);
                    if (is_digit_char(*pos)) {
                        const char* max_end = parse_int(pos);
                        max_times = std::stoull(std::string(pos, max_end - pos));
                        pos = parse_space(max_end, is_nested);
                    }
                    if (*pos != '}') {
                        throw std::runtime_error(std::string("expecting '}' at ") + pos);
                    }
                    pos = parse_space(pos + 1, is_nested);
                } else {
                    throw std::runtime_error(std::string("expecting ',' at ") + pos);
                }
                const bool has_max = max_times != UINT64_MAX;
                if (min_times > kMaxRepetitionThreshold || (has_max && max_times > kMaxRepetitionThreshold)) {
                    throw std::runtime_error(
                        "number of repetitions exceeds sane defaults, please reduce the number of repetitions");
                }
                handle_repetitions(min_times, max_times);
            } else {
                break;
            }
        }
        return pos;
    }

    const char* parse_rule(const char* src) {
        const char* name_end = parse_name(src);
        const char* pos = parse_space(name_end, false);
        const std::size_t name_len = static_cast<std::size_t>(name_end - src);
        const std::uint32_t rule_id = get_symbol_id(src, name_len);
        const std::string name(src, name_len);

        if (!(pos[0] == ':' && pos[1] == ':' && pos[2] == '=')) {
            throw std::runtime_error(std::string("expecting ::= at ") + pos);
        }
        pos = parse_space(pos + 3, true);
        pos = parse_alternates(pos, name, rule_id, false);

        if (*pos == '\r') {
            pos += pos[1] == '\n' ? 2 : 1;
        } else if (*pos == '\n') {
            pos++;
        } else if (*pos) {
            throw std::runtime_error(std::string("expecting newline or end at ") + pos);
        }
        return parse_space(pos, true);
    }

    bool parse(const char* src) {
        try {
            const char* pos = parse_space(src, true);
            while (*pos) {
                pos = parse_rule(pos);
            }
            for (const auto& rule : rules) {
                if (rule.empty()) {
                    throw std::runtime_error("Undefined rule");
                }
                for (const auto& elem : rule) {
                    if (elem.type == ElementType::rule_ref) {
                        if (elem.value >= rules.size() || rules[elem.value].empty()) {
                            for (const auto& kv : symbol_ids) {
                                if (kv.second == elem.value) {
                                    throw std::runtime_error("Undefined rule identifier '" + kv.first + "'");
                                }
                            }
                        }
                    }
                }
            }
        } catch (const std::exception& err) {
            std::fprintf(stderr, "%s: error parsing grammar: %s\n\n%s\n", __func__, err.what(), src);
            rules.clear();
            return false;
        }
        return true;
    }
};

bool is_end_of_sequence(const GrammarElement* pos) {
    return pos->type == ElementType::end || pos->type == ElementType::alt;
}

std::pair<bool, const GrammarElement*> match_char(const GrammarElement* pos, std::uint32_t chr) {
    bool found = false;
    const bool is_positive_char = pos->type == ElementType::char_match || pos->type == ElementType::char_any;
    GGML_ASSERT(is_positive_char || pos->type == ElementType::char_not);

    do {
        if (pos[1].type == ElementType::char_rng_upper) {
            found = found || (pos->value <= chr && chr <= pos[1].value);
            pos += 2;
        } else if (pos->type == ElementType::char_any) {
            found = true;
            pos += 1;
        } else {
            found = found || pos->value == chr;
            pos += 1;
        }
    } while (pos->type == ElementType::char_alt);

    return {found == is_positive_char, pos};
}

bool match_partial_char(const GrammarElement* pos, PartialUtf8 partial_utf8) {
    const bool is_positive_char = pos->type == ElementType::char_match || pos->type == ElementType::char_any;
    GGML_ASSERT(is_positive_char || pos->type == ElementType::char_not);

    const std::uint32_t partial_value = partial_utf8.value;
    const int n_remain = partial_utf8.n_remain;

    if (n_remain < 0 || (n_remain == 1 && partial_value < 2)) {
        return false;
    }

    std::uint32_t low = partial_value << (n_remain * 6);
    const std::uint32_t high = low | ((1u << (n_remain * 6)) - 1u);

    if (low == 0) {
        if (n_remain == 2) {
            low = 1u << 11;
        } else if (n_remain == 3) {
            low = 1u << 16;
        }
    }

    do {
        if (pos[1].type == ElementType::char_rng_upper) {
            if (pos->value <= high && low <= pos[1].value) {
                return is_positive_char;
            }
            pos += 2;
        } else if (pos->type == ElementType::char_any) {
            return true;
        } else {
            if (low <= pos->value && pos->value <= high) {
                return is_positive_char;
            }
            pos += 1;
        }
    } while (pos->type == ElementType::char_alt);

    return !is_positive_char;
}

bool match_token(const GrammarElement* pos, TokenId token) {
    GGML_ASSERT(pos->type == ElementType::token || pos->type == ElementType::token_not);
    if (pos->type == ElementType::token) {
        return pos->value == static_cast<std::uint32_t>(token);
    }
    return pos->value != static_cast<std::uint32_t>(token);
}

void advance_stack(const GrammarRules& rules, const GrammarStack& stack, GrammarStacks& new_stacks) {
    std::vector<GrammarStack> todo;
    todo.push_back(stack);

    auto stack_cmp = [](const GrammarStack& a, const GrammarStack& b) {
        return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(),
                                            [](const GrammarElement* pa, const GrammarElement* pb) { return pa < pb; });
    };

    std::set<GrammarStack, decltype(stack_cmp)> seen(stack_cmp);

    while (!todo.empty()) {
        GrammarStack curr_stack = std::move(todo.back());
        todo.pop_back();

        if (seen.find(curr_stack) != seen.end()) {
            continue;
        }
        seen.insert(curr_stack);

        if (curr_stack.empty()) {
            if (std::find(new_stacks.begin(), new_stacks.end(), curr_stack) == new_stacks.end()) {
                new_stacks.emplace_back(std::move(curr_stack));
            }
            continue;
        }

        const GrammarElement* pos = curr_stack.back();

        switch (pos->type) {
        case ElementType::rule_ref: {
            const std::size_t rule_id = static_cast<std::size_t>(pos->value);
            const GrammarElement* subpos = rules[rule_id].data();
            do {
                GrammarStack next_stack(curr_stack.begin(), curr_stack.end() - 1);
                if (!is_end_of_sequence(pos + 1)) {
                    next_stack.push_back(pos + 1);
                }
                if (!is_end_of_sequence(subpos)) {
                    next_stack.push_back(subpos);
                }
                todo.push_back(std::move(next_stack));
                while (!is_end_of_sequence(subpos)) {
                    subpos++;
                }
                if (subpos->type == ElementType::alt) {
                    subpos++;
                } else {
                    break;
                }
            } while (true);
            break;
        }
        case ElementType::char_match:
        case ElementType::char_not:
        case ElementType::char_any:
        case ElementType::token:
        case ElementType::token_not:
            if (std::find(new_stacks.begin(), new_stacks.end(), curr_stack) == new_stacks.end()) {
                new_stacks.emplace_back(std::move(curr_stack));
            }
            break;
        default:
            GGML_ABORT("fatal error");
        }
    }
}

GrammarCandidates reject_candidates(const GrammarRules& rules, const GrammarStacks& stacks,
                                    const GrammarCandidates& candidates);

GrammarCandidates reject_candidates_for_stack(const GrammarRules& rules, const GrammarStack& stack,
                                              const GrammarCandidates& candidates) {
    GrammarCandidates rejects;
    rejects.reserve(candidates.size());

    if (stack.empty()) {
        for (const auto& tok : candidates) {
            if (*tok.code_points != 0 || tok.partial_utf8.n_remain != 0) {
                rejects.push_back(tok);
            }
        }
        return rejects;
    }

    const GrammarElement* stack_pos = stack.back();

    if (stack_pos->type == ElementType::token || stack_pos->type == ElementType::token_not) {
        for (const auto& tok : candidates) {
            if (*tok.code_points == 0) {
                if (tok.partial_utf8.n_remain != 0) {
                    rejects.push_back(tok);
                }
            } else if (!match_token(stack_pos, tok.id)) {
                rejects.push_back(tok);
            }
        }
        return rejects;
    }

    GrammarCandidates next_candidates;
    next_candidates.reserve(candidates.size());

    for (const auto& tok : candidates) {
        if (*tok.code_points == 0) {
            if (tok.partial_utf8.n_remain != 0 && !match_partial_char(stack_pos, tok.partial_utf8)) {
                rejects.push_back(tok);
            }
        } else if (match_char(stack_pos, *tok.code_points).first) {
            next_candidates.push_back({tok.index, tok.code_points + 1, tok.partial_utf8, tok.id});
        } else {
            rejects.push_back(tok);
        }
    }

    const auto* stack_pos_after = match_char(stack_pos, 0).second;

    GrammarStack stack_after(stack.begin(), stack.end() - 1);
    if (!is_end_of_sequence(stack_pos_after)) {
        stack_after.push_back(stack_pos_after);
    }
    GrammarStacks next_stacks;
    advance_stack(rules, stack_after, next_stacks);

    auto next_rejects = reject_candidates(rules, next_stacks, next_candidates);
    for (const auto& tok : next_rejects) {
        rejects.push_back({tok.index, tok.code_points - 1, tok.partial_utf8, tok.id});
    }

    return rejects;
}

GrammarCandidates reject_candidates(const GrammarRules& rules, const GrammarStacks& stacks,
                                    const GrammarCandidates& candidates) {
    GGML_ASSERT(!stacks.empty());

    if (candidates.empty()) {
        return {};
    }

    auto rejects = reject_candidates_for_stack(rules, stacks.front(), candidates);
    for (std::size_t i = 1, size = stacks.size(); i < size; ++i) {
        rejects = reject_candidates_for_stack(rules, stacks[i], rejects);
    }
    return rejects;
}

bool detect_left_recursion(const GrammarRules& rules, std::size_t rule_index, std::vector<bool>* rules_visited,
                           std::vector<bool>* rules_in_progress, std::vector<bool>* rules_may_be_empty) {
    if ((*rules_in_progress)[rule_index]) {
        return true;
    }

    (*rules_in_progress)[rule_index] = true;

    const GrammarRule& rule = rules[rule_index];

    bool at_rule_start = true;
    for (std::size_t i = 0; i < rule.size(); i++) {
        if (is_end_of_sequence(&rule[i])) {
            if (at_rule_start) {
                (*rules_may_be_empty)[rule_index] = true;
                break;
            }
            at_rule_start = true;
        } else {
            at_rule_start = false;
        }
    }

    bool recurse_into_nonterminal = true;
    for (std::size_t i = 0; i < rule.size(); i++) {
        if (rule[i].type == ElementType::rule_ref && recurse_into_nonterminal) {
            if (detect_left_recursion(rules, static_cast<std::size_t>(rule[i].value), rules_visited, rules_in_progress,
                                      rules_may_be_empty)) {
                return true;
            }
            if (!((*rules_may_be_empty)[static_cast<std::size_t>(rule[i].value)])) {
                recurse_into_nonterminal = false;
            }
        } else if (is_end_of_sequence(&rule[i])) {
            recurse_into_nonterminal = true;
        } else {
            recurse_into_nonterminal = false;
        }
    }

    (*rules_in_progress)[rule_index] = false;
    (*rules_visited)[rule_index] = true;

    return false;
}

void accept_chr(const GrammarRules& rules, const GrammarStack& stack, std::uint32_t chr, GrammarStacks& new_stacks) {
    if (stack.empty()) {
        return;
    }

    const GrammarElement* pos = stack.back();
    if (pos->type == ElementType::token || pos->type == ElementType::token_not) {
        return;
    }

    const auto match = match_char(pos, chr);
    if (match.first) {
        GrammarStack new_stack(stack.begin(), stack.end() - 1);
        if (!is_end_of_sequence(match.second)) {
            new_stack.push_back(match.second);
        }
        advance_stack(rules, new_stack, new_stacks);
    }
}

} // namespace

struct Grammar::Impl {
    using TokenPos = std::pair<TokenId, std::pair<std::size_t, std::size_t>>;

    const Vocab* vocab = nullptr;
    std::shared_ptr<const GrammarRules> rules;
    GrammarStacks stacks;
    PartialUtf8 partial_utf8{};

    bool lazy = false;
    bool awaiting_trigger = false;
    std::string trigger_buffer;
    std::vector<TokenPos> trigger_buffer_positions;
    std::vector<TokenId> trigger_tokens;
    std::shared_ptr<const std::vector<TriggerPattern>> trigger_patterns;

    bool allows_eog() const {
        for (const auto& stack : stacks) {
            if (stack.empty()) {
                return true;
            }
        }
        return false;
    }

    void accept_token(TokenId token, const std::string& piece) {
        const auto decoded = decode_utf8(piece, partial_utf8);
        const auto& code_points = decoded.first;

        GrammarStacks stacks_new;
        stacks_new.reserve(stacks.size());

        for (const auto& stack : stacks) {
            if (stack.empty()) {
                continue;
            }

            const GrammarElement* pos = stack.back();
            if (pos->type == ElementType::token || pos->type == ElementType::token_not) {
                if (match_token(pos, token)) {
                    GrammarStack new_stack(stack.begin(), stack.end() - 1);
                    if (!is_end_of_sequence(pos + 1)) {
                        new_stack.push_back(pos + 1);
                    }
                    advance_stack(*rules, new_stack, stacks_new);
                }
            } else {
                GrammarStacks current_stacks = {stack};
                for (auto it = code_points.begin(), end = code_points.end() - 1; it != end; ++it) {
                    GrammarStacks next_stacks;
                    for (const auto& cur_stack : current_stacks) {
                        accept_chr(*rules, cur_stack, *it, next_stacks);
                    }
                    current_stacks = std::move(next_stacks);
                    if (current_stacks.empty()) {
                        break;
                    }
                }
                for (auto& surviving_stack : current_stacks) {
                    if (std::find(stacks_new.begin(), stacks_new.end(), surviving_stack) == stacks_new.end()) {
                        stacks_new.emplace_back(std::move(surviving_stack));
                    }
                }
            }
        }

        stacks = std::move(stacks_new);
        partial_utf8 = decoded.second;

        if (stacks.empty()) {
            throw std::runtime_error("Unexpected empty grammar stack after accepting piece: " + piece + " (" +
                                     std::to_string(token) + ")");
        }
    }
};

Grammar::Grammar(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Grammar::~Grammar() = default;

std::unique_ptr<Grammar> Grammar::create(const Vocab& vocab, std::string_view grammar_str, std::string_view root,
                                         bool lazy, std::span<const std::string> trigger_patterns,
                                         std::span<const TokenId> trigger_tokens) {
    GrammarParser parser(&vocab);
    const std::string grammar_copy(grammar_str);
    if (!parser.parse(grammar_copy.c_str()) || parser.rules.empty()) {
        LOG_ERR("failed to parse grammar\n");
        return nullptr;
    }

    const std::string root_copy(root);
    const auto root_it = parser.symbol_ids.find(root_copy);
    if (root_it == parser.symbol_ids.end()) {
        LOG_ERR("grammar does not contain a '%s' symbol\n", root_copy.c_str());
        return nullptr;
    }

    const std::size_t n_rules = parser.rules.size();
    const std::size_t start_rule_index = root_it->second;

    std::vector<bool> rules_visited(n_rules);
    std::vector<bool> rules_in_progress(n_rules);
    std::vector<bool> rules_may_be_empty(n_rules);
    for (std::size_t i = 0; i < n_rules; i++) {
        if (rules_visited[i]) {
            continue;
        }
        if (detect_left_recursion(parser.rules, i, &rules_visited, &rules_in_progress, &rules_may_be_empty)) {
            LOG_ERR("unsupported grammar, left recursion detected for nonterminal at index %zu\n", i);
            return nullptr;
        }
    }

    auto shared_rules = std::make_shared<GrammarRules>(std::move(parser.rules));

    GrammarStacks stacks;
    const GrammarElement* pos = (*shared_rules)[start_rule_index].data();
    do {
        GrammarStack stack;
        if (!is_end_of_sequence(pos)) {
            stack.push_back(pos);
        }
        advance_stack(*shared_rules, stack, stacks);
        while (!is_end_of_sequence(pos)) {
            pos++;
        }
        if (pos->type == ElementType::alt) {
            pos++;
        } else {
            break;
        }
    } while (true);

    auto compiled_patterns = std::make_shared<std::vector<TriggerPattern>>();
    compiled_patterns->reserve(trigger_patterns.size());
    for (const auto& pattern : trigger_patterns) {
        compiled_patterns->push_back(TriggerPattern{pattern, std::regex(pattern)});
    }

    auto impl = std::make_unique<Impl>();
    impl->vocab = &vocab;
    impl->rules = std::move(shared_rules);
    impl->stacks = std::move(stacks);
    impl->lazy = lazy;
    impl->awaiting_trigger = lazy;
    impl->trigger_tokens.assign(trigger_tokens.begin(), trigger_tokens.end());
    impl->trigger_patterns = std::move(compiled_patterns);
    return std::unique_ptr<Grammar>(new Grammar(std::move(impl)));
}

std::int32_t Grammar::vocab_size() const { return static_cast<std::int32_t>(impl_->vocab->n_tokens()); }

std::unique_ptr<Grammar> Grammar::clone() const {
    return std::unique_ptr<Grammar>(new Grammar(std::make_unique<Impl>(*impl_)));
}

bool Grammar::allows(TokenId token) const {
    if (impl_->awaiting_trigger) {
        return true;
    }
    if (impl_->vocab->is_eog(token)) {
        return impl_->allows_eog();
    }
    const std::string& piece = impl_->vocab->cached_piece(token);
    if (piece.empty() || piece[0] == 0) {
        return false;
    }
    const auto decoded = decode_utf8(piece, impl_->partial_utf8);
    const GrammarCandidates candidate{{0, decoded.first.data(), decoded.second, token}};
    return reject_candidates(*impl_->rules, impl_->stacks, candidate).empty();
}

void Grammar::apply(float* logits, std::size_t count) const {
    if (impl_->awaiting_trigger) {
        return;
    }

    const bool allow_eog = impl_->allows_eog();

    std::vector<std::pair<std::vector<std::uint32_t>, PartialUtf8>> candidates_decoded;
    candidates_decoded.reserve(count);

    GrammarCandidates candidates_grammar;
    candidates_grammar.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        const TokenId id = static_cast<TokenId>(i);
        const std::string& piece = impl_->vocab->cached_piece(id);

        if (impl_->vocab->is_eog(id)) {
            if (!allow_eog) {
                logits[i] = -INFINITY;
            }
        } else if (piece.empty() || piece[0] == 0) {
            logits[i] = -INFINITY;
        } else {
            candidates_decoded.push_back(decode_utf8(piece, impl_->partial_utf8));
            candidates_grammar.push_back(
                {i, candidates_decoded.back().first.data(), candidates_decoded.back().second, id});
        }
    }

    const auto rejects = reject_candidates(*impl_->rules, impl_->stacks, candidates_grammar);
    for (const auto& reject : rejects) {
        logits[reject.index] = -INFINITY;
    }
}

void Grammar::accept(TokenId token) {
    const auto& piece = impl_->vocab->cached_piece(token);

    if (impl_->awaiting_trigger) {
        if (std::find(impl_->trigger_tokens.begin(), impl_->trigger_tokens.end(), token) !=
            impl_->trigger_tokens.end()) {
            impl_->awaiting_trigger = false;
            impl_->trigger_buffer.clear();
            impl_->accept_token(token, piece);
            LOG_DBG("Grammar triggered on token %u (`%s`)\n", token, piece.c_str());
            return;
        }

        const auto position = std::make_pair(impl_->trigger_buffer.size(), impl_->trigger_buffer.size() + piece.size());
        impl_->trigger_buffer_positions.emplace_back(token, position);
        impl_->trigger_buffer += piece;

        for (const auto& trigger_pattern : *impl_->trigger_patterns) {
            const auto start = trigger_pattern.find(impl_->trigger_buffer);
            if (start != std::string::npos) {
                impl_->awaiting_trigger = false;

                for (const auto& [tok, tok_pos] : impl_->trigger_buffer_positions) {
                    const auto [tok_start, tok_end] = tok_pos;
                    if (tok_end <= start) {
                        continue;
                    }
                    const std::size_t piece_start = (tok_start < start) ? start : tok_start;
                    const std::size_t piece_len = tok_end - piece_start;
                    const auto tok_piece = impl_->trigger_buffer.substr(piece_start, piece_len);
                    impl_->accept_token(tok, tok_piece);
                }

                const auto constrained_str = impl_->trigger_buffer.substr(start);
                impl_->trigger_buffer.clear();
                impl_->trigger_buffer_positions.clear();
                LOG_DBG("Grammar triggered on regex: '%s'\n", constrained_str.c_str());
                return;
            }
        }
        LOG_DBG("Grammar still awaiting trigger after token %d (`%s`)\n", token, piece.c_str());
        return;
    }

    if (impl_->vocab->is_eog(token)) {
        if (impl_->allows_eog()) {
            return;
        }
        GGML_ABORT("fatal error");
    }

    impl_->accept_token(token, piece);
}

} // namespace tyloi::text::grammar
