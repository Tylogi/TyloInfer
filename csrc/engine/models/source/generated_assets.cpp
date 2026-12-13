#include "engine/models/source/generated_assets.h"

#include "components/tokenizer/src/unicode.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <array>
#include <bit>
#include <ranges>
#include <stdexcept>

namespace tyloi::models {
namespace {

using json = nlohmann::json;

constexpr std::int64_t kInt64Max = std::numeric_limits<std::int64_t>::max();
constexpr std::uint32_t kMaximumVocabulary = 1u << 20;

class ByteWriter {
  public:
    void bytes(std::string_view value) {
        for (const char character : value)
            raw.push_back(static_cast<std::byte>(character));
    }
    void integer(std::uint64_t value, unsigned width) {
        for (unsigned index = 0; index < width; ++index)
            raw.push_back(std::byte(value >> (index * 8)));
    }

    std::vector<std::byte> take() { return std::move(raw); }

  private:
    std::vector<std::byte> raw;
};

bool is_prime(std::int64_t value) {
    if (value < 2 || value % 2 == 0)
        return value == 2;
    for (std::int64_t divisor = 3; divisor * divisor <= value; divisor += 2)
        if (value % divisor == 0)
            return false;
    return true;
}

// numpy.random.default_rng(seed): SeedSequence -> PCG64 (XSL-RR 128/64).
class NumpyPcg64 {
  public:
    explicit NumpyPcg64(std::uint64_t entropy) { seed(entropy); }

    std::uint64_t next() {
        step();
        const std::uint64_t mixed = high ^ low;
        const unsigned rotation = static_cast<unsigned>(high >> 58);
        return (mixed >> rotation) | (mixed << ((-rotation) & 63));
    }

    std::uint64_t bounded(std::uint64_t bound) {
        const auto threshold = (0ULL - bound) % bound;
        while (true) {
            const auto [upper, lower] = multiply(next(), bound);
            if (lower >= threshold)
                return upper;
        }
    }

  private:
    std::uint64_t high = 0, low = 0, increment_high = 0, increment_low = 0;

    // Keep the same 128-bit product on compilers without __int128.
    static std::pair<std::uint64_t, std::uint64_t> multiply(std::uint64_t a, std::uint64_t b) {
        const std::uint64_t x = static_cast<std::uint32_t>(a), y = static_cast<std::uint32_t>(b);
        const auto mid = (a >> 32) * y + ((x * y) >> 32);
        const auto carry = (x * (b >> 32) + static_cast<std::uint32_t>(mid)) >> 32;
        return {(a >> 32) * (b >> 32) + (mid >> 32) + carry, a * b};
    }

    static std::uint32_t hash_mix(std::uint32_t value, std::uint32_t& constant) {
        value ^= constant;
        constant *= 0x931e8875u;
        value *= constant;
        value ^= value >> 16;
        return value;
    }

    static std::uint32_t mix(std::uint32_t x, std::uint32_t y) {
        std::uint32_t result = 0xca01f9ddu * x - 0x4973f715u * y;
        result ^= result >> 16;
        return result;
    }

    std::vector<std::uint64_t> seed_words(std::uint64_t entropy) const {
        // SeedSequence(entropy).generate_state(4, uint64) with the default
        // pool of four words and an empty spawn key.
        std::vector<std::uint32_t> words;
        for (std::uint64_t remaining = entropy; remaining != 0; remaining >>= 32)
            words.push_back(static_cast<std::uint32_t>(remaining & 0xFFFFFFFFu));
        if (words.empty())
            words.push_back(0);
        std::vector<std::uint32_t> pool(4, 0);
        std::uint32_t constant = 0x43b0d7e5u;
        for (std::size_t index = 0; index < pool.size(); ++index)
            pool[index] = hash_mix(index < words.size() ? words[index] : 0u, constant);
        for (std::size_t source = 0; source < pool.size(); ++source)
            for (std::size_t target = 0; target < pool.size(); ++target)
                if (source != target)
                    pool[target] = mix(pool[target], hash_mix(pool[source], constant));
        for (std::size_t source = pool.size(); source < words.size(); ++source)
            for (std::size_t target = 0; target < pool.size(); ++target)
                pool[target] = mix(pool[target], hash_mix(words[source], constant));
        std::uint32_t state_constant = 0x8b51f9ddu;
        std::vector<std::uint64_t> result(4, 0);
        for (std::size_t index = 0; index < result.size(); ++index) {
            std::uint32_t low_word = 0, high_word = 0;
            for (unsigned half = 0; half < 2; ++half) {
                std::uint32_t value = pool[(index * 2 + half) % pool.size()];
                value ^= state_constant;
                state_constant *= 0x58f38dedu;
                value *= state_constant;
                value ^= value >> 16;
                (half == 0 ? low_word : high_word) = value;
            }
            result[index] =
                static_cast<std::uint64_t>(low_word) | (static_cast<std::uint64_t>(high_word) << 32);
        }
        return result;
    }

    void step() {
        constexpr std::uint64_t multiplier_high = 2549297995355413924ULL;
        constexpr std::uint64_t multiplier_low = 4865540595714422341ULL;
        const auto [upper, lower] = multiply(low, multiplier_low);
        high = upper + high * multiplier_low + low * multiplier_high + increment_high;
        low = lower + increment_low;
        high += low < lower;
    }

    void seed(std::uint64_t entropy) {
        const auto words = seed_words(entropy);
        const std::uint64_t init_high = words[0], init_low = words[1];
        increment_high = (words[2] << 1) | (words[3] >> 63);
        increment_low = (words[3] << 1) | 1u;
        step();
        const std::uint64_t previous = low;
        low += init_low;
        high += init_high + (low < previous ? 1u : 0u);
        step();
    }
};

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
        const auto* found = std::ranges::lower_bound(table, cp, {}, &Entry::code);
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

std::vector<std::string> engram_tokenizer_vocabulary(const json& tokenizer) {
    if (!tokenizer.is_object())
        throw std::invalid_argument("invalid HF tokenizer definition");
    const auto& model = tokenizer.at("model");
    const auto& vocabulary = model.at("vocab");
    if (!vocabulary.is_object())
        throw std::invalid_argument("invalid HF tokenizer vocabulary");
    const auto added = tokenizer.contains("added_tokens") ? tokenizer.at("added_tokens") : json::array();
    if (!added.is_array())
        throw std::invalid_argument("invalid HF tokenizer added tokens");
    std::int64_t highest = -1;
    std::vector<std::pair<std::int64_t, std::string>> entries;
    const auto collect = [&](const json& value, const std::string& token) {
        if (!value.is_number_integer())
            throw std::invalid_argument("invalid HF tokenizer token ID");
        const auto id = value.get<std::int64_t>();
        if (id < 0 || id >= kMaximumVocabulary)
            throw std::invalid_argument("invalid HF tokenizer token ID");
        highest = std::max(highest, id);
        entries.emplace_back(id, token);
    };
    for (const auto& entry : vocabulary.items())
        collect(entry.value(), entry.key());
    for (const auto& entry : added)
        collect(entry.at("id"), entry.at("content").get<std::string>());
    const auto size = static_cast<std::size_t>(highest) + 1;
    if (size > kMaximumVocabulary)
        throw std::invalid_argument("HF tokenizer vocabulary is too large");
    std::vector<std::string> tokens(size);
    std::vector<bool> filled(size, false);
    for (const auto& [id, token] : entries) {
        tokens[static_cast<std::size_t>(id)] = token;
        filled[static_cast<std::size_t>(id)] = true;
    }
    if (std::ranges::any_of(filled, [](bool value) { return !value; }))
        throw std::invalid_argument("sparse HF tokenizer vocabulary");
    return tokens;
}

} // namespace

std::vector<std::byte> minicpmo45_resampler_position_asset(std::int64_t height, std::int64_t width,
                                                           std::int64_t embed_dim) {
    if (height <= 0 || width <= 0 || embed_dim <= 0 || embed_dim % 4 || height > 256 || width > 256 ||
        embed_dim > 8192 || height * width * embed_dim > (1 << 26))
        throw std::invalid_argument("invalid MiniCPM-o resampler dimensions");
    const auto quarter = embed_dim / 4;
    std::vector<std::uint16_t> axis(std::max(height, width) * 2 * quarter);
    const auto bf16 = [](float value) {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    };
    for (std::int64_t i = 0; i < quarter; ++i) {
        const auto omega = 1.f / std::pow(10000.f, static_cast<float>(i) / quarter);
        for (std::int64_t p = 0; p < std::max(height, width); ++p) {
            const auto index = p * 2 * quarter + i;
            axis[index] = bf16(std::sin(p * omega));
            axis[index + quarter] = bf16(std::cos(p * omega));
        }
    }
    ByteWriter writer;
    writer.bytes("MFQRSPB1");
    writer.integer(height, 4);
    writer.integer(width, 4);
    writer.integer(embed_dim, 4);
    auto result = writer.take();
    const auto half_bytes = static_cast<std::size_t>(embed_dim);
    result.resize(20 + height * width * half_bytes * 2);
    auto* dest = result.data() + 20;
    for (std::int64_t y = 0; y < height; ++y)
        for (std::int64_t x = 0; x < width; ++x) {
            std::memcpy(dest, axis.data() + x * 2 * quarter, half_bytes);
            std::memcpy(dest + half_bytes, axis.data() + y * 2 * quarter, half_bytes);
            dest += 2 * half_bytes;
        }
    return result;
}

std::vector<std::byte> deepseek_v41_engram_asset(std::string_view text_config,
                                                 std::string_view tokenizer_json) {
    const auto config = json::parse(text_config.begin(), text_config.end());
    const auto tokenizer = json::parse(tokenizer_json.begin(), tokenizer_json.end());
    if (!config.is_object())
        throw std::invalid_argument("DeepSeek-V4.1 Engram config must be an object");
    const auto number = [&](std::string_view key) {
        const auto found = config.find(key);
        if (found == config.end() || !found->is_number_integer())
            throw std::invalid_argument("DeepSeek-V4.1 Engram config is missing " + std::string(key));
        return found->get<std::int64_t>();
    };
    const auto layers = config.at("engram_layer_ids").get<std::vector<std::int64_t>>();
    const auto rows = config.at("engram_num_embeddings").get<std::vector<std::int64_t>>();
    const auto compressed = number("engram_compressed_vocab_size");
    const auto max_ngram = number("engram_max_ngram_size");
    const auto heads = number("engram_n_heads");
    const auto base = number("engram_vocab_size");
    const auto pad = number("engram_pad_token_id");
    const auto decoder = tokenizer.contains("decoder") && !tokenizer.at("decoder").is_null()
                             ? tokenizer.at("decoder").at("type").get<std::string>()
                             : std::string{};
    if (!decoder.empty() && decoder != "ByteLevel")
        throw std::invalid_argument("unsupported DeepSeek-V4.1 tokenizer decoder: " + decoder);
    const auto tokens = engram_tokenizer_vocabulary(tokenizer);
    const auto vocabulary = static_cast<std::int64_t>(tokens.size());
    if (layers.empty() || rows.size() != layers.size() || max_ngram < 2 || heads <= 0 || base <= 0 ||
        compressed <= 0 || compressed > vocabulary || layers.size() > 4096 || heads > 1024 ||
        max_ngram > 128 || base > INT32_MAX || layers.size() * heads * (max_ngram - 1) > 65536 ||
        std::ranges::any_of(layers, [](auto id) { return id < 0 || id > INT32_MAX; }) || pad < 0 ||
        pad >= vocabulary)
        throw std::invalid_argument("DeepSeek-V4.1 Engram config geometry is invalid");

    std::int64_t current = base - 1;
    std::vector<std::int64_t> primes;
    std::vector<std::int64_t> offsets;
    primes.reserve(layers.size() * static_cast<std::size_t>(max_ngram - 1) * static_cast<std::size_t>(heads));
    offsets.reserve(primes.capacity());
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {

        std::int64_t offset = 0;
        for (std::int64_t order = 0; order < max_ngram - 1; ++order)
            for (std::int64_t head = 0; head < heads; ++head) {
                ++current;
                while (!is_prime(current))
                    ++current;
                primes.push_back(current);
                offsets.push_back(offset);
                offset += current;
            }
        if (offset != rows[layer])
            throw std::invalid_argument("DeepSeek-V4.1 Engram table rows differ from hash buckets");
    }

    const auto bound = std::max<std::int64_t>(1, (kInt64Max / compressed) / 2);
    std::vector<std::int64_t> multipliers;
    multipliers.reserve(layers.size() * static_cast<std::size_t>(max_ngram));
    for (const auto layer : layers) {
        NumpyPcg64 rng(static_cast<std::uint64_t>(10007) * static_cast<std::uint64_t>(layer));
        for (std::int64_t order = 0; order < max_ngram; ++order)
            multipliers.push_back(
                static_cast<std::int64_t>(rng.bounded(static_cast<std::uint64_t>(bound))) * 2 + 1);
    }

    std::vector<std::int32_t> token_map(static_cast<std::size_t>(vocabulary));
    std::unordered_map<std::string, std::int32_t> compressed_ids;
    for (std::size_t id = 0; id < tokens.size(); ++id) {
        auto key = engram_token_key(tokens[id], decoder == "ByteLevel");
        const auto [found, inserted] =
            compressed_ids.emplace(std::move(key), static_cast<std::int32_t>(compressed_ids.size()));
        static_cast<void>(inserted);
        token_map[id] = found->second;
    }
    if (compressed_ids.size() != static_cast<std::size_t>(compressed))
        throw std::invalid_argument("DeepSeek-V4.1 Engram compressed vocabulary differs");

    ByteWriter writer;
    writer.bytes("MFQENGR1");
    writer.integer(static_cast<std::uint64_t>(vocabulary), 4);
    writer.integer(static_cast<std::uint64_t>(compressed), 4);
    writer.integer(layers.size(), 4);
    writer.integer(static_cast<std::uint64_t>(max_ngram), 4);
    writer.integer(static_cast<std::uint64_t>(heads), 4);
    writer.integer(static_cast<std::uint64_t>(token_map[static_cast<std::size_t>(pad)]), 4);
    for (const auto layer : layers)
        writer.integer(static_cast<std::uint64_t>(layer), 4);
    for (const auto row : rows)
        writer.integer(static_cast<std::uint64_t>(row), 8);
    for (const auto prime : primes)
        writer.integer(static_cast<std::uint64_t>(prime), 8);
    for (const auto offset : offsets)
        writer.integer(static_cast<std::uint64_t>(offset), 8);
    for (const auto multiplier : multipliers)
        writer.integer(static_cast<std::uint64_t>(multiplier), 8);
    for (const auto mapped : token_map)
        writer.integer(static_cast<std::uint64_t>(mapped), 4);
    return writer.take();
}

} // namespace tyloi::models
