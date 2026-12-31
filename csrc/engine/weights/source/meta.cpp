#include "engine/io/path.h"
#include "engine/tensor/encoding/mx/affine.h"
#include "engine/weights/source/meta.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace tyloi::weights {

namespace {
using Json = nlohmann::json;

Metadata decode(Json& input, unsigned depth = 0) {
    if (depth > 512)
        throw std::runtime_error("metadata nesting exceeds 512 levels");
    if (input.is_object()) {
        Metadata::Object fields;
        for (auto& [key, value] : input.items())
            fields.emplace_hint(fields.end(), key, decode(value, depth + 1));
        return fields;
    }
    if (input.is_array()) {
        Metadata::Array elements;
        elements.reserve(input.size());
        for (auto& value : input)
            elements.push_back(decode(value, depth + 1));
        return elements;
    }
    if (input.is_string())
        return std::move(input.get_ref<std::string&>());
    if (input.is_number_unsigned())
        return input.get<std::uint64_t>();
    if (input.is_number_integer())
        return input.get<std::int64_t>();
    if (input.is_number_float())
        return input.get<double>();
    if (input.is_boolean())
        return input.get<bool>();
    return nullptr;
}
} // namespace

Metadata Metadata::parse(std::string_view text) {
    auto input = Json::parse(text);
    return decode(input);
}

Metadata Metadata::try_parse(std::string_view text) noexcept {
    try {
        return parse(text);
    } catch (...) {
        return {};
    }
}

std::string Metadata::dump(int indent) const {
    const auto encode = [](const auto& self, const Metadata& item) -> Json {
        return std::visit(
            [&](const auto& value) -> Json {
                using T = std::decay_t<decltype(value)>;
                if constexpr (std::is_same_v<T, Object>) {
                    auto output = Json::object();
                    for (const auto& [key, field] : value)
                        output[key] = self(self, field);
                    return output;
                } else if constexpr (std::is_same_v<T, Array>) {
                    auto output = Json::array();
                    for (const auto& field : value)
                        output.push_back(self(self, field));
                    return output;
                } else {
                    return value;
                }
            },
            item.data_);
    };
    return encode(encode, *this).dump(indent);
}

bool Metadata::operator==(const Metadata& rhs) const {
    if (data_.index() == rhs.data_.index())
        return data_ == rhs.data_;
    if (!is_number() || !rhs.is_number())
        return false;
    if (!is_number_integer() || !rhs.is_number_integer())
        return get<double>() == rhs.get<double>();
    if (is_number_unsigned())
        return rhs == *this;
    const auto value = get<std::int64_t>();
    return value >= 0 && static_cast<std::uint64_t>(value) == rhs.get<std::uint64_t>();
}

Metadata::Object& Metadata::fields() {
    if (!is_object())
        throw std::runtime_error("expected metadata object");
    return std::get<Object>(data_);
}

Metadata::Array& Metadata::elements() {
    if (!is_array())
        throw std::runtime_error("expected metadata array");
    return std::get<Array>(data_);
}

const Metadata::Object& Metadata::fields() const {
    if (!is_object())
        throw std::runtime_error("expected metadata object");
    return std::get<Object>(data_);
}

const Metadata::Array& Metadata::elements() const {
    if (!is_array())
        throw std::runtime_error("expected metadata array");
    return std::get<Array>(data_);
}

const Metadata* Metadata::find(std::string_view key) const {
    if (!is_object())
        return nullptr;
    auto it = fields().find(key);
    return it == fields().end() ? nullptr : &it->second;
}

const Metadata& Metadata::at(std::string_view key) const {
    if (const auto* item = find(key))
        return *item;
    throw std::runtime_error("missing metadata field: " + std::string(key));
}

Metadata& Metadata::operator[](std::string_view key) {
    if (is_null())
        data_.emplace<Object>();
    if (!is_object())
        throw std::runtime_error("expected metadata object");
    return std::get<Object>(data_)[std::string(key)];
}
namespace {

std::optional<std::string> identifier(std::string_view name) {
    const auto valid = [](std::string_view part) {
        return !part.empty() && part.front() != '.' && part.back() != '.' && std::ranges::all_of(part, [](char value) {
            return (value >= 'a' && value <= 'z') || (value >= 'A' && value <= 'Z') || (value >= '0' && value <= '9') ||
                   value == '_' || value == '-' || value == '.';
        });
    };
    const auto separator = name.find('/');
    const bool accepted = separator == std::string_view::npos
                              ? valid(name)
                              : valid(name.substr(0, separator)) && valid(name.substr(separator + 1));
    return accepted ? std::optional{std::string(name)} : std::nullopt;
}

std::optional<std::string> label(std::string_view name) {
    if (name.empty() || name.find_first_of("/\\:\r\n") != std::string_view::npos)
        return {};
    return std::string(name);
}

std::optional<std::string> string_field(const Metadata& document, std::string_view key) {
    const auto* value = document.find(key);
    if (value == nullptr || !value->is_string())
        return {};
    return value->get<std::string>();
}

} // namespace

std::optional<std::string> checkpoint_identity(const std::unordered_map<std::string, std::string>& metadata) {
    const auto get_metadata = [&](const char* key) -> const std::string* {
        const auto found = metadata.find(key);
        return found == metadata.end() ? nullptr : &found->second;
    };
    const auto get_document = [&](const char* key) {
        const auto* value = get_metadata(key);
        return value ? Metadata::try_parse(*value) : Metadata{};
    };

    if (const auto* value = get_metadata("checkpoint_id")) {
        if (value->starts_with('"')) {
            const auto document = Metadata::try_parse(*value);
            return document.is_string() ? identifier(document.get<std::string>()) : std::nullopt;
        }
        return identifier(*value);
    }
    const auto config = get_document("hf_config");
    if (const auto value = string_field(config, "checkpoint_id"))
        return identifier(*value);
    if (const auto* value = get_metadata("general.name"))
        return label(*value);
    const auto embedded = get_document("gguf_metadata");
    if (const auto value = string_field(embedded, "general.name"))
        return label(*value);
    if (const auto value = string_field(config, "_name_or_path")) {
        for (const std::string_view prefix : {"hf://", "https://huggingface.co/"}) {
            if (value->starts_with(prefix)) {
                const auto id = std::string_view(*value).substr(prefix.size());
                if (id.find('/') != std::string_view::npos)
                    return identifier(id);
            }
        }
    }
    return {};
}

namespace {

constexpr std::string_view kAssetPrefix = "__mfq_asset__/";

} // namespace

void Assets::add(std::string name, const std::filesystem::path& path) {
    std::error_code asset_error;
    const auto resolved = io::canonical_native_path(path, asset_error);
    if (asset_error || !std::filesystem::is_regular_file(resolved, asset_error) || asset_error ||
        std::filesystem::file_size(resolved, asset_error) == 0 || asset_error) {
        throw std::runtime_error("invalid native HF runtime asset: " + io::path_to_utf8(path));
    }
    if (inline_.find(name) != inline_.end() || !paths_.emplace(name, resolved).second) {
        throw std::runtime_error("duplicate native HF runtime asset: " + io::path_to_utf8(path));
    }
}

void Assets::add(std::string name, std::string payload) {
    std::vector<std::byte> bytes(payload.size());
    if (!payload.empty()) {
        std::memcpy(bytes.data(), payload.data(), payload.size());
    }
    if (paths_.find(name) != paths_.end() || !inline_.emplace(name, std::move(bytes)).second) {
        throw std::runtime_error("duplicate native HF inline asset: " + name);
    }
}

void Assets::add_directory(const std::filesystem::path& directory) {
    std::error_code directory_error;
    if (!std::filesystem::is_directory(io::native_path(directory), directory_error) || directory_error)
        return;
    const auto resolved = io::canonical_native_path(directory, directory_error);
    if (directory_error) {
        throw std::runtime_error("cannot resolve native HF runtime asset directory: " + io::path_to_utf8(directory));
    }
    for (std::filesystem::recursive_directory_iterator iterator(resolved, directory_error), end;
         !directory_error && iterator != end; iterator.increment(directory_error)) {
        if (!iterator->is_regular_file(directory_error) || directory_error)
            continue;
        const auto relative = std::filesystem::relative(iterator->path(), resolved, directory_error);
        if (directory_error || relative.empty() || relative.is_absolute() || *relative.begin() == "..") {
            throw std::runtime_error("invalid native HF runtime asset path: " + io::path_to_utf8(iterator->path()));
        }
        const auto name = relative.generic_u8string();
        add(std::string(kAssetPrefix) + std::string(name.begin(), name.end()), iterator->path());
    }
    if (directory_error) {
        throw std::runtime_error("cannot enumerate native HF runtime assets: " + io::path_to_utf8(resolved));
    }
}

bool Assets::has(std::string_view name) const noexcept {
    const auto key = std::string(name);
    return inline_.find(key) != inline_.end() || paths_.find(key) != paths_.end();
}

std::vector<std::byte> Assets::read(std::string_view name, std::size_t maximum) const {
    const auto key = std::string(name);
    if (const auto found = inline_.find(key); found != inline_.end()) {
        if (found->second.size() > maximum)
            throw std::runtime_error("asset exceeds read limit: " + key);
        return found->second;
    }
    const auto found = paths_.find(key);
    if (found == paths_.end()) {
        throw std::runtime_error("model asset not found: " + std::string(name));
    }
    return read_file(found->second, maximum);
}

std::vector<std::string> Assets::names() const {
    std::vector<std::string> result;
    result.reserve(paths_.size() + inline_.size());
    for (const auto& [name, unused] : paths_) {
        static_cast<void>(unused);
        result.push_back(name);
    }
    for (const auto& [name, unused] : inline_) {
        static_cast<void>(unused);
        result.push_back(name);
    }
    std::sort(result.begin(), result.end());
    return result;
}

namespace {

constexpr std::uint64_t kMaxJsonSidecarBytes = std::uint64_t{256} << 20;

} // namespace

std::vector<std::byte> read_file(const std::filesystem::path& path, std::size_t maximum) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::runtime_error("cannot open " + path.string());
    stream.seekg(0, std::ios::end);
    const auto end = stream.tellg();
    if (end < 0 || static_cast<std::uintmax_t>(end) > std::numeric_limits<std::streamsize>::max()) {
        throw std::runtime_error("cannot size " + path.string());
    }
    if (static_cast<std::uintmax_t>(end) > maximum)
        throw std::runtime_error("file exceeds read limit: " + path.string());
    std::vector<std::byte> result(static_cast<std::size_t>(end));
    stream.seekg(0, std::ios::beg);
    stream.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(result.size()));
    if (!stream && !result.empty()) {
        throw std::runtime_error("cannot read " + path.string());
    }
    return result;
}

std::string read_text(const std::filesystem::path& path) {
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (error || size > kMaxJsonSidecarBytes) {
        throw std::runtime_error("JSON sidecar is too large: " + path.string());
    }
    const auto bytes = read_file(path);
    std::string result(bytes.size(), '\0');
    if (!bytes.empty()) {
        std::memcpy(result.data(), bytes.data(), bytes.size());
    }
    return result;
}

Metadata parse_json(std::string_view payload, const std::filesystem::path& path) {
    try {
        return Metadata::parse(payload);
    } catch (const std::exception& error) {
        throw std::runtime_error("invalid JSON in " + path.string() + ": " + error.what());
    }
}
} // namespace tyloi::weights

namespace tyloi::encoding {
namespace {
constexpr char magic[] = "MLXA";
}
std::vector<std::byte> MlxAffineLayout::prefix() const {
    auto checked = *this;
    checked.validate();
    const auto payload =
        weights::Metadata{{"shape", shape}, {"bits", bits}, {"group_size", group_size}, {"scale_dtype", scale_dtype}}
            .dump();
    if (payload.size() > 4088)
        throw std::invalid_argument("MLX affine metadata is too large");
    std::vector<std::byte> bytes(8 + payload.size());
    std::memcpy(bytes.data(), magic, 4);
    for (unsigned i = 0; i < 4; ++i)
        bytes[4 + i] = std::byte(payload.size() >> (8 * i));
    std::memcpy(bytes.data() + 8, payload.data(), payload.size());
    return bytes;
}
std::size_t MlxAffineLayout::prefix_size(const std::byte* bytes, std::size_t size) {
    if (size < 8 || !bytes || std::memcmp(bytes, magic, 4))
        throw std::invalid_argument("invalid MLX affine metadata");
    std::uint32_t count = 0;
    for (unsigned i = 0; i < 4; ++i)
        count |= std::uint32_t(bytes[4 + i]) << (8 * i);
    if (!count || count > 4088)
        throw std::invalid_argument("invalid MLX affine metadata length");
    return 8u + count;
}
MlxAffineLayout MlxAffineLayout::parse(const std::byte* bytes, std::size_t size) {
    const auto count = prefix_size(bytes, size);
    if (size < count)
        throw std::invalid_argument("truncated MLX affine metadata");
    const auto config = weights::Metadata::parse({reinterpret_cast<const char*>(bytes + 8), count - 8});
    MlxAffineLayout result;
    result.shape = config.at("shape").get<std::vector<std::int64_t>>();
    result.bits = config.at("bits").get<int>();
    result.group_size = config.at("group_size").get<int>();
    result.scale_dtype = config.at("scale_dtype").get<std::string>();
    result.prefix_bytes = count;
    result.validate();
    return result;
}

} // namespace tyloi::encoding
