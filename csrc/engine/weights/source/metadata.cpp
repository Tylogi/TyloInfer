#include "metadata.h"

#include <nlohmann/json.hpp>

namespace tyloi {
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

} // namespace tyloi
