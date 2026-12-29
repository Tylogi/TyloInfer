#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace tyloi {

// Model configuration and manifest values. The wire codec lives in metadata.cpp.
class Metadata {
  public:
    using Array = std::vector<Metadata>;
    using Object = std::map<std::string, Metadata, std::less<>>;

    Metadata() = default;
    Metadata(std::nullptr_t) {}
    Metadata(bool value) : data_(value) {}
    Metadata(double value) : data_(value) {}
    Metadata(std::string value) : data_(std::move(value)) {}
    Metadata(std::string_view value) : data_(std::string(value)) {}
    Metadata(const char* value) : data_(std::string(value)) {}
    Metadata(Object value) : data_(std::move(value)) {}
    Metadata(Array value) : data_(std::move(value)) {}
    Metadata(std::initializer_list<Object::value_type> fields) : data_(Object(fields)) {}
    template <typename T, std::enable_if_t<std::is_integral_v<T>, int> = 0>
    Metadata(T value)
        : data_(static_cast<std::conditional_t<std::is_signed_v<T>, std::int64_t, std::uint64_t>>(value)) {}
    template <typename T> Metadata(const std::vector<T>& values) : data_(Array(values.begin(), values.end())) {}

    static Metadata object() { return Object{}; }
    static Metadata parse(std::string_view text);
    static Metadata try_parse(std::string_view text) noexcept;
    std::string dump(int indent = -1) const;

    bool operator==(const Metadata& rhs) const;
    bool operator!=(const Metadata& rhs) const { return !(*this == rhs); }

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data_); }
    bool is_boolean() const { return std::holds_alternative<bool>(data_); }
    bool is_number_unsigned() const { return std::holds_alternative<std::uint64_t>(data_); }
    bool is_number_integer() const { return is_number_unsigned() || std::holds_alternative<std::int64_t>(data_); }
    bool is_number() const { return is_number_integer() || std::holds_alternative<double>(data_); }
    bool is_string() const { return std::holds_alternative<std::string>(data_); }
    bool is_array() const { return std::holds_alternative<Array>(data_); }
    bool is_object() const { return std::holds_alternative<Object>(data_); }

    Object& fields();
    Array& elements();
    const Object& fields() const;
    const Array& elements() const;
    const Metadata* find(std::string_view key) const;
    bool contains(std::string_view key) const { return find(key) != nullptr; }
    const Metadata& at(std::string_view key) const;
    const Metadata& at(std::size_t index) const { return elements().at(index); }
    const Metadata& operator[](std::string_view key) const { return at(key); }
    Metadata& operator[](std::string_view key);

    template <typename T> T get() const {
        if constexpr (std::is_same_v<T, Metadata>) {
            return *this;
        } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, bool>) {
            if (const auto* value = std::get_if<T>(&data_))
                return *value;
        } else if constexpr (std::is_arithmetic_v<T>) {
            if (const auto* value = std::get_if<std::int64_t>(&data_))
                return number<T>(*value);
            if (const auto* value = std::get_if<std::uint64_t>(&data_))
                return number<T>(*value);
            if (const auto* value = std::get_if<double>(&data_))
                return number<T>(*value);
        } else {
            T result;
            result.reserve(elements().size());
            for (const auto& item : elements())
                result.push_back(item.get<typename T::value_type>());
            return result;
        }
        throw std::runtime_error("unexpected metadata value type");
    }

    template <typename T> T value(std::string_view key, T fallback) const {
        const auto& object = fields();
        auto it = object.find(key);
        return it == object.end() ? std::move(fallback) : it->second.get<T>();
    }
    std::string value(std::string_view key, const char* fallback) const { return value(key, std::string(fallback)); }

  private:
    template <typename T, typename U> static T number(U value) {
        if constexpr (std::is_integral_v<T>) {
            using Limits = std::numeric_limits<T>;
            if constexpr (std::is_floating_point_v<U>) {
                if (!(value >= static_cast<U>(Limits::lowest()) && value < static_cast<U>(Limits::max()) + 1))
                    throw std::out_of_range("metadata number out of range");
            } else if constexpr (std::is_signed_v<U> == std::is_signed_v<T>) {
                if (value < Limits::lowest() || value > Limits::max())
                    throw std::out_of_range("metadata number out of range");
            } else if constexpr (std::is_signed_v<U>) {
                if (value < 0 || static_cast<std::uint64_t>(value) > Limits::max())
                    throw std::out_of_range("metadata number out of range");
            } else if (value > static_cast<std::uint64_t>(Limits::max())) {
                throw std::out_of_range("metadata number out of range");
            }
        }
        return static_cast<T>(value);
    }

    std::variant<std::nullptr_t, bool, std::int64_t, std::uint64_t, double, std::string, Array, Object> data_;
};

} // namespace tyloi

namespace tyloi::source {

// Extract a declared identity from metadata, without consulting a file name or path.
std::optional<std::string> checkpoint_identity(const std::unordered_map<std::string, std::string>& metadata);

class Assets final {
  public:
    void add(std::string name, const std::filesystem::path& path);
    void add(std::string name, std::string payload);
    void add_directory(const std::filesystem::path& directory);

    bool has(std::string_view name) const noexcept;
    std::vector<std::byte> read(std::string_view name,
                                std::size_t maximum = std::numeric_limits<std::size_t>::max()) const;
    std::vector<std::string> names() const;
    const auto& files() const noexcept { return paths_; }

  private:
    std::unordered_map<std::string, std::filesystem::path> paths_;
    std::unordered_map<std::string, std::vector<std::byte>> inline_;
};

std::vector<std::byte> read_file(const std::filesystem::path& path,
                                 std::size_t maximum = std::numeric_limits<std::size_t>::max());
std::string read_text(const std::filesystem::path& path);
Metadata parse_json(std::string_view payload, const std::filesystem::path& path);

} // namespace tyloi::source
