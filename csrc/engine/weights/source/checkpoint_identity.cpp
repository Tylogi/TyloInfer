#include "checkpoint_identity.h"

#include "engine/weights/source/metadata.h"

#include <algorithm>
#include <string_view>

namespace tyloi::source {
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

} // namespace tyloi::source
