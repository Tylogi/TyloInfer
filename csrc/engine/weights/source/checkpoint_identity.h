#pragma once

#include "nlohmann/json.hpp"

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace tyloi::source {

// Extract a declared identity from metadata, without consulting a file name or path.
inline std::optional<std::string> checkpoint_identity(const std::unordered_map<std::string, std::string>& metadata) {
    const auto identifier = [](std::string_view name) -> std::optional<std::string> {
        const auto valid = [](std::string_view part) {
            return !part.empty() && part.front() != '.' && part.back() != '.' &&
                   std::ranges::all_of(part, [](char value) {
                       return (value >= 'a' && value <= 'z') || (value >= 'A' && value <= 'Z') ||
                              (value >= '0' && value <= '9') || value == '_' || value == '-' || value == '.';
                   });
        };
        const auto separator = name.find('/');
        const bool accepted = separator == std::string_view::npos
                                  ? valid(name)
                                  : valid(name.substr(0, separator)) && valid(name.substr(separator + 1));
        return accepted ? std::optional{std::string(name)} : std::nullopt;
    };
    const auto label = [](std::string_view name) -> std::optional<std::string> {
        if (name.empty() || name.find_first_of("/\\:\r\n") != std::string_view::npos)
            return {};
        return std::string(name);
    };
    const auto get_metadata = [&](const char* key) -> const std::string* {
        const auto found = metadata.find(key);
        return found == metadata.end() ? nullptr : &found->second;
    };
    const auto get_document = [&](const char* key) {
        const auto* value = get_metadata(key);
        return value ? nlohmann::json::parse(*value, nullptr, false) : nlohmann::json{};
    };
    const auto string_field = [](const nlohmann::json& document, const char* key) -> const std::string* {
        if (!document.is_object())
            return nullptr;
        const auto value = document.find(key);
        return value == document.end() ? nullptr : value->get_ptr<const std::string*>();
    };

    if (const auto* value = get_metadata("checkpoint_id")) {
        if (value->starts_with('"')) {
            const auto document = nlohmann::json::parse(*value, nullptr, false);
            const auto* id = document.get_ptr<const std::string*>();
            return id ? identifier(*id) : std::nullopt;
        }
        return identifier(*value);
    }
    const auto config = get_document("hf_config");
    if (const auto* value = string_field(config, "checkpoint_id"))
        return identifier(*value);
    if (const auto* value = get_metadata("general.name"))
        return label(*value);
    const auto embedded = get_document("gguf_metadata");
    if (const auto* value = string_field(embedded, "general.name"))
        return label(*value);
    if (const auto* value = string_field(config, "_name_or_path")) {
        // This HF field also accepts local paths. Only unambiguous Hub IDs apply.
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
