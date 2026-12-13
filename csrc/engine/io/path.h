#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace tyloi {
inline std::filesystem::path path_from_utf8(std::string_view text) {
#if !defined(_WIN32)
    return std::filesystem::path(text);
#elif defined(__cpp_char8_t)
    return std::u8string(text.begin(), text.end());
#else
    return std::filesystem::u8path(text);
#endif
}

// Keep cache suffixes usable without a Windows long-path manifest.
inline std::filesystem::path native_path(const std::filesystem::path& path) {
#ifdef _WIN32
    auto absolute = std::filesystem::absolute(path).lexically_normal();
    const auto& text = absolute.native();
    if (text.rfind(LR"(\\?\)", 0) == 0 || text.rfind(LR"(\\.\)", 0) == 0) return absolute;
    if (text.rfind(LR"(\\)", 0) == 0) return std::filesystem::path(LR"(\\?\UNC\)" + text.substr(2));
    return std::filesystem::path(LR"(\\?\)" + text);
#else
    return path;
#endif
}
} // namespace tyloi
