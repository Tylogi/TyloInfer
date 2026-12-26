#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>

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

inline std::string path_to_utf8(const std::filesystem::path& path) {
    const auto utf8 = path.u8string();
    return {utf8.begin(), utf8.end()};
}

// Keep cache suffixes usable without a Windows long-path manifest.
inline std::filesystem::path native_path(const std::filesystem::path& path) {
#ifdef _WIN32
    if (path.empty())
        return path;
    auto absolute = std::filesystem::absolute(path).lexically_normal();
    const auto& text = absolute.native();
    if (text.rfind(LR"(\\?\)", 0) == 0 || text.rfind(LR"(\\.\)", 0) == 0)
        return absolute;
    if (text.rfind(LR"(\\)", 0) == 0)
        return std::filesystem::path(LR"(\\?\UNC\)" + text.substr(2));
    return std::filesystem::path(LR"(\\?\)" + text);
#else
    return path;
#endif
}

// Windows canonicalization can strip the extended-length prefix needed for subsequent I/O.
inline std::filesystem::path canonical_native_path(const std::filesystem::path& path, std::error_code& error) {
    const auto resolved = std::filesystem::canonical(native_path(path), error);
    return error ? resolved : native_path(resolved);
}
} // namespace tyloi
