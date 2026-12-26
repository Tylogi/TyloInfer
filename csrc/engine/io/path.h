#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>

#if defined(_WIN32) && !defined(__cpp_char8_t)
#include <climits>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace tyloi {
inline std::filesystem::path path_from_utf8(std::string_view text) {
#if !defined(_WIN32)
    return std::filesystem::path(text);
#elif defined(__cpp_char8_t)
    return std::u8string(text.begin(), text.end());
#else
    // The I/O and weight readers also build in C++17 mode.
    if (text.empty())
        return {};
    if (text.size() > INT_MAX)
        throw std::system_error(std::make_error_code(std::errc::filename_too_long));
    const auto size = static_cast<int>(text.size());
    std::wstring wide(text.size(), L'\0');
    const int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), size, wide.data(), size);
    if (count == 0)
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category());
    wide.resize(count);
    return std::filesystem::path(wide);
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
