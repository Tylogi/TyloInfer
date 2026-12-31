#include "path.h"

#ifdef _WIN32
#include <climits>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace tyloi::io {
std::filesystem::path path_from_utf8(std::string_view text) {
#ifdef _WIN32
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
#else
    return std::filesystem::path(text);
#endif
}

std::string path_to_utf8(const std::filesystem::path& path) {
    const auto utf8 = path.u8string();
    return {utf8.begin(), utf8.end()};
}
} // namespace tyloi::io
