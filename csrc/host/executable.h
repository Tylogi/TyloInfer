#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace tyloi::host {
inline std::filesystem::path executable_path() {
#ifdef _WIN32
    std::vector<wchar_t> wide(512);
    for (;;) {
        const auto count = GetModuleFileNameW(nullptr, wide.data(), static_cast<DWORD>(wide.size()));
        if (!count)
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "Find executable path");
        if (count < wide.size())
            return std::filesystem::path(std::wstring(wide.data(), count));
        wide.resize(wide.size() * 2);
    }
#elif defined(__linux__)
    return std::filesystem::read_symlink("/proc/self/exe");
#elif defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> bytes(size, '\0');
    if (_NSGetExecutablePath(bytes.data(), &size) != 0)
        throw std::system_error(std::make_error_code(std::errc::filename_too_long), "Find executable path");
    return std::filesystem::canonical(bytes.data());
#else
    throw std::system_error(std::make_error_code(std::errc::not_supported), "Find executable path");
#endif
}
} // namespace tyloi::host
