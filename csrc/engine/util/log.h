#pragma once

#include <string_view>

namespace tyloi::util {

enum class LogLevel { debug, info, warn, error, off };

bool log_enabled(LogLevel level) noexcept;
void set_log_level(LogLevel level) noexcept;
void set_log_level(std::string_view level);
#if defined(__GNUC__)
__attribute__((format(printf, 2, 3)))
#endif
void log(LogLevel level, const char* fmt, ...) noexcept;

} // namespace tyloi::util

#define TYLOI_LOG(level, ...)                                                                                          \
    do {                                                                                                               \
        if (::tyloi::util::log_enabled(::tyloi::util::LogLevel::level))                                                \
            ::tyloi::util::log(::tyloi::util::LogLevel::level, __VA_ARGS__);                                           \
    } while (0)

#define LOG_DBG(...) TYLOI_LOG(debug, __VA_ARGS__)
#define LOG_INF(...) TYLOI_LOG(info, __VA_ARGS__)
#define LOG_WRN(...) TYLOI_LOG(warn, __VA_ARGS__)
#define LOG_ERR(...) TYLOI_LOG(error, __VA_ARGS__)
