#pragma once

#include <string_view>

namespace tyloi::util {

enum class LogLevel { debug, info, warn, error, off };

void set_log_level(LogLevel level);
void set_log_level(std::string_view level);
#if defined(__GNUC__)
__attribute__((format(printf, 2, 3)))
#endif
void log(LogLevel level, const char* fmt, ...);

} // namespace tyloi::util

#define LOG_DBG(...) ::tyloi::util::log(::tyloi::util::LogLevel::debug, __VA_ARGS__)
#define LOG_INF(...) ::tyloi::util::log(::tyloi::util::LogLevel::info, __VA_ARGS__)
#define LOG_WRN(...) ::tyloi::util::log(::tyloi::util::LogLevel::warn, __VA_ARGS__)
#define LOG_ERR(...) ::tyloi::util::log(::tyloi::util::LogLevel::error, __VA_ARGS__)
