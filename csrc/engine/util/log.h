#pragma once

namespace tyloi::util {

enum class LogLevel { debug, info, warn, error };

void log(LogLevel level, const char* fmt, ...);

} // namespace tyloi::util

#define TYLOINFER_TEXT_LOG(...) ::tyloi::util::log(::tyloi::util::LogLevel::info, __VA_ARGS__)
#define TYLOINFER_TEXT_LOG_INFO(...) ::tyloi::util::log(::tyloi::util::LogLevel::info, __VA_ARGS__)
#define TYLOINFER_TEXT_LOG_WARN(...) ::tyloi::util::log(::tyloi::util::LogLevel::warn, __VA_ARGS__)
#define TYLOINFER_TEXT_LOG_ERROR(...) ::tyloi::util::log(::tyloi::util::LogLevel::error, __VA_ARGS__)
#define TYLOINFER_TEXT_LOG_DEBUG(...) ::tyloi::util::log(::tyloi::util::LogLevel::debug, __VA_ARGS__)
#define TYLOINFER_TEXT_LOG_CONT(...) ::tyloi::util::log(::tyloi::util::LogLevel::info, __VA_ARGS__)

#define LOG_DBG(...) ::tyloi::util::log(::tyloi::util::LogLevel::debug, __VA_ARGS__)
#define LOG_INF(...) ::tyloi::util::log(::tyloi::util::LogLevel::info, __VA_ARGS__)
#define LOG_WRN(...) ::tyloi::util::log(::tyloi::util::LogLevel::warn, __VA_ARGS__)
#define LOG_ERR(...) ::tyloi::util::log(::tyloi::util::LogLevel::error, __VA_ARGS__)
#define LOG_DBGV(verbosity, ...) ::tyloi::util::log(::tyloi::util::LogLevel::debug, __VA_ARGS__)
#define LOG_INFV(verbosity, ...) ::tyloi::util::log(::tyloi::util::LogLevel::info, __VA_ARGS__)
#define LOG_WRNV(verbosity, ...) ::tyloi::util::log(::tyloi::util::LogLevel::warn, __VA_ARGS__)
#define LOG_ERRV(verbosity, ...) ::tyloi::util::log(::tyloi::util::LogLevel::error, __VA_ARGS__)
