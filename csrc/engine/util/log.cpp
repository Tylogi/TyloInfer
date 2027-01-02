#include "log.h"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <stdexcept>

namespace tyloi::util {

static std::atomic<LogLevel> threshold{LogLevel::warn};

bool log_enabled(LogLevel level) noexcept {
    return level != LogLevel::off && level >= threshold.load(std::memory_order_relaxed);
}

void set_log_level(LogLevel level) noexcept { threshold.store(level, std::memory_order_relaxed); }

void set_log_level(std::string_view level) {
    if (level == "debug")
        set_log_level(LogLevel::debug);
    else if (level == "info")
        set_log_level(LogLevel::info);
    else if (level == "warn" || level == "warning")
        set_log_level(LogLevel::warn);
    else if (level == "error")
        set_log_level(LogLevel::error);
    else if (level == "off" || level == "none")
        set_log_level(LogLevel::off);
    else
        throw std::invalid_argument("Expected log level debug, info, warn, error or off");
}

void log(LogLevel level, const char* fmt, ...) noexcept {
    if (!log_enabled(level))
        return;
    va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
}

} // namespace tyloi::util
