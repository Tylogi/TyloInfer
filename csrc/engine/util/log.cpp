#include "log.h"

#include <cstdarg>
#include <cstdio>

namespace tyloi::util {

void log(LogLevel level, const char* fmt, ...) {
    if (level != LogLevel::warn && level != LogLevel::error)
        return;
    std::fputs("tyloi: ", stderr);
    va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
}

} // namespace tyloi::util
