#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace tyloi::test {
// A failed expectation must not be swallowed by a test exercising exception handling.
template <class T>
void require(const T& condition, const char* message = "requirement failed", const char* file = __builtin_FILE(),
             int line = __builtin_LINE()) {
    if (!condition) {
        std::fprintf(stderr, "%s:%d: %s\n", file, line, message);
        std::abort();
    }
}

inline void require_close(double actual, double expected, double tolerance, const char* message,
                          const char* file = __builtin_FILE(), int line = __builtin_LINE()) {
    if (std::isfinite(actual) && std::isfinite(expected) && std::isfinite(tolerance) &&
        std::abs(actual - expected) <= tolerance)
        return;
    std::fprintf(stderr, "%s:%d: %s: actual=%g expected=%g tolerance=%g\n", file, line, message, actual, expected,
                 tolerance);
    std::abort();
}

[[nodiscard]] inline int skip_test(const char* reason) {
    std::fprintf(stderr, "SKIP: %s\n", reason);
    return 77;
}
} // namespace tyloi::test
