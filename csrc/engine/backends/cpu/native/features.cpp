#include "features.h"

#if defined(TYLOINFER_CPU_PACKED_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace tyloi::cpu {

bool has_avx2() {
    static const bool supported = [] {
#if defined(TYLOINFER_CPU_PACKED_AVX2) && defined(_MSC_VER)
        int leaf[4];
        __cpuid(leaf, 0);
        if (leaf[0] < 7)
            return false;
        __cpuidex(leaf, 1, 0);
        if ((leaf[2] & ((1 << 27) | (1 << 28))) != ((1 << 27) | (1 << 28)))
            return false;
        if ((_xgetbv(0) & 6) != 6)
            return false;
        __cpuidex(leaf, 7, 0);
        return (leaf[1] & (1 << 5)) != 0;
#elif defined(TYLOINFER_CPU_PACKED_AVX2) && (defined(__GNUC__) || defined(__clang__))
        __builtin_cpu_init();
        return static_cast<bool>(__builtin_cpu_supports("avx2"));
#else
        return false;
#endif
    }();
    return supported;
}

bool has_avx2_f16c() {
    static const bool supported = [] {
        if (!has_avx2())
            return false;
#if defined(TYLOINFER_CPU_PACKED_AVX2) && defined(_MSC_VER)
        int leaf[4];
        __cpuidex(leaf, 1, 0);
        return (leaf[2] & (1 << 29)) != 0;
#elif defined(TYLOINFER_CPU_PACKED_AVX2) && (defined(__GNUC__) || defined(__clang__))
        return static_cast<bool>(__builtin_cpu_supports("f16c"));
#else
        return false;
#endif
    }();
    return supported;
}

bool has_avx2_f16c_fma() {
    static const bool supported = [] {
        if (!has_avx2_f16c())
            return false;
#if defined(TYLOINFER_CPU_PACKED_AVX2) && defined(_MSC_VER)
        int leaf[4];
        __cpuidex(leaf, 1, 0);
        return (leaf[2] & (1 << 12)) != 0;
#elif defined(TYLOINFER_CPU_PACKED_AVX2) && (defined(__GNUC__) || defined(__clang__))
        return static_cast<bool>(__builtin_cpu_supports("fma"));
#else
        return false;
#endif
    }();
    return supported;
}

} // namespace tyloi::cpu
