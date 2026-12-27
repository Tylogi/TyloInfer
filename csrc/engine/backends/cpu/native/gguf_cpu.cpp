#include "gguf_cpu.h"
#include "gguf_cpu_activation.h"
#include "gguf_cpu_activation_impl.h"
#include "gguf_cpu_simd.h"
#include "gguf_cpu_q2.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cpu/ops/activation.h"
#include <stdexcept>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <atomic>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif
#if defined(TYLOINFER_GGUF_CPU_AVX2) && !defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

namespace tyloi::cpu::gguf {
namespace simd {
void q2_project(const Projection&, const void* const*, int, float* const*, int, int, int);
}
#if defined(TYLOINFER_GGUF_CPU_IQ3_REGISTER)
static bool iq3_register_available() noexcept {
    static const bool supported = [] {
        if (!available())
            return false;
#if defined(_MSC_VER)
        if ((_xgetbv(0) & 0xe6) != 0xe6)
            return false;
        int r[4];
        __cpuidex(r, 7, 0);
        // BMI2, AVX-512 F/DQ/CD/BW/VL, and VBMI.
        constexpr unsigned required = (1u << 8) | (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
        return (unsigned(r[1]) & required) == required && (r[2] & (1 << 1));
#else
        return __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("bmi2");
#endif
    }();
    return supported;
}
#endif
bool available() noexcept {
    static const bool result = [] {
#if defined(TYLOINFER_GGUF_CPU_AVX2) && defined(_MSC_VER)
        int r[4];
        __cpuid(r, 0);
        if (r[0] < 7)
            return false;
        __cpuidex(r, 1, 0);
        constexpr int required = (1 << 12) | (1 << 27) | (1 << 28) | (1 << 29); // FMA, OSXSAVE, AVX, F16C.
        if ((r[2] & required) != required || (_xgetbv(0) & 6) != 6)
            return false;
        __cpuidex(r, 7, 0);
        return (r[1] & (1 << 5)) != 0;
#elif defined(TYLOINFER_GGUF_CPU_AVX2) && (defined(__GNUC__) || defined(__clang__))
        __builtin_cpu_init();
        return bool(__builtin_cpu_supports("avx2")) && bool(__builtin_cpu_supports("fma")) &&
               bool(__builtin_cpu_supports("f16c"));
#else
        return false;
#endif
    }();
    return result;
}
bool avx512_available() noexcept {
#if defined(TYLOINFER_GGUF_CPU_AVX512)
    static const bool result = [] {
        if (!available())
            return false;
#if defined(_MSC_VER)
        // F/DQ/CD/BW/VL cover the TU's /arch:AVX512 instruction set.
        // XCR0 must preserve opmask, upper ZMM and high ZMM registers too.
        if ((_xgetbv(0) & 0xe6) != 0xe6)
            return false;
        int r[4];
        __cpuidex(r, 7, 0);
        constexpr unsigned required = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
        return (unsigned(r[1]) & required) == required;
#elif defined(__GNUC__) || defined(__clang__)
        __builtin_cpu_init();
        return bool(__builtin_cpu_supports("avx512f")) && bool(__builtin_cpu_supports("avx512bw")) &&
               bool(__builtin_cpu_supports("avx512dq")) && bool(__builtin_cpu_supports("avx512vl"));
#else
        return false;
#endif
    }();
    return result;
#else
    return false;
#endif
}
int simd::vnni_encoding() noexcept {
    static const int result = [] {
#if defined(TYLOINFER_GGUF_CPU_AVX2) && (defined(STRATA_AVXVNNI) || defined(TYLOINFER_GGUF_VNNI_EVEX))
        if (!available())
            return 0;
        const auto cpuid = [](int leaf, int sub, int* r) {
#if defined(_MSC_VER)
            __cpuidex(r, leaf, sub);
#else
            __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
        };
        int r[4];
        cpuid(7, 0, r);
        const int maximum = r[0];
#if defined(TYLOINFER_GGUF_VNNI_EVEX)
        const bool evex = (std::uint32_t(r[1]) & ((1u << 16) | (1u << 31))) == ((1u << 16) | (1u << 31)) &&
                          (r[2] & (1 << 11)); // AVX512F, VL and VNNI: Intel CPUID leaf 7.0.
#endif
#if defined(STRATA_AVXVNNI) && STRATA_AVXVNNI
        if (maximum >= 1) {
            cpuid(7, 1, r);
            if (r[0] & (1 << 4))
                return 1; // AVX-VNNI uses VEX and needs only YMM state.
        }
#endif
#if defined(TYLOINFER_GGUF_VNNI_EVEX)
        if (evex) {
            std::uint64_t state = 0;
#if defined(_MSC_VER)
            state = _xgetbv(0);
#else
            std::uint32_t low, high;
            asm volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
            state = std::uint64_t(low) | (std::uint64_t(high) << 32);
#endif
            // EVEX256 still requires OS preservation of opmask/ZMM state.
            if ((state & 0xe6) == 0xe6)
                return 2;
        }
#endif
#endif
        return 0;
    }();
    return result;
}
// This internal packet has Q8_0 codes followed by scales and signed group sums.
constexpr int grouped_affine_q8 = GGML_TYPE_COUNT;
int activation_kind(int t) noexcept {
    switch (t) {
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
        return grouped_affine_q8;
    case GGML_TYPE_Q2_K:
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_Q6_K:
    case GGML_TYPE_IQ1_S:
    case GGML_TYPE_IQ1_M:
    case GGML_TYPE_IQ2_XXS:
    case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ4_XS:
        return GGML_TYPE_Q8_K;
    case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q5_1:
        return GGML_TYPE_Q8_1;
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_IQ4_NL:
    case GGML_TYPE_MXFP4:
    case GGML_TYPE_NVFP4:
        return GGML_TYPE_Q8_0;
    case GGML_TYPE_TQ2_T:
    case GGML_TYPE_TQK4:
    case GGML_TYPE_TQK5:
    case GGML_TYPE_TQK6:
    case GGML_TYPE_TQK7:
    case GGML_TYPE_TQP5:
    case GGML_TYPE_TQP6:
    case GGML_TYPE_TQP7:
        return GGML_TYPE_TQ2_T;
    case GGML_TYPE_Q2_0:
        return GGML_TYPE_Q2_0; // Q8_0 plus prepared bit planes.
    default:
        return -1;
    }
}
bool input_supported(int t) noexcept { return activation_kind(t) >= 0; }
} // namespace tyloi::cpu::gguf

namespace tyloi::cpu {
void copy_f16_rounded(const float* input, float* output, std::size_t count) {
#if defined(TYLOINFER_GGUF_CPU_AVX2)
    if (gguf::available()) {
        gguf::simd::copy_f16_rounded_avx2(input, output, count);
        return;
    }
#endif
    for (std::size_t i = 0; i < count; ++i)
        output[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(input[i]));
}
void swiglu(const float* gate, const float* up, float* output, std::size_t count, bool half, float limit) {
#if defined(TYLOINFER_GGUF_CPU_AVX2)
    // The gain comes from batching the repeated half conversions. FP32 has
    // none and retains its shorter scalar library-expression path.
    if (half && gguf::available()) {
        gguf::simd::swiglu_fp16_avx2(gate, up, output, count, limit);
        return;
    }
#endif
    for (std::size_t i = 0; i < count; ++i)
        output[i] = gguf::detail::swiglu_scalar(gate[i], up[i], half, limit);
}

void swiglu_fused_f16(const float* gate, const float* up, float* output, std::size_t count, float limit) {
#if defined(TYLOINFER_GGUF_CPU_AVX2)
    if (gguf::available()) {
        gguf::simd::swiglu_fused_fp16_avx2(gate, up, output, count, limit);
        return;
    }
#endif
    for (std::size_t i = 0; i < count; ++i)
        output[i] = gguf::detail::swiglu_fused_f16_scalar(gate[i], up[i], limit);
}
} // namespace tyloi::cpu

namespace tyloi::cpu::gguf {
bool down_supported(int t) noexcept { return input_supported(t); }
std::size_t input_bytes(int columns, int type) { return hidden_bytes(columns, type); }
std::size_t hidden_bytes(int columns, int type) {
    const int kind = activation_kind(type);
    if (kind < 0)
        throw std::invalid_argument("unsupported CPU projection format");
    if (columns <= 0 || columns % ggml_blck_size(static_cast<ggml_type>(type)))
        throw std::invalid_argument("CPU projection requires complete weight blocks");
    if (kind == GGML_TYPE_Q8_K)
        return std::size_t(columns / 256) * sizeof(block_q8_K);
    if (kind == grouped_affine_q8)
        return std::size_t(columns / 32) * (sizeof(block_q8_0) + 4);
    if (columns % 32)
        throw std::invalid_argument("CPU projection requires complete activation blocks");
    if (kind == GGML_TYPE_Q8_1)
        return std::size_t(columns / 32) * sizeof(block_q8_1);
    if (kind == GGML_TYPE_TQ2_T)
        return simd::trellis_activation_offset(columns) + std::size_t(columns) * sizeof(int16_t) +
               std::size_t(columns / 32) * sizeof(float);
    if (type == 42) {
        if (columns % 64)
            throw std::invalid_argument("CPU Q2_0 rows require complete 64-value blocks");
        return simd::q2_activation_offset(columns) + std::size_t((columns + 127) / 128) * sizeof(simd::Q2Activation);
    }
    return std::size_t(columns / 32) * sizeof(block_q8_0);
}
void quantize_input(const float* x, void* y, int n, int type) {
    (void)input_bytes(n, type);
    if (activation_kind(type) != GGML_TYPE_Q8_K) {
        quantize_hidden(x, y, n, type);
        return;
    }
#if defined(TYLOINFER_GGUF_CPU_AVX2)
    if (available()) {
        simd::q8k_quant_avx2(x, y, n);
        return;
    }
#endif
    quantize_row_q8_K_ref(x, static_cast<block_q8_K*>(y), n);
}
void quantize_hidden(const float* x, void* y, int n, int type) {
    if (activation_kind(type) == GGML_TYPE_Q8_K) {
        quantize_input(x, y, n, type);
        return;
    }
    (void)hidden_bytes(n, type);
    if (activation_kind(type) == GGML_TYPE_Q8_1) {
        quantize_row_q8_1_ref(x, static_cast<block_q8_1*>(y), n);
        return;
    }
#if defined(TYLOINFER_GGUF_CPU_AVX2)
    if (available()) {
        simd::hidden_quant_avx2(x, y, n, type);
        return;
    }
#endif
    auto* q = static_cast<block_q8_0*>(y);
    quantize_row_q8_0_ref(x, q, n);
    if (activation_kind(type) == GGML_TYPE_TQ2_T) {
        auto* values = reinterpret_cast<int16_t*>(static_cast<uint8_t*>(y) + simd::trellis_activation_offset(n));
        auto* scales = reinterpret_cast<float*>(values + n);
        for (int b = 0; b < n / 32; ++b) {
            scales[b] = ggml_fp16_to_fp32(q[b].d);
            for (int j = 0; j < 32; ++j)
                values[32 * b + j] = q[b].qs[j];
        }
        return;
    }
    if (type != 42)
        return;
    auto* prepared =
        reinterpret_cast<simd::Q2Activation*>(static_cast<std::uint8_t*>(y) + simd::q2_activation_offset(n));
    for (int block = 0; block < (n + 127) / 128; ++block) {
        auto& a = prepared[block];
        for (int half = 0; half < 4; ++half) {
            const int index = block * 4 + half;
            a.scale[half] = index < n / 32 ? ggml_fp16_to_fp32(q[index].d) : 0.f;
            int sum = 0;
            if (index < n / 32)
                for (int i = 0; i < 32; ++i)
                    sum += q[index].qs[i];
            a.sum[half] = float(sum) * a.scale[half];
        }
        for (int plane = 0; plane < 4; ++plane)
            for (int i = 0; i < 32; ++i) {
                const int at = block * 128 + (i / 16) * 64 + (i % 16) * 4 + plane;
                a.planes[plane * 32 + i] = at < n ? q[at / 32].qs[at % 32] : 0;
            }
    }
}
ProjectionDispatch projection_dispatch() {
    const auto* isa = std::getenv("TYLOINFER_GGUF_CPU_ISA");
    const bool wide = isa && std::strcmp(isa, "avx512") == 0 && avx512_available();
    const bool allow_wide = !isa || std::strcmp(isa, "avx2") != 0;
    const auto* trace = std::getenv("TYLOINFER_TRACE_KERNEL_DISPATCH");
    const auto* vnni = std::getenv("TYLOINFER_GGUF_CPU_VNNI");
    const bool use_vnni = allow_wide && (!vnni || vnni[0] != '0') && simd::vnni_encoding() != 0;
    bool use_iq3_register = false;
#if defined(TYLOINFER_GGUF_CPU_IQ3_REGISTER)
    use_iq3_register = allow_wide && iq3_register_available();
#endif
    return {wide, trace && trace[0] == '1', use_vnni, use_iq3_register};
}
void project(const Projection& p, const void* const* input, int tokens, float* const* output, int begin, int end) {
    project(p, input, tokens, output, begin, end, projection_dispatch());
}
void project(const Projection& p, const void* const* input, int tokens, float* const* output, int begin, int end,
             ProjectionDispatch dispatch) {
    if (!available())
        throw std::runtime_error("CPU GGUF rows require AVX2, FMA and F16C");
    if (!p.data || !input || !output || begin < 0 || end < begin || end > p.rows || tokens < 1 || tokens > 4)
        throw std::invalid_argument("CPU GGUF projection geometry");
    (void)input_bytes(p.columns, p.type);
    if (p.row_bytes < ggml_row_size(static_cast<ggml_type>(p.type), p.columns))
        throw std::invalid_argument("CPU GGUF projection row stride");
#if defined(TYLOINFER_GGUF_CPU_AVX2)
    if (p.type == 12 || p.type == 13 || p.type == 14) {
        (void)input_bytes(p.columns);
        simd::k256_rows(p.type, p.data, p.row_bytes, p.columns, input, tokens, output, begin, end);
        return;
    }
    if (p.type >= GGML_TYPE_TQ2_T && p.type <= GGML_TYPE_TQK4) {
        simd::trellis_rows(p.type, p.data, p.row_bytes, p.columns, input, tokens, output, begin, end);
        return;
    }
    if (p.type == GGML_TYPE_IQ1_M) {
        simd::iq256x_rows(p.type, p.data, p.row_bytes, p.columns, input, tokens, output, begin, end);
        return;
    }
#endif
    const int variant = dispatch.vnni && simd::vnni_encoding() ? simd::kIq256Vnni : 0;
    if (p.type == 16 || p.type == 17 || p.type == 18 || p.type == 21 || p.type == 22 || p.type == 23) {
        (void)input_bytes(p.columns);
#if defined(TYLOINFER_GGUF_CPU_IQ3_REGISTER)
        if (dispatch.iq3_register && (p.type == GGML_TYPE_IQ3_XXS || p.type == GGML_TYPE_IQ3_S) &&
            iq3_register_available() &&
            simd::iq3_register_rows(p.type, p.data, p.row_bytes, p.columns, input, tokens, output, begin, end)) {
            if (dispatch.trace) {
                static std::atomic<unsigned> seen{0};
                const unsigned bit = p.type == GGML_TYPE_IQ3_XXS ? 1u : 2u;
                if (!(seen.load(std::memory_order_relaxed) & bit) &&
                    !(seen.fetch_or(bit, std::memory_order_relaxed) & bit))
                    std::fprintf(stderr, "native_gguf_cpu_rows actual_match=1 format=%d isa=avx512_iq3_register\n",
                                 p.type);
            }
            return;
        }
#endif
#if defined(TYLOINFER_GGUF_CPU_AVX2)
        // Wider vectors did not consistently win in the complete host lane.
        // Keep explicit ISA comparison available without changing its default.
        const bool wide = p.type != 23 && dispatch.avx512 && avx512_available();
        if (dispatch.trace) {
            static std::atomic<unsigned> seen{0};
            const unsigned bit = wide ? 2 : variant ? 4 : 1;
            if (!(seen.load(std::memory_order_relaxed) & bit) && !(seen.fetch_or(bit, std::memory_order_relaxed) & bit))
                std::fprintf(stderr, "native_gguf_cpu_rows actual_match=1 isa=%s\n",
                             wide      ? "avx512"
                             : variant ? (simd::vnni_encoding() == 1 ? "avx_vnni" : "avx512_vnni_256")
                                       : "avx2");
        }
#if defined(TYLOINFER_GGUF_CPU_AVX512)
        if (wide) {
            simd::iq512_rows(p.type, p.data, p.row_bytes, p.columns, input, tokens, output, begin, end);
            return;
        }
#endif
        simd::iq256_rows_v(variant, p.type, p.data, p.row_bytes, p.columns, input, tokens, output, begin, end);
        return;
#endif
    } else if (p.type == 20 || p.type == 42) {
        (void)hidden_bytes(p.columns, p.type);
        if (p.type == 42 && p.columns % 64)
            throw std::invalid_argument("CPU Q2_0 rows require complete 64-value blocks");
#if defined(TYLOINFER_GGUF_CPU_AVX2)
        if (dispatch.trace) {
            static std::atomic<unsigned> seen{0};
            const unsigned bit = (p.type == 42 ? 4u : 1u) * (variant ? 2u : 1u);
            if (!(seen.load(std::memory_order_relaxed) & bit) && !(seen.fetch_or(bit, std::memory_order_relaxed) & bit))
                std::fprintf(stderr, "native_gguf_cpu_down actual_match=1 format=%d isa=%s\n", p.type,
                             variant ? (simd::vnni_encoding() == 1 ? "avx_vnni" : "avx512_vnni_256") : "avx2");
        }
        if (p.type == 20)
            simd::iq4nl256_down_rows_v(variant, p.data, p.row_bytes, p.columns, input, tokens, output, begin, end);
        else
            simd::q2_project(p, input, tokens, output, begin, end, variant ? simd::vnni_encoding() : 0);
        return;
#endif
    }
#if defined(TYLOINFER_GGUF_CPU_AVX2)
    if (input_supported(p.type)) {
        simd::extended_rows(p.type, p.data, p.row_bytes, p.columns, input, tokens, output, begin, end);
        return;
    }
#endif
    throw std::invalid_argument("unsupported CPU GGUF expert format");
}
} // namespace tyloi::cpu::gguf
