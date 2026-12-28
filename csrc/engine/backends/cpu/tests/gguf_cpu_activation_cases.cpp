#include "engine/backends/cpu/tests/gguf_cpu_arithmetic_cases.h"
#include "engine/ops/host_projection.h"
#include "engine/tensor/encoding/ggml/include/ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gguf_cpu_activation_test {
namespace {
// The original CPU expert expression, retained as a bitwise reference.
float reference(float gate, float up, bool half, float limit) {
    const auto round = [half](float v) { return half ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(v)) : v; };
    float g = round(gate), u = round(up);
    if (limit > 0) {
        g = std::min(g, limit);
        u = std::clamp(u, -limit, limit);
        return round((g * (1.f / (1.f + std::exp(-g)))) * u);
    }
    const float sigmoid = round(1.f / (1.f + std::exp(-g)));
    return round(round(g * sigmoid) * u);
}
std::uint32_t bits(float value) {
    std::uint32_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}
bool same_result(float a, float b) {
    // IEEE operations do not prescribe a NaN's sign or payload. All numeric
    // results, including infinities and signed zero, must match bit for bit.
    return bits(a) == bits(b) || (std::isnan(a) && std::isnan(b));
}
float fused_reference(float gate, float up, float limit) {
    const auto half = [](float value) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(value)); };
    float g = half(gate), u = half(up);
    if (limit > 0) {
        g = std::fmin(g, limit);
        u = std::fmax(-limit, std::fmin(u, limit));
    }
    return half(u * (g / (1.f + std::exp(-g))));
}
void check_fused() {
    std::vector<float> gate(65537), up(gate.size()), expected(gate.size()), actual(gate.size());
    for (std::size_t i = 0; i < gate.size(); ++i) {
        gate[i] = ggml_fp16_to_fp32(static_cast<ggml_fp16_t>(i));
        up[i] = float(int((i * 41) % 4097) - 2048) * .03125f;
    }
    const auto compare = [&](const float* g, const float* u, std::size_t count, float limit) {
        for (std::size_t i = 0; i < count; ++i)
            expected[i] = fused_reference(g[i], u[i], limit);
        tyloi::cpu::swiglu_fused_f16(g, u, actual.data(), count, limit);
        for (std::size_t i = 0; i < count; ++i)
            if (!same_result(actual[i], expected[i])) {
                std::fprintf(stderr, "CPU fused activation differs i=%zu limit=%g gate=%a up=%a got=%08x ref=%08x\n", i,
                             limit, g[i], u[i], bits(actual[i]), bits(expected[i]));
                throw std::runtime_error("CPU fused activation changed result bits");
            }
        auto alias = std::vector<float>(g, g + count);
        tyloi::cpu::swiglu_fused_f16(alias.data(), u, alias.data(), count, limit);
        for (std::size_t i = 0; i < count; ++i)
            if (!same_result(alias[i], expected[i]))
                throw std::runtime_error("CPU fused activation gate alias");
        alias.assign(u, u + count);
        tyloi::cpu::swiglu_fused_f16(g, alias.data(), alias.data(), count, limit);
        for (std::size_t i = 0; i < count; ++i)
            if (!same_result(alias[i], expected[i]))
                throw std::runtime_error("CPU fused activation up alias");
    };
    for (float limit : {0.f, .01f, 1.5f, INFINITY})
        for (int offset : {0, 1})
            compare(gate.data() + offset, up.data() + offset, 65536, limit);
    const float special[] = {0.f,      -0.f,      1e-8f,          -1e-8f,
                             0x1p-24f, -0x1p-24f, 1.f + 0x1p-11f, 1.f + 3.f * 0x1p-11f,
                             65504.f,  65520.f,   -65520.f,       1e38f,
                             -1e38f,   INFINITY,  -INFINITY,      std::numeric_limits<float>::quiet_NaN()};
    std::size_t count = 0;
    for (float g : special)
        for (float u : special) {
            gate[count] = g;
            up[count++] = u;
        }
    for (float limit : {0.f, .01f, 1.5f, INFINITY}) {
        compare(gate.data(), up.data(), count, limit);
        for (std::size_t tail : {0, 1, 7, 8, 17, 31})
            compare(gate.data() + 1, up.data() + 1, tail, limit);
    }
    std::puts("CPU fused activation all binary16 gates/clipping/tails/alias/special-value bit checks PASS");
}
void check_rounding() {
    std::vector<float> input(65537), output(input.size()), expected(input.size());
    std::uint32_t random = 173;
    for (std::size_t i = 0; i < input.size(); ++i) {
        random = random * 1664525u + 1013904223u;
        std::memcpy(&input[i], &random, sizeof(float));
        expected[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(input[i]));
    }
    for (std::size_t offset : {0, 1})
        for (std::size_t count : {0, 1, 7, 8, 31, 2048, 65536}) {
            tyloi::cpu::copy_f16_rounded(input.data() + offset, output.data(), count);
            for (std::size_t i = 0; i < count; ++i)
                if (!same_result(output[i], expected[offset + i]))
                    throw std::runtime_error("CPU binary16 output rounding changed");
            auto alias = input;
            tyloi::cpu::copy_f16_rounded(alias.data() + offset, alias.data() + offset, count);
            for (std::size_t i = 0; i < count; ++i)
                if (!same_result(alias[offset + i], expected[offset + i]))
                    throw std::runtime_error("CPU binary16 in-place rounding changed");
        }
    std::puts("CPU binary16 output rounding/tails/alias bit checks PASS");
}
} // namespace

void check() {
    check_fused();
    check_rounding();
    std::vector<float> gate(8193), up(gate.size()), expected(gate.size()), actual(gate.size());
    std::uint32_t random = 177;
    for (std::size_t i = 0; i < gate.size(); ++i) {
        random = random * 1664525u + 1013904223u;
        gate[i] = (int(random % 400000) - 200000) * .0001f;
        random = random * 1664525u + 1013904223u;
        up[i] = (int(random % 200000) - 100000) * .0001f;
    }
    const auto compare = [&](const float* a, const float* b, std::size_t count, bool half, float limit) {
        for (std::size_t i = 0; i < count; ++i)
            expected[i] = reference(a[i], b[i], half, limit);
        tyloi::cpu::gguf::swiglu(a, b, actual.data(), count, half, limit);
        for (std::size_t i = 0; i < count; ++i)
            if (!same_result(actual[i], expected[i])) {
                std::fprintf(
                    stderr, "CPU activation differs i=%zu count=%zu half=%d limit=%g gate=%a up=%a got=%08x ref=%08x\n",
                    i, count, int(half), limit, a[i], b[i], bits(actual[i]), bits(expected[i]));
                throw std::runtime_error("CPU activation changed result bits");
            }
        auto in_place = std::vector<float>(a, a + count);
        tyloi::cpu::gguf::swiglu(in_place.data(), b, in_place.data(), count, half, limit);
        for (std::size_t i = 0; i < count; ++i)
            if (!same_result(in_place[i], expected[i]))
                throw std::runtime_error("CPU activation gate alias");
        in_place.assign(b, b + count);
        tyloi::cpu::gguf::swiglu(a, in_place.data(), in_place.data(), count, half, limit);
        for (std::size_t i = 0; i < count; ++i)
            if (!same_result(in_place[i], expected[i]))
                throw std::runtime_error("CPU activation up alias");
    };
    for (bool half : {false, true})
        for (float limit : {0.f, .01f, 1.5f})
            for (int offset : {0, 1})
                for (std::size_t count : {0, 1, 7, 8, 17, 32, 257, 8192})
                    compare(gate.data() + offset, up.data() + offset, count, half, limit);
    const float special[] = {0.f,
                             -0.f,
                             1e-8f,
                             -1e-8f,
                             0x1p-24f,
                             -0x1p-24f,
                             0x1p-14f,
                             1.f,
                             -1.f,
                             1.f + 0x1p-11f,
                             1.f + 3.f * 0x1p-11f,
                             65504.f,
                             65520.f,
                             -65520.f,
                             1e38f,
                             -1e38f,
                             INFINITY,
                             -INFINITY,
                             std::numeric_limits<float>::quiet_NaN()};
    std::size_t at = 0;
    for (float g : special)
        for (float u : special) {
            gate[at] = g;
            up[at++] = u;
        }
    for (bool half : {false, true})
        for (float limit : {0.f, .01f, 1.5f, INFINITY})
            compare(gate.data(), up.data(), at, half, limit);
    // Include half subnormals and conversion ties in finite
    // vector blocks, rather than testing them only beside exceptional lanes.
    for (std::size_t i = 0; i < gate.size(); ++i) {
        const auto h = ggml_fp16_t((i * 97) % 0x7c00);
        gate[i] = ggml_fp16_to_fp32(h) * (i % 2 ? 1.f : -1.f);
        up[i] = float(int(i % 31) - 15) * .125f;
    }
    for (bool half : {false, true})
        for (float limit : {0.f, 1.5f})
            compare(gate.data(), up.data(), gate.size(), half, limit);
    std::puts("CPU activation FP16/FP32/clipping/tails/alias/special-value bit checks PASS");
}
} // namespace gguf_cpu_activation_test
