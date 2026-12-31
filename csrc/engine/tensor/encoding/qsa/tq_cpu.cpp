#include "engine/tensor/encoding/qsa/tq_cpu.h"
#include "engine/tensor/encoding/ggml/include/ggml.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tyloi::encoding::qsa {
namespace {
const std::array<float, 65536>& book() {
    static const auto values = [] {
        std::array<float, 65536> result{};
        const float gain = ggml_fp16_to_fp32(0x1eee), bias = ggml_fp16_to_fp32(0xc931);
        for (unsigned state = 0; state < 65536; ++state) {
            const std::uint32_t p = state * 0x83dcd12du;
            const auto sum = (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24);
            result[state] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(float(sum + 1024) * gain + bias));
        }
        return result;
    }();
    return values;
}
float relative(int selector) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::exp2(-2.f + 4.f * selector / 15.f))); }
struct Path {
    float cost;
    std::uint16_t state, parent;
};
struct Scratch {
    std::array<std::uint16_t, 65536> tags{}, indices{};
    std::uint16_t epoch = 0;
    std::vector<Path> beam, next, candidates;
    std::vector<std::uint16_t> parent, state;
};
thread_local Scratch scratch;
} // namespace

CpuTqRow fit_cpu_tq_row(const float* input, int bits, int budget, int state_bits) {
    if (!input || bits < 1 || bits > 8 || budget < 2 || state_bits < 8 || state_bits > 16)
        throw std::invalid_argument("invalid online CPU TQ row fitting parameters");
    const unsigned state_mask = (1u << state_bits) - 1;
    CpuTqRow result;
    result.bits = std::uint8_t(bits);
    result.state_bits = std::uint8_t(state_bits);
    result.payload.resize(32 * bits);
    double energy = 0;
    for (int i = 0; i < 256; ++i) {
        if (!std::isfinite(input[i]))
            throw std::invalid_argument("non-finite online TQ input");
        energy += double(input[i]) * input[i];
    }
    if (!energy)
        return result;
    const int branches = 1 << bits, beam_width = std::max(8, std::min(256, budget / branches));
    auto& s = scratch;
    s.beam.clear();
    s.beam.push_back({0, 0, 0});
    s.next.reserve(beam_width);
    s.parent.resize(256 * beam_width);
    s.state.resize(256 * beam_width);
    s.candidates.reserve(beam_width * branches);
    const auto& codebook = book();
    const float gain = relative(7);
    const float initial = std::sqrt(float(energy / 256)) * 1.1f;
    const auto initial_anchor = ggml_fp32_to_fp16(std::max(initial / gain, 0x1p-24f));
    if ((initial_anchor & 0x7fff) > 0x7bff)
        throw std::invalid_argument("online TQ scale exceeds FP16 range");
    const float scale = ggml_fp16_to_fp32(initial_anchor) * gain;
    const auto less = [](const Path& a, const Path& b) {
        return a.cost != b.cost ? a.cost < b.cost : a.state < b.state;
    };
    for (int step = 0; step < 288; ++step) {
        const int t = step < 32 ? 224 + step : step - 32;
        if (step == 32)
            for (auto& path : s.beam)
                path.cost = 0;
        if (++s.epoch == 0) {
            s.tags.fill(0);
            s.epoch = 1;
        }
        s.candidates.clear();
        const float target = input[t] / scale;
        for (std::size_t previous = 0; previous < s.beam.size(); ++previous) {
            const auto path = s.beam[previous];
            for (int symbol = 0; symbol < branches; ++symbol) {
                const auto state = std::uint16_t(((unsigned(path.state) << bits) | symbol) & state_mask);
                const float delta = codebook[state] - target, cost = path.cost + delta * delta;
                if (s.tags[state] != s.epoch) {
                    s.tags[state] = s.epoch;
                    s.indices[state] = std::uint16_t(s.candidates.size());
                    s.candidates.push_back({cost, state, std::uint16_t(previous)});
                } else {
                    auto& candidate = s.candidates[s.indices[state]];
                    if (cost < candidate.cost)
                        candidate = {cost, state, std::uint16_t(previous)};
                }
            }
        }
        const auto count = std::min<std::size_t>(beam_width, s.candidates.size());
        if (count < s.candidates.size())
            std::nth_element(s.candidates.begin(), s.candidates.begin() + count, s.candidates.end(), less);
        s.next.assign(s.candidates.begin(), s.candidates.begin() + count);
        if (step >= 32)
            for (std::size_t i = 0; i < count; ++i) {
                s.parent[(step - 32) * beam_width + i] = s.next[i].parent;
                s.state[(step - 32) * beam_width + i] = s.next[i].state;
            }
        s.beam.swap(s.next);
    }
    double best = std::numeric_limits<double>::infinity();
    std::array<std::uint8_t, 256> symbols{}, best_symbols{};
    std::array<float, 256> decoded{};
    for (std::size_t end = 0; end < s.beam.size(); ++end) {
        auto path = end;
        for (int t = 255; t >= 0; --t) {
            symbols[t] = std::uint8_t(s.state[t * beam_width + path] & (branches - 1));
            path = s.parent[t * beam_width + path];
        }
        std::uint16_t state = 0;
        for (int t = 256 - (16 + bits - 1) / bits; t < 256; ++t)
            state = std::uint16_t((unsigned(state) << bits) | symbols[t]);
        double numerator = 0, denominator = 0;
        for (int t = 0; t < 256; ++t) {
            state = std::uint16_t(((unsigned(state) << bits) | symbols[t]) & state_mask);
            decoded[t] = codebook[state];
            numerator += double(input[t]) * decoded[t];
            denominator += double(decoded[t]) * decoded[t];
        }
        const auto anchor = ggml_fp32_to_fp16(std::max(0.f, float(numerator / (denominator * gain))));
        const float fitted_scale = ggml_fp16_to_fp32(anchor) * gain;
        double loss = 0;
        for (int t = 0; t < 256; ++t) {
            const auto y = ggml_fp16_to_fp32(ggml_fp32_to_fp16(decoded[t] * fitted_scale));
            const double error = double(input[t]) - y;
            loss += error * error;
        }
        if (loss < best) {
            best = loss;
            result.anchor = anchor;
            best_symbols = symbols;
        }
    }
    for (int i = 0; i < 256; ++i) {
        const unsigned symbol = best_symbols[255 - i];
        const int at = i * bits, byte = at / 8, shift = at & 7;
        result.payload[byte] |= std::uint8_t(symbol << shift);
        if (shift + bits > 8)
            result.payload[byte + 1] |= std::uint8_t(symbol >> (8 - shift));
    }
    result.sse = best;
    return result;
}

std::vector<float> decode_cpu_tq_row(const CpuTqRow& row) {
    if (row.bits < 1 || row.bits > 8 || row.selector > 15 || row.payload.size() != 32 * row.bits ||
        row.state_bits < 8 || row.state_bits > 16)
        throw std::invalid_argument("invalid CPU TQ row image");
    const auto& values = book();
    const float scale = ggml_fp16_to_fp32(row.anchor) * relative(row.selector);
    std::vector<float> output(256);
    for (int i = 0; i < 256; ++i) {
        const int bit = (255 - i) * row.bits, byte = bit / 8, shift = bit & 7;
        const unsigned word = row.payload[byte] | unsigned(row.payload[(byte + 1) % row.payload.size()]) << 8 |
                              unsigned(row.payload[(byte + 2) % row.payload.size()]) << 16;
        output[i] =
            ggml_fp16_to_fp32(ggml_fp32_to_fp16(values[(word >> shift) & ((1u << row.state_bits) - 1)] * scale));
    }
    return output;
}

void pack_affine8_row(const float* input, std::vector<std::uint8_t>& output, std::size_t rows, std::size_t row) {
    float lo = 0, hi = 0;
    for (int d = 0; d < 256; ++d) {
        lo = std::min(lo, input[d]);
        hi = std::max(hi, input[d]);
    }
    const float step = std::max((hi - lo) / 255.f, 0x1p-24f);
    auto encoded = ggml_fp32_to_fp16(step);
    if (ggml_fp16_to_fp32(encoded) < step)
        ++encoded;
    const float scale = ggml_fp16_to_fp32(encoded);
    const int zero = std::clamp(-128 - int(std::nearbyint(lo / scale)), -128, 127);
    output[2 * row] = std::uint8_t(encoded);
    output[2 * row + 1] = std::uint8_t(encoded >> 8);
    output[2 * rows + row] = std::uint8_t(std::int8_t(zero));
    auto* codes = output.data() + ((3 * rows + 3) & ~std::size_t(3)) + row * 256;
    for (int d = 0; d < 256; ++d)
        codes[d] = std::uint8_t(std::int8_t(std::clamp(int(std::nearbyint(input[d] / scale)) + zero, -128, 127)));
}

std::vector<std::uint8_t> encode_cpu_qsa_affine8(const std::uint8_t* fp16_modes, std::size_t bytes, std::size_t rows) {
    if (!fp16_modes || !rows || rows % 4 || rows > std::numeric_limits<std::size_t>::max() / 520 || bytes != rows * 512)
        throw std::invalid_argument("invalid FP16 QSA affine geometry");
    std::vector<std::uint8_t> output(((3 * rows + 3) & ~std::size_t(3)) + rows * 256);
    std::array<float, 256> decoded;
    for (std::size_t row = 0; row < rows; ++row) {
        const auto* input = fp16_modes + row * 512;
        for (std::size_t d = 0; d < decoded.size(); ++d) {
            const auto half = std::uint16_t(input[2 * d] | std::uint16_t(input[2 * d + 1]) << 8);
            if ((half & 0x7c00) == 0x7c00)
                throw std::invalid_argument("non-finite canonical QSA modes");
            decoded[d] = ggml_fp16_to_fp32(half);
        }
        pack_affine8_row(decoded.data(), output, rows, row);
    }
    return output;
}
} // namespace tyloi::encoding::qsa
