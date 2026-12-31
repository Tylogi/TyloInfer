#pragma once

#include "engine/ops/host_projection.h"
#include "engine/tensor/encoding/readers/tq_rows.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace tyloi::test {
struct PackedTqFixture {
    int outputs, width, gslog;
    bool columns;
    std::vector<std::uint64_t> descriptors;
    std::vector<std::uint32_t> words;
    std::vector<std::uint8_t> scales;

    PackedTqFixture(int out, int stored, bool column_scales, int group_log, unsigned salt = 97)
        : outputs(out), width(stored), gslog(group_log), columns(column_scales), descriptors(out) {
        std::mt19937 random(salt);
        const int groups = (width + (1 << gslog) - 1) >> gslog;
        scales.resize(columns ? width * 2 : (outputs * groups + 1) / 2);
        if (columns) {
            for (int column = 0; column < width; ++column) {
                const auto scale = ggml_fp32_to_fp16((1 + float((column * 17 + 3) % 47)) / 29.f);
                std::memcpy(scales.data() + column * 2, &scale, sizeof(scale));
            }
        } else
            for (auto& scale : scales)
                scale = std::uint8_t(random());
        for (int row = 0; row < outputs; ++row) {
            // Compact descriptors require an even encoded word count.
            const int bits = width % 64 ? 2 * (1 + row % 4) : 1 + row % 8;
            const auto anchor = ggml_fp32_to_fp16((row + 1) / 23.f);
            const auto seed = random() % (1u << (16 - bits));
            auto descriptor =
                std::uint64_t(words.size()) | (std::uint64_t(bits - 1) << 32) | (std::uint64_t(anchor) << 40);
            if (width % 256)
                descriptor |= (std::uint64_t(seed & 31) << 35) | (std::uint64_t((seed >> 5) & 255) << 56) |
                              ((seed >> 13) & 1) | (std::uint64_t((seed >> 14) & 1) << 31);
            descriptors[row] = descriptor;
            for (int i = 0; i < width * bits / 32; ++i)
                words.push_back(random());
        }
    }

    cpu::PackedTqView view(int logical = 0) const {
        return {descriptors.data(),
                words.data(),
                scales.data(),
                encoding::kTqRelative,
                words.size(),
                scales.size(),
                outputs,
                logical ? logical : width,
                width,
                gslog,
                columns};
    }

    std::vector<std::uint8_t> wire() const {
        std::vector<std::uint8_t> result(64 + descriptors.size() * 8 + scales.size() + words.size() * 4);
        const bool compact = width % 256 != 0;
        std::memcpy(result.data(), compact ? "RTRELL06" : "RTRELL05", 8);
        for (const auto& [offset, value] :
             std::vector<std::pair<int, std::uint32_t>>{{8, compact ? 6u : 5u},
                                                        {12, std::uint32_t(outputs)},
                                                        {16, std::uint32_t(width)},
                                                        {20, columns ? 1u : 0u},
                                                        {24, std::uint32_t(1u << gslog)},
                                                        {28, std::uint32_t(words.size() * 4)}})
            encoding::TqLayout::integer(result.data() + offset, value, 4);
        std::memcpy(result.data() + 64, descriptors.data(), descriptors.size() * 8);
        std::memcpy(result.data() + 64 + descriptors.size() * 8, scales.data(), scales.size());
        std::memcpy(result.data() + 64 + descriptors.size() * 8 + scales.size(), words.data(), words.size() * 4);
        return result;
    }

    // Independent bit reader reconstructs the ring state one bit at a time.
    // It shares no window extraction, lookup table, or SIMD math with the op.
    float gaussian(int row, int column) const {
        const auto d = descriptors[row];
        const int bits = int((d >> 32) & 7) + 1, ring_bits = 256 * bits;
        const int ring = column / 256;
        const bool compact = width % 256 != 0;
        const int missing = compact && ring == width / 256 ? (256 - width % 256) * bits : 0;
        const auto offset = std::uint32_t(d) & (compact ? 0x7ffffffeU : 0xffffffffU);
        const auto seed =
            std::uint32_t(((d >> 35) & 31) | (((d >> 56) & 255) << 5) | ((d & 1) << 13) | (((d >> 31) & 1) << 14));
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(words.data() + offset);
        std::uint32_t state = 0;
        for (int i = 0; i < 16; ++i) {
            const int at = ((255 - column % 256) * bits + i) % ring_bits;
            const auto bit = at < missing ? (at < 16 ? (seed >> at) & 1 : 0)
                                          : (bytes[(ring * ring_bits + at - missing) / 8] >> ((at - missing) % 8)) & 1;
            state |= bit << i;
        }
        const auto hash = state * 0x83dcd12du;
        const unsigned sum = (hash & 255) + ((hash >> 8) & 255) + ((hash >> 16) & 255) + (hash >> 24);
        const double gaussian = double(sum + 1024) * ggml_fp16_to_fp32(0x1eee) + ggml_fp16_to_fp32(0xc931);
        return ggml_fp16_to_fp32(ggml_fp32_to_fp16(float(gaussian)));
    }

    float relative(int row, int column) const {
        if (columns) {
            std::uint16_t half;
            std::memcpy(&half, scales.data() + column * 2, sizeof(half));
            return ggml_fp16_to_fp32(half);
        } else {
            const int groups = (width + (1 << gslog) - 1) >> gslog;
            const auto group = row * groups + (column >> gslog);
            return ggml_fp16_to_fp32(encoding::kTqRelative[(scales[group / 2] >> ((group & 1) * 4)) & 15]);
        }
    }

    float anchor(int row) const { return ggml_fp16_to_fp32(std::uint16_t(descriptors[row] >> 40)); }

    float decoded(int row, int column) const {
        const float scale = float(double(anchor(row)) * relative(row, column));
        return ggml_fp16_to_fp32(ggml_fp32_to_fp16(float(double(gaussian(row, column)) * scale)));
    }

    // A basis vector preserves the F32 scale operations and only rounds the
    // Gaussian book to F16, unlike decoded().
    float factored_basis(int row, int column) const {
        const float scaled = float(double(gaussian(row, column)) * relative(row, column));
        return float(double(anchor(row)) * scaled);
    }
};

inline double dot_bound(int columns, double magnitude, bool simd) {
    // FP32 products, lane accumulation and a three-add horizontal reduction.
    const double steps = simd ? (columns + 7) / 8 + 4 : columns + 1;
    const double error = steps * 0x1p-24;
    return error / (1 - error) * magnitude + 0x1p-125;
}

inline double factored_dot_bound(int columns, double magnitude, bool simd) {
    // Each 16-weight partial uses two FMAs per SIMD lane plus three sums,
    // or at most sixteen scalar FMAs, followed by block FMAs and the anchor.
    const double steps = (simd ? 5 : 16) + (columns + 15) / 16 + 1;
    const double error = steps * 0x1p-24;
    return error / (1 - error) * magnitude + 0x1p-125;
}
} // namespace tyloi::test
