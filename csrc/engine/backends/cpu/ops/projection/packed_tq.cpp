#include "packed_tq.h"
#include "engine/backends/cpu/native/features.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace tyloi::cpu {
namespace {
std::uint32_t seed(std::uint64_t d) {
    return std::uint32_t(((d >> 35) & 31) | (((d >> 56) & 255) << 5) | ((d & 1) << 13) | (((d >> 31) & 1) << 14));
}
float half_at(const std::uint8_t* data) {
    std::uint16_t value;
    std::memcpy(&value, data, sizeof(value));
    return ggml_fp16_to_fp32(value);
}
} // namespace

void validate_packed_tq(const PackedTqView& w) {
    if (w.outputs <= 0 || w.outputs > INT32_MAX || w.columns <= 0 || w.stored_columns < w.columns ||
        w.stored_columns > INT32_MAX || w.stored_columns % 32 || !w.descriptors || !w.words || !w.scales ||
        !w.relative || w.gslog < 0 || w.gslog > 31 || (!w.column_scales && (w.gslog < 4 || w.gslog > 20)) ||
        (w.stored_columns % 256 && !w.column_scales))
        throw std::invalid_argument("invalid packed TQ geometry");
    const std::uint64_t groups =
        w.column_scales ? 0 : (std::uint64_t(w.stored_columns) + (1u << w.gslog) - 1) >> w.gslog;
    const auto scale_bytes =
        w.column_scales ? std::uint64_t(w.stored_columns) * 2 : (std::uint64_t(w.outputs) * groups + 1) / 2;
    if (scale_bytes > w.scale_bytes)
        throw std::invalid_argument("packed TQ scales exceed storage");
    const bool compact = w.stored_columns % 256 != 0;
    for (std::int64_t row = 0; row < w.outputs; ++row) {
        const auto d = w.descriptors[row];
        const auto bits = unsigned((d >> 32) & 7) + 1;
        const auto offset = std::uint32_t(d) & (compact ? 0x7ffffffeU : 0xffffffffU);
        const auto words = std::uint64_t(w.stored_columns) * bits / 32;
        if (((d >> 40) & 0xffff) > 0x7bff || (!compact && (d & ~0x00ffff07ffffffffULL)) ||
            (compact && ((words & 1) || seed(d) >= (1u << (16 - bits)))) || offset > w.word_count ||
            words > w.word_count - offset)
            throw std::invalid_argument("packed TQ row exceeds storage or descriptor contract");
    }
}

const float* detail::tq_gaussian_sums() {
    // The hash reduces to four byte sums. This immutable 4 KiB arithmetic
    // table is shared by all weights and replaces a 65536-entry state table.
    static const auto values = [] {
        std::array<float, 1024> result{};
        const auto gain = ggml_fp16_to_fp32(0x1eee), bias = ggml_fp16_to_fp32(0xc931);
        for (std::size_t i = 0; i < result.size(); ++i)
            result[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::fma(float(i + 1024), gain, bias)));
        return result;
    }();
    return values.data();
}

namespace {
template <bool Factored>
void scalar_rows(const PackedTqView& w, const float* input, std::int64_t batch, std::int64_t input_stride,
                 float* output, std::int64_t output_stride, std::int64_t begin, std::int64_t end) {
    const auto* book = detail::tq_gaussian_sums();
    const bool compact = w.stored_columns % 256 != 0;
    const auto groups = w.column_scales ? 0 : (w.stored_columns + (1 << w.gslog) - 1) >> w.gslog;
    std::vector<float> sums(static_cast<std::size_t>(batch));
    std::vector<float> partials(Factored ? static_cast<std::size_t>(batch) : 0);
    for (auto row = begin; row < end; ++row) {
        std::fill(sums.begin(), sums.end(), 0.f);
        if constexpr (Factored)
            std::fill(partials.begin(), partials.end(), 0.f);
        const auto d = w.descriptors[row];
        const int bits = int((d >> 32) & 7) + 1, ring_words = 8 * bits;
        const auto* words = w.words + (std::uint32_t(d) & (compact ? 0x7ffffffeU : 0xffffffffU));
        const float anchor = ggml_fp16_to_fp32(std::uint16_t(d >> 40));
        for (std::int64_t column = 0; column < w.columns; ++column) {
            const auto ring = column / 256;
            const bool tail = compact && ring == w.stored_columns / 256;
            const int skipped = tail ? int((256 - w.stored_columns % 256) * bits / 32) : 0;
            const auto word = [&](int at) {
                at %= ring_words;
                if (at >= skipped)
                    return words[ring * ring_words + at - skipped];
                return at == 0 ? seed(d) : 0u;
            };
            const int bit = int(255 - column % 256) * bits, shift = bit & 31;
            std::uint32_t state = word(bit / 32) >> shift;
            if (shift)
                state |= word(bit / 32 + 1) << (32 - shift);
            const auto hash = (state & 65535u) * 0x83dcd12du;
            const auto sum = (hash & 255) + ((hash >> 8) & 255) + ((hash >> 16) & 255) + (hash >> 24);
            const auto group = row * groups + (column >> w.gslog);
            const float relative = w.column_scales
                                       ? half_at(w.scales + column * 2)
                                       : ggml_fp16_to_fp32(w.relative[(w.scales[group / 2] >> ((group & 1) * 4)) & 15]);
            if constexpr (Factored) {
                const float weight = w.column_scales ? book[sum] * relative : book[sum];
                for (std::int64_t sample = 0; sample < batch; ++sample)
                    partials[std::size_t(sample)] =
                        std::fma(weight, input[sample * input_stride + column], partials[std::size_t(sample)]);
                if ((column + 1) % 16 == 0 || column + 1 == w.columns) {
                    const float scale = w.column_scales ? 1.f : relative;
                    for (std::int64_t sample = 0; sample < batch; ++sample) {
                        sums[std::size_t(sample)] =
                            std::fma(scale, partials[std::size_t(sample)], sums[std::size_t(sample)]);
                        partials[std::size_t(sample)] = 0.f;
                    }
                }
            } else {
                const float scale = anchor * relative;
                const float weight = ggml_fp16_to_fp32(ggml_fp32_to_fp16(book[sum] * scale));
                for (std::int64_t sample = 0; sample < batch; ++sample)
                    sums[std::size_t(sample)] += weight * input[sample * input_stride + column];
            }
        }
        for (std::int64_t sample = 0; sample < batch; ++sample) {
            if constexpr (Factored)
                output[sample * output_stride + row] = anchor * sums[std::size_t(sample)];
            else
                output[sample * output_stride + row] = sums[std::size_t(sample)];
        }
    }
}
} // namespace

void detail::packed_tq_scalar_rows(const PackedTqView& w, const float* input, std::int64_t batch,
                                   std::int64_t input_stride, float* output, std::int64_t output_stride,
                                   std::int64_t begin, std::int64_t end) {
    scalar_rows<false>(w, input, batch, input_stride, output, output_stride, begin, end);
}

void detail::packed_tq_factored_scalar_rows(const PackedTqView& w, const float* input, std::int64_t batch,
                                            std::int64_t input_stride, float* output, std::int64_t output_stride,
                                            std::int64_t begin, std::int64_t end) {
    scalar_rows<true>(w, input, batch, input_stride, output, output_stride, begin, end);
}

PackedTqRows packed_tq_rows_kernel(PackedTqMath mode) noexcept {
#ifdef TYLOINFER_CPU_PACKED_AVX2
    if (mode == PackedTqMath::decoded_f16 && has_avx2_f16c())
        return detail::packed_tq_avx2_rows;
    if (mode == PackedTqMath::factored_f16 && has_avx2_f16c_fma())
        return detail::packed_tq_factored_avx2_rows;
#endif
    return nullptr;
}
} // namespace tyloi::cpu
