#pragma once

#include <cstddef>
#include <cstdint>

namespace tyloi::cpu {

// Borrowed native TQ image fields. No decoded weight storage is retained.
struct PackedTqView {
    const std::uint64_t* descriptors = nullptr;
    const std::uint32_t* words = nullptr;
    const std::uint8_t* scales = nullptr;
    const std::uint16_t* relative = nullptr;
    std::size_t word_count = 0, scale_bytes = 0;
    std::int64_t outputs = 0, columns = 0, stored_columns = 0;
    int gslog = 0;
    bool column_scales = false;
};

using PackedTqRows = void (*)(const PackedTqView&, const float*, std::int64_t batch, std::int64_t input_stride, float*,
                              std::int64_t output_stride, std::int64_t begin, std::int64_t end);

enum class PackedTqMath {
    decoded_f16,
    // Keep the F16 Gaussian book, apply group scales after 16-value dots,
    // and apply the row anchor after accumulation. Outputs remain F32.
    factored_f16,
};

void validate_packed_tq(const PackedTqView&);
// Returns null when the efficient compressed arithmetic is unavailable.
// Callers can continue with another backend without starting scalar offload.
PackedTqRows packed_tq_rows_kernel(PackedTqMath mode = PackedTqMath::decoded_f16) noexcept;

namespace detail {
const float* tq_gaussian_sums();
void packed_tq_scalar_rows(const PackedTqView&, const float*, std::int64_t, std::int64_t, float*, std::int64_t,
                           std::int64_t, std::int64_t);
void packed_tq_avx2_rows(const PackedTqView&, const float*, std::int64_t, std::int64_t, float*, std::int64_t,
                         std::int64_t, std::int64_t);
void packed_tq_factored_scalar_rows(const PackedTqView&, const float*, std::int64_t, std::int64_t, float*, std::int64_t,
                                    std::int64_t, std::int64_t);
void packed_tq_factored_avx2_rows(const PackedTqView&, const float*, std::int64_t, std::int64_t, float*, std::int64_t,
                                  std::int64_t, std::int64_t);
} // namespace detail
} // namespace tyloi::cpu
