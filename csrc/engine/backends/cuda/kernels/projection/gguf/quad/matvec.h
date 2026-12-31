#pragma once
#include "../linear.h"

namespace tyloi::cuda::gguf {
struct QuadProjection {
    DenseProjection projection{};
    std::int64_t storage_rows = 0;
    std::int64_t row_begin = 0;
    bool quad = false;
};
// Encoded row views start at a four-row boundary. Unaligned concatenations
// retain canonical GGUF storage; canonical row gathering has no such limit.
void matvec_quad_m1(const QuadProjection&, std::int64_t columns, const void* input, bool aligned_input,
                    bool half_output, const void* residual, cudaStream_t stream);
void matvec_quad_group_m1(const QuadProjection*, std::size_t count, std::int64_t columns, const void* input,
                          bool aligned_input, bool half_output, cudaStream_t stream);

// Small verification/concurrent batches reuse each decoded weight fragment.
// Input is native Q8_1, or the position-major packet selected by its producer. The output
// is [tokens, rows]. The compressed four-row storage stays unchanged.
inline constexpr std::int64_t quad_small_m_limit = 8;
bool supports_quad_small_m(ggml_type type, std::int64_t tokens) noexcept;
void matvec_quad_small_m(const QuadProjection&, std::int64_t columns, const void* input, std::int64_t tokens,
                         bool position_major, bool half_output, cudaStream_t stream);
// Independent projections share one launch grid while retaining their own
// formats, row views and output tensors. The position-major flags describe
// packets already emitted by the shared activation quantizer.
void matvec_quad_group_small_m(const QuadProjection*, std::size_t count, std::int64_t columns, const void* native,
                               const void* interleaved, const std::uint8_t* position_major, std::int64_t tokens,
                               bool half_output, cudaStream_t stream);
// A format-paired candidate for two projections, with the same activation ABI.
void matvec_quad_pair_small_m(const QuadProjection*, std::size_t count, std::int64_t columns, const void* native,
                              const void* interleaved, const std::uint8_t* position_major, std::int64_t tokens,
                              bool half_output, cudaStream_t stream);
} // namespace tyloi::cuda::gguf
