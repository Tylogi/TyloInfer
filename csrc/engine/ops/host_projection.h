#pragma once

#include <cstddef>
#include <cstdint>

namespace tyloi::cpu {
// Copy FP32 values through binary16 rounding, retaining FP32 output storage.
void copy_f16_rounded(const float* input, float* output, std::size_t count);
// Staged sigmoid-product SwiGLU. Half operands preserve the separate
// sigmoid/product rounding; a positive clamp uses the existing F32 expression.
// Output may alias either input.
void swiglu(const float* gate, const float* up, float* output, std::size_t count, bool half, float limit);

// Rounds the two projections and the final product to F16. The division
// and multiplication of the activation itself use F32 intermediates.
void swiglu_fused_f16(const float* gate, const float* up, float* output, std::size_t count, float limit);
} // namespace tyloi::cpu

namespace tyloi::cpu::gguf {
struct Projection {
    const std::uint8_t* data = nullptr;
    std::size_t row_bytes = 0;
    int type = 0, rows = 0, columns = 0;
};
// The row implementation uses AVX2, FMA and F16C. The OS must preserve XMM/YMM.
bool available() noexcept;
bool avx512_available() noexcept;
bool input_supported(int type) noexcept;
bool down_supported(int type) noexcept;
// Equal activation kinds may share the same prepared input across projections.
int activation_kind(int type) noexcept;
std::size_t input_bytes(int columns, int type = 17);
std::size_t hidden_bytes(int columns, int type);
void quantize_input(const float* input, void* packed, int columns, int type = 17);
void quantize_hidden(const float* input, void* packed, int columns, int type);
struct ProjectionDispatch {
    bool avx512 = false, trace = false, vnni = false;
    bool iq3_register = false;
};
// Resolve configuration once before a parallel row job. Its tiles must not
// repeatedly consult process-wide environment state or update trace flags.
ProjectionDispatch projection_dispatch();
void project(const Projection&, const void* const* input, int tokens, float* const* output, int begin, int end);
void project(const Projection&, const void* const* input, int tokens, float* const* output, int begin, int end,
             ProjectionDispatch);
} // namespace tyloi::cpu::gguf

namespace tyloi::cpu::gguf {
// Preserve the expert's FP16 intermediate rounding, including the different
// unclipped and clipped SwiGLU expressions. Output may equal either input.
inline void swiglu(const float* gate, const float* up, float* output, std::size_t count, bool half, float limit) {
    ::tyloi::cpu::swiglu(gate, up, output, count, half, limit);
}
} // namespace tyloi::cpu::gguf

namespace tyloi::cpu {
// Borrowed canonical storage and the small state tables prepared by the
// format loader. No expanded weight matrix is retained by this kernel.
struct NvqDecodeView {
    const std::uint8_t* indices;
    const std::uint8_t* aux;
    std::int64_t index_bytes;
    std::int64_t aux_bytes;
    int nvec;
    int nsign;
    int groups;
    int sign_mode;
    const std::int8_t* banks[16]{};
    float multipliers[16]{};
    const std::uint8_t* states = nullptr;
    std::int64_t state_bytes = 0;
    const float* anchors = nullptr;
    std::int64_t width = 0;
    int state_bits = 0;
};

using NvqGroupDot = void (*)(const NvqDecodeView&, std::int64_t, int, std::uint32_t, const float*, std::int64_t,
                             std::int64_t, int, float, float*);
// The loader validates the borrowed storage. Inputs begin at the selected
// group, valid is 0..24, and each sample has at least valid readable floats.

// Null selects the portable caller's scalar decoder. Dispatch is performed
// outside the group loop and checks both CPU and OS AVX state support.
NvqGroupDot nvq_group_dot_kernel(int format) noexcept;
using NvqRowsDot = void (*)(const NvqDecodeView&, const float*, std::int64_t, std::int64_t, float*, std::int64_t,
                            std::int64_t, std::int64_t);
NvqRowsDot nvq_rows_dot_kernel(int format) noexcept;
// Compact state/index/sign records for JSC E8/D4. Uses indices/index_bytes
// and the same anchors/state tables; aux and states are not accessed.
NvqRowsDot nvq_dense_rows_dot_kernel(int format) noexcept;

// Borrowed, canonical NINT row storage. Group metadata has already been
// unpacked to bytes by the format loader; q codes remain compressed.
struct PackedNintView {
    const std::uint8_t* packed = nullptr;
    std::size_t packed_bytes = 0;
    const std::uint8_t* row_bits = nullptr;
    const std::int64_t* row_bit_offsets = nullptr;
    const std::uint8_t* group_scale = nullptr;
    const std::uint8_t* group_min = nullptr;
    const float* row_scale = nullptr;
    const float* row_min = nullptr;
    std::int64_t outputs = 0;
    std::int64_t width = 0;
    std::int64_t group_size = 0;
};

enum class PackedNintKernel { automatic, scalar };
using PackedNintRows = void (*)(const PackedNintView&, const float*, std::int64_t, std::int64_t, float*, std::int64_t,
                                std::int64_t, std::int64_t);
// Canonical row storage is validated by its loader; select once per expert job.
PackedNintRows packed_nint_rows_kernel() noexcept;

// FP32 activation -> FP32 output, without activation quantization or dense
// weight materialization. Strides are in float elements. Storage is borrowed
// until completion; callers must provide disjoint input and output storage.
void packed_nint_matmul(const PackedNintView& weight, const float* input, std::int64_t batch, std::int64_t input_stride,
                        float* output, std::int64_t output_stride, int threads,
                        PackedNintKernel kernel = PackedNintKernel::automatic);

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

void packed_tq_scalar_rows(const PackedTqView&, const float*, std::int64_t, std::int64_t, float*, std::int64_t,
                           std::int64_t, std::int64_t);
} // namespace tyloi::cpu

namespace tyloi::cpu {
void packed_tq_factored_scalar_rows(const PackedTqView&, const float*, std::int64_t, std::int64_t, float*, std::int64_t,
                                    std::int64_t, std::int64_t);
}
