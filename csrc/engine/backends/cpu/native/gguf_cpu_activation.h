#pragma once
#include "engine/backends/cpu/ops/activation.h"

namespace tyloi::cpu::gguf {
// Preserve the expert's FP16 intermediate rounding, including the different
// unclipped and clipped SwiGLU expressions. Output may equal either input.
inline void swiglu(const float* gate, const float* up, float* output, std::size_t count, bool half, float limit) {
    ::tyloi::cpu::swiglu(gate, up, output, count, half, limit);
}
} // namespace tyloi::cpu::gguf
