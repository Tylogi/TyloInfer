#pragma once

#include <cstddef>

namespace tyloi::cpu {
// Staged sigmoid-product SwiGLU. Half operands preserve the separate
// sigmoid/product rounding; a positive clamp uses the existing F32 expression.
// Output may alias either input.
void swiglu(const float* gate, const float* up, float* output,
    std::size_t count, bool half, float limit);

// Rounds the two projections and the final product to F16. The division
// and multiplication of the activation itself use F32 intermediates.
void swiglu_fused_f16(const float* gate, const float* up, float* output,
    std::size_t count, float limit);
}
