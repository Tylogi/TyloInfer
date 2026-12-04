#pragma once

#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace tyloi::cuda::test {

inline void verify_tq_projection_scratch() {
    constexpr auto knob = "TYLOINFER_PREFILL_TENSORCORE";
    struct Setting {
        const char* name;
        std::optional<std::string> previous;
        ~Setting() {
            if (previous) env_set(name, previous->c_str());
            else env_clear(name);
        }
    } setting{knob, env_value(knob)};

    const auto check = [](std::size_t actual, std::size_t expected, const char* error) {
        if (actual != expected) throw std::runtime_error(error);
    };
    using tq::projection_scratch_bytes;
    constexpr std::size_t mib = 1ull << 20;
    constexpr std::size_t width = 4096, outputs = 4096, rows = 512;
    constexpr std::size_t scaled = outputs * (2 * width + 2 * rows + 4) + rows * (2 * width + 4);

    env_set(knob, "a");
    check(projection_scratch_bytes(outputs, width, rows, kFloat32), scaled,
        "scaled TQ scratch omitted packed input, exponent or product storage");
    check(projection_scratch_bytes(outputs, width, rows - 1, kFloat32), 8 * mib,
        "TQ Auto estimated scaled scratch below the activation threshold");
    check(projection_scratch_bytes(outputs, width, rows, kFloat32, 2), 8 * mib,
        "groupwise TQ estimated an unavailable scaled path");

    constexpr std::size_t capped_width = 1000, capped_outputs = 65536;
    constexpr std::size_t tile_row_bytes = 2 * capped_width + 2 * rows + 4;
    constexpr auto capped_tile = 64 * mib / tile_row_bytes;
    check(projection_scratch_bytes(capped_outputs, capped_width, rows, kFloat32),
        capped_tile * tile_row_bytes + rows * (2 * capped_width + 4),
        "scaled TQ scratch and decoded tile limit diverged");

    env_set(knob, "1");
    check(projection_scratch_bytes(outputs, width, 32, kFloat32), 0,
        "short TQ projection was charged for a GEMM workspace");
    constexpr std::size_t long_row = 32 * mib;
    check(projection_scratch_bytes(64, long_row, 33, kFloat32),
        2 * long_row + 2 * 33 + 4 + 33 * (2 * long_row + 4),
        "scaled TQ scratch clipped the mandatory one-row tile");

    env_set(knob, "0");
    check(projection_scratch_bytes(outputs, width, rows, kFloat32), 8 * mib,
        "TQ Exact estimated scaled scratch");
    check(projection_scratch_bytes(outputs, width, 31, kFloat16), 0,
        "short FP16 TQ projection was charged for a GEMM workspace");
    check(projection_scratch_bytes(outputs, width, 256, kFloat16), 2 * outputs * width + 15,
        "FP16 TQ preferred tile bytes changed");
    check(projection_scratch_bytes(64, 513, 4, kFloat16, 2), 2 * 4 * 1536,
        "TQ Q8 scratch lost activation padding or group storage");

    constexpr auto max_dimension = std::numeric_limits<std::int64_t>::max();
    constexpr auto saturated = std::numeric_limits<std::size_t>::max();
    check(projection_scratch_bytes(64, max_dimension, 4, kFloat16, 2), saturated,
        "TQ Q8 scratch wrapped at an oversized geometry");
    check(projection_scratch_bytes(64, max_dimension, 256, kFloat16), saturated,
        "TQ GEMM scratch wrapped at an oversized geometry");
    env_set(knob, "1");
    check(projection_scratch_bytes(64, max_dimension, 33, kFloat32), saturated,
        "scaled TQ scratch wrapped at an oversized geometry");
}

} // namespace tyloi::cuda::test
