#pragma once

#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/blas.h"
#include "components/error.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/weights/tq/image.h"
#include "tests/packed_tq_fixture.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyloi::cuda::test {

inline void verify_tq_projection_scratch() {
    constexpr auto knob = "TYLOINFER_PREFILL_TENSORCORE";
    struct Setting {
        const char* name;
        std::optional<std::string> previous;
        ~Setting() {
            if (previous)
                env_set(name, previous->c_str());
            else
                env_clear(name);
        }
    } setting{knob, env_value(knob)};
    const Setting parallel_setting{"TYLOINFER_TQ_PARALLEL_PREFILL", env_value("TYLOINFER_TQ_PARALLEL_PREFILL")};
    env_set(parallel_setting.name, "0");

    const auto check = [](std::size_t actual, std::size_t expected, const char* error) {
        if (actual != expected)
            throw std::runtime_error(error);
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
    check(projection_scratch_bytes(64, long_row, 33, kFloat32), 2 * long_row + 2 * 33 + 4 + 33 * (2 * long_row + 4),
          "scaled TQ scratch clipped the mandatory one-row tile");

    env_set(knob, "0");
    check(projection_scratch_bytes(outputs, width, rows, kFloat32), 8 * mib, "TQ Exact estimated scaled scratch");
    check(projection_scratch_bytes(outputs, width, 31, kFloat16), 0,
          "short FP16 TQ projection was charged for a GEMM workspace");
    check(projection_scratch_bytes(outputs, width, 256, kFloat16), 2 * outputs * width + 15,
          "FP16 TQ preferred tile bytes changed");
    check(projection_scratch_bytes(64, 513, 4, kFloat16, 2), 2 * 4 * 1536,
          "TQ Q8 scratch lost activation padding or group storage");

    // The real GR injection has N=4, K=8192. A wider verification window
    // must not introduce Q8 activation packing absent from its M=1 path.
    for (const auto type : {kFloat16, kBFloat16, kFloat32}) {
        for (const auto width : {2048, 8192})
            for (const auto small_outputs : {1, 4})
                for (const auto samples : {1, 2, 3, 4, 5, 6, 7, 8})
                    check(projection_scratch_bytes(small_outputs, width, samples, type), 0,
                          "small-output TQ window introduced Q8 activation scratch");
        for (const auto samples : {1, 2, 3, 4})
            check(projection_scratch_bytes(16, 8192, samples, type), type == kBFloat16 ? 0 : samples * 12288,
                  "small-output TQ fix changed ordinary Q8 scratch admission");
        check(projection_scratch_bytes(16, 8192, 8, type), 0,
              "small-output TQ fix changed the existing M=8 direct path");
        for (const auto groups : {2, 4})
            for (const auto samples : {2, 3, 4})
                check(projection_scratch_bytes(4, 8192, samples, type, groups),
                      type == kBFloat16 ? 0 : groups * samples * 12288,
                      "small-output TQ fix changed grouped Q8 scratch admission");
    }

    constexpr auto max_dimension = std::numeric_limits<std::int64_t>::max();
    constexpr auto saturated = std::numeric_limits<std::size_t>::max();
    check(projection_scratch_bytes(64, max_dimension, 4, kFloat16, 2), saturated,
          "TQ Q8 scratch wrapped at an oversized geometry");
    check(projection_scratch_bytes(64, max_dimension, 256, kFloat16), saturated,
          "TQ GEMM scratch wrapped at an oversized geometry");
    env_set(knob, "1");
    check(projection_scratch_bytes(64, max_dimension, 33, kFloat32), saturated,
          "scaled TQ scratch wrapped at an oversized geometry");

    // Parallel FP32 prefill reserves a larger decoded wave, while the
    // minimum, mandatory row, other dtypes and grouped dispatch stay intact.
    env_set(knob, "0");
    env_set(parallel_setting.name, "1");
    check(projection_scratch_bytes(8192, 8192, 128, kFloat32), 64 * mib,
          "parallel TQ prefill did not select the 64 MiB preferred cap");
    check(projection_scratch_bytes(64, 256, 128, kFloat32), 8 * mib, "parallel TQ prefill lost the minimum allocation");
    check(projection_scratch_bytes(64, long_row, 128, kFloat32), 8 * long_row + 36,
          "parallel TQ prefill clipped the mandatory row");
    check(projection_scratch_bytes(8192, 8192, 127, kFloat32), 0, "parallel TQ prefill changed short FP32 dispatch");
    check(projection_scratch_bytes(8192, 8192, 128, kBFloat16), 8 * mib, "parallel TQ prefill changed BF16 scratch");
    check(projection_scratch_bytes(8192, 8192, 128, kFloat16), 8 * mib, "parallel TQ prefill changed FP16 dispatch");
    check(projection_scratch_bytes(8192, 8192, 256, kFloat16), 64 * mib,
          "parallel TQ prefill changed the existing FP16 preferred cap");
    check(projection_scratch_bytes(8192, 8192, 128, kFloat32, 2), 8 * mib,
          "parallel TQ prefill changed grouped scratch");
    check(projection_scratch_bytes(64, max_dimension, 128, kFloat32), saturated,
          "parallel TQ prefill scratch overflowed");
    env_clear(parallel_setting.name);
    check(projection_scratch_bytes(8192, 8192, 128, kFloat32), 64 * mib,
          "parallel TQ prefill was not enabled by default");
    env_set(parallel_setting.name, "0");
    check(projection_scratch_bytes(8192, 8192, 128, kFloat32), 8 * mib,
          "disabled parallel TQ prefill changed the original minimum");
}

} // namespace tyloi::cuda::test
