#pragma once

#include "tests/packed_tq_fixture.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/weights/tq/image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::cuda::test {
namespace tq_indexed_precision_detail {

inline encoding::TqTensor weight(int rows, int columns, bool column_scales, unsigned seed, Device device) {
    // The device tensor requires complete 256-value encoded rings. Keep
    // K=640 logical, with a stored K=768 ring and zero-padded activations.
    const int stored = (columns + 255) / 256 * 256;
    ::tyloi::test::packed_tq::Fixture fixture(rows, stored, column_scales, 6, seed);
    // Retain the fixture's mixed 1..8-bit rows, while bounding magnitudes
    // independently of the output width so all FP16 results stay finite.
    for (int row = 0; row < rows; ++row) {
        const auto anchor = ggml_fp32_to_fp16(float(1 + row % 23) / 47.f);
        fixture.descriptors[row] =
            (fixture.descriptors[row] & ~(std::uint64_t(0xffff) << 40)) | (std::uint64_t(anchor) << 40);
    }
    return to_device_tq(fixture.wire(), columns, device.index);
}

inline DenseTensor input(int columns, int phase, Device device) {
    auto values = cuda::empty({10, columns}, TensorOptions{}.device(kCPU).dtype(kFloat32));
    for (int row = 0; row < 10; ++row)
        for (int column = 0; column < columns; ++column) {
            const auto integer = (column * 37 + row * 101 + phase * 149) % 2039 - 1019;
            values.data_ptr<float>()[row * columns + column] =
                float(integer) / 701.f + float((column + 3 * row + phase) % 11 - 5) / 997.f;
        }
    return values.to(kFloat16).to(device);
}

inline DenseTensor run(std::vector<TrellisIndexedProjectionJob>& jobs, const DenseTensor& source, int outputs,
                       int tile) {
    const auto plan = cuda::from_blob(jobs.data(), {std::int64_t(jobs.size() * sizeof(jobs.front()))},
                                      TensorOptions{}.device(kCPU).dtype(kUInt8))
                          .to(source.device());
    auto output = cuda::full({8, outputs}, -37.f, source.options());
    const auto status =
        mfq_tq_indexed(plan.data_ptr<TrellisIndexedProjectionJob>(), source.data_ptr(), output.data_ptr(),
                       int(jobs.size()), outputs, 0, tile, mfq_current_cuda_stream());
    if (status)
        throw std::runtime_error("indexed precision launch failed: " + std::to_string(status));
    // Finish the operation before releasing its device job table.
    return output.cpu();
}

} // namespace tq_indexed_precision_detail

// Invoke inside the installed CUDA Executor scope. This test compares Down
// only: no routing, activation packing, SwiGLU, or expert reduction is involved.
// The archived Qwen4-35B-A3B config has moe_intermediate_size=512 and hidden_size=2048.
inline void verify_tq_indexed_down_precision() {
    using namespace tq_indexed_precision_detail;
    const Device device{kCUDA, mfq_current_cuda_device()};
    constexpr std::array source_rows{7, 2, 0, 5, 7, 2, 4, 9};
    constexpr std::array destination_rows{4, 1, 6, 3, 0, 7, 2, 5};
    int cases = 0, failures = 0;
    std::string first_failure;
    // First shape is the real expert Down; the small second shape also
    // distinguishes compact-tail arithmetic from the bulk V16 path.
    for (const auto [columns, outputs] : {std::pair{512, 2048}, std::pair{640, 24}}) {
        for (const bool column_scales : {false, true}) {
            const auto first = weight(outputs, columns, column_scales, 193, device);
            const auto second = weight(outputs, columns, column_scales, 661, device);
            const std::array views{tq::view(first), tq::view(second)};
            for (int phase = 0; phase < 2; ++phase) {
                const auto source = input(columns, phase, device);
                std::vector<TrellisIndexedProjectionJob> singles(8);
                for (int slot = 0; slot < 8; ++slot) {
                    auto& job = singles[slot];
                    job.weight = views[slot % 2];
                    job.count = 1;
                    job.input_offsets[0] = source_rows[slot] * columns;
                    job.output_offsets[0] = destination_rows[slot] * outputs;
                }
                const auto expected = run(singles, source, outputs, 1);
                for (const int tile : {2, 3, 4}) {
                    std::vector<TrellisIndexedProjectionJob> grouped;
                    // Repeated experts group nonadjacent slots. T=3 also
                    // exercises a partially populated final job (count=1).
                    for (int expert = 0; expert < 2; ++expert) {
                        TrellisIndexedProjectionJob job{};
                        job.weight = views[expert];
                        for (int slot = expert; slot < 8; slot += 2) {
                            const int at = job.count++;
                            job.input_offsets[at] = source_rows[slot] * columns;
                            job.output_offsets[at] = destination_rows[slot] * outputs;
                            if (job.count == tile) {
                                grouped.push_back(job);
                                job.count = 0;
                            }
                        }
                        if (job.count)
                            grouped.push_back(job);
                    }
                    const auto actual = run(grouped, source, outputs, tile);
                    std::int64_t mismatch = 0, first_index = -1;
                    float maximum_error = 0;
                    for (std::int64_t at = 0; at < expected.numel(); ++at) {
                        const auto a = actual.data_ptr<std::uint16_t>()[at];
                        const auto b = expected.data_ptr<std::uint16_t>()[at];
                        const float av = ggml_fp16_to_fp32(a), bv = ggml_fp16_to_fp32(b);
                        if (!std::isfinite(av) || !std::isfinite(bv))
                            throw std::runtime_error("indexed precision fixture produced nonfinite FP16 output");
                        if (a != b) {
                            ++mismatch;
                            if (first_index < 0)
                                first_index = at;
                            maximum_error = std::max(maximum_error, std::abs(av - bv));
                        }
                    }
                    ++cases;
                    if (!mismatch)
                        continue;
                    ++failures;
                    std::ostringstream message;
                    message << "TQ indexed Down FP16 K=" << columns << " N=" << outputs << " T=" << tile
                            << " scales=" << (column_scales ? "column" : "group") << " phase=" << phase
                            << " mismatches=" << mismatch << '/' << expected.numel() << " max_abs=" << maximum_error
                            << " first_slot=" << first_index / outputs << " first_row=" << first_index % outputs
                            << " actual_bits=" << actual.data_ptr<std::uint16_t>()[first_index]
                            << " M1_bits=" << expected.data_ptr<std::uint16_t>()[first_index];
                    if (first_failure.empty())
                        first_failure = message.str();
                    std::cout << message.str() << '\n';
                }
            }
        }
    }
    if (failures) {
        std::cout << "TQ indexed Down M2/3/4 vs M1: " << failures << '/' << cases << " cases differ\n";
        throw std::runtime_error(first_failure);
    }
    std::cout << "TQ indexed Down M2/3/4 vs M1: " << cases
              << " exact cases PASS (mixed1..8bit, repeated expert/input offsets, permuted output offsets)\n";
}

} // namespace tyloi::cuda::test
