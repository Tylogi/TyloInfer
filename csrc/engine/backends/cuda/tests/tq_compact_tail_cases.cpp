#include "tq_projection_cases.h"

#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/tq/routed.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "tests/packed_tq_fixture.h"
#include "engine/backends/cuda/native/tensor/tensor.h"

#include <bit>
#include <sstream>

namespace tyloi::cuda::test {
namespace tq_tail_detail {
using Fixture = ::tyloi::test::PackedTqFixture;

float add(float a, float b) {
    volatile float result = a + b;
    return result;
}
float multiply(float a, float b) {
    volatile float result = a * b;
    return result;
}

float relative(const Fixture& fixture, int row, int column) {
    if (fixture.columns) {
        std::uint16_t value;
        std::memcpy(&value, fixture.scales.data() + 2 * column, sizeof(value));
        return ggml_fp16_to_fp32(value);
    }
    const int groups = (fixture.width + (1 << fixture.gslog) - 1) >> fixture.gslog;
    const int group = row * groups + (column >> fixture.gslog);
    return ggml_fp16_to_fp32(encoding::kTqRelative[(fixture.scales[group / 2] >> ((group & 1) * 4)) & 15]);
}

// Use the independent, individual-bit fixture decoder for the Gaussian book.
// No GPU extraction window or specialization is used by this reference.
Fixture unit_book(Fixture fixture) {
    fixture.columns = true;
    fixture.scales.resize(2 * fixture.width);
    const std::uint16_t one = 0x3c00;
    for (int column = 0; column < fixture.width; ++column)
        std::memcpy(fixture.scales.data() + 2 * column, &one, sizeof(one));
    for (auto& descriptor : fixture.descriptors)
        descriptor = (descriptor & ~(std::uint64_t(0xffff) << 40)) | (std::uint64_t(one) << 40);
    return fixture;
}

float reference(const Fixture& fixture, const Fixture& book, int row, const float* input, int columns, bool half_input,
                bool compact_tail = true, int vector = 16) {
    const float anchor = ggml_fp16_to_fp32(std::uint16_t(fixture.descriptors[row] >> 40));
    const auto range = [&](int lane, int begin, int end, int vector) {
        float accumulator = 0, sums[2]{};
        for (int column = begin + lane * vector; column < end; column += 32 * vector) {
            if (half_input)
                sums[0] = sums[1] = 0;
            for (int j = 0; j < vector; ++j) {
                const int at = column + j;
                // The F16 kernel executes padded FMAs with a positive-zero
                // input; retain them when checking signed-zero boundaries.
                if (at >= columns && !half_input)
                    continue;
                float weight = half_input ? book.decoded(row, at) : fixture.decoded(row, at);
                if (half_input && fixture.columns)
                    weight = multiply(weight, relative(fixture, row, at));
                sums[j & 1] = std::fma(weight, at < columns ? input[at] : 0.f, sums[j & 1]);
            }
            if (half_input) {
                const float scale = fixture.columns ? 1.f : relative(fixture, row, column);
                accumulator = std::fma(scale, add(sums[0], sums[1]), accumulator);
            }
        }
        return half_input ? multiply(anchor, accumulator) : add(sums[0], sums[1]);
    };
    const int tail = columns % 512;
    const bool compact = compact_tail && vector == 16 && tail > 0 && tail <= 128;
    const int prefix = compact ? columns - tail : columns;
    std::array<float, 32> lanes;
    for (int lane = 0; lane < 32; ++lane) {
        lanes[lane] = range(lane, 0, prefix, vector);
        if (compact)
            lanes[lane] = add(lanes[lane], range(lane, prefix, columns, 4));
    }
    for (int step = 16; step; step /= 2)
        for (int lane = 0; lane + step < 32; ++lane)
            lanes[lane] = add(lanes[lane], lanes[lane + step]);
    return lanes[0];
}

void verify_column_scale_alignment() {
    constexpr int outputs = 11, samples = 3;
    const tensor::TensorOptions host = tensor::TensorOptions{}.device(tensor::kCPU);
    const tensor::Device device{tensor::kCUDA, 0};
    int cases = 0;
    // Stored scales contain a complete final decode vector even when the
    // logical input ends inside a pair. Relocate only this read-only field;
    // descriptors and encoded words retain their required alignment.
    for (const int columns : {1, 3, 17, 63, 64, 127, 128, 129, 511, 512, 513, 639, 640, 2560}) {
        const int stored = (columns + 63) / 64 * 64;
        Fixture fixture(outputs, stored, true, 4, 193 + columns);
        const auto book = unit_book(fixture);
        const auto wire = fixture.wire();
        const encoding::TqLayout layout(wire.data(), wire.size());
        auto bytes = weights::tq_image(wire, layout);
        const auto image =
            cuda::from_blob(bytes.data(), {std::int64_t(bytes.size())}, host.dtype(tensor::kUInt8)).to(device);
        const auto matrix = tq_view(image, layout, columns);
        for (const auto dtype : {tensor::kFloat16, tensor::kBFloat16, tensor::kFloat32}) {
            const int type = dtype == tensor::kFloat16 ? 0 : dtype == tensor::kBFloat16 ? 1 : 2;
            auto input = cuda::empty({samples, columns}, host.dtype(tensor::kFloat32));
            for (int sample = 0; sample < samples; ++sample)
                for (int column = 0; column < columns; ++column)
                    input.data_ptr<float>()[sample * columns + column] =
                        float((sample * 43 + column * 19) % 103 - 51) / 41.f;
            input = input.to(dtype);
            const auto rounded = input.to(tensor::kFloat32);
            const auto source = input.to(device);
            auto resident_expected = cuda::empty({samples, outputs}, host.dtype(tensor::kFloat32));
            for (int sample = 0; sample < samples; ++sample)
                for (int row = 0; row < outputs; ++row) {
                    const auto* x = rounded.data_ptr<float>() + sample * columns;
                    resident_expected.data_ptr<float>()[sample * outputs + row] =
                        sample == 1 ? -37.f : reference(fixture, book, row, x, columns, dtype == tensor::kFloat16);
                }
            resident_expected = resident_expected.to(dtype).to(tensor::kFloat32);
            for (const int byte_offset : {0, 8, 4, 2}) {
                auto scales =
                    cuda::empty({std::int64_t(byte_offset + fixture.scales.size())}, host.dtype(tensor::kUInt8));
                std::fill_n(scales.data_ptr<std::uint8_t>(), scales.numel(), std::uint8_t(0xa5));
                std::memcpy(scales.data_ptr<std::uint8_t>() + byte_offset, fixture.scales.data(),
                            fixture.scales.size());
                scales = scales.to(device);
                auto view = cuda::tq::view(matrix);
                view.scales = scales.data_ptr<std::uint8_t>() + byte_offset;
                if ((reinterpret_cast<std::uintptr_t>(view.scales) & 15) != std::uintptr_t(byte_offset))
                    throw std::runtime_error("TQ scale-alignment fixture did not obtain the requested alignment");
                const auto check = [&](tensor::DenseTensor output, const tensor::DenseTensor& expected,
                                       const char* mode) {
                    const auto actual = output.to(tensor::kCPU).to(tensor::kFloat32);
                    for (int i = 0; i < samples * outputs; ++i)
                        if (std::bit_cast<std::uint32_t>(actual.data_ptr<float>()[i]) !=
                            std::bit_cast<std::uint32_t>(expected.data_ptr<float>()[i])) {
                            std::ostringstream message;
                            message << "TQ column-scale load changed arithmetic: mode=" << mode << " K=" << columns
                                    << " stored=" << stored << " offset=" << byte_offset << " dtype=" << type
                                    << " slot=" << i / outputs << " row=" << i % outputs
                                    << " bits=" << 1 + ((fixture.descriptors[i % outputs] >> 32) & 7)
                                    << " actual=" << actual.data_ptr<float>()[i]
                                    << " expected=" << expected.data_ptr<float>()[i];
                            throw std::runtime_error(message.str());
                        }
                    ++cases;
                };
                auto output = cuda::full({samples, outputs}, -37.f, host.dtype(dtype)).to(device);
                std::array views{view, TrellisProjectionView{}, view};
                const auto table =
                    cuda::from_blob(views.data(), {std::int64_t(sizeof(views))}, host.dtype(tensor::kUInt8)).to(device);
                if (mfq_tq_resident_slot_down(table.data_ptr<TrellisProjectionView>(), source.data_ptr(),
                                              output.data_ptr(), samples, outputs, columns, type,
                                              mfq_current_cuda_stream()))
                    throw std::runtime_error("TQ aligned-scale resident launch failed");
                check(output, resident_expected, "resident");
                for (const int tile : {1, 2, 3, 4}) {
                    // BF16/F32 multi-token kernels have their own reduction
                    // mapping; their existing numerical tests remain in place.
                    if (tile > 1 && dtype != tensor::kFloat16)
                        continue;
                    // Every F16 Down tile now retains the singleton V16
                    // reduction, including its separate compact V4 tail.
                    const bool compact = dtype == tensor::kFloat16;
                    constexpr int vector = 16;
                    auto indexed_expected = cuda::empty({samples, outputs}, host.dtype(tensor::kFloat32));
                    for (int sample = 0; sample < samples; ++sample)
                        for (int row = 0; row < outputs; ++row)
                            indexed_expected.data_ptr<float>()[((sample + 1) % samples) * outputs + row] =
                                reference(fixture, book, row, rounded.data_ptr<float>() + sample * columns, columns,
                                          dtype == tensor::kFloat16, compact, vector);
                    indexed_expected = indexed_expected.to(dtype).to(tensor::kFloat32);
                    std::array<TrellisIndexedProjectionJob, samples> jobs{};
                    for (int sample = 0; sample < samples; ++sample) {
                        auto& job = jobs[sample / tile];
                        const int at = job.count++;
                        job.weight = view;
                        job.input_offsets[at] = sample * columns;
                        job.output_offsets[at] = ((sample + 1) % samples) * outputs;
                    }
                    const auto plan =
                        cuda::from_blob(jobs.data(), {std::int64_t(sizeof(jobs))}, host.dtype(tensor::kUInt8))
                            .to(device);
                    output = cuda::full({samples, outputs}, -37.f, host.dtype(dtype)).to(device);
                    if (mfq_tq_indexed(plan.data_ptr<TrellisIndexedProjectionJob>(), source.data_ptr(),
                                       output.data_ptr(), samples, outputs, type, tile, mfq_current_cuda_stream()))
                        throw std::runtime_error("TQ aligned-scale indexed launch failed");
                    const auto mode = "indexed-M" + std::to_string(tile);
                    check(output, indexed_expected, mode.c_str());
                }
            }
        }
    }
    std::cout << "TQ column-scale vector loads: 16/8/4/2-byte alignment, logical tails, resident/indexed M1..4 "
              << cases << " exact cases PASS\n";
}

void verify_factored_fp16_edges() {
    const tensor::TensorOptions host = tensor::TensorOptions{}.device(tensor::kCPU);
    const tensor::Device device{tensor::kCUDA, 0};
    constexpr int samples = 4;
    constexpr std::array<std::uint16_t, 18> edges{0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff,
                                                  0x0400, 0x8400, 0x3555, 0xb555, 0x3c00, 0xbc00,
                                                  0x7bff, 0xfbff, 0x0401, 0x8401, 0x3c01, 0xbc01};
    int cases = 0;
    for (const int outputs : {1, 3, 11})
        for (const int columns : {3, 17, 640, 2560}) {
            const int stored = (columns + 63) / 64 * 64;
            std::mt19937 random(7919 + columns + outputs);
            const auto finite_half = [&]() {
                const auto bits = std::uint16_t(random());
                return std::uint16_t((bits & 0x7c00) == 0x7c00 ? ((bits & 0x8000) | 0x7bff) : bits);
            };
            Fixture fixture(outputs, stored, true, 4, 317 + columns);
            for (int column = 0; column < stored; ++column) {
                const auto scale = column & 1 ? finite_half() : edges[(column / 2) % edges.size()];
                std::memcpy(fixture.scales.data() + column * 2, &scale, sizeof(scale));
            }
            for (int row = 0; row < outputs; ++row) {
                const auto anchor = edges[(row * 5 + 10) % edges.size()];
                fixture.descriptors[row] =
                    (fixture.descriptors[row] & ~(std::uint64_t(0xffff) << 40)) | (std::uint64_t(anchor) << 40);
            }
            const auto book = unit_book(fixture);
            const auto wire = fixture.wire();
            const encoding::TqLayout layout(wire.data(), wire.size());
            auto bytes = weights::tq_image(wire, layout);
            const auto image =
                cuda::from_blob(bytes.data(), {std::int64_t(bytes.size())}, host.dtype(tensor::kUInt8)).to(device);
            const auto matrix = tq_view(image, layout, columns);
            const auto view = cuda::tq::view(matrix);
            auto input = cuda::empty({samples, columns}, host.dtype(tensor::kFloat16));
            for (int sample = 0; sample < samples; ++sample)
                for (int column = 0; column < columns; ++column)
                    input.data_ptr<std::uint16_t>()[sample * columns + column] =
                        sample == 0   ? 0
                        : sample == 1 ? 0x8000
                        : sample == 2 ? edges[(column * 7 + 3) % edges.size()]
                                      : finite_half();
            const auto rounded = input.to(tensor::kFloat32);
            const auto source = input.to(device);
            const auto check = [&](const tensor::DenseTensor& output, const tensor::DenseTensor& expected,
                                   const char* mode) {
                const auto actual = output.to(tensor::kCPU);
                for (std::int64_t i = 0; i < expected.numel(); ++i)
                    if (actual.data_ptr<std::uint16_t>()[i] != expected.data_ptr<std::uint16_t>()[i]) {
                        std::ostringstream message;
                        message << "TQ factored projection changed FP16 bits: mode=" << mode << " K=" << columns
                                << " rows=" << outputs << " element=" << i
                                << " actual=" << actual.data_ptr<std::uint16_t>()[i]
                                << " expected=" << expected.data_ptr<std::uint16_t>()[i];
                        throw std::runtime_error(message.str());
                    }
                ++cases;
            };
            std::array<TrellisProjectionView, samples> views;
            views.fill(view);
            const auto table =
                cuda::from_blob(views.data(), {std::int64_t(sizeof(views))}, host.dtype(tensor::kUInt8)).to(device);
            for (const int tile : {0, 1, 2, 3, 4}) {
                const bool resident = tile == 0;
                auto expected = cuda::empty({samples, outputs}, host.dtype(tensor::kFloat32));
                for (int sample = 0; sample < samples; ++sample)
                    for (int row = 0; row < outputs; ++row)
                        expected.data_ptr<float>()[sample * outputs + row] = reference(
                            fixture, book, row, rounded.data_ptr<float>() + sample * columns, columns, true, true, 16);
                expected = expected.to(tensor::kFloat16);
                auto output = cuda::empty({samples, outputs}, source.options());
                if (resident) {
                    if (mfq_tq_resident_slot_down(table.data_ptr<TrellisProjectionView>(), source.data_ptr(),
                                                  output.data_ptr(), samples, outputs, columns, 0,
                                                  mfq_current_cuda_stream()))
                        throw std::runtime_error("TQ factored resident launch failed");
                } else {
                    std::array<TrellisIndexedProjectionJob, samples> jobs{};
                    for (int sample = 0; sample < samples; ++sample) {
                        auto& job = jobs[sample / tile];
                        const int at = job.count++;
                        job.weight = view;
                        job.input_offsets[at] = sample * columns;
                        job.output_offsets[at] = sample * outputs;
                    }
                    const auto plan =
                        cuda::from_blob(jobs.data(), {std::int64_t(sizeof(jobs))}, host.dtype(tensor::kUInt8))
                            .to(device);
                    if (mfq_tq_indexed(plan.data_ptr<TrellisIndexedProjectionJob>(), source.data_ptr(),
                                       output.data_ptr(), samples, outputs, 0, tile, mfq_current_cuda_stream()))
                        throw std::runtime_error("TQ factored indexed launch failed");
                }
                const auto mode = resident ? std::string("resident") : "indexed-M" + std::to_string(tile);
                check(output, expected, mode.c_str());
            }
            // The independent CPU checks above establish the dots. For the
            // transcendental epilogue, compare the unchanged one-row-per-warp
            // token kernel, using identical F16 projection/activation boundaries.
            TrellisIndexedProjectionJob job{};
            job.weight = view;
            job.second = view;
            job.count = 1;
            job.input_offsets[0] = 3 * columns;
            const auto plan = cuda::from_blob(&job, {std::int64_t(sizeof(job))}, host.dtype(tensor::kUInt8)).to(device);
            for (const float limit : {0.f, .75f}) {
                auto expected = cuda::empty({outputs}, source.options());
                if (mfq_tq_indexed_swiglu(plan.data_ptr<TrellisIndexedProjectionJob>(), source.data_ptr(),
                                          expected.data_ptr(), 1, outputs, 0, 2, limit, mfq_current_cuda_stream()))
                    throw std::runtime_error("TQ unchanged SwiGLU reference launch failed");
                expected = expected.to(tensor::kCPU);
                auto output = cuda::empty({outputs}, source.options());
                if (mfq_tq_indexed_swiglu(plan.data_ptr<TrellisIndexedProjectionJob>(), source.data_ptr(),
                                          output.data_ptr(), 1, outputs, 0, 1, limit, mfq_current_cuda_stream()))
                    throw std::runtime_error("TQ factored indexed SwiGLU launch failed");
                check(output, expected, "indexed-GU");
                if (mfq_tq_resident_slot_swiglu(table.data_ptr<TrellisProjectionView>(),
                                                table.data_ptr<TrellisProjectionView>(),
                                                source.data_ptr<std::uint16_t>() + 3 * columns, output.data_ptr(), 1,
                                                outputs, 0, limit, mfq_current_cuda_stream()))
                    throw std::runtime_error("TQ factored resident SwiGLU launch failed");
                check(output, expected, "resident-GU");
            }
        }
    std::cout << "TQ factored FP16 projections: finite FP16 extremes, signed zero, random inputs, odd rows, GU clamp "
              << cases << " exact cases PASS\n";
}

void verify_indexed_down_jobs() {
    constexpr int outputs = 11;
    constexpr std::uint16_t canary = 0x3555;
    const tensor::TensorOptions host = tensor::TensorOptions{}.device(tensor::kCPU);
    const tensor::Device device{tensor::kCUDA, 0};
    int cases = 0;
    // Mode 0 is finite. Modes 1/2 poison only logical padding, so replacing
    // padded FMAs by logical-column guards would incorrectly produce finite
    // answers. Mode 3 also exercises nonfinite values in active input rows.
    const auto run = [&](int columns, int scale_mode, int mode) {
        const int alignment = scale_mode == 0 ? 64 : 256;
        const int stored = (columns + alignment - 1) / alignment * alignment;
        Fixture fixture(outputs, stored, scale_mode == 0, scale_mode ? scale_mode : 4, 521 + columns);
        if (mode == 1 || mode == 2) {
            if (!fixture.columns || columns == stored)
                throw std::runtime_error("TQ padded-input fixture requires column-scale padding");
            const std::uint16_t value = mode == 1 ? 0x7c00 : 0x7e00;
            std::memcpy(fixture.scales.data() + columns * 2, &value, sizeof(value));
        }
        const auto book = unit_book(fixture);
        const auto wire = fixture.wire();
        const encoding::TqLayout layout(wire.data(), wire.size());
        auto bytes = weights::tq_image(wire, layout);
        const auto image =
            cuda::from_blob(bytes.data(), {std::int64_t(bytes.size())}, host.dtype(tensor::kUInt8)).to(device);
        const auto matrix = tq_view(image, layout, columns);
        auto view = cuda::tq::view(matrix);
        // Keep the biased FP32 epilogue in the independent reference too.
        std::array<float, outputs> bias{};
        for (int row = 0; row < outputs; ++row)
            bias[row] = float(row - 5) / 128.f;
        const auto device_bias = cuda::from_blob(bias.data(), {outputs}, host.dtype(tensor::kFloat32)).to(device);
        view.bias = device_bias.data_ptr<float>();
        for (const int tile : {1, 2, 3, 4}) {
            const int samples = 2 * tile, stride = outputs + 3;
            std::vector<std::int64_t> offsets(samples);
            std::int64_t input_size = 5;
            for (int sample = 0; sample < samples; ++sample) {
                offsets[sample] = input_size;
                input_size += columns + 1 + sample % 4;
            }
            auto input = cuda::full({input_size + 7}, -19.f, host.dtype(tensor::kFloat16));
            for (int sample = 0; sample < samples; ++sample)
                for (int column = 0; column < columns; ++column)
                    input.data_ptr<std::uint16_t>()[offsets[sample] + column] =
                        ggml_fp32_to_fp16(float((sample * 47 + column * 13) % 107 - 53) / 43.f);
            if (mode == 3) {
                input.data_ptr<std::uint16_t>()[offsets[0]] = 0x7c00;
                input.data_ptr<std::uint16_t>()[offsets[1] + columns - 1] = 0xfe00;
            }
            const auto rounded = input.to(tensor::kFloat32);
            const auto source = input.to(device);
            const std::int64_t output_size = 5 + (samples + 1) * stride + 7;
            std::vector<std::uint16_t> expected(output_size, canary);
            std::array<TrellisIndexedProjectionJob, 3> jobs{};
            // Two live jobs surround an empty job. Reverse output order and
            // retain one unwritten row plus all inter-row and outer guards.
            for (int group = 0; group < 2; ++group) {
                auto& job = jobs[group * 2];
                job.weight = view;
                job.count = group == 0 ? tile : tile - 1;
                for (int t = 0; t < tile; ++t) {
                    const int sample = group * tile + t;
                    job.input_offsets[t] = offsets[sample];
                    job.output_offsets[t] = 5 + (samples - sample) * stride;
                    if (t >= job.count)
                        continue;
                    for (int row = 0; row < outputs; ++row) {
                        const float value = reference(fixture, book, row, rounded.data_ptr<float>() + offsets[sample],
                                                      columns, true, true, 16);
                        expected[job.output_offsets[t] + row] = ggml_fp32_to_fp16(add(value, bias[row]));
                    }
                }
            }
            const auto plan =
                cuda::from_blob(jobs.data(), {std::int64_t(sizeof(jobs))}, host.dtype(tensor::kUInt8)).to(device);
            std::vector<std::uint16_t> initial(output_size, canary);
            auto output = cuda::from_blob(initial.data(), {output_size}, host.dtype(tensor::kFloat16)).to(device);
            if (mfq_tq_indexed(plan.data_ptr<TrellisIndexedProjectionJob>(), source.data_ptr(), output.data_ptr(),
                               int(jobs.size()), outputs, 0, tile, mfq_current_cuda_stream()))
                throw std::runtime_error("TQ partial indexed Down launch failed");
            const auto actual = output.to(tensor::kCPU);
            int expected_nonfinite = 0;
            for (std::int64_t i = 0; i < output_size; ++i) {
                const auto wanted = expected[i], found = actual.data_ptr<std::uint16_t>()[i];
                const bool nan = (wanted & 0x7c00) == 0x7c00 && (wanted & 0x03ff);
                expected_nonfinite += (wanted & 0x7c00) == 0x7c00;
                // Host and CUDA NaN payload conventions need not agree.
                // Every finite/infinite value, signed zero and guard is exact.
                const bool equal = nan ? ((found & 0x7c00) == 0x7c00 && (found & 0x03ff)) : found == wanted;
                if (!equal) {
                    std::ostringstream message;
                    message << "TQ indexed Down reference/guard mismatch: K=" << columns << " tile=" << tile
                            << " scale_mode=" << scale_mode << " sample_mode=" << mode << " element=" << i
                            << " actual_bits=" << found << " expected_bits=" << wanted;
                    throw std::runtime_error(message.str());
                }
            }
            if (mode && !expected_nonfinite)
                throw std::runtime_error("TQ nonfinite reference did not exercise an active output");
            ++cases;
        }
    };
    for (const int columns : {1, 3, 17, 127, 128, 129, 257, 511, 513, 639, 640})
        for (const int scale_mode : {0, 4, 6, 10})
            run(columns, scale_mode, 0);
    for (const int columns : {3, 17, 129, 513, 639})
        for (const int mode : {1, 2, 3})
            run(columns, 0, mode);
    std::cout << "TQ indexed Down: bits1..8, M1..4 singleton V16/compact-tail, column/group scales, "
              << "unaligned rows, partial/empty jobs, guards, padded nonfinite " << cases << " cases PASS\n";
}
} // namespace tq_tail_detail

void verify_tq_compact_tail() {
    using namespace tq_tail_detail;
    constexpr int outputs = 11, slots = 3;
    const tensor::TensorOptions host = tensor::TensorOptions{}.device(tensor::kCPU);
    const tensor::Device device{tensor::kCUDA, 0};
    int cases = 0;
    // K=640 exercises the production Down geometry. Other widths cover empty
    // prefixes, full vectors, two-ring prefixes and the V4 admission boundary.
    for (const int columns : {64, 128, 512, 576, 640, 768, 1088, 1152})
        for (const int scale_mode : {0, 4, 6, 10}) {
            const bool column_scales = scale_mode == 0;
            const int stored = column_scales ? columns : (columns + 255) / 256 * 256;
            Fixture fixture(outputs, stored, column_scales, column_scales ? 4 : scale_mode, 97 + columns);
            const auto book = unit_book(fixture);
            const auto wire = fixture.wire();
            const encoding::TqLayout layout(wire.data(), wire.size());
            auto bytes = weights::tq_image(wire, layout);
            const auto image =
                cuda::from_blob(bytes.data(), {std::int64_t(bytes.size())}, host.dtype(tensor::kUInt8)).to(device);
            const auto matrix = tq_view(image, layout, columns);
            const auto view = cuda::tq::view(matrix);
            std::array views{view, TrellisProjectionView{}, view};
            const auto table =
                cuda::from_blob(views.data(), {std::int64_t(sizeof(views))}, host.dtype(tensor::kUInt8)).to(device);
            for (const auto dtype : {tensor::kFloat16, tensor::kBFloat16, tensor::kFloat32}) {
                auto input = cuda::empty({slots, columns}, host.dtype(tensor::kFloat32));
                for (int sample = 0; sample < slots; ++sample)
                    for (int column = 0; column < columns; ++column)
                        input.data_ptr<float>()[sample * columns + column] =
                            float((sample * 31 + column * 17) % 101 - 50) / 37.f;
                input = input.to(dtype);
                const auto rounded = input.to(tensor::kFloat32);
                const auto source = input.to(device);
                auto expected = cuda::empty({slots, outputs}, host.dtype(tensor::kFloat32));
                for (int sample = 0; sample < slots; ++sample)
                    for (int row = 0; row < outputs; ++row)
                        expected.data_ptr<float>()[sample * outputs + row] =
                            sample == 1 ? -37.f
                                        : reference(fixture, book, row, rounded.data_ptr<float>() + sample * columns,
                                                    columns, dtype == tensor::kFloat16);
                expected = expected.to(dtype).to(tensor::kFloat32);
                auto output = cuda::empty({slots, outputs}, host.dtype(tensor::kFloat32));
                std::fill_n(output.data_ptr<float>(), slots * outputs, -37.f);
                output = output.to(dtype).to(device);
                const int type = dtype == tensor::kFloat16 ? 0 : dtype == tensor::kBFloat16 ? 1 : 2;
                const int status = mfq_tq_resident_slot_down(table.data_ptr<TrellisProjectionView>(), source.data_ptr(),
                                                             output.data_ptr(), slots, outputs, columns, type,
                                                             mfq_current_cuda_stream());
                if (status)
                    throw std::runtime_error("TQ resident compact-tail launch failed");
                const auto actual = output.to(tensor::kCPU).to(tensor::kFloat32);
                for (int i = 0; i < slots * outputs; ++i)
                    if (std::bit_cast<std::uint32_t>(actual.data_ptr<float>()[i]) !=
                        std::bit_cast<std::uint32_t>(expected.data_ptr<float>()[i])) {
                        std::ostringstream message;
                        message << "TQ resident tail changed FP32 arithmetic: K=" << columns << " stored=" << stored
                                << " scale_mode=" << scale_mode << " dtype=" << type << " slot=" << i / outputs
                                << " bits=" << 1 + ((fixture.descriptors[i % outputs] >> 32) & 7)
                                << " actual=" << actual.data_ptr<float>()[i]
                                << " expected=" << expected.data_ptr<float>()[i];
                        throw std::runtime_error(message.str());
                    }
                ++cases;
            }
        }
    std::cout << "TQ resident V4 tail: bits1..8, F16/BF16/F32, column/group scales, short/full rings, inactive slots "
              << cases << " exact cases PASS\n";
    verify_column_scale_alignment();
    verify_factored_fp16_edges();
    verify_indexed_down_jobs();
}
} // namespace tyloi::cuda::test
