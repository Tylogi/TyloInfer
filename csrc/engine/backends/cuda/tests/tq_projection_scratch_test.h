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

// Exercise exact parallel arithmetic and retry under an allocator budget
// where the preferred decoded wave cannot fit but the original 8 MiB can.
inline void verify_tq_parallel_prefill_budget() {
    struct Setting {
        const char* name;
        std::optional<std::string> previous;
        ~Setting() {
            if (previous)
                env_set(name, previous->c_str());
            else
                env_clear(name);
        }
    } tensorcore{"TYLOINFER_PREFILL_TENSORCORE", env_value("TYLOINFER_PREFILL_TENSORCORE")},
        parallel{"TYLOINFER_TQ_PARALLEL_PREFILL", env_value("TYLOINFER_TQ_PARALLEL_PREFILL")};
    env_set(tensorcore.name, "0");
    env_set(parallel.name, "0");
    constexpr std::size_t mib = 1ull << 20;
    constexpr int tokens = 128, columns = 4096, outputs = 2048;
    const Device device{kCUDA, mfq_current_cuda_device()};
    const auto context = default_context(device.index);
    const auto stream = current_stream(device.index);
    const auto options = TensorOptions{}.device(device).dtype(kFloat32);
    for (const bool column_scales : {false, true}) {
        TqGemmResources resources(device.index);
        ::tyloi::test::packed_tq::Fixture fixture(outputs, columns, column_scales, 6, 193);
        for (auto& descriptor : fixture.descriptors)
            descriptor =
                (descriptor & ~(std::uint64_t(0xffff) << 40)) | (std::uint64_t(ggml_fp32_to_fp16(.125f)) << 40);
        const auto weight = to_device_tq(fixture.wire(), columns, device.index);
        auto host = empty({tokens, columns}, options.device(kCPU));
        for (int i = 0; i < tokens * columns; ++i)
            host.data_ptr<float>()[i] = float((i * 37 + i / columns * 101) % 2039 - 1019) / 997.f;
        const auto input = host.to(device);
        env_set(parallel.name, "0");
        const auto expected = tq::project(weight, &resources.blas(), input, &resources).cpu().contiguous();
        env_set(parallel.name, "1");
        const auto expanded = tq::project(weight, &resources.blas(), input, &resources).cpu().contiguous();
        if (expanded.nbytes() != expected.nbytes() ||
            std::memcmp(expanded.data_ptr(), expected.data_ptr(), expected.nbytes()))
            throw std::runtime_error("parallel TQ preferred workspace changed exact baseline output bytes");
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
        const auto minimum_only = [&](TqGemmResources* owner, bool grouped, const char* label) {
            // Raise live bytes above the historical high-water mark, so a
            // hidden preferred allocation cannot be masked by earlier tests.
            const auto stats = context->memory_stats();
            const auto anchor_bytes = stats.peak - stats.allocated + mib;
            const auto anchor = empty({static_cast<std::int64_t>(anchor_bytes)}, options.dtype(kUInt8));
            const auto before = context->memory_stats().allocated;
            const auto value = grouped
                                   ? tq::groupwise(weight, &resources.blas(), input.reshape({tokens, 1, columns}), 1)
                                   : tq::project(weight, &resources.blas(), input, owner);
            const auto peak = context->memory_stats().peak;
            const auto maximum = before + 8 * mib + tokens * outputs * sizeof(float) + 65536;
            if (peak > maximum)
                throw std::runtime_error(std::string(label) + " retained optional workspace");
            const auto host_value = value.cpu().contiguous();
            if (std::memcmp(host_value.data_ptr(), expected.data_ptr(), expected.nbytes()))
                throw std::runtime_error(std::string(label) + " changed original arithmetic");
        };
        minimum_only(nullptr, false, "TQ missing owner");
        TqGemmResources unavailable(device.index);
        unavailable.disable_parallel_prefill();
        minimum_only(&unavailable, false, "TQ disabled pool");
        minimum_only(nullptr, true, "TQ grouped fallback");
        context->reclaim_idle_memory();
        constexpr std::size_t allowance = 20 * mib;
        std::vector<DenseTensor> occupied;
        for (int attempt = 0; context->reusable_workspace_bytes() > allowance && attempt < 8; ++attempt) {
            const auto idle = context->reusable_workspace_bytes();
            occupied.push_back(empty({static_cast<std::int64_t>(idle - allowance / 2)}, options.dtype(kUInt8)));
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
        }
        const auto reusable = context->reusable_workspace_bytes();
        if (reusable > allowance)
            throw std::runtime_error("TQ workspace pressure fixture retained excess idle memory");
        const auto limit = context->memory_stats().limit;
        const auto live = std::max(context->resident_memory_usage(), context->memory_stats().allocated);
        try {
            context->set_memory_limit(live + allowance - reusable);
            bool rejected = false;
            try {
                auto impossible = empty({64 * std::int64_t(mib)}, options.dtype(kUInt8));
            } catch (const ResourceExhausted&) {
                rejected = true;
                (void)cudaGetLastError();
            }
            if (!rejected)
                throw std::runtime_error("TQ pressure fixture did not reject the preferred allocation");
            const auto fallback = tq::project(weight, &resources.blas(), input, &resources).cpu().contiguous();
            if (fallback.nbytes() != expected.nbytes() ||
                std::memcmp(fallback.data_ptr(), expected.data_ptr(), expected.nbytes()))
                throw std::runtime_error("TQ minimum-workspace fallback changed exact baseline output bytes");
            context->set_memory_limit(limit);
        } catch (...) {
            context->set_memory_limit(limit);
            throw;
        }
        std::cout << "TQ parallel workspace column_scales=" << column_scales
                  << " exact preferred, minimum-only missing/disabled/grouped owners, "
                     "allocation rejection + bit-exact minimum retry PASS\n";
    }
}

inline void verify_tq_parallel_prefill() {
    struct Setting {
        const char* name;
        std::optional<std::string> previous;
        ~Setting() {
            if (previous)
                env_set(name, previous->c_str());
            else
                env_clear(name);
        }
    } tensorcore{"TYLOINFER_PREFILL_TENSORCORE", env_value("TYLOINFER_PREFILL_TENSORCORE")},
        parallel{"TYLOINFER_TQ_PARALLEL_PREFILL", env_value("TYLOINFER_TQ_PARALLEL_PREFILL")};
    env_set(tensorcore.name, "0");
    const Device device{kCUDA, mfq_current_cuda_device()};
    const auto options = TensorOptions{}.device(device).dtype(kFloat32);
    const auto stream = current_stream(device.index);
    const auto exact = [](const DenseTensor& value, const DenseTensor& expected, const char* label) {
        const auto host = value.cpu().contiguous();
        if (host.nbytes() != expected.nbytes() || std::memcmp(host.data_ptr(), expected.data_ptr(), host.nbytes()))
            throw std::runtime_error(label);
    };
    // Destroying each execution owner below also exercises worker/handle/event
    // cleanup after eager, bias, partial-tile and graph-fallback work.
    struct Shape {
        int outputs, columns, tokens;
    };
    for (const bool columns : {false, true}) {
        TqGemmResources resources(device.index);
        // RTRELL06 compact storage permits column scales only (TqLayout).
        // The column-scaled K4320 case has old tile485: 485*4320*4 =
        // 8,380,800 bytes, 128 mod256, and exercises alignment fallback.
        for (const auto shape : {Shape{8192, 2048, 128}, Shape{2048, 4096, 129}, Shape{2179, 4320, 128}}) {
            if (!columns && shape.columns == 4320)
                continue;
            ::tyloi::test::packed_tq::Fixture fixture(shape.outputs, (shape.columns + 31) / 32 * 32, columns, 6, 193);
            for (auto& descriptor : fixture.descriptors)
                descriptor =
                    (descriptor & ~(std::uint64_t(0xffff) << 40)) | (std::uint64_t(ggml_fp32_to_fp16(.125f)) << 40);
            const auto weight = to_device_tq(fixture.wire(), shape.columns, device.index);
            auto host = empty({shape.tokens, shape.columns}, options.device(kCPU));
            for (int i = 0; i < shape.tokens * shape.columns; ++i)
                host.data_ptr<float>()[i] = float((i * 37 + i / shape.columns * 101) % 2039 - 1019) / 997.f;
            const auto input = host.to(device);
            env_set(parallel.name, "0");
            const auto expected = tq::project(weight, &resources.blas(), input, &resources).cpu().contiguous();
            env_clear(parallel.name); // Exercise the production default.
            exact(tq::project(weight, &resources.blas(), input, &resources), expected,
                  "TQ parallel prefill differs from original arithmetic");
            exact(tq::project(weight, &resources.blas(), input), expected,
                  "TQ parallel prefill missing-owner fallback changed arithmetic");
            exact(tq::groupwise(weight, &resources.blas(), input.reshape({shape.tokens, 1, shape.columns}), 1),
                  expected, "TQ parallel setting changed groupwise fallback arithmetic");
            const auto pool = resources.parallel_prefill();
            if (!pool)
                throw std::runtime_error("TQ parallel test could not create worker resources");
            auto scratch = empty({64ll << 20}, options.dtype(kUInt8));
            auto reference = empty({shape.tokens, shape.outputs}, options);
            auto actual = empty_like(reference);
            auto bias = empty({shape.outputs}, options.device(kCPU));
            for (int row = 0; row < shape.outputs; ++row)
                bias.data_ptr<float>()[row] = float(row % 17 - 8) / 32;
            bias = bias.to(device);
            auto view = tq::view(weight);
            view.bias = bias.data_ptr<float>();
            if (mfq_tq_float_gemm(view, input.data_ptr(), reference.data_ptr(), shape.tokens, 1, 2, scratch.data_ptr(),
                                  8ull << 20, resources.blas().get(), stream.stream()))
                throw std::runtime_error("TQ serial bias test launch failed");
            const auto biased = reference.cpu().contiguous();
            const auto old_tile = std::min(shape.outputs, int((8ull << 20) / (shape.columns * sizeof(float))));
            const bool aligned_tiles = (std::size_t(old_tile) * shape.columns * sizeof(float)) % 256 == 0;
            if (shape.columns == 4320 && (old_tile != 485 || aligned_tiles))
                throw std::runtime_error("TQ compact fixture no longer exercises alignment fallback");
            if (aligned_tiles) {
                std::lock_guard<std::mutex> lease(pool->mutex);
                if (mfq_tq_float_gemm_parallel(view, input.data_ptr<float>(), actual.data_ptr<float>(), shape.tokens,
                                               scratch.data_ptr(), scratch.nbytes(), 8, pool->handles.data(),
                                               pool->streams.data(), pool->ready, pool->done.data(), stream.stream()))
                    throw std::runtime_error("TQ parallel bias test launch failed");
                exact(actual, biased, "TQ parallel prefill bias changed arithmetic");
            }
            // Unaligned compact widths are covered above through the actual
            // project entry point, which must select the original serial path.
            if (!columns && shape.outputs == 8192) {
                DenseTensor after_owner;
                {
                    TqGemmResources temporary(device.index);
                    after_owner = tq::project(weight, &temporary.blas(), input, &temporary);
                    // No synchronization or CPU read before destruction: the
                    // owner must drain workers while output storage survives.
                }
                exact(after_owner, expected, "TQ parallel owner destruction lost pending work");
                auto mailbox = empty_like(reference);
                DecodeWindow window(stream.stream());
                auto capture = window.begin_capture();
                while (capture->next()) {
                    bool warm;
                    try {
                        mailbox.copy_(tq::project(weight, &resources.blas(), input, &resources));
                        warm = capture->finish();
                    } catch (...) {
                        if (!capture->retry(std::current_exception()))
                            throw;
                        warm = true;
                    }
                    if (warm) {
                        capture->pause();
                        capture->resume();
                    }
                }
                capture->complete();
                capture.reset();
                if (!window.valid())
                    throw std::runtime_error("TQ parallel fallback graph capture failed");
                window.run();
                exact(mailbox, expected, "TQ parallel graph fallback changed original arithmetic");
            }
            std::cout << "TQ parallel prefill N=" << shape.outputs << " K=" << shape.columns << " M=" << shape.tokens
                      << " columns=" << columns << " aligned_parallel=" << aligned_tiles
                      << " exact eager, aligned bias, missing-owner and grouped fallback PASS\n";
        }
    }
}

namespace tq_small_output_detail {

inline void exact(const DenseTensor& actual, const DenseTensor& expected, const std::string& label) {
    if (actual.sizes() != expected.sizes() || actual.scalar_type() != expected.scalar_type())
        throw std::runtime_error(label + ": shape/dtype differs from independent M=1 projections");
    const auto a = actual.contiguous().cpu(), b = expected.contiguous().cpu();
    if (std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()))
        throw std::runtime_error(label + ": bytes differ from independent M=1 projections");
}

inline DenseTensor input(int samples, ScalarType type, int phase, Device device, int width) {
    auto host = cuda::empty({samples, width}, TensorOptions{}.device(kCPU).dtype(kFloat32));
    for (int row = 0; row < samples; ++row)
        for (int column = 0; column < width; ++column) {
            // Unequal amplitudes inside every 16-value Q8 group expose lossy
            // activation packing; phase changes also exercise captured inputs.
            const auto value = float((column * 37 + row * 101 + phase * 53) % 2039 - 1019) / 511.f;
            const auto gain = column % 16 == (row + phase) % 16 ? 2.125f : .375f;
            host.data_ptr<float>()[row * width + column] = value * gain + .00013f * (phase + row);
        }
    return host.to(type).to(device);
}

inline encoding::TqTensor weight(int outputs, bool columns, Device device, int width) {
    using Fixture = ::tyloi::test::packed_tq::Fixture;
    Fixture fixture(outputs, width, columns, 10, 931 + outputs);
    fixture.words.clear();
    // The shared fixture cycles 1..8 bits across rows. Select its eighth
    // row from distinct seeds so every injection output is genuinely TQ8.
    for (int row = 0; row < outputs; ++row) {
        const Fixture source(8, width, columns, 10, 193 + 41 * row);
        const auto descriptor = source.descriptors[7];
        const auto offset = std::uint32_t(descriptor);
        const auto anchor = std::uint64_t(ggml_fp32_to_fp16(float(row + 1) / 97.f));
        fixture.descriptors[row] = std::uint64_t(fixture.words.size()) | (std::uint64_t(7) << 32) | (anchor << 40);
        fixture.words.insert(fixture.words.end(), source.words.begin() + offset,
                             source.words.begin() + offset + width * 8 / 32);
    }
    return to_device_tq(fixture.wire(), width, device.index);
}

inline DenseTensor singleton(const encoding::TqTensor& weight, const DenseTensor& input) {
    std::vector<DenseTensor> rows;
    for (std::int64_t row = 0; row < input.size(0); ++row)
        rows.push_back(tq::project(weight, nullptr, input.narrow(0, row, 1)));
    return cuda::cat(rows, 0).contiguous();
}

inline void downstream(const DenseTensor& actual, const DenseTensor& expected, const std::string& label) {
    const auto streams = actual.size(-1), samples = actual.size(0);
    const auto gate = mfq_qwen4_exp::gated_residual_injection(actual, streams);
    const auto reference_gate = mfq_qwen4_exp::gated_residual_injection(expected, streams);
    exact(gate, reference_gate, label + " gate");
    // Preserve the real branch's FP16 rounding while also testing F32 gates.
    const auto options = actual.options().dtype(kFloat16);
    auto branch = cuda::full({samples, 37}, .173f, options);
    auto residual = cuda::full({samples, streams * 37}, -.031f, options);
    exact(mfq_qwen4_exp::gated_residual_post(branch, residual, gate, streams),
          mfq_qwen4_exp::gated_residual_post(branch, residual, reference_gate, streams), label + " post");
}

} // namespace tq_small_output_detail

// Call after installing the CUDA Executor scope. Kept separate from the
// scratch-only checks, which run before CUDA availability is established.
inline void verify_tq_small_output_rows() {
    using namespace tq_small_output_detail;
    const Device device{kCUDA, mfq_current_cuda_device()};
    int cases = 0, replay_cases = 0, legacy_q8_differences = 0;
    for (const int width : {2048, 8192})
        for (const bool column_scales : {false, true})
            for (const int outputs : {1, 4}) {
                const auto matrix = weight(outputs, column_scales, device, width);
                for (const auto type : {kFloat16, kBFloat16, kFloat32}) {
                    // Reproduce the old M=2..4 implementation explicitly, even after
                    // its adapter dispatch is fixed. This prevents a vacuous fixture.
                    if (type != kBFloat16) {
                        const auto witness = input(2, type, 0, device, width);
                        const auto baseline = singleton(matrix, witness);
                        auto legacy = cuda::empty_like(baseline);
                        auto scratch = cuda::empty({2 * width * 3 / 2}, witness.options().dtype(kUInt8));
                        const auto status = mfq_tq_q8_tokens(tq::view(matrix), witness.data_ptr(), legacy.data_ptr(), 2,
                                                             1, type == kFloat16 ? 0 : 2, scratch.data_ptr(),
                                                             scratch.nbytes(), mfq_current_cuda_stream());
                        if (status)
                            throw std::runtime_error("legacy small-output Q8 witness launch failed: " +
                                                     std::to_string(status));
                        const auto old_values = legacy.cpu(), single_values = baseline.cpu();
                        if (std::memcmp(old_values.data_ptr(), single_values.data_ptr(), old_values.nbytes()))
                            ++legacy_q8_differences;
                    }

                    for (const int samples : {1, 2, 3, 4, 5, 6, 7, 8}) {
                        const auto label = std::string("TQ8 small-output N=") + std::to_string(outputs) +
                                           " K=" + std::to_string(width) + " M=" + std::to_string(samples) +
                                           (type == kFloat16    ? " F16"
                                            : type == kBFloat16 ? " BF16"
                                                                : " F32") +
                                           (column_scales ? " column-scales" : " group-scales");
                        auto source = input(samples, type, 0, device, width);
                        auto expected = singleton(matrix, source);
                        auto actual = tq::project(matrix, nullptr, source);
                        exact(actual, expected, label);
                        downstream(actual, expected, label);
                        ++cases;
                        if (samples == 1)
                            continue;

                        auto mailbox = cuda::empty_like(actual);
                        DecodeWindow window(mfq_current_cuda_stream());
                        auto capture = window.begin_capture();
                        while (capture->next()) {
                            bool warm;
                            try {
                                mailbox.copy_(tq::project(matrix, nullptr, source));
                                warm = capture->finish();
                            } catch (...) {
                                if (!capture->retry(std::current_exception()))
                                    throw;
                                warm = true;
                            }
                            if (warm) {
                                capture->pause();
                                capture->resume();
                            }
                        }
                        capture->complete();
                        capture.reset();
                        if (!window.valid())
                            throw std::runtime_error(label + ": graph capture failed");
                        for (const int phase : {1, 2}) {
                            source.copy_(input(samples, type, phase, device, width));
                            expected = singleton(matrix, source);
                            window.run();
                            exact(mailbox, expected, label + " changed graph");
                            downstream(mailbox, expected, label + " changed graph");
                            ++replay_cases;
                        }
                    }
                }
            }
    if (!legacy_q8_differences)
        throw std::runtime_error("small-output fixtures did not expose the old Q8 dispatch error");
    std::cout << "TQ8 small-output F16/BF16/F32 M=1..8: " << cases << " exact projections/gates/posts, " << replay_cases
              << " changed graph replays; legacy Q8 differs in " << legacy_q8_differences << "/16 witnesses PASS\n";
}

} // namespace tyloi::cuda::test
