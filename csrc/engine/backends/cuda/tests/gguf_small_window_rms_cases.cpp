#include "gguf_projection_cases.h"
#include "gguf_storage_fixture.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/kernels/projection/gguf/quad/storage.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/projection/prefill.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/ops/ops.h"

#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gg = tyloi::cuda::gguf;
using tyloi::encoding::GgmlQuantizedTensor;
using tyloi::tensor::DenseTensor;
using tyloi::tensor::Tensor;

namespace {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
void same(const tyloi::tensor::DenseTensor& actual, const tyloi::tensor::DenseTensor& expected, const char* message) {
    auto a = actual.cpu(), e = expected.cpu();
    require(a.sizes() == e.sizes() && a.scalar_type() == e.scalar_type() && a.nbytes() == e.nbytes(), message);
    require(!a.nbytes() || std::memcmp(a.data_ptr(), e.data_ptr(), a.nbytes()) == 0, message);
}
tyloi::tensor::DenseTensor values(std::vector<std::int64_t> shape, tyloi::tensor::ScalarType dtype, float phase = 0) {
    auto host = tyloi::cuda::empty(
        shape, tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
    for (std::int64_t i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = std::sin(float(i) * .127f + phase) * 1.7f;
    return host.to(dtype).to(tyloi::tensor::kCUDA);
}
} // namespace

void same_packets(const gg::ProjectionInput& actual, const gg::ProjectionInput& expected) {
    require(actual.native.defined() == expected.native.defined(), "RMS group allocated the wrong native packet");
    require(actual.interleaved.defined() == expected.interleaved.defined(),
            "RMS group allocated the wrong position-major packet");
    if (expected.native.defined())
        same(actual.native, expected.native, "RMS group native packet differs");
    if (expected.interleaved.defined())
        same(actual.interleaved, expected.interleaved, "RMS group position-major packet differs");
}
gg::ProjectionInput residual_rms_packet(const std::vector<tyloi::encoding::GgmlQuantizedTensor>& weights,
                                        const tyloi::tensor::DenseTensor& residual,
                                        const tyloi::tensor::DenseTensor& projection,
                                        const tyloi::tensor::DenseTensor& norm, double offset,
                                        tyloi::tensor::DenseTensor& sum, tyloi::tensor::DenseTensor& normalized) {
    const auto rows = residual.size(0), width = residual.size(1);
    const auto input_uses_interleaved = [&](const auto& weight) { return gg::position_major_q8(weight, rows); };
    const bool interleaved = std::any_of(weights.begin(), weights.end(), input_uses_interleaved);
    const bool native = !std::all_of(weights.begin(), weights.end(), input_uses_interleaved);
    const bool aligned = gg::m1_aligned(weights, rows);
    const auto options = residual.options().dtype(tyloi::tensor::kUInt8);
    auto contiguous =
        native ? tyloi::cuda::empty({int64_t(rows * gg::q8_row_bytes(width))}, options) : tyloi::tensor::DenseTensor{};
    auto positions = interleaved ? tyloi::cuda::empty({int64_t(gg::interleaved_activation_bytes(rows, width))}, options)
                                 : tyloi::tensor::DenseTensor{};
    sum = tyloi::cuda::empty_like(residual);
    normalized = tyloi::cuda::empty_like(residual);
    const auto stream = tyloi::cuda::current_stream().stream();
    const bool f32 = projection.scalar_type() == tyloi::tensor::kFloat32;
    if (interleaved)
        gg::quantize_acc_rms_input_interleaved(residual.data_ptr(), projection.data_ptr(), f32, norm.data_ptr<float>(),
                                               rows, width, 1e-5, offset, sum.data_ptr(), normalized.data_ptr(),
                                               positions.data_ptr(),
                                               contiguous.defined() ? contiguous.data_ptr() : nullptr, stream);
    else {
        const auto quantize = aligned ? gg::quantize_acc_rms_input_m1_aligned : gg::quantize_acc_rms_input;
        quantize(residual.data_ptr(), projection.data_ptr(), f32, norm.data_ptr<float>(), rows, width, 1e-5, offset,
                 sum.data_ptr(), normalized.data_ptr(), contiguous.data_ptr(), stream);
    }
    return {std::move(contiguous),
            std::move(positions),
            {},
            residual.sizes().vec(),
            rows,
            tyloi::tensor::kFloat16,
            aligned};
}

void small_window_rms_checks() {
    using namespace tyloi;
    namespace cuda = tyloi::cuda;
    const auto stream = mfq_get_current_cuda_stream(0);
    int packets = 0, projections = 0;
    for (int rows : {2, 3, 4})
        for (int width : {32, 256, 2016, 2048, 4096, 5120, 17408})
            for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32})
                for (float offset : {0.f, 1.f})
                    for (bool native : {false, true}) {
                        auto input = values({rows, width}, dtype), norm = values({width}, tyloi::tensor::kFloat32, .8f);
                        input.narrow(0, 0, 1).fill_(0);
                        auto expected_norm = rms_norm_offset_cuda(input, norm, 1e-5, offset);
                        auto expected = cuda::empty({int64_t(gg::interleaved_activation_bytes(rows, width))},
                                                    input.options().dtype(tyloi::tensor::kUInt8));
                        auto expected_native =
                            cuda::empty({int64_t(rows * gg::q8_row_bytes(width))}, expected.options());
                        auto storage = cuda::empty({expected.numel() + 32}, expected.options());
                        storage.fill_(165);
                        auto actual = storage.narrow(0, 16, expected.numel());
                        auto actual_native = cuda::empty_like(expected_native),
                             actual_norm = cuda::empty_like(expected_norm);
                        gg::quantize_input_interleaved(expected_norm.data_ptr(), false, rows, width,
                                                       expected.data_ptr(), expected_native.data_ptr(),
                                                       stream.stream());
                        gg::quantize_rms_input_interleaved(
                            input.data_ptr(), dtype == tyloi::tensor::kFloat16, norm.data_ptr<float>(), rows, width,
                            1e-5, offset, actual_norm.data_ptr<float>(), actual.data_ptr(),
                            native ? actual_native.data_ptr() : nullptr, stream.stream());
                        same(actual_norm, expected_norm,
                             "position-major RMS changed normalization reduction or output");
                        same(actual, expected, "position-major RMS packet differs");
                        if (native)
                            same(actual_native, expected_native, "dual-output RMS native packet differs");
                        auto sentry = storage.cpu();
                        for (int i = 0; i < 16; ++i)
                            require(sentry.data_ptr<uint8_t>()[i] == 165 &&
                                        sentry.data_ptr<uint8_t>()[sentry.numel() - 16 + i] == 165,
                                    "RMS packet overwrote guard bytes");
                        ++packets;

                        auto residual = values({rows, width}, tyloi::tensor::kFloat16, .3f),
                             projection = values({rows, width}, dtype, .6f);
                        const auto reference = acc_rms_norm_f16_cuda(residual, projection, norm, 1e-5, offset);
                        auto summed = cuda::empty_like(residual), normalized = cuda::empty_like(residual);
                        gg::quantize_input_interleaved(reference[1].data_ptr(), true, rows, width, expected.data_ptr(),
                                                       expected_native.data_ptr(), stream.stream());
                        gg::quantize_acc_rms_input_interleaved(
                            residual.data_ptr(), projection.data_ptr(), dtype == tyloi::tensor::kFloat32,
                            norm.data_ptr<float>(), rows, width, 1e-5, offset, summed.data_ptr(), normalized.data_ptr(),
                            actual.data_ptr(), native ? actual_native.data_ptr() : nullptr, stream.stream());
                        same(summed, reference[0], "position-major residual/RMS changed the residual rounding");
                        try {
                            same(normalized, reference[1],
                                 "position-major residual/RMS changed normalization rounding");
                        } catch (...) {
                            std::cerr << "rows=" << rows << " width=" << width
                                      << " projection_float=" << (dtype == tyloi::tensor::kFloat32)
                                      << " offset=" << offset << " native=" << native << std::endl;
                            throw;
                        }
                        same(actual, expected, "position-major residual/RMS packet differs");
                        if (native)
                            same(actual_native, expected_native, "dual-output residual/RMS native packet differs");
                        ++packets;
                    }
    // A contiguous float view need not satisfy the standalone norm's float2
    // alignment. Its scalar reduction must keep the same rounded FP16 output.
    for (int width : {2048, 5120, 17408})
        for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32}) {
            const int rows = 3;
            auto norm = values({width + 1}, tyloi::tensor::kFloat32, .8f).narrow(0, 1, width);
            auto residual = values({rows, width}, tyloi::tensor::kFloat16, .3f),
                 projection = values({rows, width}, dtype, .6f);
            const auto reference = acc_rms_norm_f16_cuda(residual, projection, norm, 1e-5, 0);
            auto sum = cuda::empty_like(residual), normalized = cuda::empty_like(residual);
            auto packet = cuda::empty({int64_t(gg::interleaved_activation_bytes(rows, width))},
                                      residual.options().dtype(tyloi::tensor::kUInt8));
            gg::quantize_acc_rms_input_interleaved(residual.data_ptr(), projection.data_ptr(),
                                                   dtype == tyloi::tensor::kFloat32, norm.data_ptr<float>(), rows,
                                                   width, 1e-5, 0, sum.data_ptr(), normalized.data_ptr(),
                                                   packet.data_ptr(), nullptr, stream.stream());
            same(sum, reference[0], "unaligned norm view changed residual rounding");
            same(normalized, reference[1], "unaligned norm view selected the wrong RMS reduction");
            ++packets;
        }
    for (const auto& types : std::vector<std::vector<ggml_type>>{{GGML_TYPE_IQ3_XXS},
                                                                 {GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS},
                                                                 {GGML_TYPE_IQ3_XXS, GGML_TYPE_Q8_0},
                                                                 {GGML_TYPE_IQ4_XS, GGML_TYPE_IQ1_S},
                                                                 {GGML_TYPE_Q8_0}}) {
        const int width = 512, out = 36;
        std::vector<tyloi::encoding::GgmlQuantizedTensor> weights;
        std::vector<tyloi::tensor::Tensor> group;
        for (auto type : types) {
            weights.push_back(gguf_storage_test::packed_weight(
                type, out, width, gguf_storage_test::fixture_image(type, out, width), true));
            group.emplace_back(std::make_shared<tyloi::encoding::GgmlQuantizedTensor>(weights.back()));
        }
        auto corrected = weights;
        corrected.front().correction.emplace();
        for (int rows : {1, 2, 3, 4, 5, 32})
            for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32})
                for (float offset : {0.f, 1.f}) {
                    auto input = values({rows, width}, dtype), norm = values({width}, tyloi::tensor::kFloat32, .8f);
                    tyloi::tensor::DenseTensor normalized;
                    const auto actual = gg::prepare_rms_input(weights, input, norm, 1e-5, offset, normalized);
                    require(!actual.shape.empty(), "RMS group fusion was skipped");
                    auto expected_norm = rms_norm_offset_cuda(input, norm, 1e-5, offset);
                    same(normalized, expected_norm, "RMS group normalization differs");
                    const auto reference = gg::prepare_input(weights, expected_norm);
                    same_packets(actual, reference);
                    tyloi::tensor::DenseTensor rejected;
                    require(gg::prepare_rms_input(corrected, input, norm, 1e-5, offset, rejected).shape.empty() &&
                                !rejected.defined(),
                            "RMS fusion bypassed an original-input row correction");
                    const auto correction_input = gg::prepare_input(corrected, expected_norm);
                    require(correction_input.original.defined(), "GGUF prepared projection dropped correction input");
                    same(correction_input.original, expected_norm,
                         "GGUF row correction received the wrong normalization");
                    tyloi::tensor::Tensor normalized_group;
                    const auto outputs = ops::project_group_rms(input, norm, group, 1e-5, offset, normalized_group);
                    require(outputs.size() == weights.size() && normalized_group.defined(),
                            "RMS production dispatch was skipped");
                    same(normalized_group.dense(), expected_norm, "RMS production dispatch changed its normalization");
                    const auto expected_outputs = gg::project_input(reference, weights);
                    for (size_t i = 0; i < outputs.size(); ++i) {
                        same(outputs[i].dense(), expected_outputs[i], "RMS group projection differs");
                        ++projections;
                    }
                    auto residual = values({rows, width}, tyloi::tensor::kFloat16, .4f),
                         projection = values({rows, width}, dtype, .6f);
                    tyloi::tensor::DenseTensor sum, acc_norm;
                    const auto acc = residual_rms_packet(weights, residual, projection, norm, offset, sum, acc_norm);
                    const auto expected_acc = acc_rms_norm_f16_cuda(residual, projection, norm, 1e-5, offset);
                    same(sum, expected_acc[0], "residual/RMS group sum differs");
                    same(acc_norm, expected_acc[1], "residual/RMS group normalization differs");
                    const auto acc_reference = gg::prepare_input(weights, expected_acc[1]);
                    same_packets(acc, acc_reference);
                    tyloi::tensor::DenseTensor production_sum;
                    const auto production_acc =
                        gg::prepare_acc_rms_input(weights, residual, projection, norm, 1e-5, offset, production_sum);
                    require(!production_acc.shape.empty(), "production residual/RMS group fusion was skipped");
                    same(production_sum, expected_acc[0], "production residual/RMS group sum differs");
                    same_packets(production_acc, acc_reference);
                    require(gg::prepare_acc_rms_input(corrected, residual, projection, norm, 1e-5, offset, rejected)
                                    .shape.empty() &&
                                !rejected.defined(),
                            "residual/RMS fusion bypassed an original-input row correction");
                    const auto acc_outputs = gg::project_input(production_acc, weights),
                               expected_acc_outputs = gg::project_input(acc_reference, weights);
                    for (size_t i = 0; i < acc_outputs.size(); ++i) {
                        same(acc_outputs[i], expected_acc_outputs[i], "residual/RMS group projection differs");
                        ++projections;
                    }
                    if (rows == 3 && dtype == tyloi::tensor::kFloat16 && offset == 0 && types.size() == 2) {
                        for (bool with_residual : {false, true}) {
                            const auto run = [&] {
                                if (with_residual) {
                                    tyloi::tensor::DenseTensor sum;
                                    const auto packet = gg::prepare_acc_rms_input(weights, residual, projection, norm,
                                                                                  1e-5, offset, sum);
                                    require(!packet.shape.empty(), "captured residual/RMS group did not dispatch");
                                    return gg::project_input(packet, weights);
                                }
                                tyloi::tensor::Tensor n;
                                const auto output = ops::project_group_rms(input, norm, group, 1e-5, offset, n);
                                require(output.size() == weights.size(), "captured RMS group did not dispatch");
                                std::vector<tyloi::tensor::DenseTensor> dense;
                                for (const auto& tensor : output)
                                    dense.push_back(tensor.dense());
                                return dense;
                            };
                            tyloi::cuda::Graph graph;
                            graph.prepare_memory();
                            {
                                auto warm = run();
                            }
                            graph.capture_begin();
                            auto captured = run();
                            graph.capture_end();
                            for (int iteration = 0; iteration < 3; ++iteration) {
                                input.copy_(values({rows, width}, dtype, float(iteration) * .3f));
                                projection.copy_(values({rows, width}, dtype, float(iteration) * .4f));
                                graph.replay();
                                auto expected = with_residual
                                                    ? acc_rms_norm_f16_cuda(residual, projection, norm, 1e-5, offset)[1]
                                                    : rms_norm_offset_cuda(input, norm, 1e-5, offset);
                                const auto packet = gg::prepare_input(weights, expected);
                                const auto outputs = gg::project_input(packet, weights);
                                for (size_t i = 0; i < outputs.size(); ++i)
                                    same(captured[i], outputs[i], "changing-input mixed RMS Graph replay differs");
                            }
                        }
                    }
                }
    }
    auto input = values({2, 32}, tyloi::tensor::kFloat32), norm = values({32}, tyloi::tensor::kFloat32),
         output = cuda::empty({2048}, input.options().dtype(tyloi::tensor::kUInt8));
    bool invalid = false;
    try {
        gg::quantize_rms_input_interleaved(input.data_ptr(), false, norm.data_ptr<float>(), 2, 32, 1e-5, 0,
                                           input.data_ptr<float>(), output.data_ptr(), nullptr, stream.stream());
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    require(invalid, "replicated RMS accepted an aliased input/output");
    std::cout << "Small-window RMS dual-layout PASS packets=" << packets << " exact_projections=" << projections
              << "; native/position-major/mixed layouts, correction input and changing-input Graph replay PASS"
              << std::endl;
}
