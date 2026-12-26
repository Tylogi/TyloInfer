#pragma once

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/kernels/projection/gguf/quad/storage.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/projection/prefill.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/weights/encoding/gguf_quant.h"
#include "components/ggml/src/ggml-quants.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gguf_projection_precision_test {
namespace gg = tyloi::cuda::gguf;
using namespace tyloi;

inline void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

class Environment {
    const char* name_;
    std::string saved_;
    bool existed_ = false;

  public:
    explicit Environment(const char* name) : name_(name) {
        if (const auto* value = cuda::env_lookup(name_)) {
            saved_ = value;
            existed_ = true;
        }
        set(nullptr);
    }
    ~Environment() { set(existed_ ? saved_.c_str() : nullptr); }
    void set(const char* value) const {
#ifdef _WIN32
        _putenv_s(name_, value ? value : "");
#else
        if (value)
            setenv(name_, value, 1);
        else
            unsetenv(name_);
#endif
    }
};

inline void check_tensorcore_setting() {
    Environment shared("TYLOINFER_PREFILL_TENSORCORE");
    Environment legacy("TYLOINFER_GGUF_PREFILL_TENSORCORE");
    const auto check = [](const char* expected) {
        const auto* actual = cuda::prefill_tensorcore_setting();
        require(expected ? actual && std::strcmp(actual, expected) == 0 : !actual,
                "unexpected prefill Tensor Core setting");
    };
    check(nullptr);
    legacy.set("0");
    check("0");
    shared.set("1");
    check("1");
    legacy.set("1");
    shared.set("0");
    check("0");
    shared.set("auto");
    check("auto");
}

inline TensorOptions host_options() { return TensorOptions{}.device(kCPU).dtype(kFloat32); }

inline DenseTensor fixture_image(ggml_type format, int rows, int columns, bool large_q4_scale = false) {
    const auto stride = gguf::row_bytes(format, columns);
    auto image = cuda::empty({static_cast<int64_t>(rows * stride)}, host_options().dtype(kUInt8));
    auto* bytes = image.data_ptr<std::uint8_t>();
    const bool compact = format >= GGML_TYPE_PTQ1_0;
    for (std::size_t i = 0; i < image.nbytes(); ++i)
        bytes[i] = compact ? std::uint8_t(i * 29 + i / 7 + 17) : std::uint8_t((i * 29 + i / 11 + 7) & 63);
    if (compact || large_q4_scale) {
        const std::uint16_t scale = large_q4_scale ? 0x7bff : 0x3000;
        const auto scale_offset = format == GGML_TYPE_PTQ1_0 ? 26 : 0;
        for (std::size_t i = 0; i < image.nbytes(); i += ggml_type_size(format))
            std::memcpy(bytes + i + scale_offset, &scale, sizeof(scale));
    }
    return image;
}

inline DenseTensor reference_rows(const DenseTensor& image, ggml_type format, int rows, int columns) {
    ggml_quantize_init(format);
    const auto* traits = ggml_get_type_traits(format);
    require(format == GGML_TYPE_Q8_K || (traits && traits->to_float), "GGUF format lacks an independent CPU decoder");
    auto decoded = cuda::empty({rows, columns}, host_options());
    const auto stride = gguf::row_bytes(format, columns);
    for (int row = 0; row < rows; ++row) {
        const auto* source = image.data_ptr<std::uint8_t>() + row * stride;
        auto* target = decoded.data_ptr<float>() + row * columns;
        if (format == GGML_TYPE_Q8_K)
            dequantize_row_q8_K(reinterpret_cast<const block_q8_K*>(source), target, columns);
        else
            traits->to_float(source, target, columns);
    }
    return decoded;
}

inline GgmlQuantizedTensor fixture_weight(const DenseTensor& image, ggml_type format, int rows, int columns,
                                          bool quad = false) {
    GgmlQuantizedTensor weight;
    weight.type = format;
    weight.out = rows;
    weight.neuron_len = columns;
    weight.row_bytes = gguf::row_bytes(format, columns);
    weight.packed = image.to(kCUDA);
    if (quad) {
        const auto stream = cuda::current_stream();
        auto packed = cuda::empty_like(weight.packed);
        gg::pack_quad_storage(format, weight.packed.data_ptr(), weight.row_bytes, rows, columns, packed.data_ptr(),
                              stream.stream());
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
        weight.packed = std::move(packed);
        weight.quad_storage_rows = rows;
    }
    return weight;
}

inline DenseTensor test_input(int rows, int columns, float scale = .1f, float frequency = .017f) {
    auto input = cuda::empty({rows, columns}, host_options());
    for (std::int64_t i = 0; i < input.numel(); ++i)
        input.data_ptr<float>()[i] = scale * std::sin(static_cast<float>(i) * frequency);
    return input;
}

inline void check_streamed_q6_rows() {
    const auto stream = cuda::current_stream();
    int l2 = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, stream.device_index()));
    for (int columns : {1024, 2048, 3072}) {
        const auto stride = gguf::row_bytes(GGML_TYPE_Q6_K, columns);
        const int rows = int(std::max(0, l2) / stride) + 3;
        const auto weight = fixture_weight(fixture_image(GGML_TYPE_Q6_K, rows, columns), GGML_TYPE_Q6_K, rows, columns);
        const auto input = test_input(1, columns).to(kCUDA);
        auto packet = cuda::empty({std::int64_t(gg::q8_row_bytes(columns))}, input.options().dtype(kUInt8));
        gg::quantize_input(input.data_ptr<float>(), 1, columns, packet.data_ptr(), stream.stream());
        for (auto type : {kFloat32, kFloat16}) {
            auto actual = cuda::empty({1, rows}, input.options().dtype(type));
            auto expected = cuda::empty_like(actual);
            gg::DenseProjection projection{weight.packed.data_ptr(), stride, rows, expected.data_ptr(), GGML_TYPE_Q6_K};
            gg::matvec_group(&projection, 1, columns, packet.data_ptr(), nullptr, 1, type == kFloat16, stream.stream());
            if (type == kFloat16)
                gg::matvec_q8_f16(GGML_TYPE_Q6_K, weight.packed.data_ptr(), stride, rows, columns, packet.data_ptr(), 1,
                                  actual.data_ptr(), stream.stream());
            else
                gg::matvec_q8(GGML_TYPE_Q6_K, weight.packed.data_ptr(), stride, rows, columns, packet.data_ptr(), 1,
                              actual.data_ptr<float>(), stream.stream());
            const auto result = actual.cpu(), reference = expected.cpu();
            require(std::memcmp(result.data_ptr(), reference.data_ptr(), result.nbytes()) == 0,
                    "streamed Q6 row tiling changed projection output");
        }
    }
    std::cout << "GGUF streamed Q6 rows, partial tiles and FP16/FP32 output PASS\n";
}

inline void run_scaled_dense_prefill() {
    constexpr int columns = 256, outputs = 7;
    for (auto format : {GGML_TYPE_Q4_0, GGML_TYPE_IQ3_S}) {
        const auto bytes = fixture_image(format, outputs, columns, format == GGML_TYPE_Q4_0);
        const auto weight = fixture_weight(bytes, format, outputs, columns);
        const auto reference = reference_rows(bytes, format, outputs, columns);
        for (int rows : {33, 79}) {
            auto input = test_input(rows, columns, .1f, .17f);
            for (int row = 0; row < rows; ++row) {
                const int exponent = std::array{90, -110, -140, 0}[row % 4];
                for (int column = 0; column < columns; ++column) {
                    auto& value = input.data_ptr<float>()[row * columns + column];
                    value = row ? std::ldexp(value, exponent) : 0.f;
                }
            }
            const auto result = gg::project(weight, input.to(kCUDA), false).cpu().contiguous();
            require(result.scalar_type() == kFloat32, "GGUF scaled prefill lost FP32 output");
            for (int row = 0; row < rows; ++row)
                for (int out = 0; out < outputs; ++out) {
                    double expected = 0, magnitude = 0;
                    for (int k = 0; k < columns; ++k) {
                        const double term = double(input.data_ptr<float>()[row * columns + k]) *
                                            reference.data_ptr<float>()[out * columns + k];
                        expected += term;
                        magnitude += std::abs(term);
                    }
                    const auto actual = result.data_ptr<float>()[row * outputs + out];
                    if (!row)
                        require(actual == 0.f, "GGUF scaled prefill changed a zero row");
                    const int exponent = std::array{90, -110, -140, 0}[row % 4];
                    require(std::isfinite(actual) &&
                                std::abs(actual - expected) <= .0015 * magnitude + std::ldexp(1e-6, exponent),
                            "GGUF scaled prefill overflowed or lost row precision");
                }
        }
    }
}

inline void run_streamed_dense_prefill() {
    constexpr int outputs = 2053, columns = 1792, rows = 79;
    const auto context = cuda::default_context(cuda::current_stream().device_index());
    struct RestoreLimit {
        std::shared_ptr<cuda::Context> context;
        std::size_t previous;
        ~RestoreLimit() { context->set_memory_limit(previous); }
    } restore{context, context->memory_stats().limit};
    for (const auto& [format, quad] : {std::pair{GGML_TYPE_Q4_0, false}, std::pair{GGML_TYPE_IQ3_S, true}})
        for (auto dtype : {kFloat16, kFloat32}) {
            context->set_memory_limit(0);
            const auto weight = fixture_weight(fixture_image(format, outputs, columns), format, outputs, columns, quad);
            const auto input = test_input(rows, columns).to(kCUDA, dtype);
            const auto reference = gg::project(weight, input, false).cpu().to(kFloat32).contiguous();
            context->reclaim_idle_memory();
            const auto live = std::max(context->resident_memory_usage(), context->memory_stats().allocated);
            context->set_memory_limit(live + (6ULL << 20));
            for (int repeat = 0; repeat < 3; ++repeat) {
                const auto result = gg::project(weight, input, false).cpu().to(kFloat32).contiguous();
                double error = 0, norm = 0;
                for (std::int64_t i = 0; i < result.numel(); ++i) {
                    const double actual = result.data_ptr<float>()[i], expected = reference.data_ptr<float>()[i];
                    require(std::isfinite(actual), "streamed prefill produced a nonfinite result");
                    error += (actual - expected) * (actual - expected);
                    norm += expected * expected;
                }
                require(error <= 4e-6 * std::max(norm, 1e-30),
                        "streamed prefill changed canonical or quad tile results");
            }
        }
}

inline void run_all_format_prefill() {
    constexpr int outputs = 17, columns = 512;
    constexpr ggml_type formats[] = {
#define GGUF_PRECISION_FORMAT(format) GGML_TYPE_##format,
        TYLOINFER_GGUF_FORMATS(GGUF_PRECISION_FORMAT)
#undef GGUF_PRECISION_FORMAT
    };
    int cases = 0;
    for (auto format : formats) {
        const auto image = fixture_image(format, outputs, columns);
        const auto bank = reference_rows(image, format, outputs, columns);
        for (bool quad : {false, true}) {
            if (quad && !gg::supports_quad_storage(format))
                continue;
            const auto weight = fixture_weight(image, format, outputs, columns, quad);
            for (auto dtype : {kFloat16, kFloat32})
                for (int rows : {33, 79}) {
                    const auto input = test_input(rows, columns).to(kCUDA, dtype);
                    const auto rounded = input.cpu().to(kFloat32).contiguous();
                    const auto target = dtype == kFloat16 ? bank.to(kFloat16).to(kFloat32) : bank;
                    const auto check = [&] {
                        const auto result = gg::project(weight, input, false).cpu().to(kFloat32).contiguous();
                        double error = 0, norm = 0;
                        for (int row = 0; row < rows; ++row)
                            for (int out = 0; out < outputs; ++out) {
                                double expected = 0, magnitude = 0;
                                for (int k = 0; k < columns; ++k) {
                                    const double term = double(rounded.data_ptr<float>()[row * columns + k]) *
                                                        target.data_ptr<float>()[out * columns + k];
                                    expected += term;
                                    magnitude += std::abs(term);
                                }
                                const double actual = result.data_ptr<float>()[row * outputs + out];
                                if (!std::isfinite(actual) || std::abs(actual - expected) > .01 * magnitude + 1e-6)
                                    std::cerr << "GGUF prefill precision format=" << ggml_type_name(format)
                                              << " half=" << (dtype == kFloat16) << " quad=" << quad << " rows=" << rows
                                              << " row=" << row << " column=" << out << '\n';
                                require(std::isfinite(actual) && std::abs(actual - expected) <= .01 * magnitude + 1e-6,
                                        "GGUF prefill differs from the independent CPU decoder and dot product");
                                error += (actual - expected) * (actual - expected);
                                norm += expected * expected;
                            }
                        require(error <= 1e-4 * std::max(norm, 1e-30),
                                "GGUF prefill relative L2 error exceeds one percent");
                        ++cases;
                    };
                    check();
                    if (dtype == kFloat32 && rows == 33 && (format == GGML_TYPE_IQ2_XS || format == GGML_TYPE_Q4_0)) {
                        const auto source = cuda::current_stream();
                        cuda::Event ready;
                        ready.record(source.stream());
                        const auto other = cuda::stream_from_pool(false, source.device_index());
                        TYLOINFER_CUDA_CHECK(cudaStreamWaitEvent(other.stream(), ready.get(), 0));
                        const cuda::StreamGuard guard(other);
                        check();
                    }
                }
        }
    }
    std::cout << "GGUF all-format FP16/FP32 prefill, quad tails and cross-stream metadata PASS cases=" << cases << '\n';
}

inline void check_prefill_precision() {
    check_tensorcore_setting();
    run_scaled_dense_prefill();
    run_streamed_dense_prefill();
    run_all_format_prefill();
}

inline void check_parallel_projection(cuda::Executor& executor) {
    constexpr int columns = 768;
    const auto device = cuda::current_stream().device_index();
    std::array<Tensor, 4> weights{std::make_shared<GgmlQuantizedTensor>(fixture_weight(
                                      fixture_image(GGML_TYPE_Q6_K, 17, columns), GGML_TYPE_Q6_K, 17, columns)),
                                  std::make_shared<GgmlQuantizedTensor>(fixture_weight(
                                      fixture_image(GGML_TYPE_IQ3_S, 31, columns), GGML_TYPE_IQ3_S, 31, columns)),
                                  test_input(3, columns, .03f, .173f).to(kCUDA, kBFloat16),
                                  test_input(5, columns, .03f, .173f).to(kCUDA, kBFloat16)};
    cuda::FfnMode parallel_mode;
    cuda::FfnMode serial_mode;
    serial_mode.serial = true;
    const auto parallel = executor.projector(parallel_mode);
    const auto serial = executor.projector(serial_mode);
    auto group = parallel.group(weights);
    std::weak_ptr<cuda::Stream> branch_owner;
    int cases = 0;
    for (int rows : {2, 3, 4, 1})
        for (auto dtype : {kFloat16, kFloat32}) {
            auto base = test_input(rows, columns, .1f, .173f).to(kCUDA, dtype).reshape({1, rows, columns});
            auto input = base.clone();
            cuda::DecodeStream stream;
            auto scope = stream.enter();
            cuda::DecodeWindow window(false);
            std::vector<DenseTensor> output;
            auto recording = cuda::record_batch_forward(
                window, stream, scope, output, [&] { return parallel.run(group, input); }, [] {});
            while (recording.next()) {
            }
            require(window.can_enqueue_device_only(), "parallel GGUF projection introduced host graph tasks");
            if (rows == 1) {
                require(!executor.branches().empty(), "mixed GGUF and BF16 projection did not use the side stream");
                const auto owner = executor.branches().side(device).stream().weak_owner();
                require(!owner.expired(), "parallel projection side stream has no owner");
                if (!branch_owner.expired())
                    require(branch_owner.lock() == owner.lock(), "projection groups did not reuse their side stream");
                branch_owner = owner;
            }
            if (rows == 1 && dtype == kFloat32) {
                executor.branches().drain();
                executor.branches().clear();
                require(!branch_owner.expired(), "captured projection dropped its branch owner");
            }
            for (float amplitude : {.3f, .8f, 1.1f}) {
                input.copy_(base * amplitude);
                const auto expected = serial.run(group, input);
                window.run();
                require(expected.size() == output.size(), "parallel projection changed output boundaries");
                for (std::size_t i = 0; i < output.size(); ++i) {
                    const auto actual = output[i].cpu().contiguous();
                    const auto reference = expected[i].cpu().contiguous();
                    require(actual.sizes() == reference.sizes() && actual.scalar_type() == reference.scalar_type() &&
                                std::memcmp(actual.data_ptr(), reference.data_ptr(), actual.nbytes()) == 0,
                            "parallel projection changed output bytes");
                }
                ++cases;
            }
        }
    // Dense weights record the branch stream until their last alias is released.
    auto retained = weights.back();
    group = {};
    weights = {};
    require(!branch_owner.expired(), "parallel projection retired before its last dense weight");
    retained = {};
    require(branch_owner.expired(), "parallel projection side stream survived its last weight");
    TYLOINFER_CUDA_CHECK(cudaGetLastError());
    std::cout << "GGUF mixed parallel projection, changing graph inputs and branch teardown PASS cases=" << cases
              << '\n';
}
} // namespace gguf_projection_precision_test
