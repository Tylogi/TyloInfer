#include "model_optimization_cases.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/models/qwen4/factory.h"
#include "engine/models/qwen4_exp/factory.h"
#include "capture_fixture.h"
#include "tests/packed_tq_fixture.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/tensor/encoding/ggml/tensor.h"

#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

namespace model_optimization {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

std::string_view PackageSource::architecture() const noexcept { return "qwen4"; }
std::optional<ModelGraph> PackageSource::model_graph() const { return {}; }
const std::vector<std::filesystem::path>& PackageSource::source_paths() const noexcept { return paths; }
const std::unordered_map<std::string, std::string>& PackageSource::metadata() const noexcept { return properties; }
const std::vector<TensorMetadata>& PackageSource::tensors() const noexcept { return records; }
const TensorMetadata* PackageSource::find_tensor(std::string_view) const noexcept { return nullptr; }
void PackageSource::read_range_into(std::string_view, std::uint64_t, std::byte*, std::size_t) const {
    throw std::logic_error("package selection fixture has no tensor bytes");
}
const std::vector<std::string>& PackageSource::assets() const noexcept { return blobs; }
bool PackageSource::has_asset(std::string_view) const noexcept { return false; }
std::vector<std::byte> PackageSource::read_asset(std::string_view) const { return {}; }

PackageEnvironment::PackageEnvironment(const char* key) : name(key) {
    if (const auto* value = std::getenv(key))
        saved = value;
    set("1");
}
void PackageEnvironment::set(const char* value) const {
#ifdef _WIN32
    _putenv_s(name.c_str(), value ? value : "");
#else
    if (value)
        setenv(name.c_str(), value, 1);
    else
        unsetenv(name.c_str());
#endif
}
PackageEnvironment::~PackageEnvironment() { set(saved ? saved->c_str() : nullptr); }

SelectionEnvironment::SelectionEnvironment() {
    if (const auto* value = std::getenv("TYLOINFER_MODEL_OPTIMIZATIONS"))
        saved = value;
    set("auto");
}
void SelectionEnvironment::set(const char* value) {
#ifdef _WIN32
    _putenv_s("TYLOINFER_MODEL_OPTIMIZATIONS", value ? value : "");
#else
    if (value)
        setenv("TYLOINFER_MODEL_OPTIMIZATIONS", value, 1);
    else
        unsetenv("TYLOINFER_MODEL_OPTIMIZATIONS");
#endif
}
SelectionEnvironment::~SelectionEnvironment() { set(saved ? saved->c_str() : nullptr); }

Tensor values(std::vector<int64_t> shape, ScalarType dtype) {
    auto host = cuda::empty(shape, TensorOptions{}.device(kCPU).dtype(kFloat32));
    for (int64_t i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = std::sin(float(i) * .123f) * 3.7f;
    auto typed = host.to(dtype);
    if (dtype == kFloat16 && typed.numel() >= 5) {
        auto* bits = static_cast<std::uint16_t*>(typed.data_ptr());
        bits[0] = 0x8000;
        bits[1] = 0x0001;
        bits[2] = 0x7c00;
        bits[3] = 0x7e15;
        bits[4] = 0xfe29;
    }
    return typed.to(kCUDA);
}

void same(const Tensor& actual, const Tensor& expected) {
    auto a = actual.dense().cpu(), b = expected.dense().cpu();
    require(a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type(), "operator output changed shape or dtype");
    require(a.nbytes() == b.nbytes() && (!a.nbytes() || !std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes())),
            "operator output differs from the original model");
}

void reference_routed_q8(ggml_type type, const uint64_t* addresses, uint64_t stride, int experts, int rows, int columns,
                         const DenseTensor& ids, const DenseTensor& groups, int tokens, int routes,
                         const DenseTensor& input, bool routed_input, DenseTensor& output, cudaStream_t stream,
                         bool preserve_missing) {
    if (tokens <= 8) {
        cuda::gguf::grouped_routed_matvec_q8(type, addresses, stride, experts, rows, columns, ids.data_ptr<int64_t>(),
                                             groups.data_ptr<cuda::RouteGroup>(), tokens, routes, input.data_ptr(),
                                             routed_input, output.data_ptr<float>(), stream, preserve_missing);
        return;
    }
    // The wide reference uses a different reduction tree. Compare it within
    // FP32 rounding error, then use the established eight-row tree for exact checks.
    auto legacy = cuda::empty_like(output);
    if (preserve_missing)
        legacy.copy_(output);
    cuda::gguf::grouped_routed_matvec_q8(type, addresses, stride, experts, rows, columns, ids.data_ptr<int64_t>(),
                                         groups.data_ptr<cuda::RouteGroup>(), tokens, routes, input.data_ptr(),
                                         routed_input, legacy.data_ptr<float>(), stream, preserve_missing);
    auto partition = cuda::empty({int64_t((8 * routes + 1) * sizeof(cuda::RouteGroup))}, groups.options());
    for (int start = 0; start < tokens; start += 8) {
        const int count = std::min(8, tokens - start);
        const auto* selected = ids.data_ptr<int64_t>() + start * routes;
        const auto input_stride = (routed_input ? routes : 1) * cuda::gguf::q8_row_bytes(columns);
        const auto offset = int64_t(start) * input_stride;
        const void* activation = static_cast<const uint8_t*>(input.data_ptr()) + offset;
        auto* destination = output.data_ptr<float>() + int64_t(start) * routes * rows;
        DenseTensor padded_ids, padded_input, padded_output;
        // Inactive rows keep the eight-row reduction tree at a ragged tail.
        // A singleton uses a different Q6 tree even with identical weights.
        if (count < 8) {
            padded_ids = cuda::full({8, routes}, -1, ids.options());
            padded_ids.narrow(0, 0, count).copy_(ids.narrow(0, start, count));
            padded_input = cuda::zeros({int64_t(8 * input_stride)}, input.options());
            padded_input.narrow(0, 0, count * input_stride).copy_(input.narrow(0, offset, count * input_stride));
            padded_output = cuda::zeros({int64_t(8 * routes * rows)}, output.options());
            if (preserve_missing)
                padded_output.narrow(0, 0, count * routes * rows)
                    .copy_(output.reshape({tokens * routes * rows})
                               .narrow(0, start * routes * rows, count * routes * rows));
            selected = padded_ids.data_ptr<int64_t>();
            activation = padded_input.data_ptr();
            destination = padded_output.data_ptr<float>();
        }
        cuda::prepare_route_groups(selected, 8 * routes, 8, partition.data_ptr<cuda::RouteGroup>(), stream);
        cuda::gguf::grouped_routed_matvec_q8(type, addresses, stride, experts, rows, columns, selected,
                                             partition.data_ptr<cuda::RouteGroup>(), 8, routes, activation,
                                             routed_input, destination, stream, preserve_missing);
        if (count < 8)
            output.reshape({tokens * routes * rows})
                .narrow(0, start * routes * rows, count * routes * rows)
                .copy_(padded_output.narrow(0, 0, count * routes * rows));
    }
    auto a = output.cpu(), b = legacy.cpu();
    float scale = 0;
    for (int64_t i = 0; i < b.numel(); ++i)
        scale = std::max(scale, std::abs(b.data_ptr<float>()[i]));
    for (int64_t i = 0; i < a.numel(); ++i)
        require(std::isfinite(a.data_ptr<float>()[i]) &&
                    std::abs(a.data_ptr<float>()[i] - b.data_ptr<float>()[i]) <= 2e-6f * std::max(1.f, scale),
                "wide routed projection exceeds FP32 reduction rounding error");
}

Tensor random_values(std::vector<int64_t> shape, ScalarType dtype, unsigned seed) {
    auto host = cuda::empty(shape, TensorOptions{}.device(kCPU).dtype(kFloat32));
    std::mt19937 generator(seed);
    std::normal_distribution<float> distribution(0, .2f);
    for (int64_t i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = distribution(generator);
    return host.to(dtype).to(kCUDA);
}

void close(const Tensor& actual, const Tensor& expected) {
    auto a = actual.dense().to(kFloat32).cpu(), b = expected.dense().to(kFloat32).cpu();
    require(a.sizes() == b.sizes(), "router output shape changed");
    for (int64_t i = 0; i < a.numel(); ++i) {
        const float x = a.data_ptr<float>()[i], y = b.data_ptr<float>()[i];
        require(std::isfinite(x) && std::abs(x - y) <= 2e-5f * (1 + std::abs(y)),
                "router FP32 accumulation differs from reference");
    }
}

Tensor quantized_residual_weight(int rows, int columns, ggml_type type, unsigned seed) {
    auto source = random_values({rows, columns}, kFloat32, rows + columns + seed).dense().cpu();
    const auto stride = columns / ggml_blck_size(type) * ggml_type_size(type);
    auto host = cuda::empty({int64_t(rows * stride)}, source.options().dtype(kUInt8));
    if (type == GGML_TYPE_Q8_0)
        quantize_row_q8_0_ref(source.data_ptr<float>(), static_cast<block_q8_0*>(host.data_ptr()), source.numel());
    else if (type == GGML_TYPE_Q4_K)
        quantize_row_q4_K_ref(source.data_ptr<float>(), static_cast<block_q4_K*>(host.data_ptr()), source.numel());
    else if (type == GGML_TYPE_Q6_K)
        quantize_row_q6_K_ref(source.data_ptr<float>(), static_cast<block_q6_K*>(host.data_ptr()), source.numel());
    else if (type == GGML_TYPE_IQ4_XS)
        quantize_row_iq4_xs_ref(source.data_ptr<float>(), static_cast<block_iq4_xs*>(host.data_ptr()), source.numel());
    else
        quantize_row_q5_K_ref(source.data_ptr<float>(), static_cast<block_q5_K*>(host.data_ptr()), source.numel());
    auto encoded = std::make_shared<GgmlQuantizedTensor>();
    encoded->packed = host.to(kCUDA);
    encoded->out = rows;
    encoded->neuron_len = columns;
    encoded->row_bytes = stride;
    encoded->type = type;
    return encoded;
}

void close_affine_projection(const Tensor& actual, const Tensor& expected) {
    auto a = actual.dense().cpu(), b = expected.dense().cpu();
    require(a.sizes() == b.sizes() && a.scalar_type() == kFloat32 && b.scalar_type() == kFloat32,
            "affine projection shape or dtype changed");
    double error = 0, energy = 0;
    for (int64_t i = 0; i < a.numel(); ++i) {
        const double x = a.data_ptr<float>()[i], y = b.data_ptr<float>()[i];
        require(std::isfinite(x) && std::isfinite(y), "affine projection is nonfinite");
        error += (x - y) * (x - y);
        energy += y * y;
        require(std::abs(x - y) <= 2e-5 * (1. + std::abs(y)), "affine projection rounding error is excessive");
    }
    require(error <= 1e-12 * std::max(energy, 1e-20), "affine projection error is excessive");
}

void close_gate_hidden(const Tensor& actual, const Tensor& expected) {
    auto a = actual.dense().cpu(), b = expected.dense().cpu();
    require(a.sizes() == b.sizes() && a.scalar_type() == kUInt8 && b.scalar_type() == kUInt8 &&
                a.nbytes() % sizeof(block_q8_1) == 0,
            "Gate/Up hidden packet layout changed");
    const auto* x = static_cast<const block_q8_1*>(a.data_ptr());
    const auto* y = static_cast<const block_q8_1*>(b.data_ptr());
    double error = 0, energy = 0;
    for (std::size_t i = 0; i < a.nbytes() / sizeof(block_q8_1); ++i) {
        const double dx = ggml_fp16_to_fp32(x[i].d), dy = ggml_fp16_to_fp32(y[i].d);
        require(std::isfinite(dx) && std::isfinite(dy) && std::abs(dx - dy) <= .002 * std::abs(dy) + 1e-7,
                "Gate/Up hidden scale changed beyond FP16 rounding");
        for (int j = 0; j < 32; ++j) {
            require(std::abs(int(x[i].qs[j]) - int(y[i].qs[j])) <= 1,
                    "Gate/Up hidden code changed by more than one quantization level");
            const double v = dx * x[i].qs[j], r = dy * y[i].qs[j];
            error += (v - r) * (v - r);
            energy += r * r;
        }
    }
    require(error <= 1e-6 * std::max(energy, 1e-20), "Gate/Up hidden quantization error is excessive");
}
} // namespace model_optimization
