#include "gguf_storage_fixture.h"

#include <functional>
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/kernels/projection/gguf/quad/storage.h"
#include "engine/weights/memory.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/gguf/row_correction.h"
#include "engine/backends/cuda/ops/gguf/rotation.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/tensor/encoding/ggml/quant.h"
#include "engine/backends/cuda/executor/residency/prepare/load.h"
#include "engine/weights/source/source.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gguf_storage_test {
void progress(const char* phase) { std::cerr << "quad_storage_test phase=" << phase << '\n'; }

Execution::Execution() {
    if (!tyloi::cuda::Executor::active()) {
        owner = std::make_unique<tyloi::cuda::Executor>(tyloi::cuda::Executor::Options{}, mfq_current_cuda_device());
        scope = owner->enter();
    }
}

void TensorImages::add(const std::string& name, const std::vector<std::int64_t>& shape, ggml_type type) {
    const auto stride = tyloi::encoding::ggml::row_bytes(type, shape.back());
    std::size_t bytes = stride;
    for (std::size_t i = 0; i + 1 < shape.size(); ++i)
        bytes *= shape[i];
    auto image = std::make_shared<std::vector<std::byte>>(bytes);
    for (std::size_t i = 0; i < bytes; ++i)
        (*image)[i] = std::byte((i * 29 + i / 11 + 7) & 63);
    images_.emplace(name, image);
    auto dtype = "GGUF_" + std::string(ggml_type_name(type));
    std::transform(dtype.begin(), dtype.end(), dtype.begin(),
                   [](char c) { return c >= 'a' && c <= 'z' ? char(c - 'a' + 'A') : c; });
    records_.push_back({name, dtype, dtype, shape, bytes});
}
void Source::full_q2_codes(const std::string& name) {
    auto& image = *images_.at(name);
    for (std::size_t i = 0; i < image.size(); ++i)
        image[i] = std::byte(std::uint8_t(i * 29 + i / 7 + 17));
    const float scales[] = {0.f, 1.f / 1024, -1.f / 512, 1.f / 2048};
    for (std::size_t i = 0; i < image.size(); i += sizeof(block_q2_K)) {
        const auto block = i / sizeof(block_q2_K);
        for (int j = 0; j < 16; ++j)
            image[i + offsetof(block_q2_K, scales) + j] =
                std::byte(std::uint8_t(((block + j * 5) % 16) | (((block * 3 + j * 7) % 16) << 4)));
        const auto d = ggml_fp32_to_fp16(scales[block % 4]);
        const auto minimum = ggml_fp32_to_fp16(scales[(block + 1) % 4]);
        std::memcpy(image.data() + i + offsetof(block_q2_K, d), &d, sizeof(d));
        std::memcpy(image.data() + i + offsetof(block_q2_K, dmin), &minimum, sizeof(minimum));
    }
}
void Source::join(const std::string& name, const std::string& first, const std::string& second, ggml_type type) {
    const auto a = find_tensor(first)->shape.value(), b = find_tensor(second)->shape.value();
    require(a.size() == 2 && b.size() == 2 && a[1] == b[1], "joined fixture geometry differs");
    add(name, {a[0] + b[0], a[1]}, type);
    auto& image = *images_.at(name);
    const auto& left = *images_.at(first);
    const auto& right = *images_.at(second);
    std::memcpy(image.data(), left.data(), left.size());
    std::memcpy(image.data() + left.size(), right.data(), right.size());
}
const std::vector<std::filesystem::path>& Source::source_paths() const noexcept {
    static const std::vector<std::filesystem::path> paths;
    return paths;
}
const std::unordered_map<std::string, std::string>& Source::metadata() const noexcept {
    static const std::unordered_map<std::string, std::string> values;
    return values;
}
const std::vector<tyloi::weights::TensorMetadata>& Source::tensors() const noexcept { return records_; }
const tyloi::weights::TensorMetadata* Source::find_tensor(std::string_view name) const noexcept {
    for (const auto& record : records_)
        if (record.name == name)
            return &record;
    return nullptr;
}
tyloi::weights::Source::TensorReader Source::tensor_reader(std::string_view name) const {
    const auto image = images_.at(std::string(name));
    return
        [image, reads = reads, name = std::string(name)](std::uint64_t offset, std::byte* output, std::size_t bytes) {
            if (offset > image->size() || bytes > image->size() - offset)
                throw std::out_of_range("GGUF fixture bounded reader");
            reads->push_back({name, offset, bytes});
            std::memcpy(output, image->data() + offset, bytes);
        };
}
void Source::read_range_into(std::string_view name, std::uint64_t offset, std::byte* output, std::size_t bytes) const {
    tensor_reader(name)(offset, output, bytes);
}
const std::vector<std::string>& Source::assets() const noexcept {
    static const std::vector<std::string> values;
    return values;
}
bool Source::has_asset(std::string_view) const noexcept { return false; }
std::vector<std::byte> Source::read_asset(std::string_view) const { return {}; }
tyloi::encoding::GgmlQuantizedTensor load_canonical(const Source& source, const std::string& name, int device) {
    auto image = tyloi::weights::load_gguf(source, name, tyloi::tensor::Device(tyloi::tensor::kCPU));
    image.packed = image.packed.to(tyloi::tensor::Device(tyloi::tensor::kCUDA, device));
    return image;
}
tyloi::encoding::GgmlQuantizedTensor load_quad(const Source& source, const std::string& name, int device) {
    return tyloi::weights::load_gguf(source, name, tyloi::tensor::Device(tyloi::tensor::kCUDA, device));
}
bool complete_quad_rows(const tyloi::encoding::GgmlQuantizedTensor& weight) {
    return weight.quad_storage_rows && weight.quad_row_begin % 4 == 0 && weight.out % 4 == 0 &&
           weight.quad_row_begin + weight.out <= weight.quad_storage_rows / 4 * 4;
}

tyloi::tensor::DenseTensor fixture_image(ggml_type format, int rows, int columns, bool large_q4_scale) {
    using namespace tyloi;
    const auto stride = tyloi::encoding::ggml::row_bytes(format, columns);
    auto image = cuda::empty({static_cast<int64_t>(rows * stride)},
                             tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kUInt8));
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

tyloi::encoding::GgmlQuantizedTensor packed_weight(ggml_type type, int rows, int columns,
                                                   const tyloi::tensor::DenseTensor& bytes, bool quad) {
    tyloi::encoding::GgmlQuantizedTensor weight;
    weight.type = type;
    weight.out = rows;
    weight.neuron_len = columns;
    weight.row_bytes = ggml_row_size(type, columns);
    weight.packed = bytes.to(tyloi::tensor::kCUDA);
    if (quad && tyloi::cuda::gguf::supports_quad_storage(type)) {
        const auto stream = tyloi::cuda::current_stream();
        const auto native = std::exchange(weight.packed, tyloi::cuda::empty_like(weight.packed));
        tyloi::cuda::gguf::pack_quad_storage(type, native.data_ptr(), weight.row_bytes, rows, columns,
                                             weight.packed.data_ptr(), stream.stream());
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
        weight.quad_storage_rows = rows;
    }
    return weight;
}

tyloi::encoding::GgmlQuantizedTensor quantized_weight(ggml_type type, int rows, int columns, bool quad) {
    auto host = tyloi::cuda::empty(
        {rows, columns}, tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
    for (std::int64_t i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = std::sin(float(i) * .127f) * 1.7f;
    auto importance = tyloi::cuda::ones({columns}, host.options());
    const auto row_bytes = ggml_row_size(type, columns);
    auto bytes =
        tyloi::cuda::empty({static_cast<std::int64_t>(rows * row_bytes)}, host.options().dtype(tyloi::tensor::kUInt8));
    require(ggml_quantize_chunk(type, host.data_ptr<float>(), bytes.data_ptr(), 0, rows, columns,
                                importance.data_ptr<float>()) == bytes.nbytes(),
            "synthetic GGUF quantization failed");
    return packed_weight(type, rows, columns, bytes, quad);
}

void capture_window(tyloi::cuda::DecodeWindow& window, const std::function<void()>& forward,
                    const std::function<void()>& release) {
    auto record = window.begin_capture();
    while (record->next()) {
        bool warm;
        try {
            forward();
            warm = record->finish();
        } catch (...) {
            try {
                throw;
            } catch (const std::exception& error) {
                std::fprintf(stderr, "public capture failure: %s\n", error.what());
            } catch (...) {
            }
            if (!record->retry(std::current_exception()))
                throw;
            warm = true;
        }
        if (!warm)
            break;
        release();
        record->release_warm_outputs();
        record->pause();
        record->resume();
    }
    record->complete();
}

tyloi::encoding::GgmlRowCorrection correction(int rows, int columns, tyloi::tensor::Device device) {
    using namespace tyloi;
    const auto options = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU);
    const auto stride = tyloi::encoding::ggml::row_bytes(GGML_TYPE_TQK4, columns);
    auto packed = cuda::empty({std::int64_t(rows * stride)}, options.dtype(tyloi::tensor::kUInt8));
    auto offsets = cuda::empty({rows}, options.dtype(tyloi::tensor::kInt64));
    auto types = cuda::zeros({rows}, options.dtype(tyloi::tensor::kInt32));
    for (std::size_t at = 0; at < packed.nbytes(); ++at)
        packed.data_ptr<std::uint8_t>()[at] = std::uint8_t(at * 29 + at / 7 + 3);
    for (std::size_t at = 0; at < packed.nbytes(); at += ggml_type_size(GGML_TYPE_TQK4)) {
        const std::uint16_t scale = 0x2000;
        std::memcpy(packed.data_ptr<std::uint8_t>() + at, &scale, sizeof(scale));
    }
    for (int row = 0; row < rows; ++row)
        offsets.data_ptr<std::int64_t>()[row] = row * stride;
    for (int row : {1, 5, 11, 15})
        if (row < rows)
            types.data_ptr<std::int32_t>()[row] = GGML_TYPE_TQK4;
    return {packed.to(device), offsets.to(device), types.to(device), columns, 0, rows, 0, columns};
}
} // namespace gguf_storage_test
