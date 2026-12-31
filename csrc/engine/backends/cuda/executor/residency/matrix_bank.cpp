#include "engine/backends/cuda/executor/residency/matrix_bank.h"

#include "engine/residency.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/tensor/encoding/dense/blob.h"
#include "engine/tensor/encoding/quant/mx_blob.h"
#include "engine/tensor/encoding/mx/tensor.h"
#include "engine/tensor/encoding/quant/mfe_index.h"
#include "engine/tensor/encoding/sq/fp8_blob.h"
#include "engine/tensor/encoding/sq/tensor.h"
#include "engine/weights/source/source.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/tensor/tensor.h"

#include <cstring>
#include <limits>

namespace tyloi::weights {
namespace {

tensor::DenseTensor alias(const tensor::DenseTensor& bytes, std::size_t offset, std::span<const std::int64_t> shape,
                          tensor::ScalarType type = tensor::kUInt8) {
    return bytes.alias(tensor::make_contiguous_view(nullptr, shape, type, bytes.device()),
                       bytes.byte_offset() + offset);
}

MatrixExpertBank::Image matrix_image(const encoding::mfe::Entry& entry, std::int64_t out, std::int64_t input,
                                     const weights::Source::TensorReader& read, tensor::Device target) {
    const auto header = [&](std::size_t size) {
        if (size > entry.payload.bytes)
            throw std::invalid_argument("truncated routed matrix descriptor");
        std::vector<std::byte> bytes(size);
        read(entry.payload.offset, bytes.data(), size);
        return bytes;
    };
    const auto require_bytes = [&](std::size_t expected) {
        if (entry.payload.bytes != expected)
            throw std::invalid_argument("invalid routed matrix image length");
    };
    MatrixExpertBank::Image result;
    result.source_offset = entry.payload.offset;
    if (entry.dtype == "MXFP4" || entry.dtype == "MXFP8") {
        const auto prefix = header(56);
        const auto* raw = reinterpret_cast<const std::uint8_t*>(prefix.data());
        const std::vector<std::int64_t> storage{static_cast<std::int64_t>(encoding::fp8sq::read_u64(raw, 24)),
                                                static_cast<std::int64_t>(encoding::fp8sq::read_u64(raw, 32))};
        const std::vector<std::int64_t> scales{static_cast<std::int64_t>(encoding::fp8sq::read_u64(raw, 40)),
                                               static_cast<std::int64_t>(encoding::fp8sq::read_u64(raw, 48))};
        if (prefix != encoding::mx::prefix(entry.dtype, {out, input}, storage, scales, "routed matrix"))
            throw std::invalid_argument("routed MX matrix descriptor differs from its geometry");
        const auto scale_offset = prefix.size() + static_cast<std::size_t>(storage[0] * storage[1]);
        require_bytes(scale_offset + static_cast<std::size_t>(scales[0] * scales[1]));
        result.view = [mx4 = entry.dtype == "MXFP4", out, input, storage, scales, values_offset = prefix.size(),
                       scale_offset](const tensor::DenseTensor& bytes) -> tensor::Tensor {
            auto values = alias(bytes, values_offset, storage);
            auto scale = alias(bytes, scale_offset, scales);
            if (mx4)
                return std::make_shared<encoding::Mxfp4Tensor>(values, scale, out, input);
            return std::make_shared<encoding::Mxfp8Tensor>(values, scale, out, input);
        };
        return result;
    }
    if (entry.dtype == encoding::fp8sq::kNativeBlock128Dtype) {
        const auto prefix = header(encoding::fp8sq::kHeaderBytes);
        const auto* raw = reinterpret_cast<const std::uint8_t*>(prefix.data());
        const auto kind = static_cast<encoding::fp8sq::ScaleKind>(raw[5]);
        const char* scale_type = kind == encoding::fp8sq::ScaleKind::Bf16  ? "BF16"
                                 : kind == encoding::fp8sq::ScaleKind::F16 ? "F16"
                                 : kind == encoding::fp8sq::ScaleKind::F32 ? "F32"
                                                                           : "";
        const std::vector<std::int64_t> scales{static_cast<std::int64_t>(encoding::fp8sq::read_u64(raw, 28)),
                                               static_cast<std::int64_t>(encoding::fp8sq::read_u64(raw, 36))};
        const auto expected = encoding::fp8sq::block128_prefix({out, input}, scale_type, scales, "routed matrix");
        if (header(expected.size()) != expected)
            throw std::invalid_argument("routed block FP8 descriptor differs from its geometry");
        const auto scale_offset = expected.size() + static_cast<std::size_t>(out * input);
        require_bytes(scale_offset +
                      static_cast<std::size_t>(scales[0] * scales[1]) * encoding::fp8sq::scale_itemsize(kind));
        auto selectors = cuda::empty({out}, tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kUInt8));
        std::memset(selectors.data_ptr(), 8, static_cast<std::size_t>(out));
        auto offsets = cuda::empty({out}, tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kInt32));
        if (out * input > INT32_MAX)
            throw std::invalid_argument("routed block FP8 matrix exceeds operator offsets");
        for (std::int64_t row = 0; row < out; ++row)
            offsets.data_ptr<std::int32_t>()[row] = static_cast<std::int32_t>(row * input);
        encoding::Fp8SqTensor prototype;
        prototype.dtype = "FP8-128SQ";
        prototype.out = out;
        prototype.neuron_len = input;
        prototype.block_rows = prototype.block_columns = 128;
        prototype.scale_rows = scales[0];
        prototype.scale_columns = scales[1];
        prototype.scale_kind = static_cast<std::int64_t>(kind);
        prototype.symbols_offset = static_cast<std::int64_t>(expected.size());
        prototype.palettes_offset = prototype.symbols_offset - encoding::fp8sq::kPaletteBytes;
        prototype.scales_offset = static_cast<std::int64_t>(scale_offset);
        prototype.format_version = 1;
        prototype.row_q = selectors.to(target);
        prototype.row_symbol_byte_offsets = offsets.to(target);
        result.descriptors = {prototype.row_q, prototype.row_symbol_byte_offsets};
        result.view = [prototype](const tensor::DenseTensor& bytes) -> tensor::Tensor {
            auto view = std::make_shared<encoding::Fp8SqTensor>(prototype);
            view->blob = bytes;
            return view;
        };
        return result;
    }
    if (entry.dtype == "F16" || entry.dtype == "BF16" || entry.dtype == "F32") {
        const auto type = entry.dtype == "F16"    ? tensor::kFloat16
                          : entry.dtype == "BF16" ? tensor::kBFloat16
                                                  : tensor::kFloat32;
        const auto prefix = encoding::dense::prefix({out, input});
        if (header(prefix.size()) != prefix)
            throw std::invalid_argument("routed dense matrix shape differs");
        require_bytes(prefix.size() + static_cast<std::size_t>(out * input) * tensor::scalar_size(type));
        result.view = [offset = prefix.size(), out, input, type](const tensor::DenseTensor& bytes) -> tensor::Tensor {
            return alias(bytes, offset, std::array{out, input}, type);
        };
        return result;
    }
    throw std::invalid_argument("unsupported routed matrix encoding: " + entry.dtype);
}

// Reads may span adjacent expert images even when source descriptors separate them.
struct ImageOffsets {
    std::vector<std::uint64_t> logical, source;
};

std::vector<encoding::ReadSpan> source_spans(const ImageOffsets& images, const std::vector<encoding::ReadSpan>& reads) {
    std::vector<encoding::ReadSpan> result;
    for (const auto& request : reads) {
        auto position = request.offset;
        auto remaining = request.size;
        auto* destination = request.destination;
        if (position > images.logical.back() || remaining > images.logical.back() - position)
            throw std::out_of_range("routed matrix read exceeds source images");
        while (remaining) {
            const auto expert =
                std::upper_bound(images.logical.begin(), images.logical.end(), position) - images.logical.begin() - 1;
            const auto within = position - images.logical[expert];
            const auto count = std::min(remaining, static_cast<std::size_t>(images.logical[expert + 1] - position));
            result.push_back({images.source[expert] + within, destination, count});
            position += count;
            destination += count;
            remaining -= count;
        }
    }
    return result;
}

} // namespace

} // namespace tyloi::weights
namespace tyloi {
using namespace weights;
tensor::Tensor Residency::routed_matrix(const weights::Source& source, const TensorMetadata& record,
                                        tensor::Device target, bool host_only, std::span<const std::int64_t> expected) {
    if (record.dtype != "NATIVE-EXPERTS" || !target.is_cuda())
        throw std::invalid_argument("invalid native expert bank: " + record.name);
    auto read = source.tensor_reader(record.name);
    if (!read)
        throw std::invalid_argument("native expert source has no image reader: " + record.name);
    const auto index =
        encoding::mfe::parse(record.nbytes, [&](std::size_t offset, std::uint8_t* output, std::size_t bytes) {
            read(offset, reinterpret_cast<std::byte*>(output), bytes);
        });
    const std::array<std::int64_t, 3> shape{index.experts, index.output, index.width};
    if (index.version != 2 || index.pools.size() != static_cast<std::size_t>(index.experts) ||
        (!expected.empty() && !std::ranges::equal(shape, expected)) ||
        std::uint64_t(index.experts) * index.output > std::uint64_t(INT64_MAX) / index.width)
        throw std::invalid_argument("invalid native expert bank geometry: " + record.name);
    auto bank = std::make_shared<MatrixExpertBank>();
    bank->target = target;
    bank->name = record.name;
    bank->experts = index.experts;
    bank->out = index.output;
    bank->input = index.width;
    if (host_only)
        bank->placement = RoutedSourcePlacement::host_only;
    bank->images.resize(index.experts);
    bank->image_offsets.resize(static_cast<std::size_t>(index.experts) + 1);
    const cuda::DeviceGuard guard(target.index);
    for (const auto& entry : index.pools) {
        if (entry.ids.size() != 1 || entry.runtime.bytes)
            throw std::invalid_argument("native expert image contains unsupported runtime metadata");
        const auto id = entry.ids.front();
        bank->images[id] = matrix_image(entry, index.output, index.width, read, target);
        bank->image_offsets[id + 1] = entry.payload.bytes;
    }
    for (std::size_t i = 1; i < bank->image_offsets.size(); ++i)
        bank->image_offsets[i] += bank->image_offsets[i - 1];
    bank->validate();
    auto batch = source.tensor_batch_reader(record.name);
    auto view = std::make_shared<ImageOffsets>();
    view->logical = bank->image_offsets;
    for (const auto& image : bank->images)
        view->source.push_back(image.source_offset);
    bank->cache = routed_cache();
    bank->source_id = bank->cache->register_source(
        bank,
        [read, view](std::uint64_t offset, std::byte* output, std::size_t size) {
            for (const auto& span : source_spans(*view, {{offset, output, size}}))
                read(span.offset, span.destination, span.size);
        },
        batch ? weights::Source::TensorBatchReader(
                    [batch, view](const std::vector<encoding::ReadSpan>& reads) { batch(source_spans(*view, reads)); })
              : weights::Source::TensorBatchReader{});
    return bank;
}

} // namespace tyloi
