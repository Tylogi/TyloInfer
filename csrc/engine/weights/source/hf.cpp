#include "engine/tensor/encoding/dense/blob.h"
#include "engine/tensor/encoding/fp8/channel.h"
#include "engine/tensor/encoding/ggml/include/ggml.h"
#include "engine/tensor/encoding/quant/mfe_blob.h"
#include "engine/tensor/encoding/quant/mx_blob.h"
#include "engine/tensor/encoding/sq/fp8_blob.h"
#include "engine/weights/source/formats.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <regex>
#include <stdexcept>
#include <utility>

namespace tyloi::weights::hf {

namespace {

std::uint32_t packed_u32(const std::byte* bytes) {
    std::uint32_t result = 0;
    for (unsigned i = 0; i < 4; ++i)
        result |= std::uint32_t(std::to_integer<unsigned char>(bytes[i])) << (8 * i);
    return result;
}

std::uint16_t packed_u16(const std::byte* bytes) {
    return std::uint16_t(std::to_integer<unsigned char>(bytes[0])) |
           (std::uint16_t(std::to_integer<unsigned char>(bytes[1])) << 8);
}

float packed_scale(const std::byte* bytes, std::string_view dtype) {
    if (dtype == "F16")
        return ggml_fp16_to_fp32(packed_u16(bytes));
    const auto bits = dtype == "BF16" ? std::uint32_t(packed_u16(bytes)) << 16 : packed_u32(bytes);
    float value = 0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void read_packed_source(const Safetensors& files, const std::string& name, std::uint64_t offset, std::byte* destination,
                        std::size_t size) {
    const auto found = files.records().find(name);
    if (found == files.records().end() || offset > found->second.metadata.nbytes ||
        size > found->second.metadata.nbytes - offset)
        throw std::out_of_range("packed INT4 source range is out of bounds: " + name);
    files.read(found->second.location.shard, found->second.location.offset + offset, destination, size);
}

void read_packed_int4(const Safetensors& files, const PackedInt4& packed, std::uint64_t offset, std::byte* destination,
                      std::size_t count) {
    if (offset > packed.bytes || count > packed.bytes - offset || (count && !destination))
        throw std::out_of_range("packed INT4 execution read is out of bounds");
    if (!count)
        return;
    const auto first = offset / 20;
    const auto last = (offset + count + 19) / 20;
    const auto tile_rows =
        std::max<std::uint64_t>(1, (std::uint64_t{8} << 20) / (std::uint64_t(packed.width / 2) +
                                                               std::uint64_t(packed.groups) * packed.scale_bytes));
    const auto row_first = first / std::uint64_t(packed.blocks);
    const auto row_last = (last - 1) / std::uint64_t(packed.blocks) + 1;
    for (auto row = row_first; row < row_last;) {
        const auto end = std::min<std::uint64_t>(row_last, row + tile_rows);
        const auto rows = end - row;
        std::vector<std::byte> values(rows * std::uint64_t(packed.width / 2));
        std::vector<std::byte> scales(rows * std::uint64_t(packed.groups) * packed.scale_bytes);
        read_packed_source(files, packed.values, row * std::uint64_t(packed.width / 2), values.data(), values.size());
        read_packed_source(files, packed.scales, row * std::uint64_t(packed.groups) * packed.scale_bytes, scales.data(),
                           scales.size());
        const auto zero_row = row / 8;
        const auto zero_end = (end + 7) / 8;
        std::vector<std::byte> zeros;
        if (packed.has_zero_points) {
            zeros.resize((zero_end - zero_row) * std::uint64_t(packed.groups) * 4);
            read_packed_source(files, packed.zero_points, zero_row * std::uint64_t(packed.groups) * 4, zeros.data(),
                               zeros.size());
        }
        for (auto r = row; r < end; ++r) {
            const auto begin_block = std::max<std::uint64_t>(first, r * std::uint64_t(packed.blocks));
            const auto end_block = std::min<std::uint64_t>(last, (r + 1) * std::uint64_t(packed.blocks));
            for (auto block = begin_block; block < end_block; ++block) {
                const auto column = (block - r * std::uint64_t(packed.blocks)) * 32;
                const auto group = column / std::uint64_t(packed.group_size);
                const auto scale_offset = ((r - row) * std::uint64_t(packed.groups) + group) * packed.scale_bytes;
                const auto d = packed_scale(scales.data() + scale_offset, packed.scale_dtype);
                if (!(d >= 0) || !std::isfinite(d))
                    throw std::invalid_argument("packed INT4 scale must be finite and nonnegative");
                const auto z =
                    packed.has_zero_points
                        ? (packed_u32(zeros.data() + ((r / 8 - zero_row) * std::uint64_t(packed.groups) + group) * 4) >>
                           (4 * (r % 8))) &
                              15u
                        : 8u;
                std::array<std::byte, 20> image{};
                const auto scale_bits = ggml_fp32_to_fp16(d);
                const auto bias_bits = ggml_fp32_to_fp16(-d * float(z));
                if (!std::isfinite(ggml_fp16_to_fp32(scale_bits)) || !std::isfinite(ggml_fp16_to_fp32(bias_bits)))
                    throw std::runtime_error("packed INT4 scale exceeds GGUF execution range");
                image[0] = std::byte(scale_bits);
                image[1] = std::byte(scale_bits >> 8);
                image[2] = std::byte(bias_bits);
                image[3] = std::byte(bias_bits >> 8);
                const auto* source = values.data() + (r - row) * std::uint64_t(packed.width / 2) + column / 2;
                for (unsigned i = 0; i < 16; ++i) {
                    const auto q0 = (std::to_integer<unsigned char>(source[i / 2]) >> (4 * (i % 2))) & 15u;
                    const auto q1 = (std::to_integer<unsigned char>(source[8 + i / 2]) >> (4 * (i % 2))) & 15u;
                    image[4 + i] = std::byte(q0 | (q1 << 4));
                }
                const auto begin = std::max<std::uint64_t>(offset, block * 20);
                const auto stop = std::min<std::uint64_t>(offset + count, (block + 1) * 20);
                std::copy_n(image.data() + begin - block * 20, std::size_t(stop - begin), destination + begin - offset);
            }
        }
        row = end;
    }
}

} // namespace

void Record::read(const Safetensors& files, std::uint64_t relative_offset, std::byte* destination,
                  std::size_t size) const {
    if (relative_offset > metadata.nbytes || size > metadata.nbytes - relative_offset) {
        throw std::out_of_range("model tensor byte range is out of bounds: " + metadata.name);
    }
    const auto request_end = relative_offset + size;
    for (const auto& segment : segments) {
        const auto segment_size = segment.inline_bytes.empty() ? segment.nbytes : segment.inline_bytes.size();
        if (segment_size > std::numeric_limits<std::uint64_t>::max() - segment.offset) {
            throw std::overflow_error("HF virtual tensor segment byte size overflow");
        }
        const auto segment_end = segment.offset + segment_size;
        const auto begin = std::max(relative_offset, segment.offset);
        const auto end = std::min<std::uint64_t>(request_end, segment_end);
        if (begin >= end)
            continue;
        const auto target_offset = static_cast<std::size_t>(begin - relative_offset);
        const auto count = static_cast<std::size_t>(end - begin);
        if (!segment.inline_bytes.empty()) {
            std::copy_n(segment.inline_bytes.data() + (begin - segment.offset), count, destination + target_offset);
        } else if (segment.packed) {
            read_packed_int4(files, *segment.packed, segment.source_offset + begin - segment.offset,
                             destination + target_offset, count);
        } else {
            const auto found = files.records().find(segment.source_name);
            if (found == files.records().end()) {
                throw std::runtime_error("model tensor not found: " + segment.source_name);
            }
            const auto& source = found->second;
            const auto source_offset = segment.source_offset + begin - segment.offset;
            if (source_offset > source.metadata.nbytes || count > source.metadata.nbytes - source_offset) {
                throw std::out_of_range("model tensor byte range is out of bounds: " + segment.source_name);
            }
            files.read(source.location.shard, source.location.offset + source_offset, destination + target_offset,
                       count);
        }
    }
}

std::optional<TensorFileRange> Record::file_range(const Safetensors& files, std::uint64_t offset,
                                                  std::size_t size) const {
    if (offset > metadata.nbytes || size > metadata.nbytes - offset) {
        throw std::out_of_range("HF tensor file range is out of bounds");
    }
    for (const auto& segment : segments) {
        if (!segment.inline_bytes.empty() || segment.packed || offset < segment.offset ||
            offset - segment.offset > segment.nbytes || size > segment.nbytes - (offset - segment.offset))
            continue;
        const auto found = files.records().find(segment.source_name);
        if (found == files.records().end()) {
            throw std::runtime_error("model tensor not found: " + segment.source_name);
        }
        const auto& location = found->second.location;
        return TensorFileRange{files.paths().at(location.shard),
                               location.offset + segment.source_offset + offset - segment.offset,
                               size,
                               {}};
    }
    return std::nullopt;
}

} // namespace tyloi::weights::hf

namespace tyloi::weights::hf {
namespace {

std::uint64_t checked_add(std::uint64_t left, std::uint64_t right, std::string_view what) {
    if (right > std::numeric_limits<std::uint64_t>::max() - left) {
        throw std::overflow_error(std::string(what) + " byte size overflow");
    }
    return left + right;
}

std::uint64_t checked_product(const std::vector<std::int64_t>& shape, std::uint64_t item_size,
                              const std::string& name) {
    auto result = item_size;
    for (const auto dimension : shape) {
        if (dimension <= 0 ||
            static_cast<std::uint64_t>(dimension) > std::numeric_limits<std::uint64_t>::max() / result) {
            throw std::runtime_error("invalid Safetensors tensor shape: " + name);
        }
        result *= static_cast<std::uint64_t>(dimension);
    }
    return result;
}

std::uint64_t dense_item_size(std::string_view dtype) {
    if (dtype == "BF16" || dtype == "F16")
        return 2;
    if (dtype == "F32" || dtype == "I32")
        return 4;
    if (dtype == "I64")
        return 8;
    return 0;
}

bool packed_name(std::string_view name) {
    constexpr std::string_view suffix = ".weight_packed";
    return name.size() > suffix.size() && name.substr(name.size() - suffix.size()) == suffix;
}

bool packed_config(const Metadata& config) {
    return config.is_object() && config.value("quant_method", std::string{}) == "compressed-tensors" &&
           config.value("format", std::string{}) == "pack-quantized";
}

std::vector<std::byte> read_tensor(const Safetensors& files, const std::string& name) {
    const auto found = files.records().find(name);
    if (found == files.records().end())
        throw std::runtime_error("HF tensor not found: " + name);
    std::vector<std::byte> bytes(found->second.metadata.nbytes);
    files.read(found->second.location.shard, found->second.location.offset, bytes.data(), bytes.size());
    return bytes;
}

std::uint64_t packed_u64(const std::byte* bytes) {
    std::uint64_t value = 0;
    for (unsigned i = 0; i < 8; ++i)
        value |= std::uint64_t(std::to_integer<unsigned char>(bytes[i])) << (8 * i);
    return value;
}

const Metadata* quantization_group(const Metadata& config, const std::string& module, const char* duplicate_error) {
    const auto& groups = config.at("config_groups");
    const Metadata* selected = nullptr;
    const auto inspect = [&](const Metadata& group) {
        bool match = false;
        for (const auto& target_value : group.at("targets").elements()) {
            const auto target = target_value.get<std::string>();
            match |= target == "Linear" || target == module ||
                     (target.rfind("re:", 0) == 0 && std::regex_match(module, std::regex(target.substr(3))));
        }
        if (!match)
            return;
        if (selected)
            throw std::invalid_argument(duplicate_error);
        selected = &group;
    };
    if (groups.is_object()) {
        for (const auto& [name, group] : groups.fields())
            inspect(group);
    } else if (groups.is_array()) {
        for (const auto& group : groups.elements())
            inspect(group);
    } else {
        throw std::invalid_argument("HF config_groups must be an object or array");
    }
    return selected;
}

std::optional<Record> make_packed_int4(const Safetensors& files, const TensorMetadata& values, std::string name,
                                       const Metadata& config) {
    if (!packed_name(values.name))
        return std::nullopt;
    if (!packed_config(config) || values.dtype != "I32")
        throw std::invalid_argument("unsupported packed HF quantization contract");
    const auto module = values.name.substr(0, values.name.size() - 14);
    const auto* group = quantization_group(config, module, "packed HF weight matches multiple quantization groups");
    const auto* scheme = group ? &group->at("weights") : nullptr;
    if (scheme == nullptr || scheme->value("num_bits", 0) != 4 || scheme->value("type", std::string{}) != "int" ||
        scheme->value("strategy", std::string{}) != "group" ||
        (scheme->contains("actorder") && !(*scheme)["actorder"].is_null()))
        throw std::invalid_argument("packed HF execution requires grouped INT4 without activation reordering");
    const auto group_size = scheme->at("group_size").get<std::int64_t>();
    const auto shape_name = module + ".weight_shape";
    const auto scale_name = module + ".weight_scale";
    const auto zero_name = module + ".weight_zero_point";
    const auto* shape_record = files.find(shape_name);
    if (!shape_record || shape_record->dtype != "I64" || !shape_record->shape ||
        *shape_record->shape != std::vector<std::int64_t>{2} || shape_record->nbytes != 16)
        throw std::invalid_argument("packed INT4 weight_shape must contain two int64 dimensions");
    const auto shape_bytes = read_tensor(files, shape_name);
    const auto rows_u = packed_u64(shape_bytes.data());
    const auto width_u = packed_u64(shape_bytes.data() + 8);
    if (!rows_u || !width_u || rows_u > INT64_MAX || width_u > INT64_MAX)
        throw std::invalid_argument("invalid packed INT4 shape");
    const auto rows = static_cast<std::int64_t>(rows_u);
    const auto width = static_cast<std::int64_t>(width_u);
    if (group_size < 32 || group_size % 32 || width % group_size ||
        rows_u > std::numeric_limits<std::uint64_t>::max() / width_u || !values.shape ||
        *values.shape != std::vector<std::int64_t>{rows, width / 8} || values.nbytes != rows_u * width_u / 2)
        throw std::invalid_argument("invalid grouped packed INT4 matrix geometry");
    const auto groups = width / group_size;
    const auto blocks = width / 32;
    const auto* scale = files.find(scale_name);
    if (!scale || !scale->shape || *scale->shape != std::vector<std::int64_t>{rows, groups} ||
        (scale->dtype != "F32" && scale->dtype != "F16" && scale->dtype != "BF16"))
        throw std::invalid_argument("packed INT4 weight_scale has incompatible geometry or dtype");
    const auto scale_bytes = scale->dtype == "F32" ? std::size_t(4) : std::size_t(2);
    if (scale->nbytes != rows_u * std::uint64_t(groups) * scale_bytes)
        throw std::invalid_argument("packed INT4 scale byte count differs");
    const auto* zero = files.find(zero_name);
    const bool symmetric = scheme->value("symmetric", true);
    if ((!zero && !symmetric) || (zero && (zero->dtype != "I32" || !zero->shape ||
                                           *zero->shape != std::vector<std::int64_t>{(rows + 7) / 8, groups} ||
                                           zero->nbytes != std::uint64_t((rows + 7) / 8) * groups * 4)))
        throw std::invalid_argument("packed INT4 zero-point has incompatible geometry");
    if (rows_u > std::numeric_limits<std::uint64_t>::max() / std::uint64_t(blocks) / 20)
        throw std::overflow_error("packed INT4 execution image is too large");
    auto descriptor = std::make_shared<PackedInt4>();
    descriptor->values = values.name;
    descriptor->shape = shape_name;
    descriptor->scales = scale_name;
    descriptor->zero_points = zero_name;
    descriptor->scale_dtype = scale->dtype;
    descriptor->rows = rows;
    descriptor->width = width;
    descriptor->group_size = group_size;
    descriptor->groups = groups;
    descriptor->blocks = blocks;
    descriptor->scale_bytes = scale_bytes;
    descriptor->has_zero_points = zero != nullptr;
    descriptor->bytes = rows_u * std::uint64_t(blocks) * 20;
    Record record;
    record.metadata.name = std::move(name);
    record.metadata.dtype = "GGUF_Q4_1";
    record.metadata.stored_dtype = "GGUF_Q4_1";
    record.metadata.shape = std::vector<std::int64_t>{rows, width};
    record.metadata.nbytes = descriptor->bytes;
    record.segments.push_back({0, {}, {}, 0, descriptor->bytes, std::move(descriptor)});
    return record;
}

std::string find_scale(const Safetensors& files, const std::vector<std::string>& names, bool block_fp8) {
    for (const auto& name : names) {
        const auto* scale = files.find(name);
        if (scale != nullptr &&
            ((block_fp8 && (scale->dtype == "BF16" || scale->dtype == "F16" || scale->dtype == "F32")) ||
             (!block_fp8 && scale->dtype == "F8_E8M0"))) {
            return name;
        }
    }
    return {};
}

void append(Record& aggregate, std::uint64_t& logical_offset, std::vector<std::byte> bytes) {
    const auto count = bytes.size();
    aggregate.segments.push_back({logical_offset, std::move(bytes), {}, 0, count});
    logical_offset = checked_add(logical_offset, count, "virtual MFE metadata");
}

void append(Record& aggregate, std::uint64_t& logical_offset, const Segment& segment) {
    if (!segment.inline_bytes.empty()) {
        append(aggregate, logical_offset, segment.inline_bytes);
    } else if (segment.packed) {
        aggregate.segments.push_back({logical_offset, {}, {}, segment.source_offset, segment.nbytes, segment.packed});
        logical_offset = checked_add(logical_offset, segment.nbytes, "virtual MFE tensor");
    } else {
        aggregate.segments.push_back({logical_offset, {}, segment.source_name, segment.source_offset, segment.nbytes});
        logical_offset = checked_add(logical_offset, segment.nbytes, "virtual MFE tensor");
    }
}

std::optional<Record> make_channel_fp8(const Safetensors& files, const TensorMetadata& values, std::string name,
                                       const Metadata& config) {
    if ((values.dtype != "F8_E4M3" && values.dtype != "F8_E4M3FN") || !config.is_object() ||
        config.value("format", std::string{}) != "float-quantized") {
        return std::nullopt;
    }
    if (config.value("quant_method", std::string{}) != "compressed-tensors" || values.name.size() < 7 ||
        values.name.substr(values.name.size() - 7) != ".weight") {
        throw std::invalid_argument("unsupported channel FP8 quantization contract");
    }

    const auto module = values.name.substr(0, values.name.size() - 7);
    const auto* group = quantization_group(config, module, "FP8 weight matches multiple quantization groups");
    if (group == nullptr) {
        throw std::invalid_argument("FP8 weight has no matching quantization group");
    }

    const auto& weights = group->at("weights");
    if (weights.value("num_bits", 0) != 8 || weights.value("type", std::string{}) != "float" ||
        weights.value("strategy", std::string{}) != "channel" || !weights.value("symmetric", false) ||
        weights.value("dynamic", false) || !values.shape || values.shape->size() != 2) {
        throw std::invalid_argument("unsupported FP8 weight scale scheme");
    }

    bool dynamic = false;
    if (group->contains("input_activations") && !group->at("input_activations").is_null()) {
        const auto& input = group->at("input_activations");
        if (input.value("num_bits", 0) != 8 || input.value("type", std::string{}) != "float" ||
            input.value("strategy", std::string{}) != "token" || !input.value("symmetric", false) ||
            !input.value("dynamic", false)) {
            throw std::invalid_argument("unsupported FP8 input activation scheme");
        }
        dynamic = true;
    }
    if (group->contains("output_activations") && !group->at("output_activations").is_null()) {
        throw std::invalid_argument("FP8 output activation quantization is unsupported");
    }

    const auto scale_name = module + ".weight_scale";
    const auto* scale = files.find(scale_name);
    const auto rows = values.shape->at(0);
    const auto width = values.shape->at(1);
    if (!scale || !scale->shape ||
        (*scale->shape != std::vector<std::int64_t>{rows} && *scale->shape != std::vector<std::int64_t>{rows, 1})) {
        throw std::invalid_argument("channel FP8 scale shape must match output channels");
    }
    const auto kind = scale->dtype == "BF16"  ? encoding::fp8::ScaleKind::Bf16
                      : scale->dtype == "F16" ? encoding::fp8::ScaleKind::F16
                      : scale->dtype == "F32" ? encoding::fp8::ScaleKind::F32
                                              : throw std::invalid_argument("unsupported channel FP8 scale dtype");
    const auto image = encoding::fp8::layout(rows, width, kind, dynamic);
    if (values.nbytes != static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(width) ||
        scale->nbytes != static_cast<std::uint64_t>(rows) * encoding::fp8::scale_bytes(kind)) {
        throw std::invalid_argument("channel FP8 source size mismatch");
    }

    Record record;
    record.metadata.name = std::move(name);
    record.metadata.dtype = std::string(encoding::fp8::dtype);
    record.metadata.stored_dtype = values.dtype;
    record.metadata.shape = values.shape;
    record.metadata.nbytes = image.bytes;
    record.segments.push_back({0, encoding::fp8::prefix(image), {}, 0, 0});
    record.segments.push_back(
        {encoding::fp8::header_bytes, {}, values.name, 0, image.scales - encoding::fp8::header_bytes});
    record.segments.push_back({image.scales, {}, scale_name, 0, image.bytes - image.scales});
    return record;
}

} // namespace

Record prepare(const Safetensors& files, const TensorMetadata& values, std::string name,
               const std::vector<std::int64_t>& dense_shape, const std::vector<std::string>& scale_names,
               const Metadata& quantization, const Metadata& quantization_config) {
    if (!values.shape) {
        throw std::runtime_error("HF tensor shape is missing: " + values.name);
    }

    if (auto packed = make_packed_int4(files, values, name, quantization_config)) {
        return std::move(*packed);
    }
    if (auto channel = make_channel_fp8(files, values, name, quantization_config)) {
        return std::move(*channel);
    }
    Record record;
    record.metadata.name = std::move(name);
    record.metadata.stored_dtype = values.dtype;
    record.metadata.shape = values.shape;
    const auto item_size = dense_item_size(values.dtype);
    if (values.dtype == "U32") {
        const auto binding = mlx_affine_binding(files, quantization, values);
        const auto& layout = binding.layout;
        record.metadata.dtype = "MLX-AFFINE";
        record.metadata.shape = layout.shape;
        record.segments.push_back({0, binding.prefix, {}, 0, 0});
        record.segments.push_back({layout.prefix_bytes, {}, values.name, 0, layout.values_bytes});
        record.segments.push_back({layout.scales_offset(), {}, binding.scales, 0, layout.scales_bytes});
        record.segments.push_back({layout.biases_offset(), {}, binding.biases, 0, layout.scales_bytes});
        record.metadata.nbytes = layout.total_bytes();
    } else if (item_size != 0) {
        if (checked_product(*values.shape, item_size, values.name) != values.nbytes) {
            throw std::runtime_error("dense Safetensors byte size mismatch: " + values.name);
        }
        record.metadata.dtype = values.dtype;
        record.metadata.shape = dense_shape;
        auto prefix = encoding::dense::prefix(*record.metadata.shape);
        record.segments.push_back({0, std::move(prefix), {}, 0, 0});
        const auto values_offset = record.segments.front().inline_bytes.size();
        record.segments.push_back({values_offset, {}, values.name, 0, values.nbytes});
        record.metadata.nbytes = checked_add(values_offset, values.nbytes, "dense tensor");
    } else if (values.dtype == "I8" || values.dtype == "F8_E4M3" || values.dtype == "F8_E4M3FN") {
        if (checked_product(*values.shape, 1, values.name) != values.nbytes) {
            throw std::runtime_error("native FP8/MX values byte size mismatch: " + values.name);
        }
        auto logical_shape = *values.shape;
        std::string scale_name;
        if (values.dtype != "I8")
            scale_name = find_scale(files, scale_names, true);
        if (!scale_name.empty()) {
            record.metadata.dtype = "FP8-E4M3-BLOCK128";
        } else {
            scale_name = find_scale(files, scale_names, false);
            if (scale_name.empty()) {
                throw std::runtime_error("native FP8/MX tensor has no supported scale binding: " + values.name);
            }
            if (values.dtype == "I8") {
                if (logical_shape.size() != 2 || logical_shape[1] > std::numeric_limits<std::int64_t>::max() / 2) {
                    throw std::runtime_error("invalid native MXFP4 tensor shape: " + values.name);
                }
                logical_shape[1] *= 2;
                record.metadata.dtype = "MXFP4";
            } else {
                record.metadata.dtype = "MXFP8";
            }
        }
        record.metadata.stored_dtype = record.metadata.dtype;
        record.metadata.shape = logical_shape;
        const auto* scales = files.find(scale_name);
        if (scales == nullptr || !scales->shape) {
            throw std::runtime_error("native FP8/MX scale shape is missing: " + scale_name);
        }
        const auto scale_item_size = dense_item_size(scales->dtype);
        const bool block_fp8 = record.metadata.dtype == "FP8-E4M3-BLOCK128";
        const auto expected_scale_bytes = block_fp8 ? checked_product(*scales->shape, scale_item_size, scale_name)
                                                    : checked_product(*scales->shape, 1, scale_name);
        if ((block_fp8 && scale_item_size == 0) || expected_scale_bytes != scales->nbytes) {
            throw std::runtime_error("native FP8/MX scale byte size mismatch: " + scale_name);
        }
        auto prefix = record.metadata.dtype == "FP8-E4M3-BLOCK128"
                          ? encoding::fp8sq::block128_prefix(logical_shape, scales->dtype, *scales->shape, values.name)
                          : encoding::mx::prefix(record.metadata.dtype, logical_shape, *values.shape, *scales->shape,
                                                 values.name);
        const auto values_offset = prefix.size();
        const auto scales_offset = checked_add(values_offset, values.nbytes, "native FP8/MX tensor");
        record.segments.push_back({0, std::move(prefix), {}, 0, 0});
        record.segments.push_back({values_offset, {}, values.name, 0, values.nbytes});
        record.segments.push_back({scales_offset, {}, scale_name, 0, scales->nbytes});
        record.metadata.nbytes = checked_add(scales_offset, scales->nbytes, "native FP8/MX tensor");
    } else {
        throw std::runtime_error("unsupported full-precision HF dtype " + values.dtype + ": " + values.name);
    }
    return record;
}

Record experts(std::string name, const std::map<std::size_t, const Record*>& records) {
    const auto expert_count = records.rbegin()->first + 1;
    if (records.size() != expert_count) {
        throw std::runtime_error("native HF expert projection has missing expert IDs: " + name);
    }

    Record aggregate;
    aggregate.metadata.name = std::move(name);
    aggregate.metadata.dtype = "NATIVE-EXPERTS";
    aggregate.metadata.stored_dtype = "NATIVE-EXPERTS";
    std::vector<std::int64_t> shape;
    std::uint64_t logical_offset = 0;
    for (const auto& [expert, record] : records) {
        const auto& tensor_name = record->metadata.name;
        if (!record->metadata.shape || record->metadata.shape->size() != 2 || record->segments.empty()) {
            throw std::runtime_error("native HF expert must be rank two: " + tensor_name);
        }
        if (shape.empty()) {
            shape = *record->metadata.shape;
            if (shape[0] <= 0 || shape[1] <= 0 || shape[0] > std::numeric_limits<std::uint32_t>::max() ||
                shape[1] > std::numeric_limits<std::uint32_t>::max()) {
                throw std::runtime_error("native HF expert geometry exceeds source index: " + tensor_name);
            }
            const auto output = static_cast<std::uint32_t>(shape[0]);
            const auto input = static_cast<std::uint32_t>(shape[1]);
            append(aggregate, logical_offset,
                   encoding::mfe::header(static_cast<std::uint32_t>(expert_count), output, input,
                                         static_cast<std::uint32_t>(expert_count)));
        } else if (shape != *record->metadata.shape) {
            throw std::runtime_error("native HF expert projection has mixed geometry: " + aggregate.metadata.name);
        }

        append(aggregate, logical_offset,
               encoding::mfe::expert_prefix(static_cast<std::int32_t>(expert), record->metadata.dtype,
                                            record->metadata.nbytes));
        for (const auto& segment : record->segments)
            append(aggregate, logical_offset, segment);
    }
    aggregate.metadata.nbytes = logical_offset;
    aggregate.metadata.shape = std::vector<std::int64_t>{static_cast<std::int64_t>(expert_count), shape[0], shape[1]};
    return aggregate;
}

} // namespace tyloi::weights::hf

namespace tyloi::weights {

MlxAffineBinding mlx_affine_binding(const Safetensors& source, const Metadata& quantization,
                                    const TensorMetadata& values) {
    if (!quantization.is_object() || values.dtype != "U32" || !values.shape || values.shape->empty() ||
        values.name.size() < 7 || values.name.substr(values.name.size() - 7) != ".weight")
        throw std::invalid_argument("MLX affine weight has no valid quantization configuration: " + values.name);
    const auto module = values.name.substr(0, values.name.size() - 7);
    const auto& config = quantization.contains(module) ? quantization.at(module) : quantization;
    if (!config.is_object() || config.value("mode", std::string("affine")) != "affine")
        throw std::invalid_argument("unsupported MLX quantization mode: " + module);
    MlxAffineBinding binding;
    auto& layout = binding.layout;
    layout.bits = config.value("bits", quantization.value("bits", 4));
    layout.group_size = config.value("group_size", quantization.value("group_size", 64));
    if (layout.bits < 1 || values.shape->back() < 1 ||
        values.shape->back() > std::numeric_limits<std::int64_t>::max() / 32 || values.shape->back() * 32 % layout.bits)
        throw std::invalid_argument("invalid MLX affine packed row: " + module);
    layout.shape = *values.shape;
    layout.shape.back() = layout.shape.back() * 32 / layout.bits;
    binding.scales = module + ".scales";
    binding.biases = module + ".biases";
    const auto* scales = source.find(binding.scales);
    const auto* biases = source.find(binding.biases);
    if (!scales || !biases || !scales->shape || !biases->shape || biases->dtype != scales->dtype)
        throw std::invalid_argument("MLX affine scales/biases are missing or incompatible: " + module);
    layout.scale_dtype = scales->dtype;
    layout.validate();
    auto scale_shape = layout.shape;
    scale_shape.back() /= layout.group_size;
    if (*scales->shape != scale_shape || *biases->shape != scale_shape || scales->nbytes != layout.scales_bytes ||
        biases->nbytes != layout.scales_bytes || values.nbytes != layout.values_bytes)
        throw std::invalid_argument("MLX affine packed/scales/biases extents disagree: " + module);
    binding.prefix = layout.prefix();
    layout.prefix_bytes = binding.prefix.size();
    layout.validate();
    return binding;
}

} // namespace tyloi::weights
