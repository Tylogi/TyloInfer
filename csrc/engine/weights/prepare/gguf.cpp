#include "engine/weights/prepare/gguf.h"

#include "engine/tensor/encoding/ggml/include/ggml.h"
#include "engine/weights/encoding/dense/blob.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tyloi::gguf {
namespace {

std::vector<std::byte> read_record(const Record& record) {
    if (record.tensor.nbytes > std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("model tensor is too large to read");
    std::vector<std::byte> result(static_cast<std::size_t>(record.tensor.nbytes));
    record.read(0, result.data(), result.size());
    return result;
}

} // namespace

Record prepare(const ShardTensorInfo& tensor, std::string name, std::vector<std::int64_t> shape, bool engram_rows) {
    Record record;
    record.file = tensor.file;
    if (tensor.tensor_offset > std::numeric_limits<std::uint64_t>::max() - tensor.data_offset)
        throw std::runtime_error("GGUF tensor offset overflow: " + name);
    record.offset = tensor.data_offset + tensor.tensor_offset;
    if (record.offset > tensor.file_size || tensor.nbytes > tensor.file_size - record.offset)
        throw std::runtime_error("truncated GGUF tensor: " + name);
    const auto type = static_cast<ggml_type>(tensor.type);
    std::string dtype;
    if (engram_rows) {
        if (type != GGML_TYPE_I8 || shape.size() != 2 || shape.back() != 264)
            throw std::runtime_error("unsupported DeepSeek GGUF Engram row encoding");
        shape.back() = 256;
        dtype = "GGUF_ENGRAM_MXFP8";
    } else if (type == GGML_TYPE_F32)
        dtype = "F32";
    else if (type == GGML_TYPE_F16)
        dtype = "F16";
    else if (type == GGML_TYPE_BF16)
        dtype = "BF16";
    else if (type == GGML_TYPE_I32)
        dtype = "I32";
    else if (type == GGML_TYPE_I64)
        dtype = "I64";
    else if (type == GGML_TYPE_F8_E4M3)
        dtype = "F8_E4M3";
    else if (ggml_is_quantized(type))
        dtype = "GGUF_" + std::string(ggml_type_name(type));
    else
        throw std::runtime_error("unsupported GGUF tensor type: " + std::string(ggml_type_name(type)));
    std::transform(dtype.begin(), dtype.end(), dtype.begin(), [](unsigned char c) { return std::toupper(c); });
    if (!engram_rows && !ggml_is_quantized(type) && type != GGML_TYPE_F8_E4M3)
        record.prefix = dense::prefix(shape);
    record.tensor = {std::move(name), dtype, dtype, std::move(shape), tensor.nbytes + record.prefix.size()};
    return record;
}

void normalize(Record& record, const ShardTensorInfo& tensor, bool decay_log) {
    const auto type = static_cast<ggml_type>(tensor.type);
    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16)
        throw std::runtime_error("GGUF normalization requires floating-point tensors: " + record.tensor.name);
    std::vector<std::byte> raw(static_cast<std::size_t>(tensor.nbytes));
    record.read(record.prefix.size(), raw.data(), raw.size());
    record.inline_bytes = dense::prefix(*record.tensor.shape);
    const auto begin = record.inline_bytes.size();
    record.inline_bytes.resize(begin + tensor.elements * sizeof(float));
    for (std::int64_t j = 0; j < tensor.elements; ++j) {
        float value = 0;
        if (type == GGML_TYPE_F32)
            std::memcpy(&value, raw.data() + j * 4, 4);
        else {
            std::uint16_t bits;
            std::memcpy(&bits, raw.data() + j * 2, 2);
            if (type == GGML_TYPE_F16)
                value = ggml_fp16_to_fp32(bits);
            else {
                const std::uint32_t expanded = std::uint32_t(bits) << 16;
                std::memcpy(&value, &expanded, 4);
            }
        }
        if (decay_log) {
            if (!std::isfinite(value) || value >= 0)
                throw std::runtime_error("invalid GGUF GDN decay: " + record.tensor.name);
            value = std::log(-value);
        } else
            value -= 1.f;
        std::memcpy(record.inline_bytes.data() + begin + j * 4, &value, 4);
    }
    record.tensor.dtype = record.tensor.stored_dtype = "F32";
    record.tensor.nbytes = record.inline_bytes.size();
}

Record join(std::string name, const Record& query, const Record& key) {
    const auto& query_tensor = query.tensor;
    const auto& key_tensor = key.tensor;
    if (!query_tensor.shape || !key_tensor.shape || query_tensor.shape->size() != 2 || key_tensor.shape->size() != 2 ||
        query_tensor.shape->back() != key_tensor.shape->back() || query_tensor.dtype != key_tensor.dtype ||
        (query_tensor.dtype != "F32" && query_tensor.dtype != "F16" && query_tensor.dtype != "BF16"))
        throw std::runtime_error("GGUF indexer query/key layouts cannot be joined without changing precision");
    const std::vector<std::int64_t> shape{query_tensor.shape->front() + key_tensor.shape->front(),
                                          query_tensor.shape->back()};
    Record result;
    result.inline_bytes = dense::prefix(shape);
    for (const auto* record : {&query, &key}) {
        const auto bytes = read_record(*record);
        result.inline_bytes.insert(result.inline_bytes.end(), bytes.begin() + record->prefix.size(), bytes.end());
    }
    result.tensor = {std::move(name), query_tensor.dtype, query_tensor.stored_dtype, shape, result.inline_bytes.size()};
    return result;
}

std::array<Record, 2> split_fusion(const Record& packed, int type, std::int64_t hidden,
                                   std::array<std::string, 2> names) {
    const auto format = static_cast<ggml_type>(type);
    if (hidden <= 0 || hidden > INT64_MAX / 2 || !packed.tensor.shape ||
        *packed.tensor.shape != std::vector<std::int64_t>{hidden, 2 * hidden} || ggml_blck_size(format) <= 0 ||
        hidden % ggml_blck_size(format))
        throw std::runtime_error("GGUF MTP fusion layout cannot be split without changing precision");
    const auto row_bytes = ggml_row_size(format, hidden);
    const auto rows = static_cast<std::size_t>(hidden);
    if (!row_bytes || rows > SIZE_MAX / row_bytes / 2 ||
        packed.tensor.nbytes - packed.prefix.size() != 2 * rows * row_bytes)
        throw std::runtime_error("invalid GGUF MTP fusion byte count");
    const auto data = read_record(packed);
    const auto* payload = data.data() + packed.prefix.size();
    const std::vector<std::int64_t> shape{hidden, hidden};
    std::array<Record, 2> result;
    for (std::size_t part = 0; part < result.size(); ++part) {
        auto& output = result[part];
        if (!packed.prefix.empty())
            output.inline_bytes = dense::prefix(shape);
        const auto start = output.inline_bytes.size();
        output.inline_bytes.resize(start + rows * row_bytes);
        for (std::size_t row = 0; row < rows; ++row)
            std::memcpy(output.inline_bytes.data() + start + row * row_bytes, payload + (2 * row + part) * row_bytes,
                        row_bytes);
        output.tensor = {std::move(names[part]), packed.tensor.dtype, packed.tensor.stored_dtype, shape,
                         output.inline_bytes.size()};
    }
    return result;
}

Record join_experts(std::string name, const std::string& bank_prefix, const Record& type_map,
                    const std::unordered_map<std::string, Record>& records, nlohmann::json& layout,
                    std::vector<std::string>& bank_names) {
    if (type_map.tensor.dtype != "I32" || !type_map.tensor.shape || type_map.tensor.shape->size() != 1)
        throw std::runtime_error("invalid GGUF mixed expert type map");
    const auto count = type_map.tensor.shape->front();
    if (count <= 0 || count > (1 << 20) ||
        type_map.tensor.nbytes != type_map.prefix.size() + std::uint64_t(count) * sizeof(std::int32_t))
        throw std::runtime_error("invalid GGUF mixed expert count");
    std::vector<std::int32_t> types(static_cast<std::size_t>(count));
    type_map.read(type_map.prefix.size(), reinterpret_cast<std::byte*>(types.data()), types.size() * sizeof(types[0]));

    struct Bank {
        const Record* record;
        std::uint64_t experts, expert_bytes, consumed = 0;
    };
    std::unordered_map<ggml_type, Bank> banks;
    std::vector<std::int64_t> geometry;
    std::uint64_t offset = 0;
    Record result;
    result.pieces.reserve(types.size());
    layout = nlohmann::json::array();
    for (const auto code : types) {
        if (code < 0 || code >= GGML_TYPE_COUNT)
            throw std::runtime_error("unsupported GGUF mixed expert type");
        const auto type = static_cast<ggml_type>(code);
        auto bank = banks.find(type);
        if (bank == banks.end()) {
            if (ggml_blck_size(type) <= 0 || !ggml_is_quantized(type))
                throw std::runtime_error("unsupported GGUF mixed expert type");
            std::string suffix = ggml_type_name(type), dtype = "GGUF_" + suffix;
            std::transform(suffix.begin(), suffix.end(), suffix.begin(),
                           [](unsigned char c) { return std::tolower(c); });
            std::transform(dtype.begin(), dtype.end(), dtype.begin(), [](unsigned char c) { return std::toupper(c); });
            auto bank_name = bank_prefix + suffix + ".weight";
            const auto found = records.find(bank_name);
            if (found == records.end())
                throw std::runtime_error("GGUF mixed expert format bank is missing");
            const auto& candidate = found->second;
            if (candidate.tensor.dtype != dtype || !candidate.file || !candidate.prefix.empty() ||
                !candidate.tensor.shape || (candidate.tensor.shape->size() != 2 && candidate.tensor.shape->size() != 3))
                throw std::runtime_error("invalid GGUF mixed expert bank");
            const auto& shape = *candidate.tensor.shape;
            const auto rows = shape[shape.size() - 2], width = shape.back();
            const auto experts = shape.size() == 3 ? shape.front() : 1;
            if (rows <= 0 || width <= 0 || experts <= 0 || width % ggml_blck_size(type))
                throw std::runtime_error("invalid GGUF mixed expert geometry");
            if (geometry.empty())
                geometry = {count, rows, width};
            if (geometry[1] != rows || geometry[2] != width)
                throw std::runtime_error("GGUF mixed expert bank dimensions differ");
            const auto row_bytes = ggml_row_size(type, width);
            if (row_bytes > UINT64_MAX / std::uint64_t(rows))
                throw std::runtime_error("GGUF mixed expert size overflows");
            const auto bytes = std::uint64_t(row_bytes) * rows;
            if (!bytes || bytes > UINT64_MAX / std::uint64_t(experts) ||
                candidate.tensor.nbytes != bytes * std::uint64_t(experts))
                throw std::runtime_error("GGUF mixed expert bank size differs from its type map");
            bank = banks.emplace(type, Bank{&candidate, std::uint64_t(experts), bytes}).first;
            bank_names.push_back(std::move(bank_name));
        }
        auto& source = bank->second;
        if (source.consumed >= source.experts || source.expert_bytes > UINT64_MAX - offset)
            throw std::runtime_error("GGUF mixed expert bank size differs from its type map");
        result.pieces.push_back({offset, source.expert_bytes,
                                 source.record->offset + source.consumed * source.expert_bytes, source.record->file});
        layout.push_back({{"dtype", source.record->tensor.dtype}, {"offset", offset}, {"nbytes", source.expert_bytes}});
        offset += source.expert_bytes;
        ++source.consumed;
    }
    for (const auto& [_, bank] : banks)
        if (bank.consumed != bank.experts)
            throw std::runtime_error("GGUF mixed expert bank has unmapped experts");
    result.tensor = {std::move(name), "GGUF_MIXED", "GGUF_MIXED", std::move(geometry), offset};
    return result;
}

Record integers(std::string name, const std::vector<std::int64_t>& values) {
    Record record;
    const std::vector<std::int64_t> shape{static_cast<std::int64_t>(values.size())};
    record.inline_bytes = dense::prefix(shape);
    const auto start = record.inline_bytes.size();
    record.inline_bytes.resize(start + values.size() * sizeof(std::int64_t));
    std::memcpy(record.inline_bytes.data() + start, values.data(), values.size() * sizeof(std::int64_t));
    record.tensor = {std::move(name), "I64", "I64", shape, record.inline_bytes.size()};
    return record;
}

} // namespace tyloi::gguf
