#pragma once

#include "source.h"
#include "engine/weights/encoding/dense/blob.h"

bool is_quant_dtype(const std::string& dtype);

namespace tyloi {

const TensorMetadata& require_tensor(const source::Source& source, std::string_view name);
bool has_tensor(const source::Source& source, std::string_view name) noexcept;
bool has_tensor_prefix(const source::Source& source, std::string_view prefix);
std::vector<std::uint8_t> read_tensor(const source::Source& source, std::string_view name);
dense::Layout read_dense_layout(const source::Source& source, const TensorMetadata& record, std::size_t item_size,
                                std::optional<std::size_t> expected_rank = std::nullopt);
std::vector<std::uint8_t> read_asset(const source::Source& source, std::string_view name);
std::string read_asset_text(const source::Source& source, std::string_view name);

} // namespace tyloi
