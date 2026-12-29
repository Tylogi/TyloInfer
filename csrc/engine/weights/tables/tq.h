#pragma once

#include "engine/tensor/encoding/readers/tq_rows.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/tensor/encoding/tq/tensor.h"
#include "engine/tensor/tensor.h"
#include "engine/weights/source/source.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tyloi {

std::vector<std::int64_t> tq_shape(const tyloi::source::Source& source, std::string_view name);

std::shared_ptr<TqTable> tq_table(const tyloi::source::Source& source, std::string_view name);

bool is_tq_table(const tyloi::source::Source& source, std::string_view name);

std::array<std::int64_t, 2> tq_projection_shape(const tyloi::source::Source& source, std::string_view name);

} // namespace tyloi

std::size_t tq_image_bytes(const tyloi::TqLayout& layout);
void write_tq_image(std::span<std::uint8_t> image, std::span<const std::uint8_t> blob, const tyloi::TqLayout& layout);
std::vector<std::uint8_t> tq_image(const std::vector<std::uint8_t>& blob, const tyloi::TqLayout& layout);
tyloi::encoding::Tq tq_image_layout(const tyloi::TqLayout& layout);
