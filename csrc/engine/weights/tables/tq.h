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

namespace tyloi::weights {

std::vector<std::int64_t> tq_shape(const Source& source, std::string_view name);

std::shared_ptr<encoding::TqTable> tq_table(const Source& source, std::string_view name);

bool is_tq_table(const Source& source, std::string_view name);

std::array<std::int64_t, 2> tq_projection_shape(const Source& source, std::string_view name);

std::size_t tq_image_bytes(const encoding::TqLayout& layout);
void write_tq_image(std::span<std::uint8_t> image, std::span<const std::uint8_t> blob,
                    const encoding::TqLayout& layout);
std::vector<std::uint8_t> tq_image(const std::vector<std::uint8_t>& blob, const encoding::TqLayout& layout);
tyloi::encoding::Tq tq_image_layout(const encoding::TqLayout& layout);

} // namespace tyloi::weights
