#pragma once

#include "engine/tensor/tensor.h"
#include "engine/weights/encoding/tq/tensor.h"
#include "engine/weights/encoding/tq/rows.h"

#include <span>

// Shared TQ wire-to-device conversion used by ordinary loads, row lookups and
// the routed expert cache. Model-source loading does not participate.
std::size_t tq_image_bytes(const tyloi::TqLayout& layout);
void write_tq_image(std::span<std::uint8_t> image, std::span<const std::uint8_t> blob,
                    const tyloi::TqLayout& layout);
std::vector<std::uint8_t> tq_image(
    const std::vector<std::uint8_t>& blob, const tyloi::TqLayout& layout);
tyloi::encoding::Tq tq_image_layout(const tyloi::TqLayout& layout);
::tyloi::encoding::TqTensor tq_view(::tyloi::DenseTensor image,
                 const tyloi::TqLayout& layout, std::int64_t columns);
::tyloi::encoding::TqTensor promote_tq(const ::tyloi::encoding::TqTensor& weight,
                    const ::tyloi::Device& device);
::tyloi::encoding::TqTensor to_device_tq(const std::vector<std::uint8_t>&,
                      std::int64_t input_columns, int device, bool cuda = true);
