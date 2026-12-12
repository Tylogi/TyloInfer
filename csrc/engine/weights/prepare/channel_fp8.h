#pragma once

#include "engine/tensor/tensor.h"
#include "engine/weights/encoding/fp8/tensor.h"
#include "engine/weights/source/source.h"

#include <cstdint>
#include <vector>

namespace tyloi::weights {

ChannelFp8Tensor load_channel_fp8(
    const std::vector<std::uint8_t>& payload,
    Device target);
std::optional<TensorFileRange> channel_fp8_file_values(const source::Source&, const TensorMetadata&);
ChannelFp8Tensor load_mapped_channel_fp8(const source::Source&, const TensorMetadata&, const TensorFileRange&);

} // namespace tyloi::weights
