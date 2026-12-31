#pragma once

#include "engine/ops/ops.h"

namespace tyloi::metal::ops {

::tyloi::ops::RopeTable rope_table(std::int64_t positions, std::int64_t dimension, double base, tensor::Device device,
                                   std::int64_t frequency_dim = 0, std::int64_t active_pairs = -1);
::tyloi::ops::RopeTable make_rope(std::int64_t positions, std::int64_t dimension, double base, tensor::Device device,
                                  std::span<const std::int64_t> sections, bool interleaved, bool official,
                                  ::tyloi::ops::YarnScaling yarn);
tensor::Tensor rope(const tensor::Tensor& input, const tensor::Tensor& positions, const ::tyloi::ops::RopeTable& table,
                    bool bf16 = false, bool grid_mrope_positions = false);

} // namespace tyloi::metal::ops
