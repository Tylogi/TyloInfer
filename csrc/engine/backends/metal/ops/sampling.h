#pragma once

#include "engine/tensor/tensor.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace tyloi::metal::ops {

inline constexpr int kHierarchicalTopK = 128;

void decode_commit(const tensor::Tensor& next, tensor::Tensor& generated, tensor::Tensor& step, tensor::Tensor& input,
                   tensor::Tensor& position, tensor::Tensor& length);
tensor::Tensor sample_greedy(const tensor::Tensor& logits);
tensor::Tensor sample_stochastic(const tensor::Tensor& logits, const tensor::Tensor& random, double temperature,
                                 std::int64_t top_k, double top_p);
void add_token_counts(tensor::Tensor& counts, const tensor::Tensor& ids);
void apply_penalties(tensor::Tensor& logits, const tensor::Tensor& counts, double presence, double frequency,
                     double repetition);
std::pair<std::vector<float>, std::vector<std::int64_t>> read_topk(const tensor::Tensor& logits, std::int64_t count);

} // namespace tyloi::metal::ops
