#pragma once

#include "engine/tensor/tensor.h"
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace tyloi::ops {
struct PleWeights {
    tensor::Tensor key, value, key_norm, query_norm, conv_norm, conv;
};

// Register backend kernels for the immutable PLE geometry during model loading.
void prepare_ple(const PleWeights&, std::int64_t hidden, std::int64_t streams, std::int64_t dilation, double eps);

// Compute PLE from prepared embedding rows and update request-owned convolution history.
tensor::Tensor ple(const tensor::Tensor& input, const tensor::Tensor& embeddings, const PleWeights& weights,
                   tensor::Tensor& convolution, bool cache, std::int64_t hidden, std::int64_t streams,
                   std::int64_t dilation, double eps, std::vector<tensor::Tensor>* checkpoints = nullptr,
                   std::size_t checkpoint_offset = 0);

struct PleRow {
    tensor::Tensor input, embeddings;
    tensor::Tensor* convolution = nullptr;
    std::vector<tensor::Tensor>* checkpoints = nullptr;
};
// Share projection and gating work while retaining independent recurrence tapes.
std::vector<tensor::Tensor> ple_batch(std::span<const PleRow> rows, const PleWeights& weights, std::int64_t hidden,
                                      std::int64_t streams, std::int64_t dilation, double eps);

struct PleTreeRow {
    tensor::Tensor input, embeddings, convolution;
    std::span<const int> parents;
};
struct PleTreeResult {
    tensor::Tensor output, normalized;
};
// Evaluate ancestor convolution without publishing a speculative branch.
// Packed tensors concatenate the request rows along the token axis.
std::vector<PleTreeResult> ple_tree_batch(std::span<const PleTreeRow>, const PleWeights&, std::int64_t hidden,
                                          std::int64_t streams, std::int64_t dilation, double eps,
                                          const tensor::Tensor& packed_input = {},
                                          tensor::Tensor* packed_output = nullptr,
                                          const tensor::Tensor& packed_embeddings = {});
} // namespace tyloi::ops
