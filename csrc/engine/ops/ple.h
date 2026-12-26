#pragma once

#include "engine/tensor/tensor.h"
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace tyloi::ops {
struct PleWeights {
    Tensor key, value, key_norm, query_norm, conv_norm, conv;
};

// Register backend kernels for the immutable PLE geometry during model loading.
void prepare_ple(const PleWeights&, std::int64_t hidden, std::int64_t streams, std::int64_t dilation, double eps);

// Compute PLE from prepared embedding rows and update request-owned convolution history.
Tensor ple(const Tensor& input, const Tensor& embeddings, const PleWeights& weights, Tensor& convolution, bool cache,
           std::int64_t hidden, std::int64_t streams, std::int64_t dilation, double eps,
           std::vector<Tensor>* checkpoints = nullptr, std::size_t checkpoint_offset = 0);

struct PleRow {
    Tensor input, embeddings;
    Tensor* convolution = nullptr;
    std::vector<Tensor>* checkpoints = nullptr;
};
// Share projection and gating work while retaining independent recurrence tapes.
std::vector<Tensor> ple_batch(std::span<const PleRow> rows, const PleWeights& weights, std::int64_t hidden,
                              std::int64_t streams, std::int64_t dilation, double eps);

struct PleTreeRow {
    Tensor input, embeddings, convolution;
    std::span<const int> parents;
};
struct PleTreeResult {
    Tensor output, normalized;
};
// Evaluate ancestor convolution without publishing a speculative branch.
// Packed tensors concatenate the request rows along the token axis.
std::vector<PleTreeResult> ple_tree_batch(std::span<const PleTreeRow>, const PleWeights&, std::int64_t hidden,
                                          std::int64_t streams, std::int64_t dilation, double eps,
                                          const Tensor& packed_input = {}, Tensor* packed_output = nullptr,
                                          const Tensor& packed_embeddings = {});
} // namespace tyloi::ops
