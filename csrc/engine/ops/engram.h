#pragma once
#include "engine/tensor/tensor.h"

namespace tyloi::ops {
/** Immutable embedding projection and prepared gating weights. */
struct EngramWeights {
    tensor::Tensor projection, query_key;
};
/** Prepare the FP32 query/key product used by Engram gating. */
EngramWeights engram_weights(const tensor::Tensor& projection, const tensor::Tensor& query, const tensor::Tensor& key);
/** Select text rows before the corresponding embedding lookup. */
tensor::Tensor engram_select(const tensor::Tensor& hidden, const tensor::Tensor& text_rows = {});
/** Project gathered rows, apply gating and scatter selected results into the full hidden state. */
tensor::Tensor engram(const tensor::Tensor& hidden, const tensor::Tensor& selected, const tensor::Tensor& gathered,
                      const EngramWeights& weights, double eps, const tensor::Tensor& text_rows = {});
} // namespace tyloi::ops
