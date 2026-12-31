#include "engine/ops/engram.h"
#include "engine/ops/ops.h"
#include "engine/backends/cuda/kernels/attention/deepseek_v41.h"
#include "backend.h"
#include <utility>

namespace tyloi::ops {
EngramWeights engram_weights(const tensor::Tensor& projection, const tensor::Tensor& query, const tensor::Tensor& key) {
    tensor::Tensor product{tensor::DenseTensor{}};
    const MfqCudaGuard guard(query.device());
    auto q = query.dense().to(tensor::kFloat32).contiguous();
    auto k = key.dense().to(tensor::kFloat32).contiguous();
    product.dense() = (q * k).contiguous();
    return {projection, std::move(product)};
}
tensor::Tensor engram_select(const tensor::Tensor& hidden, const tensor::Tensor& text_rows) {
    tensor::Tensor result{tensor::DenseTensor{}};
    const auto& x = hidden.dense();
    const MfqCudaGuard guard(x.device());
    if (!text_rows.defined() || !text_rows.numel()) {
        result.dense() = x;
        return result;
    }
    auto flat = x.reshape({1, -1, x.size(2), x.size(3)});
    result.dense() = flat.index_select(1, text_rows.dense()).contiguous();
    return result;
}
tensor::Tensor engram(const tensor::Tensor& hidden, const tensor::Tensor& selected, const tensor::Tensor& gathered,
                      const EngramWeights& weights, double eps, const tensor::Tensor& text_rows) {
    tensor::Tensor result{tensor::DenseTensor{}}, projected{tensor::DenseTensor{}}, gated{tensor::DenseTensor{}};
    const auto& x = hidden.dense();
    const MfqCudaGuard guard(x.device());
    if (text_rows.defined() && !text_rows.numel()) {
        result.dense() = x;
        return result;
    }
    projected.dense() = ops::measure("deepseek_v41.engram.projection",
                                     [&] { return ops::project(gathered, weights.projection).dense(); });
    gated.dense() = ops::measure("deepseek_v41.engram.gate_add", [&] {
        return deepseek_v41_engram_gate_add_cuda(selected.dense(), projected.dense().contiguous(),
                                                 weights.query_key.dense(), eps);
    });
    if (!text_rows.defined()) {
        result.dense() = gated.dense();
        return result;
    }
    auto flat = x.reshape({1, -1, x.size(2), x.size(3)});
    auto scattered = flat.clone();
    scattered.index_copy_(1, text_rows.dense(), gated.dense());
    result.dense() = scattered.reshape(x.sizes());
    return result;
}
} // namespace tyloi::ops
