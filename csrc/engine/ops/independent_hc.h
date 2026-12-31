#pragma once
#include "engine/tensor/tensor.h"
#include <memory>

namespace tyloi::ops {
struct IndependentHcConfig {
    std::int64_t streams = 0;
    double epsilon = 1e-6, gate_epsilon = 0, post_scale = 2;
};
// Immutable routing parameters; recurrent residuals remain owned by the model.
class IndependentHc {
  public:
    struct Result {
        tensor::Tensor branch, post;
    };
    IndependentHc(const tensor::Tensor& function, const tensor::Tensor& scale, const tensor::Tensor& bias,
                  IndependentHcConfig config);
    ~IndependentHc();
    IndependentHc(IndependentHc&&) noexcept;
    IndependentHc& operator=(IndependentHc&&) noexcept;
    void prepare(const tensor::Tensor& norm, tensor::ScalarType dtype) const;
    Result pre(const tensor::Tensor& residual, const tensor::Tensor& norm = {}) const;
    std::pair<tensor::Tensor, Result> pre_after(const tensor::Tensor& residual, const tensor::Tensor& update,
                                                const Result& previous, const tensor::Tensor& norm = {},
                                                const tensor::Tensor& update_norm = {}) const;
    static tensor::Tensor post(const tensor::Tensor& residual, const tensor::Tensor& update, const Result& previous,
                               const tensor::Tensor& update_norm = {}, double epsilon = 1e-6);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace tyloi::ops
