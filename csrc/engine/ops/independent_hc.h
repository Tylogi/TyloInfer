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
        Tensor branch, post;
    };
    IndependentHc(const Tensor& function, const Tensor& scale, const Tensor& bias, IndependentHcConfig config);
    ~IndependentHc();
    IndependentHc(IndependentHc&&) noexcept;
    IndependentHc& operator=(IndependentHc&&) noexcept;
    void prepare(const Tensor& norm, ScalarType dtype) const;
    Result pre(const Tensor& residual, const Tensor& norm = {}) const;
    std::pair<Tensor, Result> pre_after(const Tensor& residual, const Tensor& update, const Result& previous,
                                        const Tensor& norm = {}, const Tensor& update_norm = {}) const;
    static Tensor post(const Tensor& residual, const Tensor& update, const Result& previous,
                       const Tensor& update_norm = {}, double epsilon = 1e-6);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace tyloi::ops
