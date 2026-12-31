#pragma once
#include "engine/tensor/tensor.h"
#include <cstdint>
#include <memory>

namespace tyloi::ops {
/** Immutable projections and normalization for gated residual mixing. */
struct ResidualWeights {
    tensor::Tensor norm, down, up, injection;
};
struct ResidualResult {
    tensor::Tensor mixed, residual, gate;
};
// An optional numerical implementation may decline an unsupported input.
// Residency, graph capture and allocation remain owned by the operator.
using ResidualPrepare = ResidualResult (*)(const ResidualWeights&, std::int64_t streams, double eps,
                                           const tensor::Tensor& input, const tensor::Tensor& branch,
                                           const tensor::Tensor& prior_gate);
/** Geometry and numerical policy for gated residual mixing. */
struct ResidualConfig {
    std::int64_t hidden = 0, streams = 0;
    double eps = 0;
    bool final = false;
    /** Execution device, independent of weight residency. */
    tensor::Device target = tensor::Device(tensor::kCUDA, 0);
    /** Preserve the native GGUF/Affine hyper-connection precision policy. */
    bool native_hyper = false;
    double norm_weight_offset = 0;
    ResidualPrepare prepare = nullptr;
    // Zero retains unrestricted callback admission. A package can reject wide
    // inputs before the backend constructs temporary public Tensor handles.
    std::int64_t prepare_max_tokens = 0;
    // Optional numerical projection; an empty result retains the backend path.
    tensor::Tensor (*projection)(const tensor::Tensor&, const tensor::Tensor&) = nullptr;
    // Model-selected reuse of an immutable wide normalized input. Core owns
    // the temporary packet and its existing stream lifetime rules.
    bool reuse_projection_input = false;
    // Optional model policy evaluated against immutable weights before they
    // move into the backend. A decline preserves the original packet lifetime.
    bool (*reuse_projection_input_if)(const ResidualWeights&) = nullptr;
};
/** Identify the numerical stage in graph profiling. */
enum class ResidualRole { none, attention, ffn, final };
/** Execute gated residual mixing with prepared immutable projections. */
class Residual {
  public:
    /** Own the mixed output, residual stream and optional injection gate. */
    using Result = ResidualResult;
    /** Create an empty slot that can later receive a loaded residual layer. */
    Residual();
    /** Prepare projection weights for this residual layer. */
    Residual(ResidualWeights weights, ResidualConfig config);
    ~Residual();
    Residual(Residual&&) noexcept;
    Residual& operator=(Residual&&) noexcept;
    Residual(const Residual&) = delete;
    Residual& operator=(const Residual&) = delete;
    /** Normalize and mix a residual stream before its branch. */
    Result pre(const tensor::Tensor& input, ResidualRole role = ResidualRole::none) const;
    /** Combine a previous branch and prepare the following residual stream. */
    Result pre_after(const tensor::Tensor& input, const tensor::Tensor& residual, const tensor::Tensor& gate,
                     ResidualRole role = ResidualRole::none) const;
    /** Add a computed branch, reusing destination when supported.
     *  Pass residual as destination only after its final use as an input. */
    tensor::Tensor post(const tensor::Tensor& input, const tensor::Tensor& residual, const tensor::Tensor& gate,
                        const tensor::Tensor& destination = {}) const;
    /** Report whether the current backend can chain this input. */
    bool can_chain(const tensor::Tensor& input) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace tyloi::ops
