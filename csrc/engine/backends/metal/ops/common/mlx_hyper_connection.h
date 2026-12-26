#pragma once

#include <optional>
#include <utility>

#include <mlx/mlx.h>

namespace tyloi::metal {

struct MlxHyperNorm {
    mlx::core::array weights;
    float epsilon;
    MlxHyperNorm(mlx::core::array value, float eps) : weights(std::move(value)), epsilon(eps) {}
    const mlx::core::array& weight() const { return weights; }
    float eps() const { return epsilon; }
    int width() const { return weights.shape(-1); }
    mlx::core::array operator()(const mlx::core::array& input, std::optional<mlx::core::Dtype> output = {}) const {
        auto value = mlx::core::astype(mlx::core::fast::rms_norm(input, weights, epsilon), input.dtype());
        return output ? mlx::core::astype(value, *output) : value;
    }
};

struct MlxHyperConnectionConfig {
    int streams = 0;
    int sinkhorn_iterations = 0;
    float norm_epsilon = 1e-6f;
    float gate_epsilon = 0.0f;
    float pre_scale = 1.0f;
    float post_scale = 2.0f;
};

struct MlxHyperConnectionState {
    mlx::core::array branch;
    mlx::core::array post;
    std::optional<mlx::core::array> combination;
};

// Fuse the residual RMS and narrow projection for a small decode batch.
std::optional<mlx::core::array> mlx_hyper_connection_decode_projection(const mlx::core::array& residual,
                                                                       const mlx::core::array& weight, float epsilon);

class MlxHyperConnection {
  public:
    MlxHyperConnection(mlx::core::array weight, mlx::core::array bias, MlxHyperConnectionConfig config,
                       std::optional<mlx::core::array> projection_scale = std::nullopt);

    // When supplied, normalize the collapsed branch before returning it.
    MlxHyperConnectionState collapse(const mlx::core::array& residual, const MlxHyperNorm* branch_norm = nullptr,
                                     bool packed_decode = false) const;
    std::pair<mlx::core::array, MlxHyperConnectionState>
    expand_and_collapse(const mlx::core::array& residual, const mlx::core::array& branch,
                        const MlxHyperConnectionState& state, const MlxHyperNorm* branch_norm = nullptr,
                        bool packed_decode = false, const MlxHyperNorm* update_norm = nullptr) const;
    static mlx::core::array expand(const mlx::core::array& residual, const mlx::core::array& branch,
                                   const MlxHyperConnectionState& state);

  private:
    mlx::core::array weight_;
    mlx::core::array prefill_weight_;
    mlx::core::array bias_;
    MlxHyperConnectionConfig config_;
    std::optional<mlx::core::array> projection_scale_;
};

} // namespace tyloi::metal
