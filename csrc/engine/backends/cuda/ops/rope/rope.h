#pragma once

#include "backend.h"
#include "engine/ops/ops.h"

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace tyloi::cuda::ops {
tyloi::ops::RopeTable rope_table(int64_t positions, int64_t dimension, double base, tensor::Device device,
                                 int64_t frequency_dim, int64_t active_pairs);
tensor::DenseTensor rope(tensor::DenseTensor input, tensor::DenseTensor positions, const tyloi::ops::RopeTable& table,
                         bool bf16, bool grid_mrope_positions);
} // namespace tyloi::cuda::ops

struct RopeCache {
    tyloi::tensor::DenseTensor cos;
    tyloi::tensor::DenseTensor sin;
    tyloi::tensor::DenseTensor sections;
    tyloi::tensor::DenseTensor empty_sections;
    tyloi::tensor::DenseTensor interleaved_order;
    tyloi::tensor::DenseTensor interleaved_inverse;
    int64_t rotary_dim = 0;

    RopeCache() = default;
    RopeCache(int64_t max_positions, int64_t dim, double base, int64_t frequency_dim = 0, int64_t active_pairs = -1,
              tyloi::tensor::Device device = tyloi::tensor::Device(tyloi::tensor::kCUDA),
              bool official_reciprocal_frequencies = false, tyloi::ops::YarnScaling yarn = {});

    void configure_mrope(const std::vector<int64_t>& configured_sections, bool interleaved,
                         int64_t configured_rotary_dim, tyloi::tensor::Device device);
    tyloi::ops::RopeTable view() const;
    tyloi::tensor::DenseTensor apply(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor pos,
                                     bool grid_mrope_positions = false) const;
    tyloi::tensor::DenseTensor apply_bf16(bool fused, tyloi::tensor::DenseTensor x,
                                          tyloi::tensor::DenseTensor pos) const;
};

namespace tyloi::cuda {

// Computes rotate-half frequencies for logical [axis,batch,token] positions.
// Uses FP32 for F32 inputs and FP16 otherwise, without a resident table.
class RotaryEmbedding {
  public:
    RotaryEmbedding(int64_t dimension, int64_t maximum, double base, std::vector<int64_t> sections, bool interleaved,
                    bool fused, tyloi::ops::YarnScaling yarn = {});
    tensor::DenseTensor forward(const tensor::DenseTensor& value, const tensor::DenseTensor& positions) const;
    // Switch only after execution and captured graphs using this module finish.
    void set_fused(bool enabled) { fused_ = enabled; }
    bool fused() const;
    tensor::DenseTensor pool_normalized(const tensor::DenseTensor& index, const tensor::DenseTensor& weight,
                                        const tensor::DenseTensor& positions, int64_t pool, double eps,
                                        const tensor::DenseTensor& completion_position = {},
                                        const tensor::DenseTensor& first_position = {},
                                        bool complete_only = false) const;
    bool pool_normalized_into(const tensor::DenseTensor& index, const tensor::DenseTensor& weight,
                              const tensor::DenseTensor& positions, const tensor::DenseTensor& cache_positions,
                              const tensor::DenseTensor& output, int64_t pool, int64_t maximum, double eps) const;
    tensor::DenseTensor forward_normalized(const tensor::DenseTensor& value, const tensor::DenseTensor& weight,
                                           const tensor::DenseTensor& positions, double eps,
                                           const tensor::DenseTensor& key_cache = {},
                                           const tensor::DenseTensor& cache_positions = {},
                                           const tensor::DenseTensor& projected_value = {},
                                           const tensor::DenseTensor& value_cache = {}) const;
    std::vector<tensor::DenseTensor> forward_normalized_grouped(
        const std::vector<tensor::DenseTensor>& values, const std::vector<tensor::DenseTensor>& weights,
        const tensor::DenseTensor& positions, double eps, int cache_entry = 1,
        const tensor::DenseTensor& key_cache = {}, const tensor::DenseTensor& cache_positions = {},
        const tensor::DenseTensor& projected_value = {}, const tensor::DenseTensor& value_cache = {}) const;

  private:
    int64_t dimension_, maximum_;
    double base_;
    std::vector<int64_t> sections_;
    bool interleaved_;
    bool fused_;
    tyloi::ops::YarnScaling yarn_;
    struct Prepared {
        tensor::DenseTensor frequencies, axes;
    };
    Prepared prepare_parameters(const tensor::DenseTensor& value) const;
    mutable std::mutex prepared_mutex_;
    mutable std::unordered_map<int, Prepared> prepared_;
};

} // namespace tyloi::cuda
