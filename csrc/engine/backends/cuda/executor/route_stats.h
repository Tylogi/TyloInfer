#pragma once

#include "engine/backends/cuda/native/tensor/backend.h"

#include <string>
#include <unordered_map>

namespace tyloi::cuda {

class RouteStats {
  public:
    explicit RouteStats(std::string path = {}, bool energy = false);
    RouteStats(const RouteStats&) = delete;
    RouteStats& operator=(const RouteStats&) = delete;

    bool enabled() const { return !path_.empty(); }
    bool energy() const { return enabled() && energy_; }
    void clear() { layers_.clear(); }
    void record(int layer, const tensor::DenseTensor& ids, const tensor::DenseTensor& weights,
                const tensor::DenseTensor& output, int experts);
    void write() const;

  private:
    struct Layer {
        tensor::DenseTensor counts, weight_sum, weight_sq_sum;
        tensor::DenseTensor output_energy, weighted_output_energy;
    };
    std::string path_;
    bool energy_;
    std::unordered_map<int, Layer> layers_;
};

} // namespace tyloi::cuda
