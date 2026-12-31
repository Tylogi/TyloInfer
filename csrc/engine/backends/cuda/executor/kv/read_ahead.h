#pragma once

#include "engine/tensor/tensor.h"
#include <memory>
#include <span>
#include <vector>

namespace tyloi::cuda {

// Each layer supplies the pinned planes it will read. Empty layers use their
// ordinary attention path. Copies run one eligible layer ahead of compute.
class KvReadAhead {
  public:
    using Planes = std::vector<tensor::DenseTensor>;

    KvReadAhead(tensor::Device device, std::span<const Planes> layers);
    ~KvReadAhead();
    Planes take(std::size_t layer);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    void submit_next(std::size_t first);
};

} // namespace tyloi::cuda
