#pragma once

#include "engine/generation/mtp/policy.h"
#include "engine/generation/sampling.h"
#include "engine/requests/sampling.h"
#include "engine/backends/cuda/ops/sampling/launch.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace tyloi::cuda {

class SamplingOps {
  public:
    using DenseTensor = tensor::DenseTensor;
    using Params = engine::SamplingParams;

    SamplingOps()
        : random_host_(::tyloi::cuda::empty(
              {1}, tensor::TensorOptions().dtype(tensor::kFloat32).device(tensor::kCPU).pinned_memory(true))),
          random_cuda_(
              ::tyloi::cuda::empty({1}, tensor::TensorOptions().dtype(tensor::kFloat32).device(tensor::kCUDA))) {}

    const tensor::DenseTensor& random_host() const noexcept { return random_host_; }

    static tensor::DenseTensor token_counts(const tensor::DenseTensor& ids, std::int64_t vocabulary,
                                            tensor::DenseTensor storage = {}) {
        if (!storage.defined())
            storage = ::tyloi::cuda::empty({vocabulary}, ids.options().dtype(tensor::kInt32));
        storage.zero_();
        sample_token_counts_add_cuda(storage, ids);
        return storage;
    }

    tensor::DenseTensor sample_greedy(tensor::DenseTensor logits) { return ::sample_greedy_cuda(std::move(logits)); }

    tensor::DenseTensor sample_stochastic(tensor::DenseTensor logits, float random, const Params& params) {
        *random_host_.data_ptr<float>() = random;
        random_cuda_.copy_(random_host_, true);
        return sample_stochastic(std::move(logits), random_cuda_, params);
    }

    tensor::DenseTensor sample_stochastic(tensor::DenseTensor logits, tensor::DenseTensor random_cuda,
                                          const Params& params) {
        if (params.top_k > 0) {
            return ::sample_top_k_top_p_cuda(std::move(logits), std::move(random_cuda), params.temperature,
                                             params.top_k, params.top_p);
        }
        return ::sample_softmax_cuda(std::move(logits), std::move(random_cuda), params.temperature);
    }

    tensor::DenseTensor apply_penalties(tensor::DenseTensor logits, const tensor::DenseTensor& counts,
                                        const Params& params) {
        return ::sample_apply_penalties_cuda(std::move(logits), counts, params.presence_penalty,
                                             params.frequency_penalty, params.repetition_penalty);
    }

    static tensor::DenseTensor constrain(const tensor::DenseTensor& logits,
                                         const engine::TokenConstraintPtr& token_constraint) {
        auto masked = logits.to(tensor::kCPU, tensor::kFloat32).contiguous();
        token_constraint->apply(masked.data_ptr<float>(), static_cast<std::size_t>(masked.numel()));
        return masked;
    }

  private:
    tensor::DenseTensor random_host_;
    tensor::DenseTensor random_cuda_;
};

using Sampler = tyloi::engine::Sampler;

} // namespace tyloi::cuda
