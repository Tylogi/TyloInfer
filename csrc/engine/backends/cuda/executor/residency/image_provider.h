#pragma once

#include "engine/backends/cuda/executor/residency/bank.h"

namespace tyloi::weights {

// A representation exposes byte storage independently of its matrix operator.
class ExpertImageProvider {
  public:
    virtual ~ExpertImageProvider() = default;
    virtual const RoutedExpertBank* expert_images(tensor::Device device) const = 0;
};

inline const RoutedExpertBank* expert_images(const tensor::Tensor& weight, tensor::Device device) {
    const auto* provider = dynamic_cast<const ExpertImageProvider*>(weight.implementation().get());
    return provider ? provider->expert_images(device) : nullptr;
}

inline bool resident_expert_images(std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down,
                                   tensor::Device device) {
    const auto resident = [device](const tensor::Tensor& weight) {
        const auto* bank = expert_images(weight, device);
        return bank && bank->resident_addresses.defined();
    };
    return !gate_up.empty() && resident(down) && std::all_of(gate_up.begin(), gate_up.end(), resident);
}

} // namespace tyloi::weights
