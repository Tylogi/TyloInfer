#pragma once

#include "engine/weights/placement.h"

#include <cstdint>
#include <climits>
#include <memory>
#include <span>
#include <stdexcept>

namespace tyloi {
class MfeTensor;
}

namespace tyloi::weights {

inline void validate_expert_geometry(std::span<const Tensor> gate_up, const Tensor& down, bool ungated = false) {
    if (gate_up.empty() || gate_up.size() > 2 || !down || down.dim() != 3 || (ungated && gate_up.size() != 1))
        throw std::invalid_argument("invalid routed expert projections");
    for (const auto& bank : gate_up)
        if (!bank || bank.dim() != 3 || bank.size(0) <= 0 || bank.size(0) > INT_MAX || bank.size(1) <= 0 ||
            bank.size(2) <= 0)
            throw std::invalid_argument("invalid selected expert bank");
    const auto& first = gate_up.front();
    if (down.size(0) != first.size(0) || down.size(1) != first.size(2) || down.size(2) <= 0 ||
        (gate_up.size() == 2 && (gate_up[1].size(0) != first.size(0) || gate_up[1].size(1) != first.size(1) ||
                                 gate_up[1].size(2) != first.size(2))) ||
        (gate_up.size() == 1 && !ungated ? first.size(1) % 2 != 0 || first.size(1) / 2 != down.size(2)
                                         : first.size(1) != down.size(2)))
        throw std::invalid_argument("incompatible selected expert bank shapes");
}

void prepare_experts(std::span<const ::tyloi::Tensor> gate_up, const ::tyloi::Tensor& down, std::int64_t top_k,
                     double limit);

bool cached(const ::tyloi::Tensor& bank);
bool expert_parallel(const ::tyloi::Tensor& gate_up, const ::tyloi::Tensor& down);

} // namespace tyloi::weights

namespace tyloi::cuda {

bool supports_projection_glu_epilogue(const MfeTensor& weight);
bool can_reuse_activation_for(const MfeTensor& producer, const MfeTensor& consumer);
bool supports_clamped_swiglu(const MfeTensor& weight);
} // namespace tyloi::cuda

std::shared_ptr<const tyloi::MfeTensor> stage_cpu_mixed_moe(const std::shared_ptr<const tyloi::MfeTensor>& runtime,
                                                            bool heterogeneous);
