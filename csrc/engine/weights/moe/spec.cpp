#include "engine/weights/moe/spec.h"

#include <climits>
#include <stdexcept>

namespace tyloi::weights {
void validate_expert_geometry(std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down, bool ungated) {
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

} // namespace tyloi::weights
