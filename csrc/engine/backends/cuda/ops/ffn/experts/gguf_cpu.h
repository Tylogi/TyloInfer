#pragma once

#include "engine/backends/cpu/native/gguf_cpu.h"
#include "engine/backends/cpu/native/gguf_cpu_activation.h"
#include "engine/backends/cuda/executor/graph/routed.h"
#include "engine/backends/cuda/ops/ffn/experts/host.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"
#include "engine/weights/cache/routed_cache.h"
#include "engine/weights/moe/ggml_bank.h"

namespace tyloi::cuda::gguf {

// Compatibility for existing arithmetic fixtures. All selection, leases,
// scratch and worker execution belong to the public host operator.
class HostExpertMath : public cuda::HostExpertMath {
    static std::optional<Plan> make_plan(const std::array<const GgmlExpertBank*, 3>& banks) {
        std::array<Tensor, 3> weights;
        for (std::size_t role = 0; role < banks.size(); ++role) {
            if (!banks[role])
                return std::nullopt;
            // Copy representation metadata only; payloads and cache stay shared.
            weights[role] = Tensor(std::make_shared<GgmlExpertBank>(*banks[role]));
        }
        return cuda::HostExpertMath::plan(
            weights, kFloat16, {::tyloi::ops::MlpActivation::silu_gated, 0, SwiGluExpression::sigmoid_product});
    }
    static Plan require_plan(const std::array<const GgmlExpertBank*, 3>& banks) {
        auto plan = make_plan(banks);
        if (!plan)
            throw std::invalid_argument("host expert arithmetic capability is unavailable");
        return std::move(*plan);
    }

  public:
    static bool supports(const std::array<const GgmlExpertBank*, 3>& banks, int rows) {
        return rows > 0 && bool(make_plan(banks));
    }
    HostExpertMath(RoutedHostBuffers& buffers, std::array<const GgmlExpertBank*, 3> banks)
        : cuda::HostExpertMath(buffers, banks, require_plan(banks)) {}
};

} // namespace tyloi::cuda::gguf
