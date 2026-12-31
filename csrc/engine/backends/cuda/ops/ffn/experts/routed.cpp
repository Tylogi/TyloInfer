#include "routed.h"
#include "engine/backends/cuda/ops/ffn/experts/moe.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"
#include "engine/backends/cuda/ops/projection/quant_linear.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/ops/activation.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/ffn/experts/prefill.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/executor/residency/mfe.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/weights/moe/spec.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/backends/cuda/executor/residency/image_provider.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/tq/routed.h"

#include <array>
#include <climits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace tyloi::cuda::ops {
tyloi::ops::SelectedExperts topk(tensor::DenseTensor logits, std::int64_t count, const tyloi::ops::MoeRouting& routing,
                                 const tensor::DenseTensor* bias) {
    MfqCudaGuard guard(logits.device().index);
    MfqOptional<tensor::DenseTensor> selection_bias = mfq_nullopt;
    if (bias)
        selection_bias = *bias;
    auto result =
        moe_topk_cuda(logits.dense().contiguous(), count, routing.activation == tyloi::ops::RouterActivation::sigmoid,
                      routing.activation == tyloi::ops::RouterActivation::sqrt_softplus, routing.normalize,
                      routing.delayed_softmax, selection_bias, 1e-20, routing.scale);
    return {std::make_shared<tensor::DenseTensor>(result.at(0)), std::make_shared<tensor::DenseTensor>(result.at(1))};
}
tensor::DenseTensor expert_scale(tensor::DenseTensor weights, tensor::DenseTensor ids,
                                 const tensor::DenseTensor& scales) {
    MfqCudaGuard guard(weights.device().index);
    return moe_apply_expert_scale_cuda(weights.dense(), ids.dense(), scales.dense());
}
tensor::DenseTensor weighted_reduce(tensor::DenseTensor pairs, tensor::DenseTensor weights) {
    MfqCudaGuard guard(pairs.device().index);
    return moe_weighted_reduce_cuda(pairs.dense(), weights.dense());
}
tyloi::ops::RoutedGeglu routed_geglu(tensor::DenseTensor input, tensor::DenseTensor ids,
                                     const tensor::Tensor& gate_bank, const tensor::Tensor& down_bank, bool trace) {
    const auto* dense_gate = gate_bank.representation<tensor::DenseTensor>();
    const auto* dense_down = down_bank.representation<tensor::DenseTensor>();
    const auto* tq_gate = gate_bank.representation<TqBank>();
    const auto* tq_down = down_bank.representation<TqBank>();
    const auto* gguf_gate = gate_bank.representation<GgmlExpertBank>();
    const auto* gguf_down = down_bank.representation<GgmlExpertBank>();
    const auto* gate_images = weights::expert_images(gate_bank, input.device());
    const auto* down_images = weights::expert_images(down_bank, input.device());
    constexpr const MfeTensor* gate = nullptr;
    constexpr const MfeTensor* down = nullptr;
    if ((!dense_gate && !tq_gate && !gguf_gate && !gate && !gate_images) ||
        (!dense_down && !tq_down && !gguf_down && !down && !down_images))
        throw std::invalid_argument("unsupported routed GEGLU expert tensor layout");
    for (const auto* bank : {dense_gate, dense_down}) {
        if (!bank)
            continue;
        if (bank->is_encoded() || !bank->is_contiguous() || bank->device() != input.device() ||
            (bank->scalar_type() != tensor::kFloat16 && bank->scalar_type() != tensor::kBFloat16 &&
             bank->scalar_type() != tensor::kFloat32))
            throw std::invalid_argument("dense expert bank must be contiguous CUDA F16/BF16/F32 on the input device");
    }
    for (const auto* bank : {tq_gate, tq_down}) {
        if (bank && (!bank->defined() || !bank->slices.empty()))
            throw std::invalid_argument("routed GEGLU does not support TQ expert-parallel slices");
    }
    if (gate_bank.size(0) > INT_MAX || gate_bank.size(1) > INT_MAX || gate_bank.size(2) > INT_MAX ||
        down_bank.size(1) > INT_MAX || ids.size(0) > INT_MAX / ids.size(1) ||
        ((tq_gate || tq_down) && ids.size(1) > 65535))
        throw std::invalid_argument("routed GEGLU geometry exceeds CUDA limits");
    MfqCudaGuard guard(input.device().index);
    auto& executor = Executor::current();
    const auto project = executor.projector(Executor::current_ffn());
    auto& profiler = executor.profiler();
    input = input.contiguous();
    const auto shared_projection = [&](const tensor::Tensor& weight, const weights::RoutedExpertBank* images) {
        return images && (supports_indexed_experts(weight, ids.size(0), ids.size(1)) ||
                          bool(expert_prefill_operator(weight, input.device()).project));
    };
    const bool shared_gate = shared_projection(gate_bank, gate_images);
    const bool shared_down = shared_projection(down_bank, down_images);
    if ((gate_images && !shared_gate && !tq_gate) || (down_images && !shared_down && !tq_down))
        throw std::invalid_argument("routed GEGLU image representation has no projection operator");
    if (shared_gate && shared_down) {
        tyloi::ops::RoutedGeglu result;
        const auto activate = [&](const tensor::DenseTensor& packed, const tensor::DenseTensor&) {
            if (trace)
                result.gate_up =
                    std::make_shared<tensor::DenseTensor>(packed.to(tensor::kFloat32).contiguous().clone());
            auto hidden = moe_geglu_split_cuda(packed.to(tensor::kFloat16).contiguous());
            if (trace)
                result.hidden = std::make_shared<tensor::DenseTensor>(hidden.to(tensor::kFloat32).contiguous().clone());
            return hidden;
        };
        const std::span joined{&gate_bank, std::size_t{1}};
        auto pairs = ::tyloi::ops::routed_activated_pairs(joined, down_bank, ids, input, activate, 0,
                                                          static_cast<int>(ids.size(0)), 0, 1, trace);
        result.pairs = std::make_shared<tensor::DenseTensor>(std::move(pairs));
        return result;
    }
    tyloi::ops::RoutedGeglu result;
    std::optional<weights::ExpertRows> gguf_rows;
    if (gguf_gate || gguf_down || shared_gate || shared_down)
        gguf_rows = weights::group_expert_rows(ids, gate_bank.size(0));
    tensor::DenseTensor packed;
    if (dense_gate)
        packed = dense_routed_projection(*dense_gate, input, ids);
    else if (gguf_gate || shared_gate)
        packed = project.run(gate_bank, input, *gguf_rows);
    else
        packed = project.run(gate_bank, input, ids);
    if (trace)
        result.gate_up = std::make_shared<tensor::DenseTensor>(packed.to(tensor::kFloat32).contiguous().clone());
    auto hidden = moe_geglu_split_cuda(packed.to(tensor::kFloat16).contiguous());
    if (trace)
        result.hidden = std::make_shared<tensor::DenseTensor>(hidden.to(tensor::kFloat32).contiguous().clone());
    tensor::DenseTensor pairs;
    if (dense_down)
        pairs = dense_routed_projection(*dense_down, hidden, ids);
    else if (gguf_down || shared_down)
        pairs = project.run(down_bank, hidden, *gguf_rows);
    else
        pairs = project.run(down_bank, hidden, ids);
    result.pairs = std::make_shared<tensor::DenseTensor>(std::move(pairs));
    return result;
}

} // namespace tyloi::cuda::ops
