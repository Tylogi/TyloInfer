#include "engine/models/common/ffn.h"
#include "engine/ops/ffn.h"

#include <stdexcept>
#include <type_traits>

namespace tyloi::models {
namespace {

tensor::Tensor dense_ffn(const Mlp& weights, const tensor::Tensor& input, bool bf16) {
    if (!weights.down())
        throw std::runtime_error("FFN down projection is missing");
    if (bf16)
        return ops::Ffn::bf16(input, weights.gate_up(), weights.down(), weights.activation, weights.swiglu_limit);
    if (weights.important_neurons) {
        const auto& extra = *weights.important_neurons;
        if (!extra.down())
            throw std::runtime_error("FFN down projection is missing");
        return ops::Ffn::additive(input, weights.gate_up(), weights.down(), weights.activation, weights.swiglu_limit,
                                  extra.gate_up(), extra.down(), extra.activation, extra.swiglu_limit);
    }
    return ops::Ffn::dense(input, weights.gate_up(), weights.down(), weights.activation, weights.swiglu_limit);
}

tensor::Tensor project_ffn(const Mlp& weights, const tensor::Tensor& input, bool bf16, bool) {
    return dense_ffn(weights, input, bf16);
}

tensor::Tensor project_ffn(const Moe& weights, const tensor::Tensor& input, bool bf16, bool serial_experts) {
    if (bf16)
        throw std::runtime_error("BF16 routed FFN is unsupported");
    return moe(weights, input, serial_experts);
}

std::optional<tensor::Tensor> normalized_ffn(const Mlp& weights, const tensor::Tensor& norm,
                                             const tensor::Tensor& residual, const tensor::Tensor& value,
                                             double epsilon, double offset) {
    if (weights.important_neurons)
        return std::nullopt;
    return ops::Ffn::residual_rms(residual, value, norm, epsilon, offset, weights.gate_up(), weights.down(),
                                  weights.activation, weights.swiglu_limit);
}

template <class Weights>
tensor::Tensor full(const Weights& weights, const tensor::Tensor& norm, const tensor::Tensor& residual,
                    const tensor::Tensor& attention_output, double epsilon, double offset, bool bf16, bool trace,
                    ops::Trace* trace_output, bool serial_experts = false) {
    if constexpr (std::is_same_v<Weights, Mlp>) {
        if (!bf16 && !(trace && trace_output))
            if (auto fused = normalized_ffn(weights, norm, residual, attention_output, epsilon, offset))
                return std::move(*fused);
    }
    const auto batch = residual.size(0), tokens = residual.size(1), width = residual.size(2);
    auto pair = ops::residual_norm(residual, attention_output, norm, epsilon, offset, bf16);
    auto input = ops::reshape(pair[1], {batch * tokens, width});
    if (trace && trace_output)
        trace_output->emplace_back("qwen.ffn_norm",
                                   ops::clone(ops::contiguous(ops::cast(ops::reshape(input, {batch, tokens, width}),
                                                                        tensor::ScalarType::float32))));
    if constexpr (!std::is_same_v<Weights, Moe>) {
        if (!bf16 && !weights.important_neurons) {
            auto flat_residual = ops::reshape(pair[0], {batch * tokens, width});
            if (auto fused = ops::Ffn::residual(input, flat_residual, weights.gate_up(), weights.down(),
                                                weights.activation, weights.swiglu_limit))
                return ops::reshape(*fused, {batch, tokens, width});
        }
    }
    auto output = ops::reshape(project_ffn(weights, input, bf16, serial_experts), {batch, tokens, width});
    if (trace && trace_output)
        trace_output->emplace_back("qwen.ffn_output",
                                   ops::clone(ops::contiguous(ops::cast(output, tensor::ScalarType::float32))));
    return ops::residual_add(pair[0], output);
}

template <class Weights>
tensor::Tensor linear(const Weights& weights, const std::array<tensor::Tensor, 2>& pair, bool serial_experts) {
    const auto& residual = pair[0];
    const auto batch = residual.size(0), tokens = residual.size(1), width = residual.size(2);
    auto input = ops::reshape(pair[1], {batch * tokens, width});
    if constexpr (!std::is_same_v<Weights, Moe>) {
        if (!weights.important_neurons) {
            auto flat_residual = ops::reshape(pair[0], {batch * tokens, width});
            if (auto fused = ops::Ffn::residual(input, flat_residual, weights.gate_up(), weights.down(),
                                                weights.activation, weights.swiglu_limit, true))
                return ops::reshape(*fused, {batch, tokens, width});
        }
    }
    auto output = ops::reshape(project_ffn(weights, input, false, serial_experts), {batch, tokens, width});
    return ops::recurrent_add(pair[0], output);
}

} // namespace

std::size_t dense_ffn_prefill_bytes(const Mlp& weights, std::int64_t tokens) {
    if (tokens <= 8 || !weights.down())
        return 0;
    // Gate, Up and their product may all be live before the Down projection.
    return tensor::make_contiguous_view(nullptr, std::array<std::int64_t, 3>{3, tokens, weights.down().size(1)},
                                        tensor::kFloat32, weights.down().device())
        .nbytes();
}

tensor::Tensor mlp(const Mlp& weights, const tensor::Tensor& input) {
    if (weights.gate_up().empty() || !weights.down())
        throw std::logic_error("MLP weights are missing");
    return dense_ffn(weights, input, false);
}

tensor::Tensor full_ffn(const Mlp& weights, const tensor::Tensor& norm, const tensor::Tensor& residual,
                        const tensor::Tensor& attention_output, double epsilon, double offset, bool bf16, bool trace,
                        ops::Trace* trace_output) {
    return full(weights, norm, residual, attention_output, epsilon, offset, bf16, trace, trace_output);
}

tensor::Tensor full_ffn(const Ffn& weights, const tensor::Tensor& norm, const tensor::Tensor& residual,
                        const tensor::Tensor& attention_output, double epsilon, double offset, bool bf16, bool trace,
                        ops::Trace* trace_output, bool serial_experts) {
    return std::visit(
        [&](const auto& value) {
            return full(value, norm, residual, attention_output, epsilon, offset, bf16, trace, trace_output,
                        serial_experts);
        },
        weights);
}

tensor::Tensor linear_ffn(const Ffn& weights, const std::array<tensor::Tensor, 2>& prepared, bool serial_experts) {
    return std::visit([&](const auto& value) { return linear(value, prepared, serial_experts); }, weights);
}

tensor::Tensor linear_ffn(const Ffn& weights, const tensor::Tensor& norm, const tensor::Tensor& residual,
                          const tensor::Tensor& attention_output, double epsilon, double offset, bool serial_experts) {
    if (const auto* mlp = std::get_if<Mlp>(&weights))
        if (auto fused = normalized_ffn(*mlp, norm, residual, attention_output, epsilon, offset))
            return std::move(*fused);
    return linear_ffn(weights, ops::recurrent_norm(residual, attention_output, norm, epsilon, offset), serial_experts);
}

tensor::Tensor feed_forward(const Ffn& weights, const tensor::Tensor& input, const tensor::Tensor& ids,
                            const tensor::Tensor& router_bias) {
    return std::visit(
        [&](const auto& value) -> tensor::Tensor {
            using Weight = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<Weight, Mlp>)
                return mlp(value, input);
            else
                return moe(value, input, false, ids, router_bias);
        },
        weights);
}

} // namespace tyloi::models
