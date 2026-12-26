#include "ffn.h"
#include "models/common/gated_mlp.h"
#include "models/common/moe.h"

#include "mfq_hip_activation_ops.h"
#include "mfq_hip_moe_ops.h"
#include "mfq_hip_norm_ops.h"
#include "mfq_hip_quant_ops.h"
#include "storage/moe_expert_cache.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

bool FFN::uses_moe_expert_cache() const { return false; }

bool FFN::tensor_parallel_dense_compatible() const {
    if (is_moe || gate_up.layers.size() != 2 || !down.tensor_parallel() ||
        down.tensor_parallel_axis != TensorParallelAxis::Input) {
        return false;
    }
    const auto& gate = gate_up.layers[0];
    const auto& up = gate_up.layers[1];
    if (!gate.tensor_parallel() || !up.tensor_parallel() || gate.tensor_parallel_axis != TensorParallelAxis::Output ||
        up.tensor_parallel_axis != TensorParallelAxis::Output ||
        gate.tensor_parallel_shards.size() != up.tensor_parallel_shards.size() ||
        gate.tensor_parallel_shards.size() != down.tensor_parallel_shards.size()) {
        return false;
    }
    for (size_t index = 0; index < gate.tensor_parallel_shards.size(); ++index) {
        const auto& gate_shard = gate.tensor_parallel_shards[index];
        const auto& up_shard = up.tensor_parallel_shards[index];
        const auto& down_shard = down.tensor_parallel_shards[index];
        if (gate_shard.device != up_shard.device || gate_shard.device != down_shard.device ||
            gate_shard.output_begin != up_shard.output_begin || gate_shard.output_end != up_shard.output_end ||
            gate_shard.output_begin != down_shard.input_begin || gate_shard.output_end != down_shard.input_end) {
            return false;
        }
    }
    return true;
}

mfq_tensor_backend::Tensor FFN::forward_tensor_parallel_dense(CudaExecutionContext& execution,
                                                              mfq_tensor_backend::Tensor xh) const {
    auto shape = xh.sizes().vec();
    auto flat = xh.reshape({-1, xh.size(-1)});
    const size_t shard_count = down.tensor_parallel_shards.size();
    std::vector<mfq_tensor_backend::Tensor> partials(shard_count);
    for (size_t launch_position = 0; launch_position < shard_count; ++launch_position) {
        const size_t index = model_parallel_launch_index(execution.config, launch_position, shard_count);
        const auto& gate_shard = gate_up.layers[0].tensor_parallel_shards[index];
        const auto& up_shard = gate_up.layers[1].tensor_parallel_shards[index];
        const auto& down_shard = down.tensor_parallel_shards[index];
        MfqCudaGuard guard(gate_shard.device);
        auto local_x = tensor_to_cuda_device(execution.model_parallel_collectives, flat, gate_shard.device);
        using Tensor = mfq_tensor_backend::Tensor;
        auto unfused = [](const auto&...) { return std::optional<Tensor>{}; };
        partials[index] = mfq::models::gated_mlp(
            local_x, geglu, swiglu_limit, unfused, unfused,
            [&](Tensor input) {
                auto gate = run_quant_linear_shard(execution.profiler, execution.kl_mmq, gate_shard, input);
                auto up = run_quant_linear_shard(execution.profiler, execution.kl_mmq, up_shard, input);
                return std::array<Tensor, 2>{std::move(gate), std::move(up)};
            },
            [&](Tensor gate_output, Tensor up_output, auto activation_kind, double limit) {
                mfq_tensor_backend::Tensor activation;
                if (activation_kind == mfq::models::GatedActivation::gelu) {
                    activation = gelu_mul_cuda(gate_output.contiguous(), up_output.contiguous());
                } else if (limit > 0.0) {
                    if (gate_output.scalar_type() == mfq_tensor_backend::kFloat16 &&
                        up_output.scalar_type() == mfq_tensor_backend::kFloat16)
                        return clipped_silu_mul_cuda(gate_output.contiguous(), up_output.contiguous(), limit);
                    auto clipped_gate =
                        mfq_tensor_backend::clamp_max(gate_output.to(mfq_tensor_backend::kFloat32), limit);
                    auto clipped_up =
                        mfq_tensor_backend::clamp(up_output.to(mfq_tensor_backend::kFloat32), -limit, limit);
                    activation = (mfq_tensor_backend::silu(clipped_gate) * clipped_up)
                                     .to(mfq_tensor_backend::kFloat16)
                                     .contiguous();
                } else {
                    activation = (mfq_tensor_backend::silu(gate_output) * up_output).contiguous();
                }
                return activation;
            },
            [&](Tensor activation) {
                return run_quant_linear_shard(execution.profiler, execution.kl_mmq, down_shard, activation);
            },
            unfused);
    }
    auto output = reduce_model_parallel_outputs(execution, std::move(partials));
    shape.back() = output.size(-1);
    return output.reshape(shape);
}

bool FFN::expert_parallel_moe_compatible() const { return false; }

mfq_tensor_backend::Tensor FFN::forward_expert_parallel_moe(CudaExecutionContext& execution,
                                                            mfq_tensor_backend::Tensor x, const MoeRoutePlan& route,
                                                            mfq_tensor_backend::Tensor route_weights) const {
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

mfq_tensor_backend::Tensor FFN::forward_dense_f32_down_kld(CudaExecutionContext& execution,
                                                           mfq_tensor_backend::Tensor xh) const {
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

mfq_tensor_backend::Tensor FFN::forward_impl(CudaExecutionContext& execution, mfq_tensor_backend::Tensor x,
                                             MfqOptional<mfq_tensor_backend::Tensor> input_ids,
                                             bool allow_important_neurons,
                                             MfqOptional<mfq_tensor_backend::Tensor> router_bias) const {
    const auto& effective_bias = router_bias.has_value() ? *router_bias : moe_router_bias;
    auto& profiler = execution.profiler;
    mfq_tensor_backend::Tensor xh;
    if (x.scalar_type() == mfq_tensor_backend::kFloat16) {
        xh = x;
    } else {
        xh = profiler.measure("ffn.input_cast", [&]() { return x.to(mfq_tensor_backend::kFloat16); });
    }
    if (allow_important_neurons && important_neurons) {
        if (is_moe) {
            throw std::runtime_error("important-neuron branches are only supported for dense FFNs");
        }
        const int64_t rows = xh.numel() / xh.size(-1);
        const bool use_f32_down =
            rows >= 16 && execution.kl_mmq.mode == KlMmqMode::Fp16 && execution.config.diagnostic_in_f32_down;
        return mfq::models::additive_branches(
            [&](size_t index) {
                const auto& branch = index == 0 ? *this : *important_neurons;
                return use_f32_down ? branch.forward_dense_f32_down_kld(execution, xh)
                                    : branch.forward_impl(execution, xh, input_ids, false);
            },
            [&](auto& run_branch, auto& outputs) {
                return !use_f32_down &&
                       decode_branch_parallel_enabled(execution.config, execution.decode_graph_serial_branches, rows) &&
                       execution.config.important_neuron_branch_parallel &&
                       important_neuron_executor->run(2, run_branch, outputs);
            },
            [&](auto low, auto high) {
                if (use_f32_down)
                    return profiler.measure("ffn.in.combine.fp32",
                                            [&] { return (low + high).to(mfq_tensor_backend::kFloat16).contiguous(); });
                return profiler.measure("ffn.in.combine",
                                        [&] { return acc_cuda(low.contiguous(), high.contiguous()); });
            });
    }
    if (tensor_parallel_dense_compatible()) {
        return profiler.measure("ffn.tensor_parallel", [&]() { return forward_tensor_parallel_dense(execution, xh); });
    }
    if (is_moe && moe_ungated_experts) {
        using Tensor = mfq_tensor_backend::Tensor;
        TYLOINFER_RUNTIME_CHECK(shared && moe_top_k > 0 && (moe_router.defined() || moe_router_projection) &&
                                    activation == mfq::models::MlpActivation::relu_squared,
                                "incomplete ungated MoE state");
        auto flat = xh.reshape({-1, xh.size(-1)}).contiguous();
        auto logits =
            moe_router_projection
                ? moe_router_projection->forward(execution, flat.to(mfq_tensor_backend::kFloat32))
                : mfq_tensor_backend::matmul(flat.to(mfq_tensor_backend::kFloat32), moe_router.transpose(0, 1));
        auto selected = moe_topk_cuda(
            logits.contiguous(), moe_top_k, moe_use_sigmoid, moe_use_sqrt_softplus, moe_normalize, moe_delayed_softmax,
            effective_bias.defined() ? MfqOptional<Tensor>(effective_bias) : mfq_nullopt, 1e-20, moe_router_scale);
        auto source = moe_latent_in.out() > 0 ? moe_latent_in.forward(execution, flat) : flat;
        Tensor pairs;
        if (moe_tq) {
            TYLOINFER_RUNTIME_CHECK(moe_tq->up && moe_tq->down && !moe_tq->gate,
                                    "ungated TQ MoE requires Up and Down banks");
            auto up = moe_tq->up->forward(source, selected[0]);
            pairs = moe_tq->down->forward(relu_squared_cuda(up.contiguous()), selected[0]);
        } else if (moe_dense_up.defined()) {
            TYLOINFER_RUNTIME_CHECK(moe_dense_down.defined() && !moe_dense_gate.defined(),
                                    "ungated dense MoE requires Up and Down banks");
            auto up = moe_dense_matmul_hip(moe_dense_up, source, selected[0]);
            pairs = moe_dense_matmul_hip(moe_dense_down, relu_squared_cuda(up.contiguous()), selected[0]);
        } else {
            throw std::runtime_error("Packed ungated experts require MFQ compatibility");
        }
        auto routed = moe_dense_weighted_reduce_hip(pairs, selected[1]);
        if (moe_latent_out.out() > 0)
            routed = moe_latent_out.forward(execution, routed);
        auto shared_output = shared->forward(execution, xh).reshape(routed.sizes()).to(mfq_tensor_backend::kFloat16);
        return (routed + shared_output).reshape(xh.sizes());
    }
    if (is_moe && (moe_tq || moe_dense_up.defined() || moe_dense_gate.defined() || moe_dense_down.defined())) {
        using Tensor = mfq_tensor_backend::Tensor;
        TYLOINFER_RUNTIME_CHECK(shared && moe_top_k > 0 && (moe_router.defined() || moe_router_projection),
                                "incomplete standard-bank MoE state");
        TYLOINFER_RUNTIME_CHECK(!moe_gate.n_experts && !moe_up.n_experts && !moe_gate_up.n_experts &&
                                    !moe_down.n_experts,
                                "standard routed banks cannot be mixed with MFE projections");
        auto flat = xh.reshape({-1, xh.size(-1)}).contiguous();
        const bool native_router = execution.kl_mmq.mode == KlMmqMode::Default && flat.size(0) == 1 &&
                                   flat.scalar_type() == mfq_tensor_backend::kFloat16 && moe_router.defined() &&
                                   moe_router.scalar_type() == mfq_tensor_backend::kFloat32 &&
                                   moe_router.is_contiguous() && moe_router.dim() == 2 && moe_router.size(0) == 384 &&
                                   moe_router.size(1) == flat.size(1) && flat.size(1) % 4 == 0;
        auto logits =
            moe_router_projection ? moe_router_projection->forward(execution, flat.to(mfq_tensor_backend::kFloat32))
            : native_router
                ? moe_router_gemv_cuda(flat, moe_router)
                : mfq_tensor_backend::matmul(flat.to(mfq_tensor_backend::kFloat32), moe_router.transpose(0, 1));
        std::vector<Tensor> selected;
        if (moe_hash_ids.defined()) {
            TYLOINFER_RUNTIME_CHECK(input_ids.has_value(), "hash-routed MoE requires current token ids");
            auto ids = moe_hash_ids
                           .index_select(0, input_ids.value().reshape({-1}).to(mfq_tensor_backend::kCUDA,
                                                                               mfq_tensor_backend::kInt64))
                           .to(mfq_tensor_backend::kInt32)
                           .contiguous();
            selected = {ids, moe_sqrtsoftplus_weights_cuda(logits.contiguous(), ids, 1e-20, moe_router_scale)};
        } else
            selected = moe_topk_cuda(logits.contiguous(), moe_top_k, moe_use_sigmoid, moe_use_sqrt_softplus,
                                     moe_normalize, moe_delayed_softmax,
                                     effective_bias.defined() ? MfqOptional<Tensor>(effective_bias) : mfq_nullopt,
                                     1e-20, moe_router_scale);
        auto source = moe_latent_in.out() > 0 ? moe_latent_in.forward(execution, flat) : flat;
        Tensor routed, pairs;
        int experts = 0;
        if (moe_tq) {
            TYLOINFER_RUNTIME_CHECK(moe_tq->gate && moe_tq->up && moe_tq->down && !moe_dense_up.defined() &&
                                        !moe_dense_gate.defined() && !moe_dense_down.defined(),
                                    "gated TQ MoE requires three matching banks");
            experts = int(moe_tq->up->experts);
            if (!geglu && execution.config.moe_route_stats_path.empty())
                routed = moe_tq->forward(source, selected[0], selected[1], float(swiglu_limit));
            else {
                auto gate = moe_tq->gate->forward(source, selected[0]);
                auto up = moe_tq->up->forward(source, selected[0]);
                auto hidden = geglu ? gelu_mul_cuda(gate.contiguous(), up.contiguous())
                              : swiglu_limit > 0
                                  ? clipped_silu_mul_cuda(gate.contiguous(), up.contiguous(), swiglu_limit)
                                  : (up * mfq_tensor_backend::silu(gate)).contiguous();
                pairs = moe_tq->down->forward(hidden, selected[0]);
                routed = moe_dense_weighted_reduce_hip(pairs, selected[1]);
            }
        } else {
            TYLOINFER_RUNTIME_CHECK(moe_dense_gate.defined() && moe_dense_up.defined() && moe_dense_down.defined(),
                                    "gated dense MoE requires Gate, Up and Down banks");
            experts = int(moe_dense_up.size(0));
            auto gate = moe_dense_matmul_hip(moe_dense_gate, source, selected[0]);
            auto up = moe_dense_matmul_hip(moe_dense_up, source, selected[0]);
            Tensor hidden;
            if (geglu)
                hidden = gelu_mul_cuda(gate.contiguous(), up.contiguous());
            else if (swiglu_limit > 0) {
                auto g = mfq_tensor_backend::clamp_max(gate.to(mfq_tensor_backend::kFloat32), swiglu_limit);
                auto u = mfq_tensor_backend::clamp(up.to(mfq_tensor_backend::kFloat32), -swiglu_limit, swiglu_limit);
                hidden = (mfq_tensor_backend::silu(g) * u).to(mfq_tensor_backend::kFloat16).contiguous();
            } else
                hidden = (up * mfq_tensor_backend::silu(gate)).contiguous();
            pairs = moe_dense_matmul_hip(moe_dense_down, hidden, selected[0]);
            routed = moe_dense_weighted_reduce_hip(pairs, selected[1]);
        }
        if (pairs.defined())
            record_moe_route_stats(execution, moe_layer, selected[0], selected[1], pairs, experts);
        if (moe_latent_out.out() > 0)
            routed = moe_latent_out.forward(execution, routed);
        auto shared_output =
            shared->forward(execution, flat).reshape(routed.sizes()).to(mfq_tensor_backend::kFloat16).contiguous();
        routed = routed.to(mfq_tensor_backend::kFloat16).contiguous();
        auto output = moe_shared_ungated
                          ? acc_cuda(routed, shared_output)
                          : moe_add_shared_gate_cuda(routed, shared_output,
                                                     mfq_tensor_backend::matmul(flat.to(mfq_tensor_backend::kFloat32),
                                                                                moe_shared_gate.transpose(0, 1))
                                                         .contiguous());
        return output.reshape(xh.sizes());
    }
    if (is_moe) {
        throw std::runtime_error("Legacy MFQ experts require a compatibility build");
    }
    using Tensor = mfq_tensor_backend::Tensor;
    using Activation = mfq::models::GatedActivation;
    if (activation == mfq::models::MlpActivation::relu_squared) {
        auto parts = gate_up.forward(execution, xh);
        TYLOINFER_RUNTIME_CHECK(parts.size() == 1, "relu-squared FFN requires one Up projection");
        return down.forward(execution, relu_squared_cuda(parts[0].contiguous()));
    }
    return mfq::models::gated_mlp(
        xh, geglu, swiglu_limit,
        [&](const Tensor& input, Activation activation, double limit) -> std::optional<Tensor> {
            if (activation != Activation::silu || limit > 0.0)
                return {};
            if (mfq::mfq_compat_enabled && nvq_fusion_enabled(execution.config) &&
                input.numel() / input.size(-1) == 1 && gate_up.nvq_prefix2 && gate_up.layers.size() == 2 &&
                gate_up.layers[0].is_nvq() && gate_up.layers[1].is_nvq() && down.is_nvq() && gate_up.outs.size() == 2 &&
                gate_up.outs[0] == gate_up.outs[1] && gate_up.outs[0] == down.nvq.neuron_len &&
                (down.nvq.gs == 24 || down.nvq.gs == 28 || down.nvq.gs == 32)) {
                auto shape = input.sizes().vec();
                shape.back() = down.nvq.out;
                return nvq_ffn_swiglu_down(profiler, gate_up.layers[0].nvq, gate_up.layers[1].nvq, down.nvq,
                                           input.reshape({-1, input.size(-1)}))
                    .reshape(shape);
            }
            return {};
        },
        [&](const Tensor& input, Activation activation, double limit) -> std::optional<Tensor> {
            if (activation == Activation::silu && limit > 0.0 && execution.config.ffn_swiglu_fusion &&
                execution.kl_mmq.mode == KlMmqMode::Default && input.is_cuda() &&
                input.scalar_type() == mfq_tensor_backend::kFloat16 && input.numel() == input.size(-1) &&
                gate_up.layers.size() == 2 && gate_up.layers[0].is_mxfp8() && gate_up.layers[1].is_mxfp8() &&
                !gate_up.layers[0].tensor_parallel() && !gate_up.layers[1].tensor_parallel()) {
                const auto& gate = gate_up.layers[0].mxfp8.weight;
                const auto& up = gate_up.layers[1].mxfp8.weight;
                if (gate.out == up.out && gate.out > 1280 && gate.out % 8 == 0 && gate.neuron_len == up.neuron_len &&
                    gate.neuron_len == input.size(-1) && gate.values.device() == input.device() &&
                    up.values.device() == input.device()) {
                    return profiler.measure("ffn.mxfp8_gate_up_clipped", [&] {
                        auto shape = input.sizes().vec();
                        shape.back() = gate.out;
                        return mxfp8_gate_up_clipped_swiglu_cuda(gate.values, gate.scales, up.values, up.scales,
                                                                 input.reshape({1, input.size(-1)}).contiguous(), limit)
                            .reshape(shape);
                    });
                }
            }
            if (limit <= 0.0 && activation == Activation::silu && execution.config.ffn_swiglu_fusion &&
                input.numel() == input.size(-1) && gate_up.layers.size() == 2 && gate_up.layers[0].is_tq() &&
                gate_up.layers[1].is_tq() && !gate_up.layers[0].tensor_parallel() &&
                !gate_up.layers[1].tensor_parallel())
                return profiler.measure("ffn.tq_gate_up_swiglu",
                                        [&] { return gate_up.forward_swiglu(execution, input); });
            if (!mfq::mfq_compat_enabled || limit > 0.0 || !gate_up.nint_grouped || !gate_up.nint.split_w.empty())
                return {};
            const auto rows = input.numel() / input.size(-1);
            if (activation == Activation::gelu && execution.config.ffn_geglu_fusion && rows == 1)
                return profiler.measure("ffn.gate_up_geglu", [&] { return gate_up.forward_geglu(execution, input); });
            if (activation == Activation::silu && execution.config.ffn_swiglu_fusion && rows >= 1 && rows <= 6 &&
                gate_up.outs.size() == 2 && gate_up.outs[0] == gate_up.outs[1])
                return profiler.measure("ffn.gate_up_swiglu", [&] { return gate_up.forward_swiglu(execution, input); });
            return {};
        },
        [&](Tensor input) {
            return profiler.measure("ffn.gate_up", [&] { return gate_up.forward(execution, input); });
        },
        [&](Tensor gate, Tensor up, Activation activation, double limit) {
            if (activation == Activation::gelu)
                return profiler.measure("ffn.geglu", [&] { return gelu_mul_cuda(gate.contiguous(), up.contiguous()); });
            if (limit > 0.0)
                return profiler.measure("ffn.swiglu_clamped", [&] {
                    if (execution.config.ffn_swiglu_fusion && gate.is_cuda() &&
                        gate.scalar_type() == mfq_tensor_backend::kFloat16 &&
                        up.scalar_type() == mfq_tensor_backend::kFloat16)
                        return clipped_silu_mul_cuda(gate.contiguous(), up.contiguous(), limit);
                    auto g = mfq_tensor_backend::clamp_max(gate.to(mfq_tensor_backend::kFloat32), limit);
                    auto u = mfq_tensor_backend::clamp(up.to(mfq_tensor_backend::kFloat32), -limit, limit);
                    return (mfq_tensor_backend::silu(g) * u).to(mfq_tensor_backend::kFloat16).contiguous();
                });
            return profiler.measure("ffn.swiglu", [&] { return (up * mfq_tensor_backend::silu(gate)).contiguous(); });
        },
        [&](Tensor hidden) { return profiler.measure("ffn.down", [&] { return down.forward(execution, hidden); }); },
        [&](const Tensor& gate, const Tensor& up, Activation activation, double limit) -> std::optional<Tensor> {
            if (activation != Activation::silu || limit > 0.0 || down.is_dense() || down.is_mxfp8())
                return {};
            return profiler.measure("ffn.down", [&] { return down.forward_input_mul(execution, up, gate, 2); });
        });
}

bool FFN::can_forward_fused_residual(const CudaExecutionConfig& config, const mfq_tensor_backend::Tensor& x,
                                     const mfq_tensor_backend::Tensor& residual) const {
    if (config.diagnostic_fp32_residual)
        return false;
    if (config.ffn_swiglu_fusion && !tq_q8_enabled() && !is_moe && !geglu && swiglu_limit <= 0.0 &&
        !important_neurons && !tensor_parallel_dense_compatible() && x.is_cuda() && residual.is_cuda() &&
        x.scalar_type() == mfq_tensor_backend::kFloat16 && residual.scalar_type() == mfq_tensor_backend::kFloat16 &&
        x.is_contiguous() && residual.is_contiguous() && x.dim() > 0 && residual.dim() > 0 && x.numel() == x.size(-1) &&
        residual.numel() == residual.size(-1) && gate_up.layers.size() == 2 && gate_up.layers[0].is_tq() &&
        gate_up.layers[1].is_tq() && down.is_tq() && !gate_up.layers[0].tensor_parallel() &&
        !gate_up.layers[1].tensor_parallel() && !down.tensor_parallel() && gate_up.outs.size() == 2 &&
        gate_up.outs[0] == gate_up.outs[1] && gate_up.outs[0] == down.tq.neuron_len &&
        x.size(-1) == gate_up.layers[0].tq.neuron_len && x.size(-1) == gate_up.layers[1].tq.neuron_len &&
        residual.size(-1) == down.tq.out)
        return true;
    return false;
}

mfq_tensor_backend::Tensor FFN::forward_fused_residual(CudaProfiler& profiler, const CudaExecutionConfig& config,
                                                       mfq_tensor_backend::Tensor x,
                                                       mfq_tensor_backend::Tensor residual) const {
    TYLOINFER_RUNTIME_CHECK(can_forward_fused_residual(config, x, residual),
                            "FFN fused residual requires a compatible single-token FFN");
    if (down.is_tq()) {
        auto hidden =
            profiler.measure("ffn.tq_swiglu", [&] { return tq_swiglu(gate_up.layers[0].tq, gate_up.layers[1].tq, x); });
        return profiler.measure("ffn.tq_down_residual", [&] { return tq_forward_residual(down.tq, hidden, residual); });
    }
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

mfq_tensor_backend::Tensor FFN::forward(CudaExecutionContext& execution, mfq_tensor_backend::Tensor x,
                                        MfqOptional<mfq_tensor_backend::Tensor> input_ids) const {
    return forward_impl(execution, std::move(x), input_ids, true);
}

mfq_tensor_backend::Tensor FFN::forward_with_router_bias(CudaExecutionContext& execution, mfq_tensor_backend::Tensor x,
                                                         mfq_tensor_backend::Tensor input_ids,
                                                         const mfq_tensor_backend::Tensor& bias) const {
    TYLOINFER_RUNTIME_CHECK(
        is_moe && !moe_hash_ids.defined() && bias.defined() &&
            ((bias.dim() == 1 &&
              bias.size(0) == (moe_router_projection ? moe_router_projection->out() : moe_router.size(0))) ||
             (bias.dim() == 2 && bias.size(0) == x.numel() / x.size(-1) &&
              bias.size(1) == (moe_router_projection ? moe_router_projection->out() : moe_router.size(0)))),
        "MoE router correction bias shape mismatch");
    return forward_impl(execution, std::move(x), std::move(input_ids), true, bias);
}

void prepare_ffn_workspaces(CudaExecutionContext& execution, FFN& f) {
    if (execution.loading_cpu_layer)
        return;
    if (f.down.tensor_parallel())
        return;
    if (mfq::mfq_compat_enabled && f.gate_up.nvq_prefix2 && f.gate_up.layers.size() == 2 && f.down.is_nvq() &&
        f.gate_up.outs.size() == 2 && f.gate_up.outs[0] == f.gate_up.outs[1] &&
        f.gate_up.outs[0] == f.down.nvq.neuron_len) {
        NvqWorkspace& ws = f.gate_up.layers[0].nvq.workspace(1);
        ws.swiglu_scratch = mfq_tensor_backend::empty(
            {f.gate_up.outs[0]},
            mfq_tensor_backend::TensorOptions().device(mfq_tensor_backend::kCUDA).dtype(mfq_tensor_backend::kFloat32));
        (void)f.down.nvq.workspace(1);
    }
    if (f.important_neurons) {
        prepare_ffn_workspaces(execution, *f.important_neurons);
    }
}
