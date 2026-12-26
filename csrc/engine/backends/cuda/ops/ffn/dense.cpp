#include "dense.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/backends/cuda/native/collectives.h"

#include <cstdio>
#include <array>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::cuda::ops {
namespace {

Mlp make_mlp(const Projector& project, std::span<const ::tyloi::Tensor> gate_up, const ::tyloi::Tensor& down,
             tyloi::ops::MlpActivation activation, double swiglu_limit) {
    return {project.group(gate_up), down, activation, activation == tyloi::ops::MlpActivation::gelu_gated,
            swiglu_limit};
}

DenseTensor run_mlp(const Mlp& op, DenseTensor input, Executor& executor, const Projector& project) {
    auto& profiler = executor.profiler();
    const auto& options = executor.options();
    const auto& projection = options.projection;
    if (op.parallel())
        return profiler.measure("ffn.tensor_parallel", [&] {
            return op.sharded(profiler, executor.mmq(), *executor.tq(), executor.collectives(),
                              project.primary_device(), projection.peer_first, projection.reduce_to_primary,
                              projection.fp16_reduce, std::move(input));
        });
    auto mlp_options = options.dense.mlp;
    mlp_options.nvq_fusion = projection.nvq_fusion;
    return op.forward(project, profiler, mlp_options, std::move(input));
}

} // namespace

DenseTensor mlp(DenseTensor input, std::span<const ::tyloi::Tensor> gate_up, const ::tyloi::Tensor& down,
                tyloi::ops::MlpActivation activation, double swiglu_limit) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    auto& executor = Executor::current();
    const auto project = executor.projector(Executor::current_ffn());
    const auto weights = make_mlp(project, gate_up, down, activation, swiglu_limit);
    weights.check(input, project.primary_device());
    if (input.scalar_type() != ::tyloi::kFloat16)
        input = executor.profiler().measure("ffn.input_cast", [&] { return input.to(::tyloi::kFloat16); });
    return run_mlp(weights, std::move(input), executor, project);
}

DenseTensor bf16_mlp(DenseTensor input, std::span<const ::tyloi::Tensor> gate_up, const ::tyloi::Tensor& down,
                     tyloi::ops::MlpActivation activation, double swiglu_limit) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    auto& executor = Executor::current();
    const auto project = executor.projector(Executor::current_ffn());
    const auto weights = make_mlp(project, gate_up, down, activation, swiglu_limit);
    weights.check(input, project.primary_device());
    return weights.bf16(project, executor.profiler(), executor.options().dense.bf16_swiglu, std::move(input))
        .to(::tyloi::kBFloat16)
        .contiguous();
}

DenseTensor additive_mlp(DenseTensor input, std::span<const ::tyloi::Tensor> gate_up, const ::tyloi::Tensor& down,
                         tyloi::ops::MlpActivation activation, double swiglu_limit,
                         std::span<const ::tyloi::Tensor> extra_gate_up, const ::tyloi::Tensor& extra_down,
                         tyloi::ops::MlpActivation extra_activation, double extra_limit) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    auto& executor = Executor::current();
    const auto project = executor.projector(Executor::current_ffn());
    const auto weights = make_mlp(project, gate_up, down, activation, swiglu_limit);
    const auto extra_weights = make_mlp(project, extra_gate_up, extra_down, extra_activation, extra_limit);
    weights.check(input, project.primary_device());
    extra_weights.check(input, project.primary_device());

    auto& profiler = executor.profiler();
    if (input.scalar_type() != ::tyloi::kFloat16)
        input = profiler.measure("ffn.input_cast", [&] { return input.to(::tyloi::kFloat16); });
    const auto rows = input.numel() / input.size(-1);
    const auto& options = executor.options();
    const bool fp32 = rows >= 16 && executor.mmq().mode == KlMmqMode::Fp16 && options.dense.important_fp32;
    auto run_branch = [&](size_t index) {
        const auto& op = index == 0 ? weights : extra_weights;
        return fp32 ? op.kld(project, profiler, executor.mmq(), input) : run_mlp(op, input, executor, project);
    };
    std::vector<DenseTensor> outputs;
    const auto& projection = options.projection;
    const bool ran_parallel = !fp32 && decode_branches(projection.parallel, Executor::current_ffn().serial, rows) &&
                              options.dense.important_parallel && executor.branches().run(2, run_branch, outputs);
    if (!ran_parallel) {
        outputs.push_back(run_branch(0));
        outputs.push_back(run_branch(1));
    }
    if (outputs.size() != 2)
        throw std::runtime_error("additive FFN requires two branch outputs");
    auto first = std::move(outputs[0]);
    auto second = std::move(outputs[1]);
    if (fp32)
        return profiler.measure("ffn.in.combine.fp32",
                                [&] { return (first + second).to(::tyloi::kFloat16).contiguous(); });
    return profiler.measure("ffn.in.combine", [&] { return acc_cuda(first.contiguous(), second.contiguous()); });
}

std::optional<DenseTensor> mlp_residual(DenseTensor input, DenseTensor residual,
                                        std::span<const ::tyloi::Tensor> gate_up, const ::tyloi::Tensor& down,
                                        tyloi::ops::MlpActivation activation, double swiglu_limit, bool recurrent) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    auto& executor = Executor::current();
    const auto project = executor.projector(Executor::current_ffn());
    const auto weights = make_mlp(project, gate_up, down, activation, swiglu_limit);
    const auto& options = executor.options();
    if (options.dense.fp32_residual)
        return std::nullopt;
    if (executor.mmq().mode == KlMmqMode::Default) {
        if (auto fused = weights.project_residual(project, executor.profiler(), input, residual))
            return fused;
    }
    if (!options.projection.nvq_fusion || !weights.can_fuse(input, residual))
        return std::nullopt;
    return executor.profiler().measure(recurrent ? "linear.ffn_down_residual" : "full.ffn_down_residual", [&] {
        return weights.fused(executor.profiler(), std::move(input), std::move(residual));
    });
}

std::optional<DenseTensor> mlp_residual_rms(const DenseTensor& residual, const DenseTensor& value,
                                            const DenseTensor& norm, double eps, double offset,
                                            std::span<const ::tyloi::Tensor> gate_up, const ::tyloi::Tensor& down,
                                            tyloi::ops::MlpActivation activation, double limit) {
    if (!residual.is_cuda() || residual.scalar_type() != kFloat16 || residual.dim() < 1 || residual.size(-1) <= 0 ||
        gate_up.size() != 2 || activation != tyloi::ops::MlpActivation::silu_gated || limit > 0)
        return std::nullopt;
    const auto rows = residual.numel() / residual.size(-1);
    const auto* gate = gate_up[0].representation<GgmlQuantizedTensor>();
    const auto* up = gate_up[1].representation<GgmlQuantizedTensor>();
    const auto* output = down.representation<GgmlQuantizedTensor>();
    if (!gate || !up || !output || !output->packed.is_cuda() || output->packed.device() != residual.device() ||
        output->out != residual.size(-1) || gate->out != output->neuron_len || up->out != gate->out ||
        (rows == 1 && !gguf::supports_gated_residual(*output)))
        return std::nullopt;
    auto& executor = Executor::current();
    if (executor.options().dense.fp32_residual || executor.mmq().mode != KlMmqMode::Default)
        return std::nullopt;

    const std::vector<GgmlQuantizedTensor> weights{*gate, *up};
    auto& profiler = executor.profiler();
    DenseTensor sum;
    auto packet = profiler.measure("ffn.residual_norm_q8", [&] {
        return gguf::prepare_acc_rms_input(weights, residual, value, norm, eps, offset, sum);
    });
    if (packet.shape.empty())
        return std::nullopt;
    const auto parts = profiler.measure("ffn.gate_up", [&] { return gguf::project_input(packet, weights); });
    auto result = profiler.measure("ffn.down_residual", [&] {
        if (rows == 1)
            return gguf::gated_residual(*output, parts[0], parts[1], sum);
        const auto project = executor.projector(Executor::current_ffn());
        auto projected = project.gated(down, parts[1], parts[0], InputGateMode::Silu);
        return acc_cuda(sum, projected.to(kFloat16).contiguous());
    });
    if (const auto* trace = env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1') {
        static thread_local std::array<bool, 32> reported{};
        if (!reported.at(rows - 1)) {
            reported[rows - 1] = true;
            std::fprintf(stderr, "native_gguf_ffn_acc_rms actual_match=1 q8_pack=1 aligned_m1=%d rows=%lld\n",
                         int(packet.aligned_m1), static_cast<long long>(rows));
        }
    }
    return result;
}

} // namespace tyloi::cuda::ops
