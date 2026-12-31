#include "dense.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/backends/cuda/native/collectives.h"

#include <array>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::cuda::ops {
namespace {

Mlp make_mlp(const Projector& project, std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down,
             tyloi::ops::MlpActivation activation, double swiglu_limit) {
    return {project.group(gate_up), down, activation, activation == tyloi::ops::MlpActivation::gelu_gated,
            swiglu_limit};
}

tensor::DenseTensor run_mlp(const Mlp& op, tensor::DenseTensor input, Executor& executor, const Projector& project) {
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

tensor::DenseTensor mlp(tensor::DenseTensor input, std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down,
                        tyloi::ops::MlpActivation activation, double swiglu_limit) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    auto& executor = Executor::current();
    const auto project = executor.projector(Executor::current_ffn());
    const auto weights = make_mlp(project, gate_up, down, activation, swiglu_limit);
    weights.check(input, project.primary_device());
    if (input.scalar_type() != tensor::kFloat16)
        input = executor.profiler().measure("ffn.input_cast", [&] { return input.to(tensor::kFloat16); });
    return run_mlp(weights, std::move(input), executor, project);
}

tensor::DenseTensor bf16_mlp(tensor::DenseTensor input, std::span<const tensor::Tensor> gate_up,
                             const tensor::Tensor& down, tyloi::ops::MlpActivation activation, double swiglu_limit) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    auto& executor = Executor::current();
    const auto project = executor.projector(Executor::current_ffn());
    const auto weights = make_mlp(project, gate_up, down, activation, swiglu_limit);
    weights.check(input, project.primary_device());
    return weights.bf16(project, executor.profiler(), executor.options().dense.bf16_swiglu, std::move(input))
        .to(tensor::kBFloat16)
        .contiguous();
}

tensor::DenseTensor additive_mlp(tensor::DenseTensor input, std::span<const tensor::Tensor> gate_up,
                                 const tensor::Tensor& down, tyloi::ops::MlpActivation activation, double swiglu_limit,
                                 std::span<const tensor::Tensor> extra_gate_up, const tensor::Tensor& extra_down,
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
    if (input.scalar_type() != tensor::kFloat16)
        input = profiler.measure("ffn.input_cast", [&] { return input.to(tensor::kFloat16); });
    const auto rows = input.numel() / input.size(-1);
    const auto& options = executor.options();
    const bool fp32 = rows >= 16 && executor.mmq().mode == KlMmqMode::Fp16 && options.dense.important_fp32;
    auto run_branch = [&](size_t index) {
        const auto& op = index == 0 ? weights : extra_weights;
        return fp32 ? op.kld(project, profiler, executor.mmq(), input) : run_mlp(op, input, executor, project);
    };
    std::vector<tensor::DenseTensor> outputs;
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
                                [&] { return (first + second).to(tensor::kFloat16).contiguous(); });
    return profiler.measure("ffn.in.combine", [&] { return acc_cuda(first.contiguous(), second.contiguous()); });
}

std::optional<tensor::DenseTensor> mlp_residual(tensor::DenseTensor input, tensor::DenseTensor residual,
                                                std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down,
                                                tyloi::ops::MlpActivation activation, double swiglu_limit,
                                                bool recurrent) {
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

std::optional<tensor::DenseTensor> mlp_residual_rms(const tensor::DenseTensor& residual,
                                                    const tensor::DenseTensor& value, const tensor::DenseTensor& norm,
                                                    double eps, double offset, std::span<const tensor::Tensor> gate_up,
                                                    const tensor::Tensor& down, tyloi::ops::MlpActivation activation,
                                                    double limit) {
    if (!residual.is_cuda() || residual.scalar_type() != tensor::kFloat16 || residual.dim() < 1 ||
        residual.size(-1) <= 0 || gate_up.size() != 2 || activation != tyloi::ops::MlpActivation::silu_gated ||
        limit > 0)
        return std::nullopt;
    const auto rows = residual.numel() / residual.size(-1);
    const auto* gate = gate_up[0].representation<encoding::GgmlQuantizedTensor>();
    const auto* up = gate_up[1].representation<encoding::GgmlQuantizedTensor>();
    const auto* output = down.representation<encoding::GgmlQuantizedTensor>();
    if (!gate || !up || !output || !output->packed.is_cuda() || output->packed.device() != residual.device() ||
        output->out != residual.size(-1) || gate->out != output->neuron_len || up->out != gate->out ||
        (rows == 1 && !gguf::supports_gated_residual(*output)))
        return std::nullopt;
    auto& executor = Executor::current();
    if (executor.options().dense.fp32_residual || executor.mmq().mode != KlMmqMode::Default)
        return std::nullopt;

    const std::vector<encoding::GgmlQuantizedTensor> weights{*gate, *up};
    auto& profiler = executor.profiler();
    tensor::DenseTensor sum;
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
        return acc_cuda(sum, projected.to(tensor::kFloat16).contiguous());
    });
    return result;
}

} // namespace tyloi::cuda::ops
