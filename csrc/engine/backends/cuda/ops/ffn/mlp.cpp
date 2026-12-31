#include "mlp.h"
#include "engine/ops/ops.h"
#include "engine/backends/cuda/native/collectives.h"
#include "engine/backends/cuda/ops/activation.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/projection/channel_fp8.h"
#include "engine/backends/cuda/ops/projection/prefill.h"
#include "engine/error.h"

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

using DenseTensor = tyloi::tensor::DenseTensor;
using ActivationKind = tyloi::ops::MlpActivation;

tyloi::tensor::DenseTensor dense_routed_projection(const tyloi::tensor::DenseTensor& bank,
                                                   const tyloi::tensor::DenseTensor& input,
                                                   const tyloi::tensor::DenseTensor& ids,
                                                   std::size_t gather_budget_bytes) {
    if (!(bank.is_cuda() && bank.is_contiguous() && bank.dim() == 3))
        throw std::runtime_error("dense routed expert bank must be contiguous CUDA [experts,out,in]");
    if (!(ids.is_cuda() && ids.dim() == 2))
        throw std::runtime_error("dense routed ids must be [tokens,routes]");
    const int64_t rows = ids.size(0), routes = ids.size(1);
    const int64_t output = bank.size(1), width = bank.size(2);
    if (!(input.size(0) == rows && input.size(-1) == width))
        throw std::runtime_error("dense routed input shape does not match the expert bank");
    if (!(input.dim() == 2 || (input.dim() == 3 && input.size(1) == routes)))
        throw std::runtime_error("dense routed activation shape does not match the route plan");
    auto project = [&](const tyloi::tensor::DenseTensor& chunk_ids, const tyloi::tensor::DenseTensor& chunk_input) {
        const int64_t count = chunk_ids.size(0);
        auto selected = bank.index_select(0, chunk_ids.reshape({-1}).to(tyloi::tensor::kInt64))
                            .reshape({count, routes, output, width});
        auto source = chunk_input.dim() == 2 ? chunk_input.unsqueeze(1).expand({count, routes, width}) : chunk_input;
        return ::tyloi::cuda::matmul(selected, source.to(bank.scalar_type()).unsqueeze(-1)).squeeze(-1);
    };
    // Every route copies its whole expert matrix, so a long prompt would gather
    // tokens * routes full matrices at once; bound each copy by row chunks.
    const auto row_bytes = static_cast<std::size_t>(routes * output * width) * bank.element_size();
    const auto rows_per_chunk = gather_budget_bytes / std::max<std::size_t>(1, row_bytes);
    const auto chunk_rows = static_cast<int64_t>(std::max<std::size_t>(1, rows_per_chunk));
    if (rows <= chunk_rows)
        return project(ids, input);
    std::vector<tyloi::tensor::DenseTensor> parts;
    parts.reserve(static_cast<std::size_t>((rows + chunk_rows - 1) / chunk_rows));
    for (int64_t start = 0; start < rows; start += chunk_rows) {
        const auto count = std::min(chunk_rows, rows - start);
        parts.push_back(project(ids.narrow(0, start, count), input.narrow(0, start, count)));
    }
    return ::tyloi::cuda::cat(parts, 0);
}

namespace tyloi::cuda {

tensor::DenseTensor expert_activation(ActivationKind activation, tensor::DenseTensor gate, tensor::DenseTensor up,
                                      double limit, SwiGluExpression expression) {
    if (activation == ActivationKind::relu_squared) {
        if (gate.defined())
            throw std::runtime_error("relu-squared experts have no gate projection");
        return relu_squared_cuda(up.contiguous());
    }
    if (!gate.defined())
        throw std::runtime_error("gated experts require a gate projection");
    if (activation == ActivationKind::gelu_gated)
        return gelu_mul_cuda(gate.contiguous(), up.contiguous());
    if (expression == SwiGluExpression::sigmoid_product)
        return staged_swiglu_cuda(gate.contiguous(), up.contiguous(), limit);
    if (limit > 0.0) {
        auto clipped_gate = ::tyloi::cuda::clamp_max(gate.to(tensor::kFloat32), limit);
        auto clipped_up = ::tyloi::cuda::clamp(up.to(tensor::kFloat32), -limit, limit);
        return (::tyloi::cuda::silu(clipped_gate) * clipped_up).to(tensor::kFloat16).contiguous();
    }
    auto fused = rounded_gate_mul_cuda(up, gate, true);
    return fused.defined() ? fused : (up * ::tyloi::cuda::silu(gate)).contiguous();
}

void Mlp::check(const tensor::DenseTensor& input, int primary) const {
    check_projection(gate_up, input);
    const bool relu = activation == ActivationKind::relu_squared;
    if (gate_up.outs.size() != (relu ? 1u : 2u))
        throw std::invalid_argument("MLP has an invalid number of projections");
    auto width = gate_up.outs[0];
    if (!relu) {
        const auto up = gate_up.outs[1];
        if (width != up && (geglu || (width != 1 && up != 1)))
            throw std::invalid_argument("MLP gate and up widths do not match");
        width = std::max(width, up);
    }
    auto device = input.device();
    if (!gate_up.layers.empty()) {
        const auto& first = gate_up.layers.front();
        if (first.representation<::tyloi::weights::ShardedTensor>())
            device = tensor::Device(tensor::kCUDA, primary);
        for (const auto& layer : gate_up.layers) {
            const auto local_device = layer.representation<::tyloi::weights::ShardedTensor>()
                                          ? tensor::Device(tensor::kCUDA, primary)
                                          : input.device();
            if (local_device != device)
                throw std::invalid_argument("MLP gate and up devices do not match");
        }
    }
    check_projection_device(down, device);
    check_projection_width(down, width);
}

bool Mlp::parallel() const {
    if (gate_up.layers.size() != 2)
        return false;
    const auto* gate = gate_up.layers[0].representation<::tyloi::weights::ShardedTensor>();
    const auto* up = gate_up.layers[1].representation<::tyloi::weights::ShardedTensor>();
    const auto* down_sharded = down.representation<::tyloi::weights::ShardedTensor>();
    if (!gate || !up || !down_sharded || gate->axis != weights::TensorParallelAxis::Output ||
        up->axis != weights::TensorParallelAxis::Output || down_sharded->axis != weights::TensorParallelAxis::Input ||
        gate->shards.size() != up->shards.size() || gate->shards.size() != down_sharded->shards.size()) {
        return false;
    }
    for (size_t index = 0; index < gate->shards.size(); ++index) {
        const auto& gate_shard = gate->shards[index];
        const auto& up_shard = up->shards[index];
        const auto& down_shard = down_sharded->shards[index];
        if (gate_shard.device != up_shard.device || gate_shard.device != down_shard.device ||
            gate_shard.output_begin != up_shard.output_begin || gate_shard.output_end != up_shard.output_end ||
            gate_shard.output_begin != down_shard.input_begin || gate_shard.output_end != down_shard.input_end) {
            return false;
        }
    }
    return true;
}

tensor::DenseTensor Mlp::sharded(CudaProfiler& profiler, KlMmqState& mmq, TqExec& tq, Collectives& collectives,
                                 int primary, bool peer_first, bool reduce_to_primary, bool fp16_reduce,
                                 tensor::DenseTensor xh) const {
    auto shape = xh.sizes().vec();
    auto flat = xh.reshape({-1, xh.size(-1)});
    const auto& gate = *gate_up.layers[0].representation<::tyloi::weights::ShardedTensor>();
    const auto& up = *gate_up.layers[1].representation<::tyloi::weights::ShardedTensor>();
    const auto& down_sharded = *down.representation<::tyloi::weights::ShardedTensor>();
    const size_t shard_count = down_sharded.shards.size();
    std::vector<tensor::DenseTensor> partials(shard_count);
    for (size_t launch_position = 0; launch_position < shard_count; ++launch_position) {
        const size_t index = parallel_index(peer_first, launch_position, shard_count);
        const auto& gate_shard = gate.shards[index];
        const auto& up_shard = up.shards[index];
        const auto& down_shard = down_sharded.shards[index];
        MfqCudaGuard guard(gate_shard.device);
        auto local_x = collectives.copy(flat, gate_shard.device);
        auto gate_output = run_quant_linear_shard(profiler, mmq, tq, gate_shard, local_x);
        auto up_output = run_quant_linear_shard(profiler, mmq, tq, up_shard, local_x);
        tensor::DenseTensor hidden;
        if (geglu) {
            hidden = gelu_mul_cuda(gate_output.contiguous(), up_output.contiguous());
        } else if (swiglu_limit > 0.0) {
            auto clipped_gate = ::tyloi::cuda::clamp_max(gate_output.to(tensor::kFloat32), swiglu_limit);
            auto clipped_up = ::tyloi::cuda::clamp(up_output.to(tensor::kFloat32), -swiglu_limit, swiglu_limit);
            hidden = (::tyloi::cuda::silu(clipped_gate) * clipped_up).to(tensor::kFloat16).contiguous();
        } else {
            hidden = (::tyloi::cuda::silu(gate_output) * up_output).contiguous();
        }
        gate_output = {};
        up_output = {};
        partials[index] = run_quant_linear_shard(profiler, mmq, tq, down_shard, hidden);
    }
    auto output = collectives.sum(std::move(partials), primary, reduce_to_primary, fp16_reduce);
    shape.back() = output.size(-1);
    return output.reshape(shape);
}

tensor::DenseTensor Mlp::forward(const Projector& project, CudaProfiler& profiler, const Options& options,
                                 tensor::DenseTensor xh) const {
    using DenseTensor = tensor::DenseTensor;
    if (activation == ActivationKind::relu_squared) {
        if (!(!parallel()))
            throw std::runtime_error("relu-squared MLP does not support tensor parallelism");
        auto parts = profiler.measure("ffn.up", [&]() { return project.run(gate_up, xh); });
        if (!(parts.size() == 1))
            throw std::runtime_error("relu-squared FFN requires exactly one Up projection");
        auto hidden = profiler.measure("ffn.relu_squared", [&]() { return relu_squared_cuda(parts[0].contiguous()); });
        return profiler.measure("ffn.down", [&]() { return project.run(down, hidden); });
    }
    const double limit = geglu ? 0.0 : swiglu_limit;
    std::optional<tensor::DenseTensor> fused_hidden;
    if (limit <= 0.0 && !geglu && gate_up.tq.defined() && gate_up.outs.size() == 2 &&
        gate_up.outs[0] == gate_up.outs[1])
        fused_hidden = profiler.measure("ffn.gate_up_swiglu", [&] { return project.swiglu(gate_up, xh); });
    if (fused_hidden)
        return profiler.measure("ffn.down", [&] { return project.run(down, *fused_hidden); });
    auto parts = profiler.measure("ffn.gate_up", [&] { return project.run(gate_up, xh); });
    if (parts.size() != 2)
        throw std::runtime_error("gated MLP requires gate and up projections");
    if (!geglu && !(limit > 0.0) && down.representation<tensor::DenseTensor>() == nullptr &&
        down.representation<encoding::Mxfp8Tensor>() == nullptr)
        return profiler.measure("ffn.down",
                                [&] { return project.gated(down, parts[1], parts[0], InputGateMode::Silu); });
    auto gate = std::move(parts[0]);
    auto up = std::move(parts[1]);
    tensor::DenseTensor hidden;
    if (geglu)
        hidden = profiler.measure("ffn.geglu", [&] { return gelu_mul_cuda(gate.contiguous(), up.contiguous()); });
    else if (limit > 0.0)
        hidden = profiler.measure("ffn.swiglu_clamped", [&] {
            auto g = ::tyloi::cuda::clamp_max(gate.to(tensor::kFloat32), limit);
            auto u = ::tyloi::cuda::clamp(up.to(tensor::kFloat32), -limit, limit);
            return (::tyloi::cuda::silu(g) * u).to(tensor::kFloat16).contiguous();
        });
    else
        hidden = profiler.measure("ffn.swiglu", [&] { return expert_activation(activation, gate, up, 0); });
    gate = {};
    up = {};
    return profiler.measure("ffn.down", [&] { return project.run(down, hidden); });
}

tensor::DenseTensor Mlp::bf16(const Projector& project, CudaProfiler& profiler, bool fused,
                              tensor::DenseTensor input) const {
    auto parts = profiler.measure("full.minicpmo45_ffn_gate_up", [&] { return project.run(gate_up, input); });
    input = {};
    if (parts.size() != 2)
        throw std::runtime_error("gated MLP requires gate and up projections");
    auto gate = std::move(parts[0]);
    auto up = std::move(parts[1]);
    gate = gate.to(tensor::kBFloat16).contiguous();
    up = up.to(tensor::kBFloat16).contiguous();
    auto hidden = profiler.measure("full.minicpmo45_ffn_swiglu", [&] {
        return fused && gate.is_cuda() && up.is_cuda() ? silu_mul_cuda(gate, up)
                                                       : (::tyloi::cuda::silu(gate) * up).contiguous();
    });
    gate = {};
    up = {};
    return profiler.measure("full.minicpmo45_ffn_down",
                            [&] { return project.run(down, hidden).to(tensor::kBFloat16).contiguous(); });
}

tensor::DenseTensor Mlp::kld(const Projector& project, CudaProfiler& profiler, KlMmqState& mmq,
                             tensor::DenseTensor xh) const {
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

std::optional<tensor::DenseTensor> Mlp::project_residual(const Projector& project, CudaProfiler& profiler,
                                                         const tensor::DenseTensor& input,
                                                         const tensor::DenseTensor& residual) const {
    if (activation != ActivationKind::silu_gated || swiglu_limit > 0 || parallel() || !input.is_cuda() ||
        input.scalar_type() != tensor::kFloat16 || !input.is_contiguous() || input.dim() != 2 ||
        (input.size(0) != 1 && input.size(0) <= 32) || input.size(1) <= 0 || residual.device() != input.device() ||
        residual.scalar_type() != tensor::kFloat16 || !residual.is_contiguous() || residual.sizes() != input.sizes() ||
        !down || down.dim() != 2 || gate_up.layers.size() != 2 || gate_up.outs.size() != 2 ||
        gate_up.outs[0] != gate_up.outs[1] || gate_up.outs[0] != down.size(1) || down.device() != input.device() ||
        down.size(0) != residual.size(1))
        return std::nullopt;
    const auto* ggml = down.representation<encoding::GgmlQuantizedTensor>();
    if (input.size(0) == 1) {
        if (!ggml || !gguf::supports_gated_residual(*ggml))
            return std::nullopt;
        auto parts = profiler.measure("ffn.gate_up", [&] { return project.run(gate_up, input); });
        return profiler.measure("ffn.down_residual", [&] {
            const auto& gate = parts[0];
            const auto& up = parts[1];
            if (gate.scalar_type() == tensor::kFloat16 && up.scalar_type() == tensor::kFloat16 &&
                gate.is_contiguous() && up.is_contiguous())
                return gguf::gated_residual(*ggml, gate, up, residual);
            auto output = project.gated(down, up, gate, InputGateMode::Silu);
            return acc_cuda(residual, output.to(tensor::kFloat16).contiguous());
        });
    }
    const auto* fp8 = down.representation<encoding::ChannelFp8Tensor>();
    const auto* trellis = down.representation<encoding::TqTensor>();
    const bool decode_weight =
        down.representation<tensor::DenseTensor>() || down.representation<encoding::Mxfp4Tensor>() ||
        down.representation<encoding::Mxfp8Tensor>() || down.representation<encoding::Fp8SqTensor>();
    if (!fp8 && (!ggml || !gguf::can_prefill_residual(*ggml, input.size(0), residual)) &&
        (!(trellis || decode_weight) ||
         !can_prefill_f16_residual(input.size(0), down.size(0), down.size(1), down.device(), residual)))
        return std::nullopt;
    auto hidden = profiler.measure("ffn.gate_up", [&] {
        if (gate_up.tq.defined())
            return project.swiglu(gate_up, input);
        auto parts = project.run(gate_up, input);
        auto gate = parts[0].to(parts[1].scalar_type());
        return expert_activation(activation, std::move(gate), std::move(parts[1]), 0);
    });
    return profiler.measure("ffn.down_residual", [&] {
        if (hidden.scalar_type() == tensor::kFloat16) {
            if (fp8)
                return channel_fp8_projection(*fp8, std::move(hidden), &profiler, nullptr, residual);
            if (ggml)
                return gguf::project_prefill_residual(*ggml, std::move(hidden), residual);
            if (trellis) {
                auto fused = tq::project_prefill_residual(*trellis, hidden, residual);
                if (fused.defined())
                    return fused;
            }
            const auto rows = down.size(0);
            const auto row_bytes = std::uint64_t(down.size(1)) * 6 + std::uint64_t(input.size(0)) * 2;
            if (decode_weight && prefill_weight_rows(rows, row_bytes, 32, input.get_device()) == rows) {
                tensor::DenseTensor decoded, output, scratch;
                try {
                    decoded = prefill_linear_weight(down);
                    output = empty_like(residual);
                } catch (const engine::ResourceExhausted&) {
                }
                if (output.defined()) {
                    const auto stream = current_stream(input.get_device());
                    auto& blas = default_context(input.get_device())->blas(stream.stream());
                    prefill_f16_residual_tile(hidden, decoded, residual, output, 0, rows, blas.get(), scratch);
                    return output;
                }
            }
        }
        return acc_cuda(residual, project.run(down, std::move(hidden)).to(tensor::kFloat16).contiguous());
    });
}

bool Mlp::can_fuse(const tensor::DenseTensor& x, const tensor::DenseTensor& residual) const { return false; }

tensor::DenseTensor Mlp::fused(CudaProfiler& profiler, tensor::DenseTensor x, tensor::DenseTensor residual) const {
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

} // namespace tyloi::cuda
