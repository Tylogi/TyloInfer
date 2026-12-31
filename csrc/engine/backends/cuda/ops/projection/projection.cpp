#include "engine/backends/cuda/executor/residency/image_provider.h"
#include "engine/tensor/indexing.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "projection.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/routed_prefill.h"
#include "engine/backends/cuda/kernels/projection/dense.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/backends/cuda/native/collectives.h"
#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/backends/cuda/ops/ffn/tq/routed.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/ops/activation.h"
#include "engine/backends/cuda/ops/projection/quant.h"
#include "engine/backends/cuda/ops/projection/channel_fp8.h"
#include "engine/backends/cuda/ops/projection/fp8_sq/tensor.h"
#include "engine/backends/cuda/executor/residency/matrix_bank.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/projection/input_scope.h"
#include "engine/backends/cuda/ops/gguf/rows.h"
#include "engine/backends/cuda/executor/residency/tq/routed.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/float_bank.h"
#include "engine/weights/tables/rows.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/backends/cuda/ops/projection/tq/rows.h"

#include <stdexcept>
#include <algorithm>
#include <optional>
#include <numeric>
#include <utility>

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/ops/projection/bias.h"
#include "engine/ops/ops.h"

namespace {
struct GgufProjectionBucket {
    const tyloi::encoding::GgmlQuantizedTensor* first;
    std::vector<std::size_t> positions;
};

bool has_dense_bf16_group(std::span<const tyloi::tensor::Tensor> weights) {
    std::size_t count = 0;
    for (const auto& weight : weights)
        if (const auto* dense = weight.representation<tyloi::tensor::DenseTensor>();
            dense && dense->is_cuda() && dense->scalar_type() == tyloi::tensor::kBFloat16 && ++count == 2)
            return true;
    return false;
}

std::vector<GgufProjectionBucket> group_gguf_inputs(std::span<const tyloi::tensor::Tensor> weights) {
    std::vector<GgufProjectionBucket> buckets;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const auto* weight = weights[i].representation<tyloi::encoding::GgmlQuantizedTensor>();
        if (!weight || !weight->packed.is_cuda() || weight->correction)
            continue;
        auto bucket = std::ranges::find_if(buckets, [&](const GgufProjectionBucket& item) {
            return item.first->packed.device() == weight->packed.device() &&
                   item.first->neuron_len == weight->neuron_len &&
                   tyloi::cuda::gguf::same_input_basis(*item.first, *weight);
        });
        if (bucket == buckets.end())
            buckets.push_back({weight, {i}});
        else
            bucket->positions.push_back(i);
    }
    std::erase_if(buckets, [](const auto& bucket) { return bucket.positions.size() < 2; });
    return buckets;
}

void project_gguf_inputs(std::span<const tyloi::tensor::Tensor> weights, std::span<const GgufProjectionBucket> buckets,
                         const tyloi::tensor::DenseTensor& input, std::vector<tyloi::tensor::DenseTensor>& output) {
    for (const auto& bucket : buckets) {
        std::vector<tyloi::encoding::GgmlQuantizedTensor> group;
        group.reserve(bucket.positions.size());
        for (const auto i : bucket.positions)
            group.push_back(*weights[i].representation<tyloi::encoding::GgmlQuantizedTensor>());
        auto result = tyloi::cuda::gguf::project_group(group, input);
        for (std::size_t i = 0; i < result.size(); ++i)
            output[bucket.positions[i]] = std::move(result[i]);
    }
}

// The encoded operator writes only its own result slots. The dense projections
// use the original activation and leave all encoded results and packing alone.
template <class Encoded>
bool project_mixed_groups(const tyloi::tensor::DenseTensor& input, std::span<const tyloi::tensor::Tensor> weights,
                          std::vector<tyloi::tensor::DenseTensor>& outputs, tyloi::cuda::Branches& branches,
                          bool parallel, bool has_independent_groups, Encoded&& project_encoded) {
    using namespace tyloi::cuda;
    std::optional<SideBranch::Scope> fork;
    bool dense = false;
    auto* window = DecodeWindow::recording();
    if (window && has_independent_groups && input.is_contiguous() && input.size(-1) > 0 &&
        input.numel() == input.size(-1) && window->allows_managed_branches(parallel)) {
        const auto parent = current_stream(input.get_device());
        auto& branch = branches.side(input.get_device());
        if (parent.stream() != branch.stream().stream()) {
            auto pool = branch.pool();
            window->prepare_branch_stream(branch.stream(), pool);
            branch.retain_pool(pool);
            fork.emplace(branch, parent);
            fork->submit([&](const StreamHandle&) -> tyloi::tensor::DenseTensor {
                dense = try_dense_bf16_projection_group_cuda(input, weights, outputs);
                return {};
            });
        }
    }
    project_encoded();
    if (!fork)
        return try_dense_bf16_projection_group_cuda(input, weights, outputs);
    if (dense) {
        for (std::size_t i = 0; i < outputs.size(); ++i)
            if (outputs[i].defined() && weights[i].representation<tyloi::tensor::DenseTensor>())
                fork->join(outputs[i]);
    }
    return dense;
}

} // namespace

QuantLinearGroup tyloi::cuda::Projector::group(std::span<const tyloi::tensor::Tensor> weights) const {
    if (weights.empty())
        throw std::runtime_error("empty quantized linear group");
    QuantLinearGroup result;
    result.decode_branch_parallel = !independent_;
    result.layers.assign(weights.begin(), weights.end());
    std::vector<::tyloi::encoding::TqTensor> tq_weights;
    bool all_tq = true;
    for (const auto& weight : weights) {
        if (!weight.defined())
            throw std::runtime_error("missing projection weight");
        result.outs.push_back(weight.size(0));
        result.cols.push_back(weight.size(1));
        result.placements.push_back(projection_placement(weight));
        const auto* tq = weight.representation<::tyloi::encoding::TqTensor>();
        if (!tq || !tq->is_cuda())
            all_tq = false;
        else
            tq_weights.push_back(*tq);
    }
    if (all_tq)
        result.tq = tq_.get(tq_weights.front().get_device())->group(std::move(tq_weights));
    return result;
}

tyloi::tensor::DenseTensor tyloi::cuda::ops::embedding(tyloi::tensor::DenseTensor ids,
                                                       const tyloi::tensor::Tensor& weight) {
    std::optional<MfqCudaGuard> guard;
    if (ids.is_cuda())
        guard.emplace(ids.device().index);
    if (const auto* rows = weight.representation<tyloi::weights::Rows>()) {
        if (rows->tq())
            return tq::lookup_rows(*rows->tq(), tyloi::tensor::Tensor(std::move(ids))).dense();
        if (rows->gguf()) {
            const auto shape = ids.sizes().vec();
            const auto host = ids.to(tyloi::tensor::kInt64).cpu().contiguous().reshape({-1});
            std::vector<std::int64_t> values(static_cast<std::size_t>(host.numel()));
            if (!values.empty())
                std::copy_n(host.data_ptr<std::int64_t>(), values.size(), values.begin());
            return gguf::lookup_rows({rows->gguf()}, rows->gguf()->rows(), values, shape, ids.device()).dense();
        }
        throw std::invalid_argument("unsupported streamed row table");
    }
    return quant_embedding_lookup(weight, ids);
}

tyloi::tensor::DenseTensor tyloi::cuda::ops::project(tyloi::tensor::DenseTensor input,
                                                     const tyloi::tensor::Tensor& weight) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return tyloi::cuda::Executor::current().projector(tyloi::cuda::Executor::current_ffn()).run(weight, input);
}

tyloi::tensor::DenseTensor tyloi::cuda::ops::project(tyloi::tensor::DenseTensor input,
                                                     const tyloi::tensor::Tensor& weight,
                                                     tyloi::tensor::DenseTensor ids) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return Executor::current().projector(Executor::current_ffn()).run(weight, std::move(input), std::move(ids));
}

tyloi::tensor::DenseTensor tyloi::cuda::ops::head_project(tyloi::tensor::DenseTensor input,
                                                          const tyloi::tensor::Tensor& weight) {
    throw std::runtime_error("Legacy head-wise projections require a compatibility build");
}

tyloi::tensor::DenseTensor tyloi::cuda::ops::low_rank(tyloi::tensor::DenseTensor input,
                                                      const tyloi::tensor::Tensor& output_a,
                                                      const tyloi::tensor::Tensor& output_b, int64_t groups,
                                                      bool groupwise, bool profile) {
    if (!(input.dim() >= 2 && groups > 0 && output_a && output_b && output_a.dim() == 2 && output_b.dim() == 2 &&
          output_a.size(0) > 0 && output_a.size(0) % groups == 0 && output_b.size(1) == output_a.size(0)))
        throw std::runtime_error("invalid grouped low-rank projection geometry");
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return Executor::current()
        .projector(Executor::current_ffn())
        .low_rank(std::move(input), output_a, output_b, groups, groupwise, profile);
}

tyloi::tensor::DenseTensor tyloi::cuda::ops::linear(tyloi::tensor::DenseTensor input,
                                                    const tyloi::tensor::Tensor& weight,
                                                    const tyloi::tensor::DenseTensor* bias) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return biased(Executor::current().projector(Executor::current_ffn()), weight, bias, input);
}

tyloi::tensor::DenseTensor tyloi::cuda::ops::affine(tyloi::tensor::DenseTensor input,
                                                    const tyloi::tensor::Tensor& weight,
                                                    const tyloi::tensor::DenseTensor* bias) {
    auto output = project(std::move(input), weight);
    if (!bias || !bias->defined())
        return output;
    if (output.device() != bias->device())
        throw std::invalid_argument("tensor devices do not match");
    std::optional<MfqCudaGuard> guard;
    if (output.is_cuda())
        guard.emplace(output.device().index);
    auto native = output;
    return native + bias->to(native.scalar_type());
}

std::vector<tyloi::tensor::DenseTensor>
tyloi::cuda::ops::project_group(tyloi::tensor::DenseTensor input, std::span<const tyloi::tensor::Tensor> weights) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    const auto project = tyloi::cuda::Executor::current().projector(tyloi::cuda::Executor::current_ffn());
    const auto group = project.group(weights);
    auto parts = project.run(group, input);
    if (parts.size() == group.size()) {
        for (std::size_t i = 0; i < parts.size(); ++i)
            if (parts[i].size(-1) != group.shape(i).rows)
                throw std::runtime_error("grouped projection output boundaries mismatch");
        return parts;
    }
    std::vector<tyloi::tensor::DenseTensor> result;
    result.reserve(group.size());
    std::size_t index = 0;
    for (const auto& part : parts) {
        int64_t offset = 0;
        while (offset < part.size(-1) && index < group.size()) {
            const auto width = group.shape(index).rows;
            if (width <= 0 || width > part.size(-1) - offset)
                throw std::runtime_error("grouped projection output boundaries mismatch");
            result.push_back(part.narrow(-1, offset, width));
            offset += width;
            ++index;
        }
        if (offset != part.size(-1))
            throw std::runtime_error("grouped projection output boundaries mismatch");
    }
    if (index != group.size())
        throw std::runtime_error("grouped projection output count mismatch");
    return result;
}

bool tyloi::cuda::ops::grouped(std::span<const tyloi::tensor::Tensor> weights) {
    return Executor::current().projector(Executor::current_ffn()).grouped(weights);
}

std::vector<tyloi::tensor::DenseTensor> tyloi::cuda::ops::project_group(tyloi::tensor::DenseTensor input,
                                                                        std::span<const tyloi::tensor::Tensor> weights,
                                                                        std::size_t prefix) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return Executor::current().projector(Executor::current_ffn()).run(weights, std::move(input), prefix);
}

tyloi::tensor::DenseTensor tyloi::cuda::ops::sigmoid_project(tyloi::tensor::DenseTensor input,
                                                             tyloi::tensor::DenseTensor gate,
                                                             const tyloi::tensor::Tensor& weight) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return tyloi::cuda::Executor::current()
        .projector(tyloi::cuda::Executor::current_ffn())
        .gated(weight, input, gate, InputGateMode::Sigmoid);
}

tyloi::tensor::DenseTensor run_quant_linear_shard(CudaProfiler& profiler, KlMmqState& kl_mmq, TqExec& tq,
                                                  const tyloi::weights::ShardedTensor::Shard& shard,
                                                  tyloi::tensor::DenseTensor x,
                                                  MfqOptional<tyloi::tensor::DenseTensor> gate,
                                                  InputGateMode gate_mode) {
    MfqCudaGuard guard(shard.device);
    const auto& weight = shard.weight;
    const auto gated = [&](InputGateMode first, InputGateMode second) {
        if (!(gate_mode == first || gate_mode == second))
            throw std::runtime_error("input gate mode is not supported by this projection");
    };
    if (const auto* gguf = weight.representation<tyloi::encoding::GgmlQuantizedTensor>()) {
        if (gate.has_value()) {
            gated(InputGateMode::Sigmoid, InputGateMode::Silu);
            auto local_gate = gate.value().to(x.scalar_type());
            x = x * (gate_mode == InputGateMode::Sigmoid ? ::tyloi::cuda::sigmoid(local_gate)
                                                         : ::tyloi::cuda::silu(local_gate));
        }
        check_device(*gguf, x);
        return tyloi::cuda::gguf::project(*gguf, std::move(x));
    }
    if (const auto* fp8 = weight.representation<tyloi::encoding::ChannelFp8Tensor>()) {
        if (gate.has_value()) {
            gated(InputGateMode::Sigmoid, InputGateMode::Silu);
            auto local_gate = gate.value().to(x.scalar_type());
            x = x * (gate_mode == InputGateMode::Sigmoid ? ::tyloi::cuda::sigmoid(local_gate)
                                                         : ::tyloi::cuda::silu(local_gate));
        }
        check_device(*fp8, x);
        return tyloi::cuda::channel_fp8_projection(*fp8, std::move(x), &profiler);
    }
    if (const auto* tq_weight = weight.representation<tyloi::encoding::TqTensor>()) {
        if (gate.has_value()) {
            gated(InputGateMode::Sigmoid, InputGateMode::Silu);
            auto local_gate = gate.value().to(x.scalar_type());
            x = x * (gate_mode == InputGateMode::Sigmoid ? ::tyloi::cuda::sigmoid(local_gate)
                                                         : ::tyloi::cuda::silu(local_gate));
        }
        return profiler.measure("tq.tensor_parallel", [&] {
            const auto resources = tq.get(shard.device);
            return tyloi::cuda::tq::project(*tq_weight, &resources->blas(), std::move(x), resources.get());
        });
    }
    if (const auto* sq8 = weight.representation<tyloi::encoding::Fp8SqTensor>()) {
        if (gate.has_value())
            gated(InputGateMode::Sigmoid, InputGateMode::Silu);
        check_device(*sq8, x);
        if (gate.has_value())
            x = x * (gate_mode == InputGateMode::Sigmoid ? ::tyloi::cuda::sigmoid(gate.value())
                                                         : ::tyloi::cuda::silu(gate.value()));
        return tyloi::cuda::sq_matmul(*sq8, x);
    }
    if (const auto* mx4 = weight.representation<tyloi::encoding::Mxfp4Tensor>()) {
        if (gate.has_value())
            throw std::runtime_error("MXFP4 tensor-parallel linear does not support input gating");
        check_device(*mx4, x);
        return mxfp4_matmul(*mx4, x);
    }
    if (const auto* dense = weight.representation<tyloi::tensor::DenseTensor>()) {
        if (gate.has_value())
            gated(InputGateMode::Sigmoid, InputGateMode::Silu);
        check_device(*dense, x);
        auto local = x.to(dense->scalar_type());
        if (gate.has_value()) {
            auto local_gate = gate.value().to(local.scalar_type());
            local = gate_mode == InputGateMode::Sigmoid ? local * ::tyloi::cuda::sigmoid(local_gate)
                                                        : local * ::tyloi::cuda::silu(local_gate);
        }
        return dense_projection(std::move(local), *dense);
    }
    const auto& mx8 = payload_as<tyloi::encoding::Mxfp8Tensor>(weight);
    if (gate.has_value())
        throw std::runtime_error("MXFP8 tensor-parallel linear does not support input gating");
    check_device(mx8, x);
    return mxfp8_matmul(profiler, mx8, x);
}

namespace {
template <class Format> const Format* local_format(const tyloi::tensor::Tensor& weight) {
    return weight.representation<Format>();
}

template <class Format> bool holds(const tyloi::tensor::TensorImpl& weight) {
    const auto* sharded = dynamic_cast<const tyloi::weights::ShardedTensor*>(&weight);
    if (!sharded)
        return dynamic_cast<const Format*>(&weight) != nullptr;
    return std::all_of(sharded->shards.begin(), sharded->shards.end(),
                       [](const tyloi::weights::ShardedTensor::Shard& shard) {
                           return shard.weight.representation<Format>() != nullptr;
                       });
}

template <class Format> bool holds(const tyloi::tensor::Tensor& weight) {
    return holds<Format>(*weight.implementation());
}
} // namespace

namespace tyloi::cuda {

using tensor::Slice;

tensor::DenseTensor Projector::low_rank(tensor::DenseTensor attention, const tensor::Tensor& output_a,
                                        const tensor::Tensor& output_b, int64_t groups, bool groupwise_output,
                                        bool profile) const {
    const auto batch = attention.size(0);
    const auto tokens = attention.size(1);
    const auto rows = batch * tokens;
    const auto rank = output_a.size(0) / groups;
    auto grouped = attention.contiguous().reshape({rows, groups, output_a.size(1)}).to(tensor::kFloat16);
    const auto measure = [&](const char* name, auto&& operation) {
        return profile ? profiler_.measure(name, operation) : operation();
    };
    const auto* tq_weight = output_a.representation<tyloi::encoding::TqTensor>();
    if (tq_weight != nullptr) {
        auto low_rank = measure("dsv4.output_a", [&] {
            const auto resources = tq_.get(grouped.get_device());
            return tyloi::cuda::tq::groupwise(*tq_weight, &resources->blas(), grouped, groups);
        });
        return measure("dsv4.output_b",
                       [&] { return run(output_b, low_rank).reshape({batch, tokens, output_b.size(0)}); });
    }
    if (groupwise_output && holds<encoding::Mxfp8Tensor>(output_a) && output_a.size(0) == groups * rank) {
        auto low_rank = measure("dsv4.output_a", [&]() { return groupwise(output_a, grouped, groups); });
        return measure("dsv4.output_b",
                       [&]() { return run(output_b, low_rank).reshape({batch, tokens, output_b.size(0)}); });
    }
    auto expanded = measure("dsv4.output_a", [&]() {
        return run(output_a, grouped.reshape({rows * groups, grouped.size(-1)})).reshape({rows, groups, groups, rank});
    });
    std::vector<tensor::DenseTensor> diagonal;
    diagonal.reserve(static_cast<std::size_t>(groups));
    for (std::int64_t group = 0; group < groups; ++group) {
        diagonal.push_back(expanded.index({Slice(), group, group, Slice()}));
    }
    auto low_rank =
        ::tyloi::cuda::stack(diagonal, 1).reshape({rows, output_a.size(0)}).to(tensor::kFloat16).contiguous();
    return measure("dsv4.output_b",
                   [&]() { return run(output_b, low_rank).reshape({batch, tokens, output_b.size(0)}); });
}

std::vector<tensor::DenseTensor> Projector::grouped(const std::vector<tensor::Tensor>& projections,
                                                    tensor::DenseTensor x) const {
    if (!tensor_parallel_output_projections_compatible(projections))
        throw std::runtime_error("tensor-parallel output projections are incompatible");
    for (const auto& projection : projections)
        check_projection(projection, x);
    auto output_shape = x.sizes().vec();
    auto flat = x.reshape({-1, x.size(-1)});
    const size_t shard_count = projections.front().representation<tyloi::weights::ShardedTensor>()->shards.size();
    if (projection_major_) {
        std::vector<tensor::DenseTensor> local_inputs(shard_count);
        for (size_t launch_position = 0; launch_position < shard_count; ++launch_position) {
            const size_t shard = parallel_index(options_.peer_first, launch_position, shard_count);
            const int device =
                projections.front().representation<tyloi::weights::ShardedTensor>()->shards[shard].device;
            MfqCudaGuard guard(device);
            local_inputs[shard] = collectives_.copy(flat, device);
        }

        const int primary = primary_;
        std::vector<tensor::DenseTensor> result;
        result.reserve(projections.size());
        for (const auto& projection : projections) {
            std::vector<tensor::DenseTensor> local_outputs(shard_count);
            for (size_t launch_position = 0; launch_position < shard_count; ++launch_position) {
                const size_t shard = parallel_index(options_.peer_first, launch_position, shard_count);
                const auto& weight = projection.representation<tyloi::weights::ShardedTensor>()->shards[shard];
                MfqCudaGuard guard(weight.device);
                local_outputs[shard] = run_quant_linear_shard(profiler_, mmq_, tq_, weight, local_inputs[shard]);
            }
            MfqCudaGuard primary_guard(primary);
            std::vector<tensor::DenseTensor> gathered;
            gathered.reserve(shard_count);
            for (auto& output : local_outputs) {
                gathered.push_back(collectives_.copy(output, primary));
            }
            auto combined = ::tyloi::cuda::cat(gathered, -1).contiguous();
            auto shape = output_shape;
            shape.back() = combined.size(-1);
            result.push_back(combined.reshape(shape));
        }
        return result;
    }
    std::vector<std::vector<tensor::DenseTensor>> local_outputs(projections.size());
    for (auto& outputs : local_outputs) {
        outputs.resize(shard_count);
    }
    for (size_t launch_position = 0; launch_position < shard_count; ++launch_position) {
        const size_t shard = parallel_index(options_.peer_first, launch_position, shard_count);
        const int device = projections.front().representation<tyloi::weights::ShardedTensor>()->shards[shard].device;
        MfqCudaGuard guard(device);
        // All projections consume the same immutable activation. Transfer it
        // once per rank, then keep the independent local projection work on
        // that rank before gathering each output.
        auto local_x = collectives_.copy(flat, device);
        for (size_t projection = 0; projection < projections.size(); ++projection) {
            local_outputs[projection][shard] = run_quant_linear_shard(
                profiler_, mmq_, tq_,
                projections[projection].representation<tyloi::weights::ShardedTensor>()->shards[shard], local_x);
        }
    }

    const int primary = primary_;
    MfqCudaGuard primary_guard(primary);
    std::vector<tensor::DenseTensor> result;
    result.reserve(projections.size());
    for (auto& projection_outputs : local_outputs) {
        std::vector<tensor::DenseTensor> gathered;
        gathered.reserve(shard_count);
        for (auto& output : projection_outputs) {
            gathered.push_back(collectives_.copy(output, primary));
        }
        auto combined = ::tyloi::cuda::cat(gathered, -1).contiguous();
        auto shape = output_shape;
        shape.back() = combined.size(-1);
        result.push_back(combined.reshape(shape));
    }
    return result;
}

tensor::DenseTensor Projector::sharded(const ::tyloi::weights::ShardedTensor& weight, tensor::DenseTensor x,
                                       MfqOptional<tensor::DenseTensor> gate, InputGateMode gate_mode) const {
    if (!(weight.axis == weights::TensorParallelAxis::Output || weight.axis == weights::TensorParallelAxis::Input))
        throw std::runtime_error("tensor-parallel linear has an invalid axis");
    std::vector<tensor::DenseTensor> local_outputs(weight.shards.size());
    for (size_t launch_position = 0; launch_position < weight.shards.size(); ++launch_position) {
        const size_t index = parallel_index(options_.peer_first, launch_position, weight.shards.size());
        const auto& shard = weight.shards[index];
        MfqCudaGuard guard(shard.device);
        tensor::DenseTensor local_x = x;
        tensor::DenseTensor local_gate;
        if (weight.axis == weights::TensorParallelAxis::Input) {
            local_x = x.narrow(-1, shard.input_begin, shard.input_end - shard.input_begin);
            if (gate.has_value()) {
                local_gate = gate.value().narrow(-1, shard.input_begin, shard.input_end - shard.input_begin);
            }
        } else if (gate.has_value()) {
            local_gate = gate.value();
        }
        local_x = collectives_.copy(local_x, shard.device);
        if (gate.has_value()) {
            local_gate = collectives_.copy(local_gate, shard.device);
        }
        if (const auto* mx8 = shard.weight.representation<encoding::Mxfp8Tensor>();
            mx8 != nullptr && weight.axis == weights::TensorParallelAxis::Input) {
            if (gate.has_value())
                throw std::runtime_error("MXFP8 input-axis tensor parallelism does not support gating");
            check_device(*mx8, local_x);
            local_outputs[index] = mxfp8_matmul_f32(profiler_, *mx8, local_x);
        } else {
            local_outputs[index] = run_quant_linear_shard(
                profiler_, mmq_, tq_, shard, local_x,
                gate.has_value() ? MfqOptional<tensor::DenseTensor>(local_gate) : mfq_nullopt, gate_mode);
        }
    }

    const int primary = primary_;
    MfqCudaGuard primary_guard(primary);
    if (weight.axis == weights::TensorParallelAxis::Output) {
        std::vector<tensor::DenseTensor> gathered;
        gathered.reserve(local_outputs.size());
        for (auto& output : local_outputs) {
            gathered.push_back(collectives_.copy(output, primary));
        }
        return ::tyloi::cuda::cat(gathered, -1).contiguous();
    }

    auto reduced =
        collectives_.sum(std::move(local_outputs), primary_, options_.reduce_to_primary, options_.fp16_reduce);
    return holds<encoding::Mxfp8Tensor>(weight) ? reduced.to(x.scalar_type()).contiguous() : reduced;
}

tensor::DenseTensor Projector::run(const tensor::Tensor& weight, tensor::DenseTensor x) const {
    check_projection(weight, x);
    if (const auto* encoded = local_format<encoding::GgmlQuantizedTensor>(weight))
        return gguf::project(*encoded, std::move(x));
    if (const auto* block = local_format<encoding::Fp8SqTensor>(weight))
        return sq_matmul(*block, std::move(x));
    if (const auto* fp8 = local_format<encoding::ChannelFp8Tensor>(weight))
        return channel_fp8_projection(*fp8, std::move(x), &profiler_);
    if (const auto* tq = local_format<tyloi::encoding::TqTensor>(weight); tq != nullptr)
        return profiler_.measure("tq.linear", [&] {
            const auto resources = tq_.get(x.get_device());
            return tyloi::cuda::tq::project(*tq, &resources->blas(), std::move(x), resources.get());
        });
    if (const auto* sharded_weight = weight.representation<tyloi::weights::ShardedTensor>()) {
        auto shape = x.sizes().vec();
        auto y = sharded(*sharded_weight, x.reshape({-1, x.size(-1)}), mfq_nullopt, InputGateMode::None);
        shape.back() = y.size(-1);
        return y.reshape(shape);
    }
    if (const auto* mx4 = local_format<encoding::Mxfp4Tensor>(weight); mx4 != nullptr) {
        auto shape = x.sizes().vec();
        auto y = mxfp4_matmul(*mx4, x.reshape({-1, x.size(-1)}));
        shape.back() = y.size(-1);
        return y.reshape(shape);
    }
    if (const auto* dense = local_format<tensor::DenseTensor>(weight); dense != nullptr)
        return dense_projection(x, *dense);
    const auto& mx8 = payload_as<encoding::Mxfp8Tensor>(weight);
    auto shape = x.sizes().vec();
    auto y = mxfp8_matmul(profiler_, mx8, x.reshape({-1, x.size(-1)}));
    shape.back() = y.size(-1);
    return y.reshape(shape);
}

tensor::DenseTensor Projector::run(const tensor::Tensor& weight, tensor::DenseTensor x, tensor::DenseTensor ids) const {
    if (ids.dim() == 2 && supports_indexed_experts(weight, ids.size(0), ids.size(1)))
        return run(weight, std::move(x), weights::group_expert_rows(ids, weight.size(0)));
    if (const auto* bank = weights::expert_images(weight, x.device()))
        return run(weight, std::move(x), weights::group_expert_rows(ids, bank->experts));
    if (const auto* w = weight.representation<tensor::DenseTensor>()) {
        const auto rows = ids.size(0), routes = ids.size(1);
        const auto output = w->size(1), input = w->size(2);
        auto selected = w->index_select(0, ids.reshape({-1}).to(tensor::kInt64)).reshape({rows, routes, output, input});
        auto source = x.dim() == 2 ? x.unsqueeze(1).expand({rows, routes, input}) : x;
        return ::tyloi::cuda::matmul(selected, source.to(w->scalar_type()).unsqueeze(-1)).squeeze(-1);
    }
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

bool supports_indexed_experts(const tensor::Tensor& weight, std::int64_t rows, std::int64_t routes) {
    if (rows <= 0 || routes <= 0 || rows > INT_MAX / routes)
        return false;
    if (const auto* dense = weight.representation<FloatingExpertBank>())
        return dense->defined() && dense->out > 0 && dense->out <= INT_MAX && dense->input > 0 &&
               dense->input < INT_MAX &&
               (dense->dtype == tensor::kFloat16 || dense->dtype == tensor::kBFloat16 ||
                dense->dtype == tensor::kFloat32);
    if (const auto* ggml = weight.representation<GgmlExpertBank>())
        return rows <= 32 && routes <= 16 && gguf::supports_indexed_routed(ggml->image);
    if (const auto* tq = weight.representation<TqBank>())
        return tq->defined() && tq->slices.empty() && tq->experts <= INT_MAX && tq->input <= INT_MAX - 255 &&
               tq->out <= INT_MAX;
    return false;
}

bool supports_resident_expert_routes(std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down,
                                     const tensor::DenseTensor& ids) {
    if (!ids.is_cuda() || ids.dim() != 2 || ids.size(0) > 32 ||
        !weights::resident_expert_images(gate_up, down, ids.device()))
        return false;
    const auto indexed = [&](const tensor::Tensor& weight) {
        return supports_indexed_experts(weight, ids.size(0), ids.size(1));
    };
    return indexed(down) && std::ranges::all_of(gate_up, indexed);
}

bool supports_indexed_expert_mask(const tensor::Tensor& weight, std::int64_t rows, std::int64_t routes) {
    if (!supports_indexed_experts(weight, rows, routes))
        return false;
    // Each operator explicitly guarantees zero for absent expert images.
    if (weight.representation<GgmlExpertBank>() || weight.representation<TqBank>() ||
        weight.representation<FloatingExpertBank>())
        return true;
    return false;
}

tensor::DenseTensor project_indexed_experts(const tensor::Tensor& weight, const tensor::DenseTensor& addresses,
                                            const weights::ExpertRows& rows, const tensor::DenseTensor& input) {
    if (const auto* dense = weight.representation<FloatingExpertBank>()) {
        if (rows.experts != dense->experts || input.size(-1) != dense->input)
            throw std::invalid_argument("floating expert projection geometry differs");
        return dense_indexed_projection_cuda(input, addresses, rows.device_ids.reshape({rows.tokens, rows.routes}),
                                             rows.device_groups, dense->dtype, dense->out);
    }
    if (const auto* ggml = weight.representation<GgmlExpertBank>())
        return gguf::project_indexed(ggml->image, addresses, rows, input);
    if (const auto* tq = weight.representation<TqBank>())
        return tq_ops::project_indexed_images(*tq, addresses, rows, input);
    throw std::invalid_argument("expert representation has no indexed operator");
}

ExpertPrefillOperator expert_prefill_operator(const tensor::Tensor& weight, tensor::Device device) {
    if (const auto* bank = weight.representation<MatrixExpertBank>()) {
        return {std::size_t(bank->out) * bank->input * sizeof(std::uint16_t),
                [bank, owner = weight.implementation()](std::int64_t expert, const tensor::DenseTensor& image,
                                                        const tensor::DenseTensor& input) {
                    return ops::project(input, bank->view_image(expert, image)).to(input.scalar_type());
                }};
    }
    if (const auto* bank = weight.representation<FloatingExpertBank>()) {
        return {0,
                [bank, owner = weight.implementation()](std::int64_t, const tensor::DenseTensor& image,
                                                        const tensor::DenseTensor& input) {
                    const auto matrix = bank->view_image(image);
                    return cuda::matmul(input.to(bank->dtype), matrix.transpose(0, 1));
                },
                {},
                [columns = bank->input, type = bank->dtype](std::size_t rows, tensor::ScalarType input, std::int64_t) {
                    return input == type
                               ? std::size_t{0}
                               : engine::prefill_budget_mul(engine::prefill_budget_mul(rows, std::size_t(columns)),
                                                            tensor::scalar_size(type));
                },
                {},
                [type = bank->dtype](tensor::ScalarType) { return type; }};
    }
    if (const auto* bank = weight.representation<TqBank>()) {
        const auto resources = Executor::current().tq()->get(device.index);
        const auto cache = bank->cache;
        const auto source = bank->source_id;
        return {0,
                [cache, source, resources](std::int64_t expert, const tensor::DenseTensor& image,
                                           const tensor::DenseTensor& input) {
                    return tq::project(cache->view_image(source, expert, image), &resources->blas(), input,
                                       resources.get());
                },
                [bank, owner = weight.implementation()](
                    std::span<const tensor::DenseTensor> images, std::span<const std::int64_t> experts,
                    const weights::ExpertRows& rows, std::size_t first, const tensor::DenseTensor& input,
                    tensor::DenseTensor& output, bool grouped_only) {
                    if (grouped_only)
                        return false;
                    return tq_ops::routed_projection(*bank, images, experts, rows, first, input, output);
                },
                [outputs = weight.size(1), columns = weight.size(2)](std::size_t rows, tensor::ScalarType type,
                                                                     std::int64_t request_rows) {
                    if (const auto indexed = tq_ops::routed_projection_scratch(request_rows, rows))
                        return *indexed;
                    return tq::projection_scratch_bytes(outputs, columns, rows, type);
                }};
    }
    if (const auto* ggml = weight.representation<GgmlExpertBank>()) {
        const auto image = ggml->image;
        return {std::size_t(weight.size(1)) * weight.size(2) * sizeof(std::uint16_t),
                [image](std::int64_t expert, const tensor::DenseTensor& bytes, const tensor::DenseTensor& input) {
                    auto view = image;
                    view.packed = bytes;
                    if (view.correction) {
                        view.correction->first = expert * view.out;
                        view.correction->rows = view.out;
                    }
                    return gguf::project(view, input);
                },
                [ggml, owner = weight.implementation()](
                    std::span<const tensor::DenseTensor> images, std::span<const std::int64_t> experts,
                    const weights::ExpertRows& rows, std::size_t first, const tensor::DenseTensor& input,
                    tensor::DenseTensor& output, bool grouped_only) {
                    weights::PreparedExperts prepared;
                    prepared.images.assign(images.begin(), images.end());
                    weights::attach_ggml_views(prepared, *ggml, experts);
                    return gguf::project_routed(prepared.ggml, rows, first, input, output, grouped_only);
                },
                {},
                [image, device](std::size_t rows, tensor::ScalarType type) {
                    return gguf::grouped_routed_scratch(image, rows, type, device.index);
                },
                [](tensor::ScalarType input) { return input == tensor::kBFloat16 ? tensor::kFloat16 : input; }};
    }
    return {};
}

tensor::DenseTensor Projector::run(const tensor::Tensor& weight, tensor::DenseTensor input,
                                   const weights::ExpertRows& rows) const {
    const auto* bank = weights::expert_images(weight, input.device());
    if (!bank || !weight.defined() || (input.dim() != 2 && input.dim() != 3) || rows.experts != bank->experts ||
        input.size(0) != rows.tokens || input.size(-1) != weight.size(2) ||
        (input.dim() == 3 && input.size(1) != rows.routes) ||
        (rows.tokens &&
         (rows.device_ids.defined() ? rows.device_ids.device() : rows.indices().slots.device()) != input.device()))
        throw std::invalid_argument("invalid routed projection geometry");
    const cuda::DeviceGuard guard(input.device().index);
    if (rows.device_ids.defined())
        return project_indexed_experts(weight, bank->resident_addresses, rows, input);
    const auto arithmetic = expert_prefill_operator(weight, input.device());
    const bool use_projection =
        arithmetic.project && (arithmetic.routed || (rows.tokens > 32 && input.scalar_type() == tensor::kFloat16) ||
                               !supports_indexed_experts(weight, rows.tokens, rows.routes));
    const auto output_options = input.options().dtype(arithmetic.result_type(input.scalar_type()));
    auto result = arithmetic.routed || use_projection
                      ? cuda::empty({rows.tokens, rows.routes, weight.size(1)}, output_options)
                      : cuda::zeros({rows.tokens, rows.routes, weight.size(1)}, output_options);
    auto output = result.reshape({rows.tokens * rows.routes, weight.size(1)});
    auto indexed = rows;
    if (!arithmetic.routed && !use_projection)
        indexed.device_ids = rows.host_ids.to(input.device()).to(tensor::kInt32).contiguous();
    if (rows.groups.empty())
        return result;
    // The routed MMQ operator consumes contiguous ranges in the row plan.
    // Keep that order and account for the largest group in each upload wave.
    std::vector<std::size_t> order(rows.groups.size());
    std::iota(order.begin(), order.end(), 0);
    std::size_t maximum = 0;
    for (const auto& group : rows.groups)
        maximum = std::max(maximum, std::size_t(group.count));
    const auto scratch = [&](std::size_t) {
        const auto projected_rows =
            arithmetic.routed || use_projection ? maximum : std::size_t(rows.tokens * rows.routes);
        const auto decoded = arithmetic.scratch_bytes(projected_rows, input.scalar_type(), rows.tokens);
        const auto activation = engine::prefill_budget_mul(
            engine::prefill_budget_mul(
                projected_rows, engine::prefill_budget_add(std::size_t(weight.size(1)), std::size_t(weight.size(2)))),
            sizeof(float));
        return engine::prefill_budget_add(decoded, activation);
    };
    const auto project = [&](const RoutedPrefillWave& wave, const weights::RoutedImages& images) {
        if (arithmetic.routed && arithmetic.routed(images.images, wave.experts, rows, wave.first, input, output, false))
            return;
        if (use_projection) {
            const auto source = input.reshape({-1, input.size(-1)});
            const auto& indices = input.dim() == 3 ? rows.indices().slots : rows.indices().inputs;
            for (std::size_t i = 0; i < images.images.size(); ++i) {
                const auto& group = rows.groups[wave.indices[i]];
                auto value = arithmetic.project(group.expert, images.images[i],
                                                source.index_select(0, indices.narrow(0, group.begin, group.count)));
                output.index_copy_(0, rows.indices().slots.narrow(0, group.begin, group.count), value);
            }
        } else {
            auto host =
                cuda::zeros({bank->experts}, tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kInt64));
            for (std::size_t i = 0; i < images.images.size(); ++i)
                host.data_ptr<std::int64_t>()[wave.experts[i]] =
                    reinterpret_cast<std::intptr_t>(images.images[i].data_ptr());
            auto partial = project_indexed_experts(weight, host.to(input.device()), indexed, input);
            result = (result + partial).contiguous();
        }
    };
    RoutedPrefillStats stats;
    if (!run_routed_prefill(
            std::span{&bank, 1}, rows, order, input.options(), {}, scratch, [](const RoutedPrefillWave&) {},
            [](const RoutedPrefillWave&, std::span<weights::RoutedImages>) {}, project, stats))
        throw std::runtime_error("insufficient workspace for routed projection");
    return result;
}

bool Projector::grouped(std::span<const tensor::Tensor> weights) const {
    if (weights.empty())
        return false;
    const ::tyloi::encoding::TqTensor* first = nullptr;
    size_t tq_count = 0;
    bool all_fp8 = true;
    bool all_gguf = true;
    const encoding::GgmlQuantizedTensor* first_gguf = nullptr;
    for (const auto& weight : weights) {
        const auto* encoded = weight.representation<encoding::GgmlQuantizedTensor>();
        all_gguf = all_gguf && encoded && encoded->packed.is_cuda() && weight.size(1) == weights.front().size(1) &&
                   weight.device() == weights.front().device() &&
                   (!first_gguf || gguf::same_input_basis(*first_gguf, *encoded));
        if (encoded && !first_gguf)
            first_gguf = encoded;
        const auto* fp8 = weight.representation<encoding::ChannelFp8Tensor>();
        all_fp8 = all_fp8 && fp8 && fp8->dynamic_activations && fp8->values.is_cuda() &&
                  weight.size(1) == weights.front().size(1) && weight.device() == weights.front().device();
        const auto* tq = weight.representation<::tyloi::encoding::TqTensor>();
        if (tq && tq->is_cuda()) {
            if (first && (weight.size(1) != first->size(1) || tq->device() != first->device()))
                return false;
            if (!first)
                first = tq;
            ++tq_count;
        }
    }
    return tq_count >= 2 || all_fp8 || all_gguf || !group_gguf_inputs(weights).empty() || has_dense_bf16_group(weights);
}

std::vector<tensor::DenseTensor> Projector::run(std::span<const tensor::Tensor> weights, tensor::DenseTensor x,
                                                size_t prefix, TqGroupNumeric tq_numeric) const {
    const ProjectionInputScope prepared_input(x, true);
    if (!(prefix >= 1 && prefix <= weights.size()))
        throw std::runtime_error("invalid grouped projection prefix");
    struct {
        std::span<const tensor::Tensor> weights;
        QuantLinearGroup group;
        std::vector<size_t> indices;
        size_t prefix;
        bool joined = false;
    } projections{weights, {}, {}, prefix};
    for (const auto& weight : weights)
        check_projection(weight, x);
    std::vector<tensor::Tensor> tq_weights;
    const ::tyloi::encoding::TqTensor* first = nullptr;
    bool compatible = true;
    for (size_t i = 0; i < weights.size(); ++i) {
        const auto* tq = weights[i].representation<::tyloi::encoding::TqTensor>();
        if (!tq || !tq->is_cuda())
            continue;
        if (first && (weights[i].size(1) != first->size(1) || tq->device() != first->device())) {
            compatible = false;
            break;
        }
        if (!first)
            first = tq;
        tq_weights.push_back(weights[i]);
        projections.indices.push_back(i);
    }
    if (compatible && tq_weights.size() >= 2) {
        projections.group = group(tq_weights);
        projections.joined = prefix > 1 && projections.indices.size() >= prefix;
        for (size_t i = 0; projections.joined && i < prefix; ++i)
            projections.joined = projections.indices[i] == i;
        if (projections.joined)
            projections.group.tq.join_prefix(prefix);
    } else if (compatible && grouped(weights)) {
        projections.group = group(weights);
    }
    const auto join = [&projections](std::vector<tensor::DenseTensor> outputs) {
        if (projections.prefix <= 1 || outputs.empty())
            return outputs;
        std::vector<tensor::DenseTensor> prefix(outputs.begin(), outputs.begin() + projections.prefix);
        auto combined = ::tyloi::cuda::cat(prefix, -1);
        outputs.erase(outputs.begin(), outputs.begin() + projections.prefix);
        outputs.insert(outputs.begin(), std::move(combined));
        return outputs;
    };
    const auto run_separate = [&] {
        std::vector<tensor::DenseTensor> outputs;
        outputs.reserve(projections.weights.size());
        for (const auto& weight : projections.weights) {
            outputs.push_back(run(weight, x));
        }
        return join(std::move(outputs));
    };

    if (projections.group.tq.defined() && x.is_cuda()) {
        std::vector<tensor::DenseTensor> outputs(projections.weights.size());
        project_mixed_groups(x, projections.weights, outputs, branches_, options_.parallel,
                             has_dense_bf16_group(projections.weights), [&] {
                                 auto grouped = tq_numeric ? tq_numeric(x, tq_weights, projections.joined ? prefix : 1)
                                                           : std::vector<tensor::DenseTensor>{};
                                 if (grouped.empty())
                                     grouped = run(projections.group, x);
                                 if (grouped.size() != tq_weights.size() - (projections.joined ? prefix - 1 : 0))
                                     throw std::runtime_error("TQ numeric group changed output boundaries");
                                 for (size_t i = 0, j = 0; i < projections.indices.size(); ++i) {
                                     outputs[projections.indices[i]] = std::move(grouped[j++]);
                                     if (projections.joined && i == 0)
                                         i += projections.prefix - 1;
                                 }
                                 project_gguf_inputs(projections.weights, group_gguf_inputs(projections.weights), x,
                                                     outputs);
                             });
        for (size_t i = 0; i < projections.weights.size(); ++i) {
            if (projections.joined && i > 0 && i < projections.prefix) {
                continue;
            }
            if (!outputs[i].defined())
                outputs[i] = run(projections.weights[i], x);
        }
        if (projections.joined) {
            outputs.erase(outputs.begin() + 1, outputs.begin() + projections.prefix);
            return outputs;
        }
        return join(std::move(outputs));
    }

    if (!projections.group.layers.empty() && x.is_cuda() &&
        (x.numel() / x.size(-1) > 8 ||
         projections.group.layers.front().representation<encoding::GgmlQuantizedTensor>() ||
         !group_gguf_inputs(weights).empty() || has_dense_bf16_group(weights))) {
        if (projections.prefix == weights.size() && projections.prefix > 1 && x.numel() == x.size(-1)) {
            const auto buckets = group_gguf_inputs(weights);
            if (buckets.size() == 1 && buckets.front().positions.size() == weights.size()) {
                std::vector<encoding::GgmlQuantizedTensor> encoded;
                encoded.reserve(weights.size());
                for (const auto& weight : weights)
                    encoded.push_back(*weight.representation<encoding::GgmlQuantizedTensor>());
                tensor::DenseTensor joined;
                auto parts = gguf::project_group(encoded, x, &joined);
                if (joined.defined())
                    return {std::move(joined)};
                return join(std::move(parts));
            }
        }
        return join(run(projections.group, x));
    }
    return run_separate();
}

tensor::DenseTensor Projector::groupwise(const tensor::Tensor& weight, tensor::DenseTensor grouped,
                                         int64_t groups) const {
    check_projection(weight, grouped);
    if (!(holds<encoding::Mxfp8Tensor>(weight)))
        throw std::runtime_error("groupwise MXFP8 projection requires an MXFP8 tensor");
    const auto* sharded_weight = weight.representation<tyloi::weights::ShardedTensor>();
    if (!sharded_weight) {
        return mxfp8_groupwise_matmul(profiler_, payload_as<encoding::Mxfp8Tensor>(weight), grouped, groups);
    }
    if (!(sharded_weight->axis == weights::TensorParallelAxis::Input))
        throw std::runtime_error("groupwise MXFP8 tensor parallelism requires input-axis shards");
    std::vector<tensor::DenseTensor> partials;
    partials.reserve(sharded_weight->shards.size());
    for (const auto& shard : sharded_weight->shards) {
        const auto* shard_mx8 = shard.weight.representation<encoding::Mxfp8Tensor>();
        if (!(shard_mx8 != nullptr))
            throw std::runtime_error("groupwise MXFP8 tensor-parallel shard representation mismatch");
        MfqCudaGuard guard(shard.device);
        auto local = grouped.narrow(-1, shard.input_begin, shard.input_end - shard.input_begin);
        local = collectives_.copy(local, shard.device);
        partials.push_back(mxfp8_groupwise_matmul_f32(profiler_, *shard_mx8, local, groups));
    }
    return collectives_.sum(std::move(partials), primary_, options_.reduce_to_primary, options_.fp16_reduce)
        .to(grouped.scalar_type())
        .contiguous();
}

tensor::DenseTensor Projector::gated(const tensor::Tensor& weight, tensor::DenseTensor x, tensor::DenseTensor gate,
                                     InputGateMode mode) const {
    if (!x.defined() || x.dim() < 1)
        throw std::invalid_argument("projection input must have a last dimension");
    check_projection_device(weight, x.device());
    if (x.dim() == 3 && gate.dim() == 4) {
        if (gate.size(0) != x.size(0) || gate.size(1) != x.size(1) || !gate.size(3) || x.size(2) % gate.size(3) ||
            x.size(2) / gate.size(3) != gate.size(2))
            throw std::invalid_argument("projection head gate shape does not match input");
        if (mmq_.mode == KlMmqMode::Default && (mode == InputGateMode::Sigmoid || mode == InputGateMode::Silu)) {
            if (const auto* ggml = weight.representation<encoding::GgmlQuantizedTensor>()) {
                auto output = gguf::project_gated(*ggml, x, gate, mode == InputGateMode::Silu);
                if (output.defined())
                    return output;
            }
        }
        gate = gate.contiguous().reshape(x.sizes());
    }
    auto width = x.size(-1);
    const auto* shards = weight.representation<tyloi::weights::ShardedTensor>();
    if ((!shards || shards->axis == weights::TensorParallelAxis::Output) && !holds<encoding::NintTensor>(weight) &&
        !holds<encoding::NvqTensor>(weight) && gate.defined() && gate.dim() > 0 && width == 1)
        width = gate.size(-1);
    check_projection_width(weight, width);
    if (const auto* sharded_weight = weight.representation<tyloi::weights::ShardedTensor>()) {
        auto shape = x.sizes().vec();
        auto y = sharded(*sharded_weight, x.reshape({-1, x.size(-1)}), gate.reshape({-1, gate.size(-1)}), mode);
        shape.back() = y.size(-1);
        return y.reshape(shape);
    }
    if (const auto* dense = local_format<tensor::DenseTensor>(weight); dense != nullptr) {
        if (!(mode == InputGateMode::Sigmoid || mode == InputGateMode::Silu))
            throw std::runtime_error("dense input gate mode must be sigmoid or SiLU");
        // Match the existing dense shard path, including dtype rounding.
        auto local = x.to(dense->scalar_type());
        auto local_gate = gate.to(dense->scalar_type());
        auto gated = mode == InputGateMode::Sigmoid ? local * ::tyloi::cuda::sigmoid(local_gate)
                                                    : local * ::tyloi::cuda::silu(local_gate);
        return dense_projection(gated, *dense);
    }
    if (!(mode == InputGateMode::Sigmoid || mode == InputGateMode::Silu))
        throw std::runtime_error("input gate mode must be sigmoid or SiLU");
    if (mmq_.mode == KlMmqMode::Default) {
        if (const auto* ggml = weight.representation<encoding::GgmlQuantizedTensor>()) {
            auto output = gguf::project_gated(*ggml, x, gate, mode == InputGateMode::Silu);
            if (output.defined())
                return output;
        }
    }
    auto local_gate = gate.to(x.scalar_type());
    if (auto fused = rounded_gate_mul_cuda(x, local_gate, mode == InputGateMode::Silu); fused.defined())
        return run(weight, std::move(fused));
    auto gated =
        mode == InputGateMode::Sigmoid ? x * ::tyloi::cuda::sigmoid(local_gate) : x * ::tyloi::cuda::silu(local_gate);
    return run(weight, gated);
}

std::vector<tensor::DenseTensor> Projector::run(const QuantLinearGroup& group, tensor::DenseTensor x) const {
    const ProjectionInputScope prepared_input(x, true);
    check_projection(group, x);
    if (group.tq.defined())
        return profiler_.measure("tq.parallel", [&] {
            const auto resources = tq_.get(x.get_device());
            return group.tq.forward(&resources->blas(), std::move(x), resources.get());
        });
    const bool default_mmq = mmq_.mode == KlMmqMode::Default;
    if (!x.is_cuda()) {
        std::vector<tensor::DenseTensor> result;
        result.reserve(group.layers.size());
        for (const auto& layer : group.layers) {
            result.push_back(run(layer, x));
        }
        return result;
    }
    if (!group.layers.empty() && std::all_of(group.layers.begin(), group.layers.end(), [](const auto& layer) {
            return layer.template representation<encoding::GgmlQuantizedTensor>() != nullptr;
        })) {
        std::vector<encoding::GgmlQuantizedTensor> weights;
        weights.reserve(group.layers.size());
        for (const auto& layer : group.layers)
            weights.push_back(*layer.representation<encoding::GgmlQuantizedTensor>());
        return gguf::project_group(weights, std::move(x));
    }
    const auto gguf_buckets = group_gguf_inputs(group.layers);
    const bool dense_group = has_dense_bf16_group(group.layers);
    if (!gguf_buckets.empty() || dense_group) {
        std::vector<tensor::DenseTensor> outputs(group.layers.size());
        const bool dense = project_mixed_groups(x, group.layers, outputs, branches_, options_.parallel,
                                                dense_group && !gguf_buckets.empty(),
                                                [&] { project_gguf_inputs(group.layers, gguf_buckets, x, outputs); });
        if (dense || !gguf_buckets.empty()) {
            for (std::size_t i = 0; i < outputs.size(); ++i)
                if (!outputs[i].defined())
                    outputs[i] = run(group.layers[i], x);
            return outputs;
        }
    }
    if (x.numel() / x.size(-1) > 8 && !group.layers.empty() &&
        std::all_of(group.layers.begin(), group.layers.end(), [&](const auto& layer) {
            const auto* fp8 = layer.template representation<encoding::ChannelFp8Tensor>();
            return fp8 && fp8->dynamic_activations && fp8->neuron_len == x.size(-1) &&
                   fp8->values.device() == x.device();
        })) {
        auto prepared = prepare_channel_fp8_input(x, &profiler_);
        std::vector<tensor::DenseTensor> result;
        result.reserve(group.layers.size());
        for (const auto& layer : group.layers)
            result.push_back(
                channel_fp8_projection(*layer.representation<encoding::ChannelFp8Tensor>(), x, &profiler_, &prepared));
        return result;
    }
    if (options_.grouped && group.tensor_parallel_output_compatible()) {
        return grouped(group.tensor_parallel_output_projections(), x);
    }
    std::vector<tensor::DenseTensor> result;
    if (default_mmq && group.decode_branch_parallel &&
        decode_branches(options_.parallel, serial_, x.numel() / x.size(-1)) &&
        branches_.run(group.layers.size(), [&](size_t index) { return run(group.layers[index], x); }, result)) {
        return result;
    }
    result.reserve(group.layers.size());
    for (const auto& layer : group.layers) {
        result.push_back(run(layer, x));
    }
    return result;
}

tensor::DenseTensor Projector::swiglu(const QuantLinearGroup& group, tensor::DenseTensor x) const {
    check_projection(group, x);
    if (group.tq.defined() && group.outs.size() == 2 && group.outs[0] == group.outs[1])
        return profiler_.measure("tq.swiglu", [&] {
            const auto resources = tq_.get(x.get_device());
            return group.tq.swiglu(&resources->blas(), std::move(x), resources.get());
        });
    const bool default_mmq = mmq_.mode == KlMmqMode::Default;
    if (group.outs.size() != 2 || group.outs[0] != group.outs[1]) {
        throw std::runtime_error("SwiGLU requires equal gate/up output widths");
    }
    auto parts = run(group, x);
    return ::tyloi::cuda::silu(parts[0]) * parts[1];
}

tensor::DenseTensor Projector::geglu(const QuantLinearGroup& group, tensor::DenseTensor x) const {
    check_projection(group, x);

    if (group.outs.size() != 2 || group.outs[0] != group.outs[1]) {
        throw std::runtime_error("GeGLU requires equal gate/up output widths");
    }
    auto parts = run(group, x);
    return gelu_mul_cuda(parts[0].contiguous(), parts[1].contiguous());
}

tensor::DenseTensor embed(const tensor::Tensor& weight, tensor::DenseTensor ids, Collectives& copies,
                          CudaProfiler& profiler, int device) {
    ids = copies.copy(ids.to(tensor::kInt64), device).contiguous();
    return profiler.measure("model.embed", [&] { return quant_embedding_lookup(weight, ids); });
}

tensor::DenseTensor logits(const tensor::Tensor& weight, tensor::DenseTensor hidden, const Projector& project,
                           CudaProfiler& profiler, double softcap) {
    auto output = profiler.measure("model.lm_head", [&] { return project.run(weight, hidden); });
    return softcap > 0.0 ? ::tyloi::cuda::tanh(output / softcap) * softcap : output;
}

} // namespace tyloi::cuda
