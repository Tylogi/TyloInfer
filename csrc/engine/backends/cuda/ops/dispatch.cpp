#include "engine/ops/ops.h"
#include "engine/ops/ffn.h"
#include "engine/state/recurrent/state.h"

#include "engine/error.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/tensor/encoding/quant/nint_tensor.h"
#include "engine/tensor/encoding/quant/nvq_tensor.h"
#include "engine/tensor/encoding/tq/tensor.h"
#include "engine/backends/cuda/executor/residency/batch.h"
#include "engine/weights/moe/spec.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/tq/routed.h"
#include "engine/backends/cuda/native/collectives.h"
#include "engine/backends/cuda/ops/ffn/experts/moe.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/projection/parallel.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/activation.h"
#include "engine/backends/cuda/executor/route_stats.h"
#include "engine/backends/cuda/ops/norm/rms.h"
#include "engine/backends/cuda/ops/norm/layer.h"
#include "engine/backends/cuda/ops/vision/attention.h"
#include "engine/backends/cuda/ops/ffn/dense.h"
#include "engine/backends/cuda/ops/ffn/experts/routed.h"
#include "engine/backends/cuda/ops/ffn/experts/prefill.h"
#include "engine/backends/cuda/ops/ffn/residual.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/backends/cuda/ops/projection/scaled.h"
#include "engine/backends/cuda/ops/projection/input_scope.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/gguf/prefill_fusion.h"
#include "engine/backends/cuda/ops/tensor.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/ops/attention/attention.h"
#include "engine/backends/cuda/ops/attention/kv/cache.h"
#include "engine/backends/cuda/ops/rope/rope.h"
#include "engine/backends/cuda/ops/rope/tail.h"
#include "engine/backends/cuda/native/profile.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/ops/sampling/launch.h"
#include "engine/backends/cuda/ops/attention/gdn/launch.h"
#include "engine/backends/cuda/ops/attention/gdn/replay.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include <stdexcept>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>

namespace tyloi::ops {

tensor::Tensor Ffn::prepare_router(const tensor::Tensor& weights) { return weights; }
tensor::Tensor Ffn::router(const tensor::Tensor& input, const tensor::Tensor& weights) {
    auto value = cast(input, tensor::kFloat32);
    return weights.is_encoded() ? ops::project(value, weights) : matmul(value, transpose(weights, 0, 1));
}
void schedule_layer(const tensor::Tensor&, std::size_t) {}
void schedule(const tensor::Tensor&) {}
std::unique_ptr<::tyloi::Executor::Scope> dense_scope(::tyloi::Executor* executor, tensor::Device target) {
    if (!executor)
        return cuda::Executor::current().enter(cuda::FfnMode{});
    if (!target.is_cuda() || target.index < 0)
        throw std::invalid_argument("dense scope requires a CUDA device");
    auto* cuda_executor = dynamic_cast<cuda::Executor*>(executor);
    if (!cuda_executor)
        throw std::invalid_argument("dense scope requires a CUDA executor");
    return cuda_executor->enter(target.index, cuda::FfnMode{});
}

namespace {
const tensor::DenseTensor& dense(const tensor::Tensor& value) {
    const auto* result = value.representation<tensor::DenseTensor>();
    if (!result || result->is_encoded())
        throw std::invalid_argument("operation requires a dense tensor");
    return *result;
}
tensor::DenseTensor& dense(tensor::Tensor& value) {
    auto* result = value.representation<tensor::DenseTensor>();
    if (!result || result->is_encoded())
        throw std::invalid_argument("operation requires a dense tensor");
    return *result;
}
tensor::Tensor owner(tensor::DenseTensor value) { return std::make_shared<tensor::DenseTensor>(std::move(value)); }
std::vector<tensor::Tensor> owners(std::vector<tensor::DenseTensor> values) {
    std::vector<tensor::Tensor> result;
    result.reserve(values.size());
    for (auto& value : values)
        result.push_back(owner(std::move(value)));
    return result;
}
void device(tensor::Device value) {
    if (!value.is_cpu() && !value.is_cuda())
        throw std::invalid_argument("unsupported tensor device");
    if (value.is_cuda())
        (void)cuda::Executor::current();
}
void input(const tensor::Tensor& value_tensor) {
    const auto& value = dense(value_tensor);
    if (!value.defined())
        throw std::invalid_argument("undefined tensor");
    value.require_dense();
    device(value.device());
}
void compatible(const tensor::Tensor& left_tensor, const tensor::Tensor& right_tensor) {
    const auto& left = ::tyloi::ops::dense(left_tensor);
    const auto& right = ::tyloi::ops::dense(right_tensor);
    input(left);
    input(right);
    if (left.device() != right.device())
        throw std::invalid_argument("tensor devices do not match");
}
void residual_inputs(const tensor::Tensor& residual, const tensor::Tensor& value) {
    compatible(residual, value);
    if (residual.dim() != 3 || value.dim() != 3 || residual.size(0) != value.size(0) ||
        residual.size(1) != value.size(1) || residual.size(2) != value.size(2))
        throw std::invalid_argument("residual inputs must have matching [batch,tokens,width] shapes");
}
void require_cuda(const tensor::Tensor& value_tensor) {
    const auto& value = ::tyloi::ops::dense(value_tensor);
    if (!value.device().is_cuda())
        throw std::invalid_argument("operation requires a CUDA tensor");
}
bool encoded(std::initializer_list<const tensor::Tensor> values) {
    for (const auto& value : values)
        if (value.defined() && value.is_encoded())
            return true;
    return false;
}
} // namespace

AttentionResult attention(const AttentionInput& request, const state::KvView& kv, const AttentionConfig& config) {
    compatible(request.query, request.key);
    compatible(request.query, request.value);
    input(request.positions);
    input(request.write_positions);
    if (request.sequence_lengths.defined())
        input(request.sequence_lengths);
    if (request.attention_mask.defined())
        input(request.attention_mask);
    const bool completed = request.complete_kv_length > 0 && request.bidirectional_prefix > 0;
    if (completed && (!kv.defined() || kv.paged() || request.cache_position < 0 || request.query.dim() != 4 ||
                      request.query.size(0) != kv.batch || request.query.size(3) != kv.head_dim ||
                      request.complete_kv_length > kv.physical_key.size(2) ||
                      request.complete_kv_length > kv.physical_value.size(2) ||
                      request.cache_position > request.complete_kv_length - request.query.size(2)))
        throw std::invalid_argument("complete attention window exceeds its KV storage");
    const bool packed_window = completed && kv.quantization.enabled();
    if (request.query.dim() != 4 || request.key.dim() != 4 || request.value.dim() != 4 ||
        (!packed_window && dense(request.key).sizes() != dense(request.value).sizes()) ||
        request.query.size(0) != request.key.size(0) || request.query.size(2) != request.key.size(2) ||
        (!packed_window && request.query.size(3) != request.key.size(3)) || request.key.size(1) <= 0 ||
        request.query.size(1) <= 0 || request.query.size(3) <= 0)
        throw std::invalid_argument("attention query, key and value geometry is incompatible");
    for (const auto& tensor : {kv.visible_key, kv.visible_value, kv.physical_key, kv.physical_value, kv.key_chunk_ptrs,
                               kv.value_chunk_ptrs, kv.page_table})
        if (tensor.defined())
            compatible(request.query, tensor);
    require_cuda(request.query);
    return cuda::ops::attention(request, kv, config);
}

std::int64_t attention_parts(std::int64_t planned_len, tensor::Device target) {
    device(target);
    if (!target.is_cuda())
        throw std::invalid_argument("attention parts require a CUDA device");
    return cuda::ops::attention_parts(planned_len);
}

tensor::Tensor attention(const tensor::Tensor& query_tensor, const tensor::Tensor& key_tensor,
                         const tensor::Tensor& value_tensor, const tensor::Tensor& mask, double scale) {
    const auto& query = dense(query_tensor);
    const auto& key = dense(key_tensor);
    const auto& value = dense(value_tensor);
    compatible(query, key);
    compatible(query, value);
    if (mask.defined())
        compatible(query, mask);
    if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4 || query.size(3) != key.size(3) ||
        key.size(2) != value.size(2))
        throw std::invalid_argument("attention query, key and value geometry is incompatible");
    const auto broadcasts = [](std::int64_t a, std::int64_t b) { return a == b || a == 1 || b == 1; };
    for (int axis = 0; axis < 2; ++axis) {
        const auto q = query.size(axis), k = key.size(axis), v = value.size(axis);
        if (!broadcasts(q, k) || !broadcasts(q > k ? q : k, v))
            throw std::invalid_argument("attention query, key and value geometry is incompatible");
    }
    require_cuda(query);
    MfqCudaGuard guard(query.device());
    return owner(cuda::ops::vision_attention(query, key, value, mask ? &dense(mask) : nullptr, scale));
}

tensor::Tensor sparse_attention(const tensor::Tensor& query_tensor, const tensor::Tensor& cache_tensor,
                                const tensor::Tensor& indices_tensor, const tensor::Tensor& mask_tensor,
                                const tensor::Tensor& sinks_tensor, double scale_value) {
    const auto& query = dense(query_tensor);
    const auto& cache = dense(cache_tensor);
    const auto& indices = dense(indices_tensor);
    const auto& mask = dense(mask_tensor);
    const auto& sinks = dense(sinks_tensor);
    compatible(query, cache);
    compatible(query, indices);
    compatible(query, mask);
    compatible(query, sinks);
    require_cuda(query);
    if (query.dim() != 4 || cache.dim() != 3 || indices.dim() != 3 || mask.sizes() != indices.sizes() ||
        sinks.dim() != 1 || query.size(0) != cache.size(0) || query.size(0) != indices.size(0) ||
        query.size(2) != indices.size(1) || query.size(3) != cache.size(2))
        throw std::invalid_argument("sparse attention geometry is incompatible");
    return owner(cuda::ops::sparse_attention(query, cache, indices, mask, sinks, scale_value));
}

tensor::Tensor mla_attention(const tensor::Tensor& query, const tensor::Tensor& cache, const tensor::Tensor& lengths,
                             const tensor::Tensor& indices, std::int64_t length, std::int64_t planned, double scale) {
    compatible(query, cache);
    require_cuda(query);
    if (query.dim() != 4 || cache.dim() != 4 || query.size(0) != cache.size(0) || cache.size(1) != 1 ||
        query.size(3) != 576 || cache.size(3) != 576 || length <= 0 || length > cache.size(2) || planned < 0 ||
        (planned > 0 && (planned < length || planned > cache.size(2))))
        throw std::invalid_argument("MLA attention geometry is incompatible");
    if (lengths) {
        compatible(query, lengths);
        if (lengths.dim() != 1 || lengths.size(0) != query.size(0))
            throw std::invalid_argument("MLA lengths must have shape [batch]");
    }
    if (indices) {
        compatible(query, indices);
        if (indices.dim() != 3 || indices.size(0) != query.size(0) || indices.size(1) != query.size(2))
            throw std::invalid_argument("MLA indices must have shape [batch,tokens,selected]");
    }
    return owner(cuda::ops::mla_attention(dense(query), dense(cache), lengths ? dense(lengths) : tensor::DenseTensor{},
                                          indices ? dense(indices) : tensor::DenseTensor{}, length, planned, scale));
}

tensor::Tensor norm_rope_kv(const AttentionInput& request, const state::KvView& kv, const RopeTable& table,
                            const tensor::Tensor& q_norm, const tensor::Tensor& k_norm, double eps, double offset) {
    if (!request.query.is_cuda())
        return {};
    if (encoded({request.query,
                 request.key,
                 request.value,
                 request.positions,
                 request.write_positions,
                 table.cos,
                 table.sin,
                 table.sections,
                 table.empty_sections,
                 table.interleaved_order,
                 table.interleaved_inverse,
                 q_norm,
                 k_norm,
                 kv.visible_key,
                 kv.visible_value,
                 kv.physical_key,
                 kv.physical_value,
                 kv.key_chunk_ptrs,
                 kv.value_chunk_ptrs,
                 kv.page_table,
                 request.sequence_lengths,
                 request.attention_mask}))
        return {};
    auto result = cuda::ops::norm_rope_kv(request, kv, table, dense(q_norm), dense(k_norm), eps, offset);
    return result ? owner(std::move(*result)) : tensor::Tensor{};
}
tensor::Tensor rope_kv(const AttentionInput& request, const state::KvView& kv, const RopeTable& table) {
    if (!request.query.is_cuda())
        return {};
    if (encoded({request.query,
                 request.key,
                 request.value,
                 request.positions,
                 request.write_positions,
                 table.cos,
                 table.sin,
                 table.sections,
                 table.empty_sections,
                 table.interleaved_order,
                 table.interleaved_inverse,
                 kv.visible_key,
                 kv.visible_value,
                 kv.physical_key,
                 kv.physical_value,
                 kv.key_chunk_ptrs,
                 kv.value_chunk_ptrs,
                 kv.page_table,
                 request.sequence_lengths,
                 request.attention_mask}))
        return {};
    auto result = cuda::ops::rope_kv(request, kv, table);
    return result ? owner(std::move(*result)) : tensor::Tensor{};
}

std::pair<tensor::Tensor, tensor::Tensor> append_kv(state::KvView kv, const tensor::Tensor& key_tensor,
                                                    const tensor::Tensor& value_tensor,
                                                    const tensor::Tensor& positions_tensor, std::int64_t start,
                                                    bool contiguous_prefill_prefix) {
    const auto& key = dense(key_tensor);
    const auto& value = dense(value_tensor);
    const auto& positions = dense(positions_tensor);
    compatible(key, value);
    compatible(key, positions);
    if (key.dim() != 4 || value.dim() != 4 || key.sizes() != value.sizes())
        throw std::invalid_argument("KV write key and value geometry is incompatible");
    for (const auto& tensor :
         {kv.physical_key, kv.physical_value, kv.key_chunk_ptrs, kv.value_chunk_ptrs, kv.page_table})
        if (tensor.defined())
            compatible(key, tensor);
    // A zero batch skips the unpaged, unquantized index writes.
    if (kv.paged() || kv.quantization.enabled() || positions.dim() != 2 || positions.size(0) != 0)
        require_cuda(key);
    auto result = cuda::ops::append_kv(std::move(kv), key, value, positions, start, contiguous_prefill_prefix);
    return {owner(std::move(result.first)), owner(std::move(result.second))};
}

tensor::Tensor add_residual(const tensor::Tensor& residual_tensor, const tensor::Tensor& value_tensor,
                            ResidualMode mode) {
    const auto& residual = ::tyloi::ops::dense(residual_tensor);
    const auto& value = ::tyloi::ops::dense(value_tensor);
    compatible(residual, value);
    require_cuda(residual);
    return owner(cuda::ops::add_residual(residual, value, mode == ResidualMode::configured));
}

std::array<tensor::Tensor, 2> residual_norm(const tensor::Tensor& residual, const tensor::Tensor& value,
                                            const tensor::Tensor& weight, double eps, double offset, bool bf16) {
    residual_inputs(residual, value);
    compatible(residual, weight);
    if (weight.numel() != residual.size(2))
        throw std::invalid_argument("residual norm weight has the wrong width");
    auto result = cuda::ops::residual_norm(dense(residual), dense(value), weight, eps, offset, bf16);
    return {owner(std::move(result[0])), owner(std::move(result[1]))};
}
std::array<tensor::Tensor, 2> recurrent_norm(const tensor::Tensor& residual, const tensor::Tensor& value,
                                             const tensor::Tensor& weight, double eps, double offset) {
    residual_inputs(residual, value);
    compatible(residual, weight);
    if (weight.numel() != residual.size(2))
        throw std::invalid_argument("residual norm weight has the wrong width");
    auto result = cuda::ops::recurrent_norm(dense(residual), dense(value), weight, eps, offset);
    return {owner(std::move(result[0])), owner(std::move(result[1]))};
}
tensor::Tensor residual_add(const tensor::Tensor& residual, const tensor::Tensor& value) {
    residual_inputs(residual, value);
    return owner(cuda::ops::residual_add(dense(residual), dense(value)));
}
tensor::Tensor recurrent_add(const tensor::Tensor& residual, const tensor::Tensor& value) {
    residual_inputs(residual, value);
    return owner(cuda::ops::recurrent_add(dense(residual), dense(value)));
}
std::optional<ResidualNorms>
residual_norms(const tensor::Tensor& residual_tensor, const tensor::Tensor& attention_tensor,
               const tensor::Tensor& attention_weight_tensor, const tensor::Tensor& dense_weight_tensor,
               const tensor::Tensor& router_weight_tensor, const tensor::Tensor& expert_weight_tensor, double eps) {
    if (!residual_tensor.is_cuda() || encoded({residual_tensor, attention_tensor, attention_weight_tensor,
                                               dense_weight_tensor, router_weight_tensor, expert_weight_tensor}))
        return std::nullopt;
    const auto& residual = ::tyloi::ops::dense(residual_tensor);
    const auto& attention = ::tyloi::ops::dense(attention_tensor);
    const auto& attention_weight = ::tyloi::ops::dense(attention_weight_tensor);
    const auto& dense_weight = ::tyloi::ops::dense(dense_weight_tensor);
    const auto& router_weight = ::tyloi::ops::dense(router_weight_tensor);
    const auto& expert_weight = ::tyloi::ops::dense(expert_weight_tensor);
    return cuda::ops::residual_norms(residual, attention, attention_weight, dense_weight, router_weight, expert_weight,
                                     eps);
}
tensor::Tensor merge_norms(const tensor::Tensor& dense_tensor, const tensor::Tensor& experts_tensor,
                           const tensor::Tensor& residual_tensor, const tensor::Tensor& dense_weight_tensor,
                           const tensor::Tensor& expert_weight_tensor, const tensor::Tensor& output_weight_tensor,
                           const tensor::Tensor& scale_tensor, double eps) {
    const auto& dense = ::tyloi::ops::dense(dense_tensor);
    const auto& experts = ::tyloi::ops::dense(experts_tensor);
    const auto& residual = ::tyloi::ops::dense(residual_tensor);
    const auto& dense_weight = ::tyloi::ops::dense(dense_weight_tensor);
    const auto& expert_weight = ::tyloi::ops::dense(expert_weight_tensor);
    const auto& output_weight = ::tyloi::ops::dense(output_weight_tensor);
    const auto& scale = ::tyloi::ops::dense(scale_tensor);
    for (const tensor::DenseTensor* value : std::initializer_list<const tensor::DenseTensor*>{
             &experts, &residual, &dense_weight, &expert_weight, &output_weight, &scale})
        compatible(dense, *value);
    require_cuda(dense);
    return owner(
        cuda::ops::merge_norms(dense, experts, residual, dense_weight, expert_weight, output_weight, scale, eps));
}
SelectedExperts topk(const tensor::Tensor& logits_tensor, std::int64_t count, const MoeRouting& routing,
                     const tensor::Tensor& bias) {
    const auto& logits = ::tyloi::ops::dense(logits_tensor);
    input(logits);
    require_cuda(logits);
    const auto* selection_bias = bias.defined() ? &dense(bias) : nullptr;
    if (selection_bias)
        compatible(logits, bias);
    return cuda::ops::topk(logits, count, routing, selection_bias);
}
void expert_scale(tensor::Tensor& weights_tensor, const tensor::Tensor& ids_tensor,
                  const tensor::Tensor& scales_tensor) {
    auto& weights = dense(weights_tensor);
    const auto& ids = dense(ids_tensor);
    const auto& scales = dense(scales_tensor);
    compatible(weights, ids);
    compatible(weights, scales);
    require_cuda(weights);
    cuda::ops::expert_scale(weights, ids, scales);
}
tensor::Tensor weighted_reduce(const tensor::Tensor& pairs_tensor, const tensor::Tensor& weights_tensor) {
    const auto& pairs = ::tyloi::ops::dense(pairs_tensor);
    const auto& weights = ::tyloi::ops::dense(weights_tensor);
    compatible(pairs, weights);
    require_cuda(pairs);
    return owner(cuda::ops::weighted_reduce(pairs, weights));
}
RoutedExperts Ffn::routed(const tensor::Tensor& input_tensor, const tensor::Tensor& weights_tensor,
                          weights::ExpertBatch& batch, const ExpertSpec& spec) {
    if (!batch.impl_)
        throw std::invalid_argument("expert batch has been moved");
    auto& b = *batch.impl_;
    const auto& x = ::tyloi::ops::dense(input_tensor);
    const auto& weights = ::tyloi::ops::dense(weights_tensor);
    const auto& ids = ::tyloi::ops::dense(b.ids);
    if (!std::isfinite(spec.swiglu_limit) || spec.swiglu_limit < 0)
        throw std::invalid_argument("routed expert clamp must be finite and nonnegative");
    compatible(input_tensor, weights_tensor);
    compatible(input_tensor, b.ids);
    require_cuda(input_tensor);
    if (x.dim() != 2 || x.scalar_type() != tensor::kFloat16 || !x.is_contiguous() || ids.dim() != 2 ||
        (ids.scalar_type() != tensor::kInt32 && ids.scalar_type() != tensor::kInt64) || ids.size(0) != x.size(0) ||
        ids.size(1) <= 0 || weights.sizes() != ids.sizes() || weights.scalar_type() != tensor::kFloat32 ||
        !ids.is_contiguous() || !weights.is_contiguous() || x.size(0) <= 0 || x.size(1) <= 0 ||
        (spec.activation == MlpActivation::relu_squared) != b.ungated)
        throw std::invalid_argument("routed expert input geometry mismatch");
    const auto& gate_bank = b.gate_up_weights;
    if (gate_bank.empty() || !b.down_weight.defined())
        throw std::invalid_argument("routed expert banks are missing");
    const auto& gate = gate_bank[0];
    const auto& up = b.split ? gate_bank[1] : gate_bank[0];
    const auto& down = b.down_weight;
    const bool dense_routed = bool(b.dense_gate) || bool(b.dense_up) || bool(b.dense_gate_up) || bool(b.dense_down);
    const bool tq_routed = bool(b.tq.gate || b.tq.up || b.tq.down);
    if ((b.ungated && spec.swiglu_limit != 0) || (spec.activation == MlpActivation::gelu_gated &&
                                                  (tq_routed || b.sharded || (!dense_routed && !b.indexed_images))))
        throw std::invalid_argument("unsupported routed expert activation or clamp");
    if (gate.dim() != 3 || up.dim() != 3 || down.dim() != 3 || gate.size(0) <= 0 || gate.size(0) != up.size(0) ||
        gate.size(0) != down.size(0) || gate.size(2) != x.size(1) || up.size(2) != x.size(1) || gate.size(1) <= 0 ||
        up.size(1) <= 0 || down.size(1) <= 0 ||
        (b.ungated ? down.size(2) != up.size(1)
                   : (b.split ? gate.size(1) != up.size(1) || down.size(2) != up.size(1)
                              : gate.size(1) % 2 != 0 || down.size(2) != gate.size(1) / 2)) ||
        down.size(1) != x.size(1))
        throw std::invalid_argument("routed expert bank geometry mismatch");
    auto& executor = cuda::Executor::current();
    const auto& mode = cuda::Executor::current_ffn();
    auto project = executor.projector(mode);
    auto& profiler = executor.profiler();
    auto& stats = executor.routes();
    const auto& options = executor.options().ffn;
    const auto& projection = executor.options().projection;
    if ((b.indexed_images || b.ungated) && !b.route.prefill) {
        auto pairs = routed_graph_pairs(
            gate_bank, down, ids, x,
            [&](const tensor::DenseTensor& left, const tensor::DenseTensor& right) {
                const auto width = down.size(2);
                if (b.ungated)
                    return cuda::expert_activation(spec.activation, {}, left, 0,
                                                   cuda::SwiGluExpression::sigmoid_product);
                if (right.defined())
                    return cuda::expert_activation(spec.activation, left, right, spec.swiglu_limit,
                                                   cuda::SwiGluExpression::sigmoid_product);
                return cuda::expert_activation(spec.activation, left.narrow(-1, 0, width),
                                               left.narrow(-1, width, width), spec.swiglu_limit,
                                               cuda::SwiGluExpression::sigmoid_product);
            },
            static_cast<int>(b.route.row_offset), static_cast<int>(b.route.row_total), 0, 1, {}, true,
            cuda::HostExpertActivation{spec.activation, spec.swiglu_limit, cuda::SwiGluExpression::sigmoid_product});
        if (pairs.defined()) {
            stats.record(spec.layer, ids, weights, pairs, static_cast<int>(gate.size(0)));
            b.retire();
            return {owner(moe_weighted_reduce_cuda(std::move(pairs), weights)), true};
        }
    }
    b.ready();
    auto routed_input = x;
    tensor::DenseTensor result;
    bool reduced = false;
    if (b.tq.gate || b.tq.up || b.tq.down) {
        if (!b.tq.up || !b.tq.down || (!b.ungated && !b.tq.gate) || (b.ungated && b.tq.gate))
            throw std::runtime_error("TQ routed FFN requires matching Gate, Up and Down projections");
        if (b.ungated) {
            auto up_value = profiler.measure("moe.tq_up", [&] {
                return b.indexed_rows ? project.run(up, routed_input, *b.indexed_rows)
                                      : project.run(up, routed_input, ids);
            });
            auto hidden = profiler.measure("moe.tq_activation", [&] {
                return cuda::expert_activation(spec.activation, {}, std::move(up_value), 0,
                                               cuda::SwiGluExpression::sigmoid_product);
            });
            auto pairs = profiler.measure("moe.tq_down", [&] {
                return b.indexed_rows ? project.run(down, hidden, *b.indexed_rows) : project.run(down, hidden, ids);
            });
            result = profiler.measure("moe.tq_reduce", [&] { return moe_weighted_reduce_cuda(pairs, weights); });
        } else {
            result = profiler.measure("moe.tq", [&] {
                return project.run(b.tq, routed_input, ids, weights, static_cast<float>(spec.swiglu_limit),
                                   b.route.row_offset, b.route.row_total, mode.batch_serial, b.route.prefill,
                                   b.route_readback.get());
            });
        }
        reduced = true;
    } else if (dense_routed || b.indexed_images) {
        if (!b.indexed_images &&
            (!b.dense_down || (b.ungated && !b.dense_up) || (!b.ungated && !b.dense_gate && !b.dense_gate_up)))
            throw std::runtime_error("dense routed MoE requires compatible Gate, Up and Down banks");
        const auto& rows = b.indexed_rows;
        tensor::DenseTensor pairs;
        if (rows && rows->tokens > 32 && !b.ungated && !mode.batch_serial) {
            pairs = profiler.measure("moe.prefill", [&] {
                return cuda::project_prefill_experts(
                    gate_bank, down, *rows, x,
                    [&](const tensor::DenseTensor& left, const tensor::DenseTensor& right) {
                        const auto width = down.size(2);
                        return cuda::expert_activation(spec.activation,
                                                       right.defined() ? left : left.narrow(-1, 0, width),
                                                       right.defined() ? right : left.narrow(-1, width, width),
                                                       spec.swiglu_limit, cuda::SwiGluExpression::sigmoid_product);
                    },
                    spec.activation == MlpActivation::silu_gated ? std::optional<double>{spec.swiglu_limit}
                                                                 : std::nullopt);
            });
        }
        if (!pairs.defined()) {
            const auto selected = [&](const tensor::Tensor& bank, const tensor::DenseTensor& input) {
                return rows ? project.run(bank, input, *rows) : ::dense_routed_projection(bank.dense(), input, ids);
            };
            tensor::DenseTensor up_value;
            tensor::DenseTensor gate_value;
            if (!b.split && !b.ungated) {
                auto gate_up = profiler.measure(rows ? "moe.gguf_gate_up" : "moe.dense_gate_up",
                                                [&] { return selected(gate, x); });
                const auto width = gate_up.size(-1) / 2;
                gate_value = gate_up.narrow(-1, 0, width);
                up_value = gate_up.narrow(-1, width, width);
            } else {
                up_value = profiler.measure(rows ? "moe.gguf_up" : "moe.dense_up", [&] { return selected(up, x); });
            }
            if (b.split)
                gate_value =
                    profiler.measure(rows ? "moe.gguf_gate" : "moe.dense_gate", [&] { return selected(gate, x); });
            auto hidden = profiler.measure(rows ? "moe.gguf_activation" : "moe.dense_activation", [&] {
                return cuda::expert_activation(spec.activation, std::move(gate_value), std::move(up_value),
                                               spec.swiglu_limit, cuda::SwiGluExpression::sigmoid_product);
            });
            pairs = profiler.measure(rows ? "moe.gguf_down" : "moe.dense_down", [&] { return selected(down, hidden); });
        }
        result = profiler.measure(rows ? "moe.gguf_reduce" : "moe.dense_reduce",
                                  [&] { return moe_weighted_reduce_cuda(pairs, weights); });
        stats.record(spec.layer, ids, weights, pairs, static_cast<int>(gate.size(0)));
        reduced = true;
    } else
        throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
    b.retire();
    return {owner(std::move(result)), reduced};
}

tensor::Tensor Ffn::combine(const RoutedExperts& experts, const tensor::Tensor& weights_tensor,
                            const tensor::Tensor& shared_tensor, const tensor::Tensor& shared_logits_tensor) {
    const auto& values = ::tyloi::ops::dense(experts.values);
    const auto& weights = ::tyloi::ops::dense(weights_tensor);
    const auto* shared = shared_tensor.defined() ? &::tyloi::ops::dense(shared_tensor) : nullptr;
    const auto* logits = shared_logits_tensor.defined() ? &::tyloi::ops::dense(shared_logits_tensor) : nullptr;
    compatible(experts.values, weights_tensor);
    if (shared)
        compatible(experts.values, shared_tensor);
    if (shared_logits_tensor.defined())
        compatible(experts.values, shared_logits_tensor);
    require_cuda(experts.values);
    if (weights.dim() != 2 || weights.scalar_type() != tensor::kFloat32 || !weights.is_contiguous() ||
        (shared && (shared->dim() != 2 || shared->scalar_type() != tensor::kFloat16 || !shared->is_contiguous())) ||
        (logits && (!shared || logits->dim() != 2 || logits->size(0) != shared->size(0) || logits->size(1) != 1 ||
                    logits->scalar_type() != tensor::kFloat32 || !logits->is_contiguous())) ||
        (experts.reduced ? values.dim() != 2 || (shared && values.sizes() != shared->sizes())
                         : values.dim() != 3 || values.size(1) != weights.size(1) ||
                               (shared && (values.size(0) != shared->size(0) || values.size(2) != shared->size(1)))) ||
        (shared && weights.size(0) != shared->size(0)))
        throw std::invalid_argument("expert combination geometry mismatch");
    auto& executor = cuda::Executor::current();
    auto& profiler = executor.profiler();
    if (!shared) {
        if (shared_logits_tensor.defined())
            throw std::invalid_argument("shared gate logits require a shared expert output");
        auto reduced = experts.reduced
                           ? values
                           : profiler.measure("moe.reduce", [&] { return moe_weighted_reduce_cuda(values, weights); });
        return owner(std::move(reduced));
    }
    if (shared_logits_tensor.defined() && !experts.reduced && !cuda::Executor::current_ffn().unfused &&
        executor.options().ffn.reduce_fusion && values.size(0) <= 8)
        return owner(profiler.measure("moe.reduce_combine", [&] {
            return moe_weighted_reduce_shared_gate_cuda(values, weights, *shared, *logits);
        }));
    auto reduced = experts.reduced
                       ? values
                       : profiler.measure("moe.reduce", [&] { return moe_weighted_reduce_cuda(values, weights); });
    return owner(profiler.measure("moe.combine", [&] {
        if (shared_logits_tensor.defined())
            return moe_add_shared_gate_cuda(reduced.contiguous(), *shared, *logits);
        auto shared_value = *shared;
        if (reduced.scalar_type() != shared_value.scalar_type())
            shared_value = shared_value.to(reduced.scalar_type()).contiguous();
        return acc_cuda(reduced.contiguous(), shared_value);
    }));
}

RoutedGeglu routed_geglu(const tensor::Tensor& value_tensor, const tensor::Tensor& ids_tensor,
                         const tensor::Tensor& gate_up, const tensor::Tensor& down, bool trace) {
    const auto& value = ::tyloi::ops::dense(value_tensor);
    const auto& ids = ::tyloi::ops::dense(ids_tensor);
    compatible(value, ids);
    if (!gate_up.defined() || !down.defined() || gate_up.dim() != 3 || down.dim() != 3 || value.dim() != 2 ||
        ids.dim() != 2 || value.size(0) != ids.size(0) || value.scalar_type() != tensor::kFloat16 ||
        ids.scalar_type() != tensor::kInt32 || value.size(0) <= 0 || value.size(1) <= 0 || ids.size(1) <= 0 ||
        gate_up.size(0) <= 0 || gate_up.size(1) <= 0 || down.size(1) <= 0 || gate_up.size(0) != down.size(0) ||
        gate_up.size(2) != value.size(-1) || gate_up.size(1) % 2 != 0 || gate_up.size(1) / 2 != down.size(2))
        throw std::invalid_argument("routed GEGLU input, routes, and expert banks are incompatible");
    require_cuda(value);
    return cuda::ops::routed_geglu(value, ids, gate_up, down, trace);
}

tensor::Tensor depthwise_conv2d(const tensor::Tensor& input, const tensor::Tensor& weight) {
    compatible(input, weight);
    require_cuda(input);
    if (input.dim() != 4 || weight.dim() != 4 || input.size(1) != weight.size(0) || weight.size(1) != 1 ||
        weight.size(2) % 2 != 1 || weight.size(3) % 2 != 1)
        throw std::invalid_argument("depthwise_conv2d expects [N,C,H,W] and [C,1,kH,kW] with odd kernels");
    const std::array<int64_t, 2> unit{1, 1}, pad{weight.size(2) / 2, weight.size(3) / 2};
    return owner(cuda::conv2d(dense(input), dense(weight), {}, unit, pad, unit, input.size(1)));
}

tensor::Tensor axial_rope(const tensor::Tensor& value_tensor, const std::vector<std::int32_t>& positions,
                          double theta) {
    const auto& value = ::tyloi::ops::dense(value_tensor);
    input(value);
    require_cuda(value);
    return owner(cuda::ops::axial_rope(value, positions, theta));
}
tensor::Tensor segmented_attention(const tensor::Tensor& query_tensor, const tensor::Tensor& key_tensor,
                                   const tensor::Tensor& value_tensor, const std::vector<std::int32_t>& lengths) {
    const auto& query = ::tyloi::ops::dense(query_tensor);
    const auto& key = ::tyloi::ops::dense(key_tensor);
    const auto& value = ::tyloi::ops::dense(value_tensor);
    compatible(query, key);
    compatible(query, value);
    require_cuda(query);
    return owner(cuda::ops::segmented_attention(query, key, value, lengths,
                                                cuda::Executor::current().attention_options().kernels.mma_prefill));
}

tensor::Tensor low_rank(const tensor::Tensor& value_tensor, const tensor::Tensor& output_a,
                        const tensor::Tensor& output_b, std::int64_t groups, bool groupwise, bool profile) {
    const auto& value = ::tyloi::ops::dense(value_tensor);
    input(value);
    return owner(cuda::ops::low_rank(value, output_a, output_b, groups, groupwise, profile));
}
tensor::Tensor Ffn::dense(const tensor::Tensor& value_tensor, std::span<const tensor::Tensor> gate_up,
                          const tensor::Tensor& down, MlpActivation activation, double swiglu_limit) {
    const auto& value = ::tyloi::ops::dense(value_tensor);
    input(value);
    return owner(cuda::ops::mlp(value, gate_up, down, activation, swiglu_limit));
}
std::optional<tensor::Tensor> Ffn::normalized(const tensor::Tensor&, const tensor::Tensor&, double, double,
                                              std::span<const tensor::Tensor>, const tensor::Tensor&, MlpActivation,
                                              double) {
    return std::nullopt;
}

tensor::Tensor Ffn::bf16(const tensor::Tensor& value, std::span<const tensor::Tensor> gate_up,
                         const tensor::Tensor& down, MlpActivation activation, double swiglu_limit) {
    input(value);
    return owner(cuda::ops::bf16_mlp(::tyloi::ops::dense(value), gate_up, down, activation, swiglu_limit));
}
tensor::Tensor Ffn::additive(const tensor::Tensor& value, std::span<const tensor::Tensor> gate_up,
                             const tensor::Tensor& down, MlpActivation activation, double limit,
                             std::span<const tensor::Tensor> extra_gate_up, const tensor::Tensor& extra_down,
                             MlpActivation extra_activation, double extra_limit) {
    input(value);
    return owner(cuda::ops::additive_mlp(::tyloi::ops::dense(value), gate_up, down, activation, limit, extra_gate_up,
                                         extra_down, extra_activation, extra_limit));
}
std::optional<tensor::Tensor> Ffn::residual(const tensor::Tensor& value, const tensor::Tensor& residual,
                                            std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down,
                                            MlpActivation activation, double swiglu_limit, bool recurrent) {
    compatible(value, residual);
    if (value.dim() != 2 || ::tyloi::ops::dense(value).sizes() != ::tyloi::ops::dense(residual).sizes())
        throw std::invalid_argument("fused MLP residual inputs must have matching [rows,width] shapes");
    auto result = cuda::ops::mlp_residual(::tyloi::ops::dense(value), ::tyloi::ops::dense(residual), gate_up, down,
                                          activation, swiglu_limit, recurrent);
    if (!result)
        return std::nullopt;
    return owner(std::move(*result));
}
std::optional<tensor::Tensor> Ffn::residual_rms(const tensor::Tensor& residual, const tensor::Tensor& value,
                                                const tensor::Tensor& norm, double eps, double offset,
                                                std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down,
                                                MlpActivation activation, double limit) {
    const auto* r = residual.representation<tensor::DenseTensor>();
    const auto* v = value.representation<tensor::DenseTensor>();
    const auto* w = norm.representation<tensor::DenseTensor>();
    if (!r || !v || !w)
        return std::nullopt;
    auto result = cuda::ops::mlp_residual_rms(*r, *v, *w, eps, offset, gate_up, down, activation, limit);
    if (!result)
        return std::nullopt;
    return owner(std::move(*result));
}
std::array<tensor::Tensor, 2> linear_gates(const tensor::Tensor& alpha, const tensor::Tensor& beta,
                                           const tensor::Tensor& dt_bias, const tensor::Tensor& a_log) {
    compatible(alpha, beta);
    compatible(alpha, dt_bias);
    compatible(alpha, a_log);
    const auto& a = dense(alpha);
    const auto& b = dense(beta);
    if (a.dim() != 3 || a.sizes() != b.sizes() || dt_bias.numel() != a.size(2) || a_log.numel() != a.size(2))
        throw std::invalid_argument("linear gate geometry mismatch");
    if (a.is_cuda()) {
        auto result = linear_gate_beta_cuda(a, b, dense(dt_bias), dense(a_log));
        return {owner(result[0]), owner(result[1])};
    }
    auto gate =
        cuda::softplus(a.to(tensor::kFloat32) + dense(dt_bias).to(tensor::kFloat32).reshape({1, 1, a.size(2)})) *
        (-cuda::exp(dense(a_log).to(tensor::kFloat32))).reshape({1, 1, a.size(2)});
    return {owner(gate.transpose(1, 2).contiguous()),
            owner(cuda::sigmoid(b.to(tensor::kFloat32)).transpose(1, 2).contiguous())};
}

std::array<tensor::Tensor, 3> linear_conv(tensor::Tensor& convolution, const tensor::Tensor& qkv_or_qk,
                                          const tensor::Tensor& value, const tensor::Tensor& weight,
                                          const tensor::Tensor& bias, std::int64_t nk, std::int64_t nv, std::int64_t dk,
                                          std::int64_t dv, double eps, bool replay) {
    compatible(convolution, qkv_or_qk);
    compatible(convolution, weight);
    if (value.defined())
        compatible(convolution, value);
    if (bias.defined())
        compatible(convolution, bias);
    auto& state = dense(convolution);
    const auto& x = dense(qkv_or_qk);
    const auto& w = dense(weight);
    const auto ksz = nk * dk, vsz = nv * dv, channels = 2 * ksz + vsz;
    if (nk <= 0 || nv <= 0 || dk <= 0 || dv <= 0 || nv % nk || x.dim() != 3 || state.dim() != 3 ||
        x.size(0) != state.size(0) || state.size(2) != channels || x.size(1) <= 0 ||
        x.size(2) != (value.defined() ? 2 * ksz : channels) ||
        (value.defined() &&
         (value.dim() != 3 || value.size(0) != x.size(0) || value.size(1) != x.size(1) || value.size(2) != vsz)))
        throw std::invalid_argument("linear convolution geometry mismatch");
    const auto B = x.size(0), T = x.size(1), kernel = state.size(1) + 1;
    const bool valid_weight =
        (w.dim() == 3 && w.size(1) == 1 &&
         ((w.size(0) == channels && w.size(2) == kernel) ||
          (!state.is_cuda() && w.size(0) != channels && w.size(0) == kernel && w.size(2) == channels))) ||
        (w.dim() == 2 && ((w.size(0) == channels && w.size(1) == kernel) ||
                          (w.size(0) != channels && w.size(1) == channels && w.size(0) == kernel)));
    if (!valid_weight || (bias.defined() && bias.numel() != 0 && (bias.dim() != 1 || bias.size(0) != channels)))
        throw std::invalid_argument("linear convolution weight or bias geometry mismatch");
    if (state.is_cuda() &&
        (!state.is_contiguous() || state.scalar_type() != tensor::kFloat32 || !w.is_contiguous() ||
         w.scalar_type() != tensor::kFloat32 ||
         (bias.defined() && (!dense(bias).is_contiguous() || dense(bias).scalar_type() != tensor::kFloat32))))
        throw std::invalid_argument("CUDA linear convolution state, weight and bias must be contiguous float32");
    auto empty_bias = bias.defined()
                          ? dense(bias)
                          : cuda::empty({0}, tensor::TensorOptions().device(state.device()).dtype(tensor::kFloat32));
    if (!replay && state.is_cuda() && value.defined() &&
        (T == 1 || (T >= 256 && cuda::Executor::current().mode().linear.fused_conv))) {
        auto result = T == 1 ? linear_conv_qkv_decode_cuda(state, x.contiguous(), dense(value).contiguous(), w,
                                                           empty_bias, nk, nv, dk, dv, eps)
                             : linear_conv_qkv_prefill_cuda(state, x.contiguous(), dense(value).contiguous(), w,
                                                            empty_bias, nk, nv, dk, dv, eps);
        if (T != 1)
            state.copy_(result[3]);
        return {owner(result[0]), owner(result[1]), owner(result[2])};
    }
    auto qkv = value.defined() ? cuda::cat({x.to(tensor::kFloat32), dense(value).to(tensor::kFloat32)}, -1)
                               : x.to(tensor::kFloat32);
    tensor::DenseTensor conv;
    if (!replay && state.is_cuda() && T == 1)
        conv = ssm_conv_silu_decode_cuda(state, qkv, w, empty_bias);
    else {
        auto conv_input = cuda::cat({state, qkv}, 1);
        state.copy_(conv_input.narrow(1, conv_input.size(1) - (kernel - 1), kernel - 1));
        if (state.is_cuda())
            conv = ssm_conv_silu_cuda(conv_input, w, empty_bias, T);
        else {
            auto wf = w.to(tensor::kFloat32);
            if (wf.dim() == 3)
                wf = wf.squeeze(1);
            if (wf.size(0) != channels && wf.size(1) == channels)
                wf = wf.transpose(0, 1).contiguous();
            conv = (conv_input.unfold(1, kernel, 1) * wf.reshape({1, 1, channels, kernel})).sum(-1);
            if (bias.defined() && bias.numel() != 0)
                conv = conv + dense(bias).to(tensor::kFloat32).reshape({1, 1, channels});
            conv = cuda::silu(conv);
        }
    }
    auto q = conv.narrow(2, 0, ksz).reshape({B, T, nk, dk}).transpose(1, 2);
    auto k = conv.narrow(2, ksz, ksz).reshape({B, T, nk, dk}).transpose(1, 2);
    auto v = conv.narrow(2, 2 * ksz, vsz).reshape({B, T, nv, dv}).transpose(1, 2);
    if (state.is_cuda()) {
        q = l2_norm_cuda(q.contiguous().reshape({-1, dk}), eps).reshape_as(q);
        k = l2_norm_cuda(k.contiguous().reshape({-1, dk}), eps).reshape_as(k);
    } else {
        q = q.contiguous();
        k = k.contiguous();
        v = v.contiguous();
        q = q / cuda::sqrt(q.square().sum(-1, true)).clamp_min(eps);
        k = k / cuda::sqrt(k.square().sum(-1, true)).clamp_min(eps);
    }
    return {owner(q), owner(k), owner(v)};
}

tensor::Tensor linear_recur(const tensor::Tensor& query, const tensor::Tensor& key, const tensor::Tensor& value,
                            const tensor::Tensor& gate, const tensor::Tensor& beta, tensor::Tensor& recurrent,
                            bool transposed, bool tiled) {
    compatible(query, key);
    compatible(query, value);
    compatible(query, gate);
    compatible(query, beta);
    compatible(query, recurrent);
    auto q = dense(query), k = dense(key), v = dense(value);
    auto& state = dense(recurrent);
    const auto& g = dense(gate);
    const auto& b = dense(beta);
    if (q.dim() != 4 || q.sizes() != k.sizes() || v.dim() != 4 || g.dim() != 3 || g.sizes() != b.sizes() ||
        state.dim() != 4 || q.size(0) != v.size(0) || q.size(2) != v.size(2) || q.size(1) <= 0 ||
        v.size(1) % q.size(1) || g.size(0) != v.size(0) || g.size(1) != v.size(1) || g.size(2) != v.size(2) ||
        state.size(0) != v.size(0) || state.size(1) != v.size(1) ||
        state.size(2) != (transposed ? v.size(3) : q.size(3)) || state.size(3) != (transposed ? q.size(3) : v.size(3)))
        throw std::invalid_argument("linear recurrence geometry mismatch");
    if (q.is_cuda()) {
        std::vector<tensor::DenseTensor> result;
        if (transposed)
            result =
                tiled ? gdn_inplace_transposed_tiled_cuda(q.contiguous(), k.contiguous(), v.contiguous(), g, b, state)
                      : gdn_inplace_transposed_cuda(q.contiguous(), k.contiguous(), v.contiguous(), g, b, state);
        else
            result = tiled ? gdn_inplace_tiled_cuda(q.contiguous(), k.contiguous(), v.contiguous(), g, b, state)
                           : gdn_inplace_cuda(q.contiguous(), k.contiguous(), v.contiguous(), g, b, state);
        recurrent = owner(result[1]);
        return owner(result[0]);
    }
    if (q.size(1) != v.size(1)) {
        auto repeat = v.size(1) / q.size(1);
        q = tiled ? q.repeat({1, repeat, 1, 1}) : q.repeat_interleave(repeat, 1);
        k = tiled ? k.repeat({1, repeat, 1, 1}) : k.repeat_interleave(repeat, 1);
    }
    auto r = transposed ? state.transpose(-1, -2) : state;
    std::vector<tensor::DenseTensor> outputs;
    for (std::int64_t t = 0; t < v.size(2); ++t) {
        auto qt = q.select(2, t), kt = k.select(2, t), vt = v.select(2, t);
        r = r * cuda::exp(g.select(2, t)).reshape({v.size(0), v.size(1), 1, 1});
        auto delta =
            (vt - cuda::matmul(r.transpose(-1, -2), kt.unsqueeze(-1)).squeeze(-1)) * b.select(2, t).unsqueeze(-1);
        r = r + kt.unsqueeze(-1) * delta.unsqueeze(-2);
        outputs.push_back(cuda::matmul(r.transpose(-1, -2), qt.unsqueeze(-1)).squeeze(-1) *
                          (1.0 / std::sqrt(static_cast<double>(q.size(3)))));
    }
    recurrent = owner((transposed ? r.transpose(-1, -2) : r).contiguous());
    return owner(cuda::stack(outputs, 2));
}

tensor::Tensor prepare_linear_decode_rows(std::span<const state::RecurrentView> rows, std::int64_t nk, std::int64_t nv,
                                          std::int64_t width, std::int64_t taps) {
    if (rows.size() < 2 || (width != 32 && width != 64 && width != 128) || nk <= 0 || nv <= 0 || nv % nk ||
        nk > (std::numeric_limits<int>::max() / width - nv) / 2 || taps < 2 || taps > std::numeric_limits<int>::max() ||
        rows.size() > static_cast<std::size_t>(std::numeric_limits<int>::max() / nv / 4) || rows.size() > 65535 ||
        !rows.front().recurrent)
        return {};
    const auto device = rows.front().recurrent.device();
    if (!device.is_cuda() || cuda::Executor::current().mmq().mode != KlMmqMode::Default)
        return {};
    const auto valid = [&](const tensor::Tensor& tensor, std::span<const std::int64_t> shape) {
        const auto* value = tensor.representation<tensor::DenseTensor>();
        return value && value->defined() && value->device() == device && value->scalar_type() == tensor::kFloat32 &&
               value->is_contiguous() && value->sizes() == tensor::IntArrayRef(shape);
    };
    const std::array conv_shape{std::int64_t{1}, taps - 1, (2 * nk + nv) * width};
    const std::array state_shape{std::int64_t{1}, nv, width, width};
    const std::array scratch_shape{std::int64_t{1}, nv, width + 1};
    for (const auto& row : rows)
        if (row.transposed != rows.front().transposed || !valid(row.convolution, conv_shape) ||
            !valid(row.recurrent, state_shape))
            return {};
    const bool counters = gdn_decode_tiles(device.index, static_cast<std::int64_t>(rows.size()), nv) > 1;
    std::vector<std::array<const tensor::DenseTensor*, 3>> addresses;
    addresses.reserve(rows.size());
    for (const auto& row : rows) {
        if (counters && !valid(row.decode_workspace, scratch_shape)) {
            const cuda::ResidentAllocationScope resident;
            row.decode_workspace = owner(cuda::zeros(scratch_shape, dense(row.recurrent).options()));
        }
        addresses.push_back(
            {&dense(row.convolution), &dense(row.recurrent), counters ? &dense(row.decode_workspace) : nullptr});
    }
    return owner(gdn_decode_state_addresses(addresses, device));
}

std::optional<LinearDecode> linear_decode(const tensor::Tensor& qkv, const tensor::Tensor& gate,
                                          const tensor::Tensor& alpha, const tensor::Tensor& beta,
                                          tensor::Tensor& convolution, tensor::Tensor& recurrent,
                                          tensor::Tensor& decode_workspace, const tensor::Tensor& conv_weight,
                                          const tensor::Tensor& dt_bias, const tensor::Tensor& a_log,
                                          const tensor::Tensor& norm, const tensor::Tensor& out_weight, std::int64_t nk,
                                          std::int64_t nv, std::int64_t width, double eps, bool transposed, bool tiled,
                                          bool verify, const tensor::Tensor& addresses, bool project_output) {
    const std::array<const tensor::Tensor*, 10> tensors{&qkv,       &gate,        &alpha,   &beta,  &convolution,
                                                        &recurrent, &conv_weight, &dt_bias, &a_log, &norm};
    for (const auto* tensor : tensors)
        if (!tensor->defined() || !tensor->representation<tensor::DenseTensor>() || tensor->is_encoded())
            return std::nullopt;
    const auto* out = out_weight.representation<encoding::GgmlQuantizedTensor>();
    const auto& x = dense(qkv);
    if (!x.is_cuda() || !out_weight.defined() || out_weight.representation<weights::ShardedTensor>() ||
        cuda::Executor::current().mmq().mode != KlMmqMode::Default || (width != 32 && width != 64 && width != 128) ||
        nk <= 0 || nv <= 0 || nv % nk || nk > (std::numeric_limits<int>::max() / width - nv) / 2 ||
        !std::isfinite(eps) || eps <= 0 || x.dim() != 3 || x.size(0) <= 0 ||
        (verify ? (x.size(0) != 1 && !addresses) || x.size(1) < 2 || x.size(1) > 8 || width != 128 : x.size(1) != 1) ||
        out_weight.dim() != 2 || out_weight.size(1) != nv * width || out_weight.device() != x.device())
        return std::nullopt;
    const auto& z = dense(gate);
    const auto& a = dense(alpha);
    const auto& b = dense(beta);
    auto& conv = dense(convolution);
    auto& state = dense(recurrent);
    auto weight = dense(conv_weight);
    const auto& dt = dense(dt_bias);
    const auto& log = dense(a_log);
    const auto& scale = dense(norm);
    const auto batch = x.size(0), tokens = x.size(1), channels = (2 * nk + nv) * width;
    const bool independent = addresses.defined();
    const auto state_batch = independent ? 1 : batch;
    if (independent && (!addresses.representation<tensor::DenseTensor>() || addresses.device() != x.device() ||
                        addresses.scalar_type() != tensor::kInt64 || addresses.dim() != 2 ||
                        addresses.size(0) != batch || addresses.size(1) != 3))
        return std::nullopt;
    const auto real = [&](const tensor::DenseTensor& t) {
        return t.is_cuda() && t.device() == x.device() && t.is_contiguous() && t.scalar_type() == tensor::kFloat32;
    };
    if (x.size(2) != channels || x.stride(2) != 1 || (verify ? x.stride(1) < channels : x.stride(0) < channels) ||
        (x.scalar_type() != tensor::kFloat16 && x.scalar_type() != tensor::kFloat32) || !real(conv) || !real(state) ||
        !real(weight) || !real(dt) || !real(log) || !real(scale) || conv.dim() != 3 || conv.size(1) < 1 ||
        conv.sizes().vec() != std::vector<std::int64_t>({state_batch, conv.size(1), channels}) ||
        state.sizes().vec() != std::vector<std::int64_t>({state_batch, nv, width, width}) || dt.numel() != nv ||
        log.numel() != nv || scale.numel() != width)
        return std::nullopt;
    const auto taps = conv.size(1) + 1;
    if ((verify && (taps != 4 || nv > 65535)) || taps > std::numeric_limits<int>::max() ||
        batch > std::numeric_limits<int>::max() / nv / 4)
        return std::nullopt;
    if (weight.dim() == 2 && weight.size(0) == channels && weight.size(1) == taps)
        weight = weight.reshape({channels, 1, taps});
    if (weight.sizes().vec() != std::vector<std::int64_t>({channels, 1, taps}) &&
        weight.sizes().vec() != std::vector<std::int64_t>({taps, channels}))
        return std::nullopt;
    if (!z.is_cuda() || !a.is_cuda() || !b.is_cuda() || z.device() != x.device() || a.device() != x.device() ||
        b.device() != x.device() || z.sizes().vec() != std::vector<std::int64_t>({batch, tokens, nv * width}) ||
        a.sizes().vec() != std::vector<std::int64_t>({batch, tokens, nv}) || b.sizes() != a.sizes() ||
        z.stride(2) != 1 || (verify ? z.stride(1) <= 0 : z.stride(0) < nv * width) || a.stride(1) <= 0 ||
        a.stride(2) <= 0 || b.stride(1) <= 0 || b.stride(2) <= 0 || z.scalar_type() != a.scalar_type() ||
        a.scalar_type() != b.scalar_type() ||
        (a.scalar_type() != tensor::kFloat16 && a.scalar_type() != tensor::kFloat32))
        return std::nullopt;
    const bool quantized = project_output && out && !cuda::gguf::original_input(*out);
    const bool position_major = verify && quantized && cuda::gguf::position_major_q8(*out, batch * tokens);
    const int tiles = verify ? 0 : gdn_decode_tiles(x.get_device(), batch, nv);
    tensor::DenseTensor workspace;
    if (!independent && tiles > 1) {
        const std::array shape{batch, nv, width + 1};
        if (decode_workspace && real(dense(decode_workspace)) &&
            dense(decode_workspace).sizes() == tensor::IntArrayRef(shape)) {
            workspace = dense(decode_workspace);
        } else {
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            const auto stream = cuda::current_stream(x.get_device()).stream();
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
            if (capture == cudaStreamCaptureStatusNone) {
                const cuda::ResidentAllocationScope resident;
                workspace = cuda::zeros(shape, conv.options());
                decode_workspace = owner(workspace);
            }
        }
    }
    auto result = verify
                      ? gdn_verify_window_cuda(x, z, a, b, conv, state, weight, dt, log, scale, nk, nv, eps, eps, true,
                                               false, transposed, tiled, quantized, position_major,
                                               independent ? dense(addresses) : tensor::DenseTensor{}, independent)
                      : gdn_decode_core_cuda(x, z, a, b, conv, state, weight, dt, log, scale, nk, nv, width, eps, eps,
                                             true, false, transposed, workspace, true,
                                             independent ? dense(addresses) : tensor::DenseTensor{}, tiled, quantized);
    tensor::Tensor output =
        quantized ? owner(cuda::gguf::project_q8(*out, result[0], batch * tokens, tensor::kFloat32, position_major))
                  : owner(std::move(result[0]));
    if (project_output && !quantized)
        output = project(output, out_weight);
    if (!independent && result[1].data_ptr() != conv.data_ptr())
        conv.copy_(result[1]);
    return LinearDecode{std::move(output), verify ? owner(std::move(result[3])) : tensor::Tensor{},
                        verify && !independent ? owner(std::move(result[2])) : tensor::Tensor{}};
}

void linear_replay(tensor::Tensor& convolution, tensor::Tensor& recurrent, const tensor::Tensor& qkv,
                   const tensor::Tensor& updates, std::int64_t retained, bool transposed) {
    auto& conv = dense(convolution);
    auto& state = dense(recurrent);
    if (!try_gdn_replay_updates_cuda(dense(qkv), dense(updates), conv, state, conv, state, retained, transposed))
        throw std::invalid_argument("invalid linear-attention recorded replay");
}

bool linear_replay_prefix(tensor::Tensor&, tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&,
                          const tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&,
                          std::int64_t, std::int64_t, std::int64_t, std::int64_t, double, std::int64_t, bool, bool) {
    return false;
}

void prepare_linear_kernels(const tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&,
                            const tensor::Tensor&, std::int64_t, std::int64_t, std::int64_t, double, bool) {}

tensor::Tensor materialize(const ScaledProjection& product) {
    return owner(cuda::gguf::gguf_prefill_materialize(
        {dense(product.values), dense(product.row_exponents), dense(product.column_exponents)}));
}

static cuda::gguf::GgufPrefillProduct prefill_product(const tensor::Tensor& weight, const tensor::DenseTensor& input,
                                                      const tensor::DenseTensor& input_exponents = {}) {
    try {
        if (const auto* ggml = weight.representation<encoding::GgmlQuantizedTensor>())
            return cuda::gguf::gguf_prefill_product(*ggml, input, input_exponents);
        if (const auto* tq = weight.representation<encoding::TqTensor>())
            return cuda::tq::prefill_product(*tq, input, input_exponents);
        return {};
    } catch (const engine::ResourceExhausted&) {
        return {};
    }
}

std::vector<tensor::Tensor> project_scaled_prefix(const tensor::DenseTensor& input,
                                                  std::span<const tensor::Tensor> weights,
                                                  const ProjectionOverride& projection, ScaledProjection& scaled) {
    scaled = {};
    if (weights.size() < 2 || !input.is_cuda() || !input.is_contiguous() || input.scalar_type() != tensor::kFloat32 ||
        cuda::Executor::current().mmq().mode != KlMmqMode::Default || cuda::DecodeWindow::recording() ||
        cuda::GraphAllocationPlan::warming())
        return {};
    cudaStreamCaptureStatus capture;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(cuda::current_stream(input.get_device()).stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone)
        return {};
    cuda::ProjectionInputScope packed(input, true);
    if (projection.group_function) {
        auto result = projection.group_function(input, weights, 1);
        if (!result.empty())
            return result;
    }
    tensor::Tensor first;
    if (projection.function)
        first = projection.function(input, weights.front());
    if (!first) {
        auto product = prefill_product(weights.front(), input);
        if (!product.defined())
            return {};
        scaled = {owner(std::move(product.values)), owner(std::move(product.row_exponents)),
                  owner(std::move(product.column_exponents))};
        auto shape = input.sizes().vec();
        shape.back() = scaled.values.size(-1);
        first = owner(scaled.values.dense().reshape(shape));
    }
    auto result = projection.group(input, weights.subspan(1), 1);
    result.insert(result.begin(), std::move(first));
    return result;
}

std::optional<std::array<tensor::Tensor, 2>>
linear_readout(const tensor::Tensor& attended, const tensor::Tensor& gate, const ScaledProjection& scaled_gate,
               const tensor::Tensor& linear_norm, const tensor::Tensor& out_weight, const tensor::Tensor& residual,
               const tensor::Tensor& ffn_norm, double eps, double offset) {
    if (!residual.is_cuda() || !residual.is_contiguous() || residual.dim() != 3 || !out_weight ||
        out_weight.dim() != 2 || out_weight.device() != residual.device() ||
        !(out_weight.representation<encoding::GgmlQuantizedTensor>() ||
          out_weight.representation<encoding::TqTensor>() || out_weight.representation<encoding::NintTensor>() ||
          out_weight.representation<encoding::NvqTensor>()) ||
        residual.scalar_type() != tensor::kFloat16 || residual.size(1) < 512 ||
        out_weight.size(0) != residual.size(2) || !ffn_norm.defined() || ffn_norm.dim() < 1 ||
        !ffn_norm.is_contiguous() || ffn_norm.device() != residual.device() ||
        ffn_norm.scalar_type() != tensor::kFloat32 || ffn_norm.numel() != residual.size(2) ||
        ffn_norm.size(-1) != residual.size(2) || !std::isfinite(float(eps)) || float(eps) <= 0 ||
        !std::isfinite(float(offset)))
        return std::nullopt;
    if (const auto* ggml = out_weight.representation<encoding::GgmlQuantizedTensor>();
        ggml && cuda::gguf::original_input(*ggml))
        return std::nullopt;
    auto& executor = cuda::Executor::current();
    if (executor.mmq().mode != KlMmqMode::Default || executor.options().dense.fp32_residual)
        return std::nullopt;
    const auto& y = dense(attended);
    const auto& norm = dense(linear_norm);
    const auto& skip = dense(residual);
    if (y.device() != skip.device() || y.dim() != 4 || y.size(0) != skip.size(0) || y.size(2) != skip.size(1) ||
        out_weight.size(1) != y.size(1) * y.size(3))
        return std::nullopt;
    const cuda::DeviceGuard guard(y.get_device());
    cudaStreamCaptureStatus capture;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(cuda::current_stream(y.get_device()).stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone || cuda::GraphAllocationPlan::warming())
        return std::nullopt;
    const auto gate_product =
        scaled_gate ? cuda::gguf::GgufPrefillProduct{dense(scaled_gate.values), dense(scaled_gate.row_exponents),
                                                     dense(scaled_gate.column_exponents)}
                    : cuda::gguf::GgufPrefillProduct{};
    try {
        const auto [packed, exponents] = cuda::gguf::pack_rms_gated_input(y, gate ? dense(gate) : tensor::DenseTensor{},
                                                                          norm, eps, true, gate_product);
        if (!packed.defined())
            return std::nullopt;
        auto product = prefill_product(out_weight, packed, exponents);
        if (!product.defined())
            return std::nullopt;
        assert(product.values.size(0) == packed.size(0) && product.values.size(1) == skip.size(-1));
        auto pair =
            cuda::gguf::gguf_prefill_acc_rms(product, skip.reshape({-1, skip.size(-1)}), dense(ffn_norm), eps, offset);
        return std::array<tensor::Tensor, 2>{owner(pair[0].reshape(skip.sizes())),
                                             owner(pair[1].reshape(skip.sizes()))};
    } catch (const engine::ResourceExhausted&) {
        return std::nullopt;
    }
}

std::vector<tensor::Tensor> project_group_rms(const tensor::Tensor& input, const tensor::Tensor& norm,
                                              std::span<const tensor::Tensor> group, double eps, double offset,
                                              tensor::Tensor& normalized, std::span<ScaledProjection> scaled) {
    for (auto& product : scaled)
        product = {};
    if (!input.defined() || !norm.defined() || !input.is_cuda() || input.dim() < 1 ||
        !input.representation<tensor::DenseTensor>() || !norm.representation<tensor::DenseTensor>() ||
        input.is_encoded() || norm.is_encoded() || input.size(-1) <= 0 || group.empty() ||
        cuda::Executor::current().mmq().mode != KlMmqMode::Default)
        return {};
    const auto& x = dense(input);
    const auto& scale = dense(norm);
    const auto width = x.size(-1);
    const auto rows = x.numel() / width;
    if (!x.is_contiguous() || scale.dim() < 1 || scale.size(-1) != width || !std::isfinite(float(eps)) ||
        float(eps) <= 0 || !std::isfinite(float(offset)) || (rows > 32 && rows < 512))
        return {};
    std::vector<encoding::GgmlQuantizedTensor> short_weights;
    for (const auto& weight : group) {
        if (const auto* gguf = weight.representation<encoding::GgmlQuantizedTensor>()) {
            if (gguf->neuron_len != width || gguf->packed.device() != x.device() || cuda::gguf::original_input(*gguf))
                return {};
            if (rows <= 32)
                short_weights.push_back(*gguf);
            continue;
        }
        if (rows <= 32 || !weight || weight.dim() != 2 || weight.size(1) != width || weight.device() != x.device() ||
            !(weight.representation<encoding::TqTensor>() || weight.representation<encoding::NintTensor>() ||
              weight.representation<encoding::NvqTensor>()))
            return {};
    }
    tensor::DenseTensor value;
    if (rows <= 32) {
        auto prepared = cuda::gguf::prepare_rms_input(short_weights, x, scale, eps, offset, value);
        if (prepared.shape.empty())
            return {};
        auto result = owners(cuda::gguf::project_input(prepared, short_weights));
        normalized = owner(std::move(value));
        return result;
    }
    // Use the same flat view in the prepared scope and grouped projection.
    // Each matrix can consume the same scaled FP16 input without repacking.
    const cuda::DeviceGuard guard(x.get_device());
    const auto stream = cuda::current_stream(x.get_device());
    cudaStreamCaptureStatus capture;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone || cuda::GraphAllocationPlan::warming())
        return {};
    std::unique_ptr<cuda::gguf::GgufPrefillInputScope> scope;
    try {
        scope = cuda::gguf::GgufPrefillInputScope::prepare_rms(x.reshape({rows, width}), scale, eps, offset, value);
    } catch (const engine::ResourceExhausted&) {
        return {};
    }
    if (!scope)
        return {};
    assert(value.scalar_type() == tensor::kFloat32);
    auto shape = x.sizes().vec();
    std::size_t prefix = 0;
    auto& executor = cuda::Executor::current();
    if (!scaled.empty() && executor.mode().linear.fused_conv) {
        const auto limit = std::min({scaled.size(), group.size(), std::size_t{2}});
        for (; prefix < limit; ++prefix) {
            if (prefix == 1 && (x.scalar_type() != tensor::kFloat16 || executor.fp32_residual()))
                break;
            auto product = prefill_product(group[prefix], value);
            if (!product.defined())
                break;
            scaled[prefix] = {owner(std::move(product.values)), owner(std::move(product.row_exponents)),
                              owner(std::move(product.column_exponents))};
        }
    }
    std::vector<tensor::Tensor> result(group.size());
    auto projector = executor.projector(cuda::Executor::current_ffn());
    for (auto index = prefix; index < group.size(); ++index) {
        auto out = projector.run(group[index], value);
        shape.back() = out.size(-1);
        result[index] = owner(out.reshape(shape));
    }
    normalized = owner(value.reshape(x.sizes()));
    return result;
}

std::optional<std::vector<tensor::Tensor>> linear_shared(const tensor::Tensor& input_tensor,
                                                         std::span<const tensor::Tensor> qkv, const tensor::Tensor& z,
                                                         std::span<const tensor::Tensor> ab) {
    const auto& value = dense(input_tensor);
    input(value);
    if (!value.is_cuda() || !cuda::Executor::current().mode().linear.shared_input || qkv.size() != 2)
        return std::nullopt;
    std::vector<tensor::Tensor> projections{qkv[0], qkv[1], z};
    if (ab.size() == 2 && ab[0].representation<weights::ShardedTensor>() &&
        ab[1].representation<weights::ShardedTensor>()) {
        projections.push_back(ab[0]);
        projections.push_back(ab[1]);
    }
    if (!tensor_parallel_output_projections_compatible(projections))
        return std::nullopt;
    return measure("linear.split_projections", [&] {
        return owners(cuda::Executor::current().projector(cuda::Executor::current_ffn()).grouped(projections, value));
    });
}

tensor::Tensor silu_project(const tensor::Tensor& input_tensor, const tensor::Tensor& gate_tensor,
                            const tensor::Tensor& weight) {
    compatible(input_tensor, gate_tensor);
    const auto& value = dense(input_tensor);
    const auto& gate = dense(gate_tensor);
    if (const auto* w = weight.representation<tensor::DenseTensor>(); w && !w->is_encoded()) {
        compatible(input_tensor, weight);
        if (value.dim() == 0 || value.sizes() != gate.sizes() || w->dim() != 2 || value.size(-1) != w->size(1))
            throw std::invalid_argument("dense gated projection geometry mismatch");
        auto shape = value.sizes().vec();
        shape.back() = w->size(0);
        auto gated = value.to(w->scalar_type()) * cuda::silu(gate.to(w->scalar_type()));
        return owner(dense_projection(gated.reshape({-1, value.size(-1)}), *w).reshape(shape));
    }
    return owner(cuda::Executor::current()
                     .projector(cuda::Executor::current_ffn())
                     .gated(weight, value, gate, InputGateMode::Silu));
}
tensor::Tensor sigmoid_project(const tensor::Tensor& value_tensor, const tensor::Tensor& gate_tensor,
                               const tensor::Tensor& weight) {
    const auto& value = ::tyloi::ops::dense(value_tensor);
    const auto& gate = ::tyloi::ops::dense(gate_tensor);
    compatible(value, gate);
    return owner(cuda::ops::sigmoid_project(value, gate, weight));
}

} // namespace tyloi::ops
