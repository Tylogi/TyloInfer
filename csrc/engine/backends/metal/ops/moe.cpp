#include "engine/backends/metal/ops/moe.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/backends/metal/native/allocation.h"
#include "engine/backends/metal/ops/ffn/projection.h"
#include "engine/backends/metal/ops/projection/projection.h"
#include "engine/backends/metal/ops/common/mlx_moe_ops.h"
#include "engine/ops/ops.h"
#include "engine/ops/ffn.h"
#include "engine/weights/moe/spec.h"
#include "backends/metal/runtime/mlx_packed_expert_cache.h"
#include "backends/metal/runtime/mlx_projection_batch.h"
#include "backends/metal/runtime/mlx_tq_expert_cache.h"
#include "backends/metal/storage/gguf/mlx_gguf_expert_cache.h"
#include "backends/metal/storage/mlx/mlx_affine_expert_cache.h"
#include "engine/backends/metal/native/kernel_prepare.h"
#include "engine/weights/memory.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace mx = mlx::core;

namespace tyloi::metal {

ExpertBank::ExpertBank(ExpertCache cache, std::size_t layer, ExpertRole role, std::array<std::int64_t, 3> shape)
    : cache_(std::move(cache)), layer_(layer), role_(role), shape_(shape) {
    if (!std::visit([](const auto& value) { return bool(value); }, cache_) ||
        std::any_of(shape_.begin(), shape_.end(), [](auto n) { return n <= 0; }))
        throw std::invalid_argument("invalid Metal expert bank");
    (void)numel();
}

std::int64_t ExpertBank::numel() const {
    std::int64_t result = 1;
    for (auto size : shape_) {
        if (size > std::numeric_limits<std::int64_t>::max() / result)
            throw std::overflow_error("expert bank shape overflow");
        result *= size;
    }
    return result;
}

std::int64_t ExpertBank::size(std::int64_t dimension) const {
    if (dimension < 0)
        dimension += 3;
    if (dimension < 0 || dimension >= 3)
        throw std::out_of_range("expert bank dimension");
    return shape_[dimension];
}

void ExpertBank::record_stream(std::uintptr_t, std::shared_ptr<void>) const {
    throw std::runtime_error("Metal tensor stream recording is not supported");
}

} // namespace tyloi::metal

namespace tyloi::weights {

struct ExpertBatch::Impl {
    std::vector<tensor::Tensor> gate_up;
    tensor::Tensor down;
    tensor::Tensor ids;
    std::int64_t row_offset = 0;
    std::int64_t row_total = 0;
    ops::MlpActivation activation = ops::MlpActivation::silu_gated;
};

ExpertBatch::ExpertBatch(std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down, const tensor::Tensor& ids,
                         std::int64_t row_offset, std::int64_t row_total, ops::MlpActivation activation, bool)
    : impl_(std::make_unique<Impl>(
          Impl{{gate_up.begin(), gate_up.end()}, down, ids, row_offset, row_total, activation})) {
    if (row_offset < 0 || row_total <= 0 || row_offset > row_total || ids.size(0) > row_total - row_offset)
        throw std::invalid_argument("invalid packed Metal MoE route row coordinates");
    if (activation == ops::MlpActivation::relu_squared)
        throw std::invalid_argument("Metal routed experts do not support relu_squared activation");
}
ExpertBatch::~ExpertBatch() = default;
ExpertBatch::ExpertBatch(ExpertBatch&&) noexcept = default;
ExpertBatch& ExpertBatch::operator=(ExpertBatch&&) noexcept = default;

bool cached(const tensor::Tensor& bank) {
    if (const auto* expert = bank.representation<metal::ExpertBank>())
        return std::visit(
            [](const auto& cache) {
                using Cache = typename std::decay_t<decltype(cache)>::element_type;
                if constexpr (std::is_same_v<Cache, metal::MlxTqExpertCache>)
                    return cache->limit_bytes() < cache->maximum();
                else
                    return cache->requires_row_admission();
            },
            expert->cache());
    return false;
}

} // namespace tyloi::weights

namespace tyloi::ops {

tensor::Tensor Ffn::router(const tensor::Tensor& value, const tensor::Tensor& weights) {
    if (weights.is_encoded())
        return ops::project(cast(value, tensor::kFloat32), weights);
    using namespace mx;
    const auto& input = metal::as_array(value);
    const auto& weight = metal::as_array(weights);
    if (input.ndim() != 2 || input.shape(1) != 3072 || input.shape(0) < 1 || input.shape(0) > 32 ||
        input.dtype() != bfloat16 || weight.dtype() != bfloat16 || weight.shape() != Shape{512, 3072})
        return metal::tensor(matmul(astype(input, float32), transpose(astype(weight, float32))));
    static const auto kernel = [] {
        CompileOptions options;
        options.math_mode = MathMode::Fast;
        return fast::metal_kernel("moe_f32_router_from_bf16", {"input", "weights"}, {"logits"}, R"METAL(
            {
            #pragma clang fp reassociate(off)
                const uint lane = thread_index_in_simdgroup;
                const uint first = (threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup) * 2u;
                const uint first_row = TILE == 1 ? 0u : threadgroup_position_in_grid.y * TILE;
                float sum[TILE][2] = {};
                for (uint k = lane * 4u; k < 3072u; k += 128u) {
                    float4 weights_for_output[2];
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 2u; ++i)
                        weights_for_output[i] = float4(*reinterpret_cast<device const bfloat4*>(
                            weights + 3072u * (first + i) + k));
                    #pragma clang loop unroll(full)
                    for (uint r = 0u; r < TILE; ++r) {
                        const uint row = first_row + r;
                        if constexpr (TILE > 1) if (row >= uint(input_shape[0])) continue;
                        const auto activation = float4(*reinterpret_cast<device const bfloat4*>(
                            input + row * 3072u + k));
                        #pragma clang loop unroll(full)
                        for (uint i = 0u; i < 2u; ++i) {
                            const auto w = weights_for_output[i];
                            sum[r][i] = fma(w.x, activation.x, sum[r][i]);
                            sum[r][i] = fma(w.y, activation.y, sum[r][i]);
                            sum[r][i] = fma(w.z, activation.z, sum[r][i]);
                            sum[r][i] = fma(w.w, activation.w, sum[r][i]);
                        }
                    }
                }
                // Keep the reduction order of the FP32 router projection.
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < TILE; ++r) {
                    const uint row = first_row + r;
                    if constexpr (TILE > 1) if (row >= uint(input_shape[0])) continue;
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 2u; ++i) {
                        for (ushort offset = 16u; offset > 0u; offset /= 2u)
                            sum[r][i] += simd_shuffle_down(sum[r][i], offset);
                        if (lane == 0u) logits[row * 512u + first + i] = sum[r][i];
                    }
                }
            }
            )METAL",
                                  "", true, false, options);
    }();
    const int rows = input.shape(0), tile = std::min(rows, 4);
    return metal::tensor(kernel({contiguous(input), weight}, {{rows, 512}}, {float32},
                                {8192, (rows + tile - 1) / tile, 1}, {128, 1, 1}, {{"TILE", tile}}, std::nullopt, false,
                                {})
                             .front());
}
tensor::Tensor Ffn::prepare_router(const tensor::Tensor& weights) {
    if (weights.is_encoded() || weights.dim() != 2 || weights.size(0) != 512 || weights.size(1) != 3072 ||
        weights.scalar_type() != tensor::kFloat32)
        return weights;
    const auto& weight = metal::as_array(weights);
    auto compact = mx::astype(weight, mx::bfloat16);
    if (!mx::array_equal(mx::astype(compact, mx::float32), weight).item<bool>())
        return weights;
    compact.eval();
    metal::AllocationScope::record(compact);
    auto result = metal::tensor(std::move(compact));
    if (auto* preparation = metal::MlxKernelPreparation::current())
        preparation->collect([&] {
            for (int rows : {1, 2, 3, 4, 6, 8, 16, 32})
                preparation->add(metal::as_array(router(metal::tensor(mx::zeros({rows, 3072}, mx::bfloat16)), result)));
        });
    return result;
}
namespace {

class NativeMoe final : public FusedMoe {
  public:
    std::shared_ptr<metal::MlxGgufExpertCache> cache;
    std::size_t layer;
    std::array<metal::MlxNativeGgufWeight, 3> shared;
    mx::array router, scalar_gate, slots;
    int top_k;
    bool block_verification_tiles = false;

    NativeMoe(std::shared_ptr<metal::MlxGgufExpertCache> cache, std::size_t layer,
              std::array<metal::MlxNativeGgufWeight, 3> shared, mx::array router, mx::array scalar_gate, int top_k)
        : cache(std::move(cache)), layer(layer), shared(std::move(shared)), router(std::move(router)),
          scalar_gate(std::move(scalar_gate)), slots(mx::arange(this->router.shape(0), mx::uint32)), top_k(top_k) {
        auto* preparation = metal::MlxKernelPreparation::current();
        block_verification_tiles = preparation && preparation->block_drafting() && this->router.shape(1) == 2048 &&
                                   this->router.shape(0) == 256 && this->shared[0].outputs == 512 && top_k == 8;
        if (block_verification_tiles)
            preparation->note_gguf_verification_tiles();
        mx::eval(this->router, this->scalar_gate, slots);
        for (const auto& value : {this->router, this->scalar_gate, slots})
            weights::observe_weight(metal::tensor(value));
    }

    std::optional<tensor::Tensor> forward(const tensor::Tensor& input, MoeExecution execution = {}) const override {
        if (auto output = cache->apply_fused(layer, metal::as_array(input), shared, router, scalar_gate, slots, top_k,
                                             execution.uniform_expert_rows,
                                             execution.short_expert_tiles || block_verification_tiles))
            return metal::tensor(std::move(*output));
        return std::nullopt;
    }
};

mx::array dense_projection(const mx::array& input, const tensor::Tensor& bank, const mx::array& ids, bool paired) {
    auto selected = mx::take(metal::as_array(bank), ids, 0);
    auto matrix = mx::transpose(selected, {0, 1, 3, 2});
    auto source = mx::astype(input, selected.dtype());
    auto rows = paired ? mx::expand_dims(source, 2) : mx::expand_dims(mx::expand_dims(source, 1), 2);
    return mx::squeeze(mx::matmul(rows, matrix), 2);
}

void check_banks(const std::vector<tensor::Tensor>& banks, const tensor::Tensor& down, std::int64_t input_width,
                 std::int64_t output_width) {
    if ((banks.size() != 1 && banks.size() != 2) || !down || down.dim() != 3)
        throw std::invalid_argument("routed expert banks are missing");
    for (const auto& bank : banks) {
        if (!bank || bank.dim() != 3 || bank.size(0) != down.size(0) || bank.size(2) != input_width || !bank.is_metal())
            throw std::invalid_argument("routed expert bank geometry mismatch");
    }
    if (!down.is_metal() || down.size(1) != output_width || down.size(2) <= 0 ||
        (banks.size() == 1 ? banks[0].size(1) != 2 * down.size(2)
                           : banks[0].size(1) != down.size(2) || banks[1].size(1) != down.size(2)))
        throw std::invalid_argument("routed expert bank geometry mismatch");
}

template <class Work> tensor::Tensor rows(const tensor::Tensor& input, std::int64_t count, Work work) {
    if (count <= 0 || input.size(0) <= count)
        return work(input);
    std::vector<tensor::Tensor> output;
    for (std::int64_t start = 0; start < input.size(0); start += count)
        output.push_back(work(slice(input, 0, start, std::min(start + count, input.size(0)))));
    return cat(output, 0);
}

tensor::Tensor shared_ffn(std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down_weight,
                          const tensor::Tensor& input, std::int64_t projection_rows, double limit) {
    if (gate_up.size() != 2 || !gate_up[0] || !gate_up[1] || !down_weight || input.dim() != 2)
        throw std::invalid_argument("Metal shared FFN requires Gate, Up and Down projections");
    return rows(input, projection_rows, [&](const tensor::Tensor& part) {
        return project(metal::ops::project_swiglu(part, gate_up, limit), down_weight);
    });
}

bool paged_mfe_or_limited_tq(std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down) {
    bool paged = false;
    if (paged)
        return true;
    const auto* bank = gate_up.empty() ? nullptr : gate_up.front().representation<metal::ExpertBank>();
    if (!bank)
        return false;
    const auto* cache = std::get_if<std::shared_ptr<metal::MlxTqExpertCache>>(&bank->cache());
    return cache && *cache && (*cache)->limit_bytes() < (*cache)->maximum();
}

} // namespace

std::shared_ptr<const FusedMoe>
Ffn::prepare_moe(std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down, const tensor::Tensor& router,
                 std::int64_t top_k, const MoeRouting& routing, std::span<const tensor::Tensor> shared_gate_up,
                 const tensor::Tensor& shared_down, const tensor::Tensor& shared_gate, const ExpertSpec& spec) {
    if ((gate_up.size() != 1 && gate_up.size() != 2) || !down || !router || !shared_gate || router.is_encoded() ||
        shared_gate.is_encoded() || router.dim() != 2 || shared_gate.dim() != 2 || shared_gate.size(0) != 1 ||
        shared_gate.size(1) != router.size(1) || top_k <= 0 || top_k > router.size(0) || router.size(0) > 512 ||
        router.size(0) % 8 || router.size(1) % 256 || !routing.normalize || routing.delayed_softmax ||
        routing.activation != RouterActivation::softmax || routing.scale != 1 ||
        spec.activation != MlpActivation::silu_gated || spec.swiglu_limit != 0 || shared_gate_up.size() != 2 ||
        !shared_down || down.size(2) % 64)
        return {};
    const auto* gate = gate_up.front().representation<metal::ExpertBank>();
    const auto* lower = down.representation<metal::ExpertBank>();
    if (!gate || !lower || lower->role() != metal::ExpertRole::down || gate->cache() != lower->cache() ||
        gate->layer() != lower->layer())
        return {};
    if (gate_up.size() == 1) {
        if (gate->role() != metal::ExpertRole::gate_up)
            return {};
    } else {
        const auto* up = gate_up[1].representation<metal::ExpertBank>();
        if (!up || gate->role() != metal::ExpertRole::gate || up->role() != metal::ExpertRole::up ||
            gate->cache() != up->cache() || gate->layer() != up->layer())
            return {};
    }
    const auto* packed = std::get_if<std::shared_ptr<metal::MlxPackedExpertCache>>(&gate->cache());
    auto cache = packed ? std::dynamic_pointer_cast<metal::MlxGgufExpertCache>(*packed) : nullptr;
    if (!cache)
        return {};
    std::vector<metal::MlxNativeGgufWeight> projections;
    for (const auto& weight : {shared_gate_up[0], shared_gate_up[1], shared_down}) {
        if (!weight || weight.dim() != 2)
            return {};
        const auto linear = metal::ffn_projection(weight);
        const auto* gguf = linear.gguf_weight_ref();
        if (!gguf || !gguf->native_weight_ref())
            return {};
        projections.push_back(*gguf->native_weight_ref());
    }
    if (projections[0].outputs != down.size(2) || projections[1].outputs != down.size(2) ||
        projections[0].width != router.size(1) || projections[1].width != router.size(1) ||
        projections[2].width != down.size(2) || projections[2].outputs != router.size(1) ||
        !cache->prepare_fused(gate->layer()))
        return {};
    auto r = metal::as_array(router);
    if (r.dtype() != mx::bfloat16 && r.dtype() != mx::float32)
        r = mx::astype(r, mx::float32);
    auto result =
        std::make_shared<NativeMoe>(cache, gate->layer(), std::array{projections[0], projections[1], projections[2]},
                                    std::move(r), mx::astype(metal::as_array(shared_gate), mx::float32), int(top_k));
    if (auto* preparation = metal::MlxKernelPreparation::current())
        preparation->collect([&] {
            for (const auto rows : preparation->row_buckets()) {
                const auto input =
                    metal::tensor(mx::zeros({rows, int(router.size(1))}, preparation->activation_dtype()));
                if (auto output = result->forward(input))
                    preparation->add(metal::as_array(*output));
                if (rows <= 32)
                    for (const MoeExecution execution : {MoeExecution{true, false}, MoeExecution{true, true}})
                        if (auto output = result->forward(input, execution))
                            preparation->add(metal::as_array(*output));
            }
        });
    return result;
}

tensor::Tensor weighted_reduce(const tensor::Tensor& pairs, const tensor::Tensor& weights) {
    return metal::tensor(metal::moe_weighted_reduce(metal::as_array(pairs), metal::as_array(weights)));
}

RoutedExperts Ffn::routed(const tensor::Tensor& input, const tensor::Tensor& route_weights, weights::ExpertBatch& batch,
                          const ExpertSpec& spec) {
    if (!batch.impl_)
        throw std::invalid_argument("expert batch has been moved");
    const auto& b = *batch.impl_;
    if (!input.is_metal() || input.dim() != 2 ||
        (input.scalar_type() != tensor::kFloat16 && input.scalar_type() != tensor::kBFloat16 &&
         input.scalar_type() != tensor::kFloat32) ||
        input.size(0) <= 0 || input.size(1) <= 0 || !b.ids.is_metal() || b.ids.dim() != 2 ||
        b.ids.scalar_type() != tensor::kInt32 || b.ids.size(0) != input.size(0) || b.ids.size(1) <= 0 ||
        !route_weights.is_metal() || route_weights.dim() != 2 || route_weights.scalar_type() != tensor::kFloat32 ||
        route_weights.size(0) != b.ids.size(0) || route_weights.size(1) != b.ids.size(1) ||
        !std::isfinite(spec.swiglu_limit) || spec.swiglu_limit < 0)
        throw std::invalid_argument("routed expert input geometry mismatch");
    if (spec.activation != MlpActivation::silu_gated)
        throw std::invalid_argument("Metal routed experts support only silu_gated activation");
    check_banks(b.gate_up, b.down, input.size(1), input.size(1));
    const auto* gate = b.gate_up[0].representation<metal::ExpertBank>();
    const auto* down = b.down.representation<metal::ExpertBank>();
    tensor::Tensor result;
    if (gate || down || (b.gate_up.size() == 2 && b.gate_up[1].representation<metal::ExpertBank>())) {
        const auto* up = b.gate_up.size() == 2 ? b.gate_up[1].representation<metal::ExpertBank>() : nullptr;
        const bool combined = b.gate_up.size() == 1 && gate && gate->role() == metal::ExpertRole::gate_up;
        if (!gate || !down || down->role() != metal::ExpertRole::down || gate->layer() != down->layer() ||
            gate->cache() != down->cache() ||
            (!combined && (!up || gate->role() != metal::ExpertRole::gate || up->role() != metal::ExpertRole::up ||
                           gate->layer() != up->layer() || gate->cache() != up->cache())))
            throw std::invalid_argument("incompatible Metal cached expert banks");
        const auto& ids = metal::as_array(b.ids);
        const auto& weights = metal::as_array(route_weights);
        auto value = std::visit(
            [&](const auto& cache) -> mx::array {
                using Cache = typename std::decay_t<decltype(cache)>::element_type;
                if constexpr (std::is_same_v<Cache, metal::MlxTqExpertCache>) {
                    return cache->apply_ffn(gate->layer(), metal::as_array(input), ids, weights,
                                            static_cast<float>(spec.swiglu_limit), false);
                } else {
                    if (spec.unique_per_token || (metal::is_topk_ids(b.ids, b.down.size(0)) &&
                                                  dynamic_cast<const metal::MlxAffineExpertCache*>(cache.get())))
                        return cache->apply_unique_ffn(gate->layer(), metal::as_array(input), ids, weights,
                                                       static_cast<float>(spec.swiglu_limit));
                    return cache->apply_ffn(gate->layer(), metal::as_array(input), ids, weights, nullptr,
                                            static_cast<float>(spec.swiglu_limit));
                }
            },
            gate->cache());
        result = metal::tensor(std::move(value));
    } else {
        if (b.down.is_encoded() || std::any_of(b.gate_up.begin(), b.gate_up.end(),
                                               [](const tensor::Tensor& bank) { return bank.is_encoded(); }))
            throw std::invalid_argument("unsupported Metal expert bank representation");
        const auto& ids = metal::as_array(b.ids);
        auto gate_values = dense_projection(metal::as_array(input), b.gate_up[0], ids, false);
        auto hidden = b.gate_up.size() == 1
                          ? (spec.swiglu_limit > 0 ? metal::moe_limited_swiglu_split(gate_values, spec.swiglu_limit)
                                                   : metal::moe_swiglu_split(gate_values))
                          : ([&] {
                                auto up = dense_projection(metal::as_array(input), b.gate_up[1], ids, false);
                                return spec.swiglu_limit > 0
                                           ? metal::moe_limited_swiglu_pair(gate_values, up, spec.swiglu_limit)
                                           : metal::moe_swiglu_pair(gate_values, up);
                            })();
        auto pairs = dense_projection(hidden, b.down, ids, true);
        result = metal::tensor(metal::moe_weighted_reduce(pairs, metal::as_array(route_weights)));
    }
    return {cast(result, input.scalar_type()), true};
}

tensor::Tensor Ffn::combine(const RoutedExperts& experts, const tensor::Tensor& route_weights,
                            const tensor::Tensor& shared, const tensor::Tensor& shared_logits) {
    auto values = experts.reduced
                      ? metal::as_array(experts.values)
                      : metal::moe_weighted_reduce(metal::as_array(experts.values), metal::as_array(route_weights));
    if (!shared)
        return metal::tensor(std::move(values));
    if (!shared_logits)
        return metal::tensor(values + metal::as_array(shared));
    if (shared.dim() != 2 || shared.size(0) != experts.values.size(0) || shared.size(1) != experts.values.size(-1) ||
        shared_logits.dim() != 2 || shared_logits.size(0) != shared.size(0) || shared_logits.size(1) != 1 ||
        shared_logits.scalar_type() != tensor::kFloat32)
        throw std::invalid_argument("Metal shared expert combination geometry mismatch");
    return metal::tensor(metal::moe_add_shared_gate(values, metal::as_array(shared), metal::as_array(shared_logits)));
}

tensor::Tensor Ffn::routed_shared(const tensor::Tensor& input, const tensor::Tensor& route_weights,
                                  weights::ExpertBatch& batch, std::span<const tensor::Tensor> shared_gate_up,
                                  const tensor::Tensor& shared_down, const tensor::Tensor& gate_input,
                                  const tensor::Tensor& gate_weight, const ExpertSpec& spec,
                                  std::int64_t projection_rows) {
    if (!batch.impl_ || !input || !gate_input || !gate_weight || input.dim() != 2 || gate_input.dim() != 2 ||
        gate_input.size(0) != input.size(0) || gate_input.size(1) != input.size(1) || shared_gate_up.size() != 2 ||
        !shared_gate_up[0] || !shared_gate_up[1] || !shared_down || gate_weight.dim() != 2 ||
        gate_weight.size(0) != 1 || gate_weight.size(1) != input.size(1) ||
        spec.activation != MlpActivation::silu_gated)
        throw std::invalid_argument("invalid Metal routed shared FFN arguments");
    const auto& b = *batch.impl_;
    const auto cache_rows = paged_mfe_or_limited_tq(b.gate_up, b.down) ? 1 : 0;
    auto run = [&](const tensor::Tensor& part, const tensor::Tensor& part_gate_input, weights::ExpertBatch& part_batch,
                   const tensor::Tensor& part_weights) {
        auto shared = shared_ffn(shared_gate_up, shared_down, part, projection_rows, spec.swiglu_limit);
        auto logits = Ffn::project(part_gate_input, gate_weight, projection_rows);
        auto experts = Ffn::routed(part, part_weights, part_batch, spec);
        return Ffn::combine(experts, part_weights, shared, cast(logits, tensor::kFloat32));
    };
    if (cache_rows == 0 || input.size(0) <= 1)
        return run(input, gate_input, batch, route_weights);

    std::vector<tensor::Tensor> output;
    output.reserve(static_cast<std::size_t>((input.size(0) + cache_rows - 1) / cache_rows));
    for (std::int64_t start = 0; start < input.size(0); start += cache_rows) {
        const auto end = std::min(start + cache_rows, input.size(0));
        auto part_input = slice(input, 0, start, end);
        auto part_gate = slice(gate_input, 0, start, end);
        auto part_weights = slice(route_weights, 0, start, end);
        auto part_ids = slice(b.ids, 0, start, end);
        weights::ExpertBatch part_batch(b.gate_up, b.down, part_ids, b.row_offset + start, b.row_total,
                                        spec.activation);
        output.push_back(run(part_input, part_gate, part_batch, part_weights));
    }
    return cat(output, 0);
}

} // namespace tyloi::ops
