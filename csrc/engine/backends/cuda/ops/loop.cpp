#include "engine/ops/loop.h"
#include "engine/backends/cuda/kernels/inkling2/loop_mixing.h"
#include "engine/backends/cuda/kernels/inkling2/attention.h"
#include "engine/backends/cuda/kernels/attention/relative.h"
#include "engine/backends/cuda/kernels/projection/low_rank_blend.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/backends/cuda/ops/attention/kv/cache.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"

namespace tyloi::ops {
namespace gpu = tyloi::cuda;
Tensor depth_mix(std::span<const Tensor> bank, const Tensor& current, const Tensor& query, double epsilon) {
    std::vector<DenseTensor> values;
    for (const auto& v : bank)
        values.push_back(v.dense());
    return gpu::inkling2::residual_depth_mix(values, current.dense(), query.dense(), epsilon);
}
Tensor loop_blend(const Tensor& current, const Tensor& message, const Tensor& gain, const Tensor& forget) {
    return gpu::inkling2::blend_loop_message(current.dense(), message.dense(), gain.dense(), forget.dense());
}
Tensor loop_clip(const Tensor& input, const Tensor& weight, double limit, bool clip) {
    return gpu::inkling2::normalize_loop_attention_projection(input.dense(), weight ? weight.dense() : DenseTensor{},
                                                              limit, clip);
}
Tensor loop_position_scale(const Tensor& input, const Tensor& positions, double floor, double alpha) {
    auto scale = 1.0 + gpu::log(gpu::clamp_min((positions.dense().to(kFloat32) + 1.0) / floor, 1.0)) * alpha;
    return input.dense() * scale.reshape({-1, input.size(1), 1, 1});
}
Tensor residual_convolution(std::span<Tensor* const> histories, const Tensor& input, const Tensor& weight,
                            const Tensor& dynamic) {
    std::vector<DenseTensor*> states;
    for (auto* h : histories)
        states.push_back(&h->dense());
    const auto taps = dynamic ? dynamic.dense() : DenseTensor{};
    if (states.size() == 1)
        return gpu::inkling2::residual_short_convolution(*states[0], input.dense(), weight.dense(), taps);
    return gpu::inkling2::residual_short_convolution(states, input.dense(), weight.dense(), taps);
}
void retain_convolution(Tensor& history, const Tensor& previous, const Tensor& input, std::int64_t retained) {
    auto count = gpu::full({1}, retained, TensorOptions{}.device(input.device()).dtype(kInt64));
    gpu::inkling2::retain_convolution_prefix(history.dense(), previous.dense(), input.dense(), count);
}
Tensor relative_attention(const Tensor& query, const Tensor& key, const Tensor& value, const Tensor& lengths,
                          const Tensor& bias, const Tensor& sinks, std::span<const RelativeCache> caches,
                          std::span<const RelativeCache> staged, std::span<const std::int64_t> cursors,
                          const Tensor& cache_positions) {
    std::vector<gpu::attention::RelativeCache> targets, backing;
    for (const auto& c : caches)
        targets.push_back({c.key.dense(), c.value.dense(), int(c.window)});
    for (const auto& c : staged)
        backing.push_back({c.key.dense(), c.value.dense(), int(c.window)});
    if (targets.size() == 1 && backing.empty()) {
        if (caches.front().view && caches.front().key.is_cuda() && caches.front().key.scalar_type() == kFloat16)
            gpu::ops::append_kv(*caches.front().view, key.dense(), value.dense(), cache_positions.dense(),
                                cursors.front(), false);
        else
            gpu::attention::append_relative_kv(key.dense(), value.dense(), lengths.dense(), targets[0]);
        return gpu::attention::relative_attention(query.dense(), targets[0].key, targets[0].value, lengths.dense(),
                                                  bias.dense(), sinks.dense(), targets[0].window);
    }
    return gpu::attention::relative_decode(query.dense(), key.dense(), value.dense(), lengths.dense(), bias.dense(),
                                           sinks.dense(), targets, backing);
}
Tensor relative_attention_project(const Tensor& attended, const Tensor& gate, const Tensor& weight) {
    auto gated = gpu::attention::apply_attention_gate(attended.dense(), gate.dense());
    if (!gated.defined()) {
        auto flat = attended.dense().transpose(1, 2).reshape({attended.size(0), attended.size(2), -1}).contiguous();
        gated = flat * gpu::sigmoid(gate.dense());
    }
    return gpu::ops::project(gated, weight);
}
Tensor situ(const Tensor& input, double beta, double linear_beta) {
    return gpu::inkling2::situ_gate_up(input.dense(), beta, linear_beta);
}
std::vector<Tensor> loop_controls(std::span<const LoopControl> controls, double epsilon) {
    std::vector<gpu::projection::LowRankBlend> weights;
    for (const auto& c : controls)
        weights.push_back({c.current.dense(), c.message.dense(), c.down, c.gain, c.forget});
    auto combined = gpu::projection::grouped_low_rank_blend(weights, epsilon);
    std::vector<Tensor> result;
    for (std::size_t i = 0; i < controls.size(); ++i) {
        if (combined.defined()) {
            result.push_back(combined.select(0, i));
            continue;
        }
        const auto& c = controls[i];
        auto joined = rms_norm_concat_pair_cuda(c.current.dense(), c.message.dense(), c.unit.dense(), epsilon);
        const std::array group{c.gain, c.forget};
        auto projected = gpu::ops::project_group(gpu::ops::project(joined, c.down), group);
        result.push_back(gpu::inkling2::blend_loop_message(c.current.dense(), c.message.dense(),
                                                           projected[0].to(kFloat32), projected[1].to(kFloat32)));
    }
    return result;
}
RoutedExperts situ_experts(const Tensor& input, const Tensor& ids, const Tensor& coefficients, const Tensor& gate_up,
                           const Tensor& down, double beta, double linear_beta, std::int64_t offset, std::int64_t total,
                           std::int64_t visit, std::int64_t visits) {
    const auto& flat = input.dense();
    const auto activate = [&](const DenseTensor& projected) {
        return gpu::inkling2::situ_gate_up(projected.contiguous(), beta, linear_beta);
    };
    auto pairs = routed_graph_pairs({&gate_up, 1}, down, ids.dense(), flat,
                                    [&](const DenseTensor& gate, const DenseTensor&) { return activate(gate); },
                                    int(offset), int(total), visit, visits, {float(beta), float(linear_beta)});
    if (pairs.defined())
        return {pairs, false};
    const auto direct = gpu::supports_resident_expert_routes({&gate_up, 1}, down, ids.dense());
    auto rows = weights::group_expert_rows(ids.dense(), gate_up.size(0), direct);
    pairs = routed_prefill_pairs(gate_up, down, rows, flat, activate);
    if (!pairs.defined()) {
        auto project = gpu::Executor::current().projector(gpu::Executor::current_ffn());
        auto hidden = activate(project.run(gate_up, flat, rows));
        pairs = project.run(down, std::move(hidden), rows).contiguous();
    }
    weights::observe_expert_routes({&gate_up, 1}, down, input.device(), rows.host_ids, int(offset), int(total), false,
                                   visit, visits);
    return {pairs, false};
}
std::optional<Tensor> routed_residual_convolution(std::span<Tensor* const> histories, const Tensor& pairs,
                                                  const Tensor& coefficients, const Tensor& weight,
                                                  const Tensor& residual) {
    std::vector<DenseTensor*> states;
    for (auto* h : histories)
        states.push_back(&h->dense());
    auto result = gpu::inkling2::routed_short_convolution_step(states, pairs.dense(), coefficients.dense(),
                                                               weight.dense(), residual.dense());
    if (result.defined())
        return Tensor(result);
    return std::nullopt;
}
std::array<Tensor, 4> normalize_loop_projections(std::span<const LoopProjectionNormalization> inputs,
                                                 const Tensor& positions, double position_floor,
                                                 double position_alpha) {
    std::vector<gpu::attention::ProjectionNormalization> rows;
    for (const auto& p : inputs)
        rows.push_back({p.input.dense(), p.weight ? p.weight.dense() : DenseTensor{}, float(p.limit), p.clip,
                        p.head_major_half, p.position_scale});
    const auto native =
        gpu::attention::normalize_attention_projections(rows, positions.dense(), position_floor, position_alpha);
    if (native[0].defined())
        return {Tensor(native[0]), Tensor(native[1]), Tensor(native[2]), Tensor(native[3])};
    if (inputs.size() != 4)
        throw std::invalid_argument("loop attention requires four projections");
    std::array<Tensor, 4> result;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& p = inputs[i];
        auto value = loop_clip(p.input, p.weight, p.limit, p.clip);
        if (p.position_scale)
            value = loop_position_scale(value, positions, position_floor, position_alpha);
        result[i] = p.head_major_half ? contiguous(transpose(cast(value, kFloat16), 1, 2)) : value;
    }
    return result;
}
} // namespace tyloi::ops
