#include "prefill.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/routed_prefill.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/executor/residency/image_provider.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"

namespace tyloi::cuda {

DenseTensor project_prefill_experts(std::span<const Tensor> gate_up, const Tensor& down,
                                    const weights::ExpertRows& rows, const DenseTensor& input,
                                    const std::function<DenseTensor(const DenseTensor&, const DenseTensor&)>& activate,
                                    std::optional<double> fused_swiglu) {
    if (gate_up.empty() || gate_up.size() > 2 || rows.tokens <= 32 || rows.groups.empty() ||
        rows.device_ids.defined() || input.dim() != 2 || input.size(0) != rows.tokens || !activate || !down)
        return {};
    const auto* g = gate_up[0].representation<GgmlExpertBank>();
    const auto* u = gate_up.size() == 2 ? gate_up[1].representation<GgmlExpertBank>() : nullptr;
    const auto* d = down.representation<GgmlExpertBank>();
    if (g && d && (gate_up.size() == 1 || (u && fused_swiglu))) {
        auto result =
            gate_up.size() == 1
                ? gguf::project_prefill_moe(*g, *d, rows, input,
                                            [&](const DenseTensor& values) { return activate(values, {}); })
                : gguf::project_prefill_moe(*g, *u, *d, rows, input, *fused_swiglu > 0 ? fused_swiglu : std::nullopt);
        if (result.defined())
            return result;
    }
    std::array<const weights::RoutedExpertBank*, 3> storage{};
    std::array<ExpertPrefillOperator, 3> arithmetic;
    const auto roles = gate_up.size() + 1;
    const auto input_type = input.scalar_type();
    if (input_type != kFloat16)
        return {};
    for (std::size_t role = 0; role < roles; ++role) {
        const auto& weight = role == gate_up.size() ? down : gate_up[role];
        storage[role] = weights::expert_images(weight, input.device());
        arithmetic[role] = expert_prefill_operator(weight, input.device());
        // This shared wave and its activation callback use input-typed buffers.
        // A typed output needs the per-role projector's own buffers and rounding.
        if (!storage[role] || !arithmetic[role].project || arithmetic[role].result_type(input_type) != input_type)
            return {};
    }
    auto result = cuda::empty({rows.tokens * rows.routes, down.size(1)}, input.options());
    std::vector<DenseTensor> hidden;
    weights::ExpertRows compact{};
    DenseTensor compact_input, destinations, compact_hidden;
    std::array<bool, 3> grouped{};
    auto& profiler = Executor::current().profiler();
    const auto order = routed_prefill_order(rows.groups);
    const auto add = engine::prefill_budget_add;
    const auto mul = engine::prefill_budget_mul;
    const auto scratch = [&](std::size_t tokens) {
        std::array<std::size_t, 3> single_work{}, grouped_work{};
        for (std::size_t role = 0; role < roles; ++role) {
            const auto& op = arithmetic[role];
            const auto batch = op.grouped_scratch ? op.grouped_scratch(tokens, input.scalar_type()) : std::nullopt;
            grouped[role] = batch.has_value();
            single_work[role] = op.scratch_bytes(tokens, input.scalar_type(), rows.tokens);
            grouped_work[role] = batch.value_or(0);
        }
        const auto bytes = [&](std::size_t width) { return mul(mul(tokens, width), input.element_size()); };
        const bool pack = std::ranges::any_of(grouped, [](bool batch) { return batch; });
        const auto input_bytes = bytes(input.size(1));
        const auto hidden_bytes = bytes(down.size(2));
        const auto gate_bytes = bytes(gate_up.front().size(1));
        const auto up_bytes = gate_up.size() == 2 ? bytes(gate_up.back().size(1)) : 0;
        const auto role_work = [&](std::size_t role, std::size_t temporary) {
            return std::max(add(single_work[role], temporary), grouped_work[role]);
        };
        // A single-expert fallback writes into a compact output which is
        // already allocated. The temporary projection result remains live until copied.
        const auto gate_work =
            std::max(role_work(0, pack ? gate_bytes : 0), gate_up.size() == 2 ? role_work(1, pack ? up_bytes : 0) : 0);
        const auto projection_peak =
            add(add(input_bytes, add(gate_bytes, up_bytes)), add(gate_work, pack ? 0 : hidden_bytes));
        // A joined projection may expose noncontiguous gate/up halves. Their
        // contiguous copies are live during activation, after projection scratch ends.
        const auto activation_peak = add(add(gate_bytes, up_bytes), add(add(hidden_bytes, pack ? 0 : input_bytes),
                                                                        gate_up.size() == 1 ? gate_bytes : 0));
        const auto down_peak = add(add(bytes(down.size(1)), hidden_bytes), role_work(roles - 1, 0));
        const auto plan = pack ? mul(tokens, 3 * sizeof(std::int64_t)) : 0;
        return add(plan, std::max({projection_peak, activation_peak, down_peak}));
    };
    const auto prepare = [&](const RoutedPrefillWave& wave) {
        hidden.resize(wave.indices.size());
        if (wave.indices.size() < 2 || std::ranges::none_of(grouped, [](bool batch) { return batch; }))
            return;
        std::vector<DenseTensor> inputs, slots;
        compact.routes = 1;
        compact.experts = rows.experts;
        for (const auto index : wave.indices) {
            const auto& group = rows.groups[index];
            compact.groups.push_back({group.expert, compact.tokens, group.count});
            compact.tokens += group.count;
            inputs.push_back(rows.indices().inputs.narrow(0, group.begin, group.count));
            slots.push_back(rows.indices().slots.narrow(0, group.begin, group.count));
        }
        compact.grouped.inputs = compact.grouped.slots = cuda::arange(compact.tokens, rows.indices().slots.options());
        compact_input = input.index_select(0, cuda::cat(inputs, 0));
        destinations = cuda::cat(slots, 0);
    };
    const auto project_grouped = [&](std::size_t role, const RoutedPrefillWave& wave,
                                     const weights::RoutedImages& images, const DenseTensor& source,
                                     std::int64_t width) {
        if (!grouped[role])
            return DenseTensor{};
        auto output = cuda::empty({compact.tokens, width}, source.options());
        std::optional<CudaProfiler::Range> profile;
        if (profiler.enabled)
            profile.emplace(profiler, "moe.prefill.grouped_projection");
        if (!arithmetic[role].routed(images.images, wave.experts, compact, 0, source, output, true))
            return DenseTensor{};
        if (profile)
            profile->finish();
        return output;
    };
    const auto run_gate_up = [&](const RoutedPrefillWave& wave, std::span<weights::RoutedImages> images) {
        std::optional<CudaProfiler::Range> profile;
        if (profiler.enabled)
            profile.emplace(profiler, "moe.prefill.wave");
        if (compact_input.defined()) {
            const auto project = [&](std::size_t role) {
                const auto width = gate_up[role].size(1);
                auto output = project_grouped(role, wave, images[role], compact_input, width);
                if (output.defined())
                    return output;
                output = cuda::empty({compact.tokens, width}, compact_input.options());
                for (std::size_t i = 0; i < wave.indices.size(); ++i) {
                    const auto& group = compact.groups[i];
                    auto value = arithmetic[role].project(group.expert, images[role].images[i],
                                                          compact_input.narrow(0, group.begin, group.count));
                    output.narrow(0, group.begin, group.count).copy_(value);
                }
                return output;
            };
            auto left = project(0);
            auto right = gate_up.size() == 2 ? project(1) : DenseTensor{};
            compact_input = {};
            compact_hidden = activate(left, right);
        } else {
            for (std::size_t i = 0; i < wave.indices.size(); ++i) {
                const auto& group = rows.groups[wave.indices[i]];
                auto selected = input.index_select(0, rows.indices().inputs.narrow(0, group.begin, group.count));
                auto left = arithmetic[0].project(group.expert, images[0].images[i], selected);
                auto right = gate_up.size() == 2 ? arithmetic[1].project(group.expert, images[1].images[i], selected)
                                                 : DenseTensor{};
                hidden[i] = activate(left, right);
            }
        }
        if (profile)
            profile->finish();
    };
    const auto run_down = [&](const RoutedPrefillWave& wave, const weights::RoutedImages& images) {
        auto output = compact_hidden.defined() ? project_grouped(roles - 1, wave, images, compact_hidden, down.size(1))
                                               : DenseTensor{};
        if (output.defined()) {
            result.index_copy_(0, destinations, output);
        } else {
            for (std::size_t i = 0; i < wave.indices.size(); ++i) {
                const auto& group = rows.groups[wave.indices[i]];
                const auto& local = compact_hidden.defined() ? compact.groups[i] : group;
                auto source = compact_hidden.defined() ? compact_hidden.narrow(0, local.begin, local.count)
                                                       : std::move(hidden[i]);
                auto value = arithmetic[roles - 1].project(group.expert, images.images[i], source);
                result.index_copy_(0, rows.indices().slots.narrow(0, group.begin, group.count), value);
            }
        }
        compact_hidden = {};
        compact = {};
        destinations = {};
    };
    RoutedPrefillStats stats;
    if (!run_routed_prefill(std::span{storage}.first(roles), rows, order, input.options(), {}, scratch, prepare,
                            run_gate_up, run_down, stats))
        return {};
    if (cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
        static std::atomic<bool> reported{false};
        if (!reported.exchange(true))
            std::fprintf(stderr,
                         "native_routed_moe_prefill decoded_gemm=1 overlap_down=1 upload_waves=%zu arenas=%zu "
                         "wave_experts=%zu\n",
                         stats.waves, stats.buffers, stats.capacity);
    }
    return result.reshape({rows.tokens, rows.routes, down.size(1)});
}

} // namespace tyloi::cuda
