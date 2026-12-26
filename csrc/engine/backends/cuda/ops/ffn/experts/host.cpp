#include "host.h"
#include "components/error.h"

#include "engine/backends/cpu/executor/expert_pool.h"
#include "engine/backends/cpu/ops/activation.h"
#include "engine/backends/cuda/executor/graph/routed.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"
#include "engine/weights/cache/routed_cache.h"
#include "engine/backends/cuda/kernels/moe/raw.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <cuda_fp16.h>

namespace tyloi::cuda {
namespace {

std::size_t host_workspace_add(std::size_t a, std::size_t b) {
    return a > std::numeric_limits<std::size_t>::max() - b ? std::numeric_limits<std::size_t>::max() : a + b;
}
std::size_t host_workspace_mul(std::size_t a, std::size_t b) {
    return b && a > std::numeric_limits<std::size_t>::max() / b ? std::numeric_limits<std::size_t>::max() : a * b;
}

} // namespace

std::size_t HostExpertMath::Plan::workspace_bytes(std::size_t rows, std::size_t routes) const {
    const auto pairs = host_workspace_mul(rows, routes);
    const auto output = std::size_t(projections[count - 1].outputs);
    const auto input = std::size_t(projections[0].columns);
    auto bytes = host_workspace_mul(
        host_workspace_add(host_workspace_mul(rows, input), host_workspace_mul(pairs, output)), sizeof(float));
    bytes = host_workspace_add(bytes, host_workspace_mul(rows, host_workspace_mul(host_workspace_add(routes, 31) / 32,
                                                                                  sizeof(std::uint32_t))));
    bytes = host_workspace_add(
        bytes, host_workspace_mul(
                   pairs, host_workspace_add(
                              sizeof(int), host_workspace_mul(host_workspace_add(host_workspace_mul(width, 3), output),
                                                              sizeof(float)))));
    for (std::size_t role = 0; role < count; ++role) {
        if (role == 1 && count == 3 && shared_input)
            continue;
        if (const auto& size = projections[role].workspace_bytes)
            bytes = host_workspace_add(bytes, size(role + 1 == count ? pairs : rows, pairs));
    }
    return bytes;
}

std::optional<HostExpertMath::Plan> HostExpertMath::plan(std::span<const Tensor> weights, ScalarType input,
                                                         HostExpertActivation activation) {
    // The current public route exporter preserves F16 input as FP32 values.
    // A caller-provided activation callback alone is not a host math contract.
    const bool supported_activation = activation.rounding == HostExpertRounding::staged_f16
                                          ? activation.expression == SwiGluExpression::sigmoid_product
                                          : activation.expression == SwiGluExpression::silu_product;
    if (weights.size() < 2 || weights.size() > 3 || input != kFloat16 ||
        activation.kind != ::tyloi::ops::MlpActivation::silu_gated || !supported_activation ||
        !std::isfinite(activation.limit) || activation.limit < 0)
        return std::nullopt;
    Plan result;
    result.activation = activation;
    result.count = weights.size();
    for (std::size_t role = 0; role < weights.size(); ++role) {
        result.weights[role] = weights[role];
        result.projections[role] =
            host_expert_projection(weights[role], role + 1 == weights.size(), activation.projection);
        if (!result.projections[role])
            return std::nullopt;
    }
    const auto& down = result.projections[weights.size() - 1];
    result.width = down.columns;
    result.half_activation = result.projections[0].half_output;
    // The available export/activation pair preserves F16 operands. It does
    // not silently round a future F32 projection capability to F16.
    if (!result.half_activation || (weights.size() == 3 && !result.projections[1].half_output))
        return std::nullopt;
    if (result.width > INT_MAX / 2 || result.projections[0].outputs != result.width * (weights.size() == 2 ? 2 : 1))
        return std::nullopt;
    if (weights.size() == 3) {
        if (result.projections[1].columns != result.projections[0].columns ||
            result.projections[1].outputs != result.width)
            return std::nullopt;
        result.shared_input = result.projections[0].shares_input && result.projections[0].shares_input(weights[1]);
    }
    return result;
}

struct HostExpertMath::Impl {
    struct Job {
        std::array<std::shared_ptr<const std::byte>, 3> images;
        std::array<HostProjectionRows, 3> rows;
        std::vector<int> pairs;
        std::int64_t expert = -1;
        std::size_t pageable_bytes = 0;
        int count = 0, offset = 0;
    };

    Plan plan;
    std::array<const weights::RoutedExpertBank*, 3> banks{};
    std::vector<Job> jobs;
    std::vector<int> source_rows;
    std::array<HostProjectionInput, 3> inputs;
    DenseTensor gate_up, hidden, values;

    void clear_jobs() noexcept { jobs.clear(); }

    static DenseTensor image_view(const std::shared_ptr<const std::byte>& owner, std::size_t bytes) {
        if (!owner || bytes > std::size_t(INT64_MAX))
            throw std::invalid_argument("invalid retained host expert image");
        auto view = cuda::from_blob(const_cast<std::byte*>(owner.get()), {std::int64_t(bytes)},
                                    TensorOptions{}.device(kCPU).dtype(kUInt8));
        view.storage()->owner = std::const_pointer_cast<std::byte>(owner);
        return view;
    }

    static void resize(DenseTensor& value, int rows, int columns) {
        if (!value.defined() || value.size(0) < rows || value.size(1) != columns)
            value = cuda::zeros({rows, columns}, TensorOptions{}.device(kCPU).dtype(kFloat32));
    }
};

HostExpertMath::HostExpertMath(RoutedHostBuffers& output, weights::RoutedBanks banks, Plan plan)
    : RoutedHostWork(output), data_(std::make_unique<Impl>()) {
    if (plan.count < 2 || plan.count > 3 || banks.size() != plan.count || !banks[0] || !banks[0]->cache ||
        buffers.input.size(1) != plan.projections[0].columns ||
        buffers.values.size(1) != plan.projections[plan.count - 1].outputs)
        throw std::invalid_argument("host expert bank geometry differs");
    for (std::size_t role = 0; role < banks.size(); ++role) {
        if (!banks[role] || banks[role]->cache != banks[0]->cache || banks[role]->experts != banks[0]->experts)
            throw std::invalid_argument("host expert banks must share cache and expert identities");
        data_->banks[role] = banks[role];
    }
    data_->plan = std::move(plan);
    for (std::size_t role = 0; role < data_->plan.count; ++role) {
        data_->inputs[role].capacity_rows =
            std::size_t(role + 1 == data_->plan.count ? buffers.values.size(0) : buffers.input.size(0));
        data_->inputs[role].capacity_selected = std::size_t(buffers.values.size(0));
    }
}

HostExpertMath::~HostExpertMath() = default;

namespace {
struct HostGraphPlan {
    HostExpertMath::Plan math;
    std::optional<double> fraction;
};

std::optional<HostGraphPlan> prepare_host_graph(std::span<const Tensor> projections, weights::RoutedBanks banks,
                                                std::int64_t rows, ScalarType dtype, HostExpertActivation activation) {
    if (banks.empty() || !banks.front() || !banks.front()->cache ||
        std::ranges::any_of(banks, [&](auto* bank) { return !bank || bank->cache != banks.front()->cache; }) ||
        std::ranges::all_of(banks, [](auto* bank) { return bank->resident_addresses.defined(); }))
        return std::nullopt;
    const auto fraction = options::ram_pcie_fraction();
    if (fraction.value_or(0.0) >= 1)
        return std::nullopt;
    auto math = HostExpertMath::plan(projections, dtype, activation);
    if (!math || math->projections[0].columns <= 0 || rows <= 0 || rows > INT_MAX / math->projections[0].columns)
        return std::nullopt;
    return HostGraphPlan{std::move(*math), fraction};
}
} // namespace

void HostExpertMath::graph_requirements(std::span<const Tensor> projections, Device device, std::int64_t rows,
                                        std::int64_t routes, std::size_t tiles, bool overlap,
                                        HostExpertActivation activation, RoutedGraphRequirements& result) {
    std::array<const weights::RoutedExpertBank*, 3> banks{};
    if (!overlap || projections.size() < 2 || projections.size() > banks.size())
        return;
    for (std::size_t role = 0; role < projections.size(); ++role)
        banks[role] = weights::expert_images(projections[role], device);
    const auto selected = std::span{banks}.first(projections.size());
    const auto prepared = prepare_host_graph(projections, selected, rows, kFloat16, activation);
    if (!prepared)
        return;
    const auto placement_words = host_workspace_add(1, host_workspace_mul(rows, host_workspace_add(routes, 31) / 32));
    result.add(device, host_workspace_mul(placement_words, sizeof(std::uint32_t)), tiles);
    result.add(Device(kCPU), host_workspace_add(prepared->math.workspace_bytes(rows, routes), sizeof(std::uint32_t)),
               tiles);
    const auto input = std::size_t(prepared->math.projections[0].columns);
    const auto output = std::size_t(prepared->math.projections[prepared->math.count - 1].outputs);
    const auto pinned = host_workspace_add(
        host_workspace_mul(host_workspace_add(host_workspace_mul(rows, input),
                                              host_workspace_mul(host_workspace_mul(rows, routes), output)),
                           sizeof(float)),
        host_workspace_mul(placement_words, sizeof(std::uint32_t)));
    add_graph_pinned_growth(&result.pinned_growth, device, pinned, tiles);
    std::vector<std::pair<Device, std::size_t>> old_pinned, new_pinned;
    const auto existing = DecodeWindow::fixed_growth(device, false, false, 2, &old_pinned);
    for (const auto& [target, bytes] : DecodeWindow::fixed_growth(device, false, false, 3, &new_pinned)) {
        const auto before = std::ranges::find_if(existing, [&](const auto& entry) { return entry.first == target; });
        const auto base = before == existing.end() ? 0 : before->second;
        if (bytes > base)
            result.add(target, bytes - base, tiles);
    }
    for (const auto& [target, bytes] : new_pinned) {
        const auto before = std::ranges::find(old_pinned, target, &std::pair<Device, std::size_t>::first);
        const auto base = before == old_pinned.end() ? 0 : before->second;
        if (bytes > base)
            add_graph_pinned_growth(&result.pinned_growth, target, bytes - base, tiles);
    }
}

void HostExpertMath::attach(RoutedGraphStage& stage, DecodeWindow& window, const DenseTensor& input,
                            HostExpertActivation activation) {
    if (!stage.uses_staging() || !stage.resident_table || !input.is_contiguous() || input.numel() > INT_MAX)
        return;
    const auto banks = std::span{stage.banks}.first(stage.count);
    auto prepared = prepare_host_graph(std::span{stage.projections}.first(stage.count), banks, stage.host_ids.size(0),
                                       input.scalar_type(), activation);
    if (!prepared)
        return;
    try {
        auto& buffers = stage.replay->host_buffers(
            input.device(), static_cast<int>(stage.host_ids.size(0)), static_cast<int>(stage.host_ids.size(1)),
            static_cast<int>(input.size(-1)), prepared->math.projections[prepared->math.count - 1].outputs);
        auto work = std::make_unique<HostExpertMath>(buffers, banks, std::move(prepared->math));
        auto ready = window.signal();
        stage.cpu_experts = std::move(work);
        stage.cpu_ready = std::move(ready);
        stage.pcie_fraction = prepared->fraction;
    } catch (const ResourceExhausted&) {
        if (prepared->fraction)
            throw;
    }
}

void HostExpertMath::publish_routes(RoutedGraphStage& stage, const DenseTensor& ids, const DenseTensor* input,
                                    const std::function<void()>& publish_indexed) {
    const auto* host = stage.cpu_experts ? &stage.cpu_experts->buffers : nullptr;
    if (host && !input)
        throw std::logic_error("routed host math has no input to publish");
    const auto exported = host ? stage.cpu_experts->prepare_input_export(*input) : DenseTensor{};
    if (exported.defined() && cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
        static std::atomic_flag reported{};
        if (!reported.test_and_set(std::memory_order_relaxed))
            std::fprintf(stderr, "native_routed_prepare_input actual_match=1 shared_host_export=1\n");
    }
    // Warmup must reserve the same prepared input as capture. Host consumers
    // run only during replay, but their input preparation owns graph scratch.
    const bool copy_input = stage.capturing && host && !exported.defined();
    if (publish_indexed && stage.capturing && stage.resident_table && !copy_input &&
        (ids.scalar_type() == kInt32 || ids.scalar_type() == kInt64) && ids.is_contiguous() && ids.numel() <= 1024) {
        publish_indexed();
        return;
    }
    stage.publish_routes(ids, copy_input ? input->data_ptr() : nullptr, copy_input ? host->mapped_input : nullptr,
                         copy_input ? static_cast<int>(input->numel()) : 0);
}

const RoutedHostBuffers* HostExpertMath::join(const RoutedGraphStage& stage, cudaStream_t stream) {
    if (!stage.capturing || !stage.cpu_experts)
        return nullptr;
    stage.join_host(stream);
    return &stage.cpu_experts->buffers;
}

void HostExpertMath::merge(const RoutedGraphStage& stage, DenseTensor& pairs) {
    if (!stage.capturing || !stage.cpu_experts)
        return;
    (void)join(stage, current_stream(pairs.get_device()).stream());
    stage.cpu_experts->merge_pairs(pairs);
}

DenseTensor HostExpertMath::prepare_input_export(const DenseTensor& input) const {
    const auto& export_input = data_->plan.projections[0].export_input;
    return export_input ? export_input(input, buffers.mapped_input) : DenseTensor{};
}

void HostExpertMath::merge_pairs(DenseTensor& pairs) const {
    if (!pairs.defined() || !pairs.is_cuda() || !pairs.is_contiguous() || pairs.dim() != 3 ||
        pairs.size(0) != buffers.input.size(0) || pairs.size(1) != buffers.routes ||
        pairs.size(2) != buffers.values.size(1) || (pairs.scalar_type() != kFloat16 && pairs.scalar_type() != kFloat32))
        throw std::invalid_argument("host pair merge geometry differs");
    const auto stream = current_stream(pairs.get_device());
    pairs.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    moe_raw::merge_host_pairs(pairs.data_ptr(), buffers.mapped_values, buffers.joined_masks(), int(pairs.size(0)),
                              buffers.routes, int(pairs.size(2)),
                              pairs.scalar_type() == kFloat16 ? NumericType::f16 : NumericType::f32, stream.stream());
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
}

std::size_t HostExpertMath::select(std::span<const std::int64_t> ids, std::vector<std::int64_t>& missing,
                                   std::size_t quota, std::vector<std::vector<std::int64_t>>* slots) {
    if (ids.size() > std::size_t(INT_MAX) || ids.size() != std::size_t(buffers.values.size(0)))
        throw std::invalid_argument("host expert route geometry differs");
    auto& state = *data_;
    const auto banks = std::span{state.banks}.first(state.plan.count);
    try {
        buffers.partition(
            missing, quota, state.jobs,
            [&](auto expert) -> std::optional<Impl::Job> {
                for (std::size_t role = 0; role < state.plan.count; ++role)
                    if (!state.plan.projections[role].supports(expert))
                        return std::nullopt;
                Impl::Job job;
                job.expert = expert;
                job.images = banks[0]->cache->retain_ram_expert(banks, expert, job.pageable_bytes);
                if (!job.images[0])
                    return std::nullopt;
                for (std::size_t pair = 0; pair < ids.size(); ++pair)
                    if (ids[pair] == expert)
                        job.pairs.push_back(int(pair));
                job.count = int(job.pairs.size());
                if (!job.count)
                    return std::nullopt;
                return job;
            },
            slots);
    } catch (...) {
        state.clear_jobs();
        throw;
    }
    if (auto* profile = cuda::routed_replay_profile)
        for (const auto& job : state.jobs)
            for (const auto* bank : banks) {
                ++profile->cpu_selected_images;
                profile->cpu_selected_bytes += bank->bytes(job.expert);
            }
    return state.jobs.size();
}

void HostExpertMath::prepare_workspace() {
    auto& state = *data_;
    if (state.jobs.empty())
        return;
    try {
        const auto& plan = state.plan;
        const int capacity = int(buffers.values.size(0));
        Impl::resize(state.gate_up, capacity, 2 * plan.width);
        Impl::resize(state.hidden, capacity, plan.width);
        Impl::resize(state.values, capacity, plan.projections[plan.count - 1].outputs);
        state.source_rows.reserve(capacity);
        for (std::size_t role = 0; role < plan.count; ++role) {
            if (role == 1 && plan.count == 3 && plan.shared_input)
                continue;
            auto& input = state.inputs[role];
            input.capacity_rows = std::size_t(role + 1 == plan.count ? buffers.values.size(0) : buffers.input.size(0));
            input.capacity_selected = std::size_t(buffers.values.size(0));
            if (const auto& reserve = plan.projections[role].reserve_workspace)
                reserve(input);
        }
    } catch (...) {
        state.clear_jobs();
        throw;
    }
}

void HostExpertMath::run() {
    auto& state = *data_;
    if (state.jobs.empty())
        return;
    struct Retire {
        Impl& state;
        ~Retire() { state.clear_jobs(); }
    } retire{state};
    // Standalone callers retain the same lazy contract. Graph calls prepare
    // explicitly before phase publication, so this capacity check allocates
    // nothing inside the measured lane.
    prepare_workspace();
    const auto& plan = state.plan;
    const auto down = plan.count - 1;
    const int width = plan.width;
    const int output = plan.projections[down].outputs;
    const auto limit = float(std::min(plan.activation.limit, double(std::numeric_limits<float>::max())));
    state.source_rows.clear();
    for (auto& job : state.jobs) {
        job.offset = int(state.source_rows.size());
        for (const int pair : job.pairs)
            state.source_rows.push_back(pair / buffers.routes);
        for (std::size_t role = 0; role < plan.count; ++role) {
            const auto& projection = plan.projections[role];
            const auto& bind = projection.bind_retained ? projection.bind_retained : projection.bind;
            job.rows[role] = bind(job.expert, Impl::image_view(job.images[role], state.banks[role]->bytes(job.expert)));
        }
    }
    const int pairs = int(state.source_rows.size());
    // Input conversion and the actual expert math remain in the measured lane.
    plan.projections[0].prepare(buffers.input, state.source_rows, state.inputs[0]);
    if (plan.count == 3 && !plan.shared_input)
        plan.projections[1].prepare(buffers.input, state.source_rows, state.inputs[1]);

    const auto gate_up = [&](std::int64_t begin, std::int64_t end) {
        while (begin < end) {
            const auto& job = state.jobs[begin / width];
            const int first = int(begin % width);
            const int count = int(std::min<std::int64_t>({width - first, end - begin, 256}));
            auto* packed = state.gate_up.data_ptr<float>() + std::size_t(job.offset) * 2 * width;
            job.rows[0].run(state.inputs[0], job.offset, job.count, packed, 2 * width, first, first + count);
            if (plan.count == 3)
                job.rows[1].run(state.inputs[plan.shared_input ? 0 : 1], job.offset, job.count, packed + width,
                                2 * width, first, first + count);
            else
                job.rows[0].run(state.inputs[0], job.offset, job.count, packed, 2 * width, width + first,
                                width + first + count);
            for (int row = 0; row < job.count; ++row) {
                const auto* gate = packed + std::size_t(row) * 2 * width + first;
                const auto* up = gate + width;
                auto* hidden = state.hidden.data_ptr<float>() + std::size_t(job.offset + row) * width + first;
                if (plan.activation.rounding == HostExpertRounding::fused_f16)
                    cpu::swiglu_fused_f16(gate, up, hidden, count, limit);
                else
                    cpu::swiglu(gate, up, hidden, count, plan.half_activation, limit);
            }
            begin += count;
        }
    };
    const auto project_down = [&](std::int64_t begin, std::int64_t end) {
        while (begin < end) {
            const auto& job = state.jobs[begin / output];
            const int first = int(begin % output);
            const int count = int(std::min<std::int64_t>(output - first, end - begin));
            auto* values = state.values.data_ptr<float>() + std::size_t(job.offset) * output;
            job.rows[down].run(state.inputs[down], job.offset, job.count, values, output, first, first + count);
            for (int row = 0; row < job.count; ++row) {
                const auto* source = values + std::size_t(row) * output + first;
                auto* target = buffers.values.data_ptr<float>() + std::size_t(job.pairs[row]) * output + first;
                if (plan.projections[down].half_output) {
                    cpu::copy_f16_rounded(source, target, count);
                } else
                    std::memcpy(target, source, std::size_t(count) * sizeof(float));
            }
            begin += count;
        }
    };
    auto& workers = cpu::expert_pool();
    auto* profile = routed_replay_profile;
    HostParallelProfile gate_up_profile{}, down_profile{};
    workers.rows(std::int64_t(state.jobs.size()) * width, gate_up, profile ? &gate_up_profile : nullptr, false);
    plan.projections[down].prepare(state.hidden.narrow(0, 0, pairs), {}, state.inputs[down]);
    workers.rows(std::int64_t(state.jobs.size()) * output, project_down, profile ? &down_profile : nullptr, false);
    if (profile) {
        profile->host_gate_up_ns += gate_up_profile.wall_ns;
        profile->host_down_ns += down_profile.wall_ns;
        profile->host_pool_wait_ns += gate_up_profile.caller_wait_ns + down_profile.caller_wait_ns;
        profile->host_pool_wake_ns =
            std::max({profile->host_pool_wake_ns, gate_up_profile.worker_wake_max_ns, down_profile.worker_wake_max_ns});
        profile->host_pool_work_ns += gate_up_profile.work_ns + down_profile.work_ns;
    }
}

} // namespace tyloi::cuda
