#include "engine/ops/ffn.h"
#include "routed_resident_overlap_cases.h"
#include "routed_expert_cases.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/ops/ops.h"
#include "engine/weights/moe/spec.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engine/backends/cuda/native/branches.h"

namespace tyloi::cuda::test {
namespace routed_shared_stream_detail {

struct OptionsScope {
    std::array<const char*, 6> names{
        "TYLOINFER_MOE_DIRECT_RAM",      "TYLOINFER_ROUTED_RESIDENT_OVERLAP",   "TYLOINFER_MOE_RAM_PCIE_FRACTION",
        "TYLOINFER_TRACE_LAYER_TIMINGS", "TYLOINFER_TRACE_LAYER_TIMINGS_CLOCK", "TYLOINFER_MOE_FUSED_SHARED_REDUCE"};
    std::array<std::optional<std::string>, 6> values;
    OptionsScope() {
        for (std::size_t i = 0; i < names.size(); ++i)
            values[i] = env_value(names[i]);
    }
    ~OptionsScope() {
        for (std::size_t i = 0; i < names.size(); ++i)
            if (values[i])
                env_set(names[i], values[i]->c_str());
            else
                env_clear(names[i]);
    }
};

template <class Work> void capture(DecodeWindow& window, Work work) {
    auto recording = window.begin_capture();
    while (recording->next()) {
        bool warm;
        try {
            work();
            warm = recording->finish();
        } catch (...) {
            if (!recording->retry(std::current_exception()))
                throw;
            warm = true;
        }
        if (warm) {
            recording->pause();
            recording->resume();
        }
    }
    recording->complete();
}

void branch_types(Executor& executor, Device device) {
    using resident_overlap_detail::require;
    for (const auto type : {kFloat16, kFloat32})
        for (int rows = 1; rows <= 4; ++rows) {
            std::weak_ptr<Stream> stream_lifetime;
            std::weak_ptr<void> pool_lifetime;
            {
                SideBranch branch(device.index);
                stream_lifetime = branch.stream().weak_owner();
                const auto options = TensorOptions{}.device(device).dtype(type);
                auto input = cuda::full({rows, 256}, .25, options);
                auto output = cuda::empty_like(input);
                int calls = 0, forked = 0;
                const auto run = [&] {
                    auto source = input * 1.f;
                    for (int layer = 0; layer < 3; ++layer) {
                        auto* window = DecodeWindow::recording();
                        if (window) {
                            auto pool = branch.pool();
                            window->prepare_branch_stream(branch.stream(), pool);
                            branch.retain_pool(pool);
                        }
                        const auto parent = current_stream(device.index);
                        SideBranch::Scope scope(branch, parent);
                        auto side = scope.submit([&](const StreamHandle& stream) {
                            ++calls;
                            forked += current_stream(device.index).stream() != parent.stream();
                            source.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
                            return source * 2.f;
                        });
                        auto main = source * 3.f;
                        scope.join(side);
                        source = main + side;
                    }
                    return source;
                };
                const auto eager = run();
                require(calls == 3 && forked == 3, "shared branch eager work did not fork once per layer");
                require(eager.equal(input * 125.f), "shared branch eager join changed arithmetic");
                {
                    DecodeWindow window(mfq_current_cuda_stream());
                    capture(window, [&] { output.copy_(run()); });
                    pool_lifetime = branch.pool();
                    require(!pool_lifetime.expired() && window.can_enqueue_device_only(),
                            "pure shared branch graph lost its pool or retained a host callback");
                    const auto captured_calls = calls;
                    for (const float value : {.125f, -.25f, .5f}) {
                        input.fill_(value);
                        window.run();
                        require(calls == captured_calls && output.equal(input * 125.f),
                                "shared branch replay invoked a host callback or retained a stale input");
                    }
                }
                executor.drain();
                require(pool_lifetime.expired(), "destroyed shared graph retained its branch pool");
            }
            executor.drain();
            require(stream_lifetime.expired(), "shared branch tensors retained a destroyed stream");
        }
}

} // namespace routed_shared_stream_detail

void verify_routed_shared_stream_cases(int kind, bool profiling, const std::shared_ptr<TqTable>& table,
                                       bool fp32_shared, ScalarType route_type) {
    using namespace resident_overlap_detail;
    using routed_shared_stream_detail::capture;
    const Device device(kCUDA, mfq_current_cuda_device());
    Executor::current().drain();
    routed_shared_stream_detail::OptionsScope restore;
    if (fp32_shared)
        env_clear("TYLOINFER_MOE_FUSED_SHARED_REDUCE");
    env_set("TYLOINFER_MOE_RAM_PCIE_FRACTION", "1");
    if (profiling) {
        env_set("TYLOINFER_TRACE_LAYER_TIMINGS", "3");
        env_set("TYLOINFER_TRACE_LAYER_TIMINGS_CLOCK", "1");
    }
    require(kind != 1 || bool(table), "profiled TQ shared fixture needs its source table");
    int cases = 0;
    for (const bool parallel : {false, true}) {
        if (profiling && !parallel)
            continue;
        auto policy = Executor::current().options();
        policy.projection.parallel = parallel;
        Executor executor(policy, device.index);
        auto execution = executor.enter();
        auto mode = Executor::current_ffn();
        mode.batch_serial = false;
        auto ffn_scope = executor.enter(mode);
        for (int placement = 0; placement < 4; ++placement) {
            if (profiling && placement != 2 && placement != 3)
                continue;
            env_set("TYLOINFER_MOE_DIRECT_RAM", placement == 2 ? "0" : "1");
            env_set("TYLOINFER_ROUTED_RESIDENT_OVERLAP", placement == 1 ? "0" : "1");
            std::weak_ptr<weights::RoutedExpertCache> cache_lifetime;
            {
                const bool permanent = placement == 3;
                auto storage = std::make_shared<weights::RoutedExpertCache>(0, 8 << 20, 0);
                auto tq = kind == 1 ? std::make_shared<TqCache>(storage, executor.tq()) : nullptr;
                cache_lifetime = storage;
                struct Layer {
                    std::array<Tensor, 2> gate_up;
                    Tensor down;
                };
                std::array<Layer, 3> layers;
                std::size_t budget = 0;
                for (auto& layer : layers) {
                    layer.gate_up = {bank(storage, tq, table, device, kind, width, permanent, "gate"),
                                     bank(storage, tq, table, device, kind, width, permanent, "up")};
                    layer.down = bank(storage, tq, table, device, kind, width, permanent, "down");
                    for (const auto& value : {layer.gate_up[0], layer.gate_up[1], layer.down}) {
                        const auto* image = weights::expert_images(value, device);
                        require(image && image->resident.defined() == permanent,
                                "shared-stream fixture expert placement differs from its case");
                        budget += 2 * weights::routed_upload_stride(image->bytes(0));
                    }
                }
                const auto options = TensorOptions{}.device(device).dtype(kFloat16);
                const std::array shared_gate_up{Tensor(cuda::full({width, width}, .01, options)),
                                                Tensor(cuda::full({width, width}, .015, options))};
                const Tensor shared_down(cuda::full({width, width}, .005, options));
                const Tensor shared_gate(cuda::full({1, width}, .01, fp32_shared ? options.dtype(kFloat32) : options));
                for (int rows = 1; rows <= 4; ++rows)
                    for (const auto input_type : {kFloat16, kFloat32}) {
                        if (profiling && ((rows != 1 && rows != 3) || input_type != kFloat16))
                            continue;
                        auto input = cuda::full({rows, width}, .0125, options.dtype(input_type));
                        auto ids = cuda::zeros({rows, routes}, options.dtype(route_type));
                        auto scores = cuda::full({rows, routes}, .3, options.dtype(kFloat32));
                        std::array<DenseTensor, 3> output;
                        for (auto& value : output)
                            value = cuda::empty({rows, width}, fp32_shared ? options.dtype(kFloat32) : options);
                        const auto run = [&] {
                            // The public FFN consumes F16. Model inputs in F32
                            // follow its declared conversion before expert math.
                            const auto source =
                                (input * 1.f).to(::tyloi::ops::Ffn::input_type(layers[0].down, input_type));
                            std::array<DenseTensor, 3> values;
                            for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                                if (profiling)
                                    if (auto* window = DecodeWindow::recording())
                                        window->mark(static_cast<int>(layer), "ffn_pre_end");
                                auto current = source;
                                if (layer) {
                                    const auto& previous = values[layer - 1];
                                    // The TQ fixture has unit row anchors, unlike the small
                                    // GGUF weights. Bound feedback while retaining a continuous
                                    // dependency on the previous layer and every replay's input.
                                    current = kind == 1 ? source + (previous / (previous.abs() + 1.f)) * .004f
                                                        : source + previous * .125f;
                                    if (fp32_shared)
                                        current = current.to(kFloat16);
                                }
                                weights::ExpertBatch batch(layers[layer].gate_up, layers[layer].down, Tensor(ids), 0,
                                                           rows);
                                values[layer] = ::tyloi::ops::Ffn::routed_shared(Tensor(current), Tensor(scores), batch,
                                                                                 shared_gate_up, shared_down,
                                                                                 Tensor(current), shared_gate, {})
                                                    .dense();
                            }
                            return values;
                        };
                        const auto validate_reference = [&](const std::array<DenseTensor, 3>& values, int replay) {
                            float previous_peak = 0;
                            for (std::size_t layer = 0; layer < values.size(); ++layer) {
                                require(values[layer].sizes() == input.sizes(),
                                        "shared FFN eager output geometry changed");
                                if (fp32_shared)
                                    require(values[layer].scalar_type() == kFloat32,
                                            "F32 shared gate failed to exercise promoted routed output");
                                const auto host = values[layer].to(kFloat32).cpu();
                                float peak = 0;
                                for (std::int64_t i = 0; i < host.numel(); ++i) {
                                    const auto value = host.data_ptr<float>()[i];
                                    if (!std::isfinite(value))
                                        throw std::runtime_error(
                                            "shared FFN eager reference is nonfinite: kind=" + std::to_string(kind) +
                                            " placement=" + std::to_string(placement) +
                                            " rows=" + std::to_string(rows) + " replay=" + std::to_string(replay) +
                                            " layer=" + std::to_string(layer) + " index=" + std::to_string(i) +
                                            " value=" + std::to_string(value) +
                                            " previous_layer_peak=" + std::to_string(previous_peak));
                                    peak = std::max(peak, std::abs(value));
                                }
                                previous_peak = peak;
                            }
                        };
                        auto eager = run();
                        validate_reference(eager, -1);
                        executor.drain();
                        storage->resize(0);
                        std::weak_ptr<void> pool_lifetime;
                        {
                            DecodeWindow window(mfq_current_cuda_stream(), profiling);
                            capture(window, [&] {
                                if (profiling)
                                    window.mark(-1, "window_begin");
                                const auto values = run();
                                for (std::size_t layer = 0; layer < output.size(); ++layer)
                                    output[layer].copy_(values[layer]);
                                if (profiling)
                                    window.mark(-1, "window_end");
                            });
                            std::array<DenseTensor, 3> original;
                            std::unique_ptr<DecodeWindow> original_window;
                            if (fp32_shared) {
                                // A separate graph retains the exact old materialized
                                // reduce/cast/add path, with the same stream policy.
                                for (auto& value : original)
                                    value = cuda::empty({rows, width}, options.dtype(kFloat32));
                                env_set("TYLOINFER_MOE_FUSED_SHARED_REDUCE", "0");
                                original_window = std::make_unique<DecodeWindow>(mfq_current_cuda_stream(), profiling);
                                capture(*original_window, [&] {
                                    const auto values = run();
                                    for (std::size_t layer = 0; layer < original.size(); ++layer)
                                        original[layer].copy_(values[layer]);
                                });
                                env_clear("TYLOINFER_MOE_FUSED_SHARED_REDUCE");
                                if (permanent && !profiling) {
                                    std::cout << "shared F32 graph nodes rows=" << rows << " parallel=" << parallel
                                              << " original=" << original_window->nodes()
                                              << " candidate=" << window.nodes() << '\n';
                                    require(original_window->nodes() == window.nodes() + 3 * layers.size(),
                                            "shared F32 reduction did not fuse gate, cast and add per layer");
                                }
                            }
                            pool_lifetime = executor.branches().side(device.index).pool();
                            require(pool_lifetime.expired() != parallel,
                                    "shared FFN graph did not follow the public parallel projection option");
                            if (profiling)
                                require(!window.can_enqueue_device_only(),
                                        "profiled shared FFN bypassed timing collection");
                            else if (permanent)
                                require(window.can_enqueue_device_only(),
                                        "permanent shared FFN graph unexpectedly requires host expert I/O");
                            for (int replay = 0; replay < 3; ++replay) {
                                input.fill_(.008 + .004 * replay);
                                scores.fill_(.1 + .1 * replay);
                                std::vector<std::int32_t> selected(rows * routes);
                                for (std::size_t i = 0; i < selected.size(); ++i)
                                    selected[i] = (i + replay * 2) % experts;
                                ids.copy_(cuda::tensor(selected, options.dtype(kInt32))
                                              .to(route_type)
                                              .reshape({rows, routes}));
                                storage->resize(budget);
                                const auto expected = run();
                                validate_reference(expected, replay);
                                executor.drain();
                                if (!permanent) {
                                    storage->resize(0);
                                    storage->resize(replay == 1 ? 0 : budget);
                                }
                                const auto transferred = storage->streamed_bytes();
                                if (original_window)
                                    original_window->run();
                                window.run();
                                if (!permanent && replay == 1)
                                    require(storage->streamed_bytes() > transferred,
                                            "zero-budget shared FFN replay did not exercise streamed expert uploads");
                                for (std::size_t layer = 0; layer < output.size(); ++layer)
                                    close(output[layer], expected[layer]);
                                if (original_window)
                                    for (std::size_t layer = 0; layer < output.size(); ++layer) {
                                        const auto a = output[layer].cpu(), b = original[layer].cpu();
                                        require(a.nbytes() == b.nbytes() &&
                                                    !std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()),
                                                "shared F32 fusion differs from the original captured reduce/cast/add "
                                                "graph");
                                    }
                                if (profiling) {
                                    const auto phases = window.gpu_phases();
                                    require(!phases.empty() && phases.front().from == "window_begin" &&
                                                phases.back().to == "window_end",
                                            "shared profile lost its main-stream boundaries");
                                    std::size_t joins = 0;
                                    for (const auto& phase : phases) {
                                        require(phase.samples == std::uint64_t(replay + 1) && phase.min_ns >= 0 &&
                                                    phase.max_ns >= phase.min_ns && phase.total_ns >= phase.max_ns,
                                                "shared fork/join lost or reordered a timestamp sample");
                                        if (phase.from == "shared_join_begin" && phase.to == "shared_join_end") {
                                            require(phase.from_layer == int(joins) && phase.layer == int(joins),
                                                    "shared join timestamps crossed layer boundaries");
                                            ++joins;
                                        }
                                    }
                                    require(joins == layers.size(),
                                            "profiled shared FFN did not record every actual fork/join");
                                }
                                ++cases;
                            }
                        }
                        executor.drain();
                        require(pool_lifetime.expired(), "destroyed shared FFN window retained its branch pool");
                    }
                if (placement == 2) {
                    const auto entries = storage->metrics();
                    const auto metric = [&](const char* name) {
                        const auto found = std::find_if(entries.begin(), entries.end(),
                                                        [&](const auto& entry) { return entry.first == name; });
                        if (found == entries.end())
                            throw std::runtime_error("shared-stream source metric is missing");
                        return found->second;
                    };
                    require(metric("ram_expert_pinned_reserved_bytes") == 0 &&
                                metric("gguf_graph_pageable_pack_bytes") > 0,
                            "shared-stream pageable case did not exercise pageable source packing");
                }
            }
            executor.drain();
            require(cache_lifetime.expired(), "shared FFN graph retained a destroyed expert cache");
        }
        if (parallel && !profiling)
            routed_shared_stream_detail::branch_types(executor, device);
        executor.drain();
        executor.clear();
    }
    std::cout << "public shared FFN/SideBranch: M1..4, F16/F32 conversion, serial/parallel, "
                 "resident/streamed/pageable, three layers, changing routes/inputs, owner release cases="
              << cases << " kind=" << kind << " profile=" << profiling << " shared_f32=" << fp32_shared
              << " route_bytes=" << (route_type == kInt64 ? 8 : 4) << " PASS\n";
}

void verify_routed_shared_stream(const std::shared_ptr<TqTable>& table) {
    verify_routed_shared_stream_cases(0, false);
    verify_routed_shared_stream_cases(0, false, {}, false, kInt64);
    verify_routed_shared_stream_cases(0, true);
    if (table)
        verify_routed_shared_stream_cases(1, true, table);
}

} // namespace tyloi::cuda::test
