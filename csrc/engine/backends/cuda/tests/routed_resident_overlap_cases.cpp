#include "routed_resident_overlap_cases.h"

#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/ops/ops.h"
#include "engine/weights/moe/spec.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/weights/moe/metrics.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/weights/source/source.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engine/backends/cuda/ops/ffn/experts/routed.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/ops/ffn.h"
#include "engine/backends/cuda/executor/residency/image_provider.h"
#include "engine/backends/cuda/executor/residency/tq/routed.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyloi::cuda::test {
namespace resident_overlap_detail {

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void close(const DenseTensor& actual, const DenseTensor& expected) {
    const auto a = actual.to(kFloat32).cpu(), e = expected.to(kFloat32).cpu();
    require(a.sizes() == e.sizes(), "resident overlap output shape differs");
    float error = 0, peak = 0;
    for (std::int64_t i = 0; i < a.numel(); ++i) {
        require(std::isfinite(e.data_ptr<float>()[i]), "resident overlap reference produced nonfinite output");
        require(std::isfinite(a.data_ptr<float>()[i]), "resident overlap produced nonfinite output");
        error = std::max(error, std::abs(a.data_ptr<float>()[i] - e.data_ptr<float>()[i]));
        peak = std::max(peak, std::abs(e.data_ptr<float>()[i]));
    }
    const float tolerance = std::max(1e-5f, 4.f / 1024.f * peak);
    if (error > tolerance)
        throw std::runtime_error("resident/streamed Graph sum differs from eager FFN: error=" + std::to_string(error) +
                                 " tolerance=" + std::to_string(tolerance));
}

Tensor bank(const std::shared_ptr<weights::RoutedExpertCache>& storage, const std::shared_ptr<TqCache>& tq,
            const std::shared_ptr<TqTable>& table, Device device, int kind, int outputs, bool permanent,
            const std::string& role) {
    const auto name = "model.block.0.mlp.experts." + role + ".weight";
    if (kind == 1) {
        // Trim the provided eight-expert source to this fixture's four expert
        // identities, preserving its per-row 3/4-bit payloads for joined GU.
        auto wire = std::make_shared<std::vector<std::uint8_t>>(table->slice_rows(0, experts * outputs));
        auto segment =
            std::make_shared<TqRows>(wire->size(), [wire](std::uint64_t offset, std::byte* target, std::size_t bytes) {
                if (offset > wire->size() || bytes > wire->size() - offset)
                    throw std::out_of_range("resident overlap TQ source read");
                std::memcpy(target, wire->data() + offset, bytes);
            });
        auto source = std::make_shared<TqTable>(std::vector{segment}, width, experts * outputs, wire->size());
        source->prepare_routed_metadata();
        auto result = std::make_shared<TqBank>();
        result->cache = tq;
        result->source_id = tq->add(std::move(source), outputs, permanent, name);
        result->experts = experts;
        result->input = width;
        result->out = outputs;
        return Tensor(std::move(result));
    }
    auto result = std::make_shared<GgmlExpertBank>();
    result->cache = storage;
    result->target = device;
    result->experts = experts;
    result->name = name;
    result->image.type = GGML_TYPE_Q8_0;
    result->image.out = outputs;
    result->image.neuron_len = width;
    result->image.row_bytes = ggml_row_size(result->image.type, width);
    result->expert_bytes = outputs * result->image.row_bytes;
    auto bytes = std::make_shared<std::vector<std::byte>>(experts * result->expert_bytes);
    std::array<float, width> values;
    for (int expert = 0; expert < experts; ++expert)
        for (int row = 0; row < outputs; ++row) {
            for (int column = 0; column < width; ++column)
                values[column] = .015f + .001f * ((expert * 3 + row + column) % 11);
            quantize_row_q8_0_ref(values.data(),
                                  reinterpret_cast<block_q8_0*>(bytes->data() + expert * result->expert_bytes +
                                                                row * result->image.row_bytes),
                                  width);
        }
    result->source_id = storage->register_source(
        result,
        [bytes](std::uint64_t offset, std::byte* target, std::size_t size) {
            if (offset > bytes->size() || size > bytes->size() - offset)
                throw std::out_of_range("resident overlap GGUF source read");
            std::memcpy(target, bytes->data() + offset, size);
        },
        {}, permanent);
    return Tensor(std::move(result));
}

void masked_projection(const Tensor& weight, const DenseTensor& ids, Device device) {
    const auto tokens = ids.size(0), routes = ids.size(1);
    require(supports_indexed_expert_mask(weight, tokens, routes),
            "indexed expert operator did not expose its masked-output contract");
    const auto* images = weights::expert_images(weight, device);
    const std::array<std::int64_t, experts> all{0, 1, 2, 3};
    auto prepared = images->cache->prepare(*images, all);
    prepared.wait();
    auto addresses = cuda::empty({experts}, TensorOptions{}.device(kCPU).dtype(kInt64));
    for (int expert = 0; expert < experts; ++expert)
        addresses.data_ptr<std::int64_t>()[expert] =
            reinterpret_cast<std::intptr_t>(prepared.images[expert].data_ptr());
    const auto rows = weights::group_expert_rows(ids, experts, true);
    const auto host_ids = ids.cpu();
    const auto options = TensorOptions{}.device(device).dtype(kFloat16);
    for (const bool routed : {false, true}) {
        const auto input =
            routed ? cuda::full({tokens, routes, width}, .0125, options) : cuda::full({tokens, width}, .0125, options);
        const auto full = project_indexed_experts(weight, addresses.to(device), rows, input).to(kFloat32).cpu();
        for (const unsigned mask : {0u, 5u, 10u}) {
            auto selected = addresses.clone();
            for (int expert = 0; expert < experts; ++expert)
                if (!(mask & (1u << expert)))
                    selected.data_ptr<std::int64_t>()[expert] = 0;
            const auto actual = project_indexed_experts(weight, selected.to(device), rows, input).to(kFloat32).cpu();
            auto expected = full.clone();
            for (int slot = 0; slot < tokens * routes; ++slot) {
                const bool present = mask & (1u << host_ids.data_ptr<std::int32_t>()[slot]);
                if (present)
                    continue;
                auto* wanted = expected.data_ptr<float>() + slot * weight.size(1);
                const auto* value = actual.data_ptr<float>() + slot * weight.size(1);
                std::fill_n(wanted, weight.size(1), 0.f);
                require(std::all_of(value, value + weight.size(1), [](float element) { return element == 0.f; }),
                        "masked expert address produced a nonzero output");
            }
            close(actual, expected);
        }
    }
    prepared.retire();
}

} // namespace resident_overlap_detail

void verify_routed_resident_overlap(const std::shared_ptr<TqTable>& table, Executor& executor) {
    using namespace resident_overlap_detail;
    const Device device(kCUDA, mfq_current_cuda_device());
    const auto options = TensorOptions{}.device(device).dtype(kFloat16);
    struct OverlapOptionScope {
        std::optional<std::string> current = env_value("TYLOINFER_ROUTED_RESIDENT_OVERLAP");
        std::optional<std::string> legacy = env_value("TYLOINFER_GGUF_RESIDENT_OVERLAP");
        std::optional<std::string> pcie = env_value("TYLOINFER_MOE_RAM_PCIE_FRACTION");
        ~OverlapOptionScope() {
            if (current)
                env_set("TYLOINFER_ROUTED_RESIDENT_OVERLAP", current->c_str());
            else
                env_clear("TYLOINFER_ROUTED_RESIDENT_OVERLAP");
            if (legacy)
                env_set("TYLOINFER_GGUF_RESIDENT_OVERLAP", legacy->c_str());
            else
                env_clear("TYLOINFER_GGUF_RESIDENT_OVERLAP");
            if (pcie)
                env_set("TYLOINFER_MOE_RAM_PCIE_FRACTION", pcie->c_str());
            else
                env_clear("TYLOINFER_MOE_RAM_PCIE_FRACTION");
        }
    } option_scope;
    // This fixture checks the two GPU partitions. Host expert execution and
    // its third partition have independent numerical and ownership tests.
    env_set("TYLOINFER_MOE_RAM_PCIE_FRACTION", "1");
    env_clear("TYLOINFER_ROUTED_RESIDENT_OVERLAP");
    env_clear("TYLOINFER_GGUF_RESIDENT_OVERLAP");
    require(cuda::options::routed_resident_overlap(), "routed overlap default is disabled");
    env_set("TYLOINFER_GGUF_RESIDENT_OVERLAP", "0");
    require(!cuda::options::routed_resident_overlap(), "routed overlap ignored its legacy alias");
    env_set("TYLOINFER_ROUTED_RESIDENT_OVERLAP", "1");
    require(cuda::options::routed_resident_overlap(), "routed overlap primary enable did not override legacy disable");
    env_set("TYLOINFER_GGUF_RESIDENT_OVERLAP", "1");
    env_set("TYLOINFER_ROUTED_RESIDENT_OVERLAP", "0");
    require(!cuda::options::routed_resident_overlap(), "routed overlap primary disable did not override legacy enable");
    env_clear("TYLOINFER_ROUTED_RESIDENT_OVERLAP");
    require(cuda::options::routed_resident_overlap(), "routed overlap did not restore legacy fallback");
    struct Case {
        std::vector<int> gate_up;
        int down;
        bool shared = false;
        int rows = 3;
        bool overlap = true, trace = false;
        std::vector<unsigned> permanence;
        ::tyloi::ops::MlpActivation activation = ::tyloi::ops::MlpActivation::silu_gated;
    };
    std::vector<Case> cases{{{0, 1}, 0}, {{1, 0}, 1}, {{0}, 1}, {{1}, 0}, {{0}, 0, true}};
    // Single-stream decode, including the joined GGUF shared-FFN branch and
    // a permanent Gate/Up projection with streamed Down.
    cases.push_back({{0}, 0, true, 1, true, false, {0u}});
    cases.push_back({{1}, 0, false, 1, true, false, {1u}});
    // Explicitly disabled generic and fused math paths use the common stage
    // without resident tables. Trace also requires a single full activation.
    cases.push_back({{0, 1}, 0, false, 3, false, false, {1u}});
    cases.push_back({{1, 1}, 1, false, 3, false, false, {1u}});
    cases.push_back({{1}, 0, false, 3, true, true, {1u}});
    cases.push_back({{1, 1}, 1, false, 3, true, false, {1u}, ::tyloi::ops::MlpActivation::gelu_gated});
    std::array<std::array<bool, 2>, 3> tested_masks{};
    auto mode = Executor::current_ffn();
    mode.batch_serial = false;
    auto execution = executor.enter(mode);
    for (const auto& test : cases)
        for (const unsigned permanent_roles :
             test.permanence.empty() ? std::vector<unsigned>{0u, 1u, 1u << test.gate_up.size()} : test.permanence) {
            const auto tokens = test.rows;
            const bool partitioned = test.overlap && !test.trace;
            env_set("TYLOINFER_ROUTED_RESIDENT_OVERLAP", test.overlap ? "1" : "0");
            auto storage = std::make_shared<weights::RoutedExpertCache>(0, 8 << 20, 0);
            auto tq = std::make_shared<TqCache>(storage, executor.tq());
            std::vector<Tensor> gate_up;
            for (std::size_t role = 0; role < test.gate_up.size(); ++role)
                gate_up.push_back(bank(storage, tq, table, device, test.gate_up[role],
                                       test.gate_up.size() == 1 ? 2 * width : width, permanent_roles & (1u << role),
                                       test.gate_up.size() == 1 ? "gate_up"
                                       : role                   ? "up"
                                                                : "gate"));
            const auto down =
                bank(storage, tq, table, device, test.down, width, permanent_roles & (1u << gate_up.size()), "down");
            std::vector<Tensor> projections = gate_up;
            projections.push_back(down);
            std::vector<const weights::RoutedExpertBank*> banks;
            std::size_t budget = 0;
            for (const auto& projection : projections) {
                const auto* image = weights::expert_images(projection, device);
                require(image && image->cache == storage, "overlap fixture split its cache owner");
                banks.push_back(image);
                if (!image->resident.defined())
                    for (int expert = 0; expert < experts; ++expert)
                        budget += weights::routed_upload_stride(image->bytes(expert));
            }
            if (test.activation == ::tyloi::ops::MlpActivation::gelu_gated) {
                // The same three TQ banks use raw indexed addresses for GELU and
                // descriptor jobs for fused SwiGLU. Budget the selected arithmetic
                // while retaining identical shared image upload requirements.
                const auto fused = ::tq_banks(gate_up[0], gate_up[1], down);
                for (const auto rows : {1, 3}) {
                    RoutedGraphRequirements gelu, callback, swiglu, fused_math;
                    require(routed_graph_requirements(gate_up, down, test.activation, device, rows, routes, 1, &gelu) &&
                                routed_graph_requirements(gate_up, down, std::nullopt, device, rows, routes, 1,
                                                          &callback) &&
                                routed_graph_requirements(gate_up, down, ::tyloi::ops::MlpActivation::silu_gated,
                                                          device, rows, routes, 1, &swiglu),
                            "TQ activation graph plan was rejected");
                    fused.graph_requirements(device, rows, routes, 1, fused_math);
                    require(gelu.tables == callback.tables && gelu.peak_images == callback.peak_images,
                            "GELU graph budget disagrees with its indexed activation callback");
                    require(swiglu.tables == fused_math.tables && swiglu.peak_images == fused_math.peak_images,
                            "SwiGLU graph budget lost its fused operator plan");
                    require(gelu.tables != swiglu.tables && gelu.peak_images == swiglu.peak_images,
                            "TQ graph budget selected arithmetic from encoding instead of activation");
                }
            }
            auto input = cuda::full({tokens, width}, .0125, options);
            auto scores = cuda::full({tokens, routes}, 1.0 / routes, options.dtype(kFloat32));
            const auto host_routes = [tokens](int shift) {
                std::vector<std::int32_t> result{0, 1, 2, 2, 1, 0, 1, 0, 2};
                result.resize(tokens * routes);
                for (auto& expert : result)
                    expert = (expert + shift) % experts;
                return result;
            };
            auto ids = cuda::tensor(host_routes(0), options.dtype(kInt32)).reshape({tokens, routes});
            for (std::size_t role = 0; role < projections.size(); ++role) {
                const auto kind = role == gate_up.size() ? test.down : test.gate_up[role];
                const auto joined = projections[role].size(1) == 2 * width;
                if (!tested_masks[kind][joined]) {
                    masked_projection(projections[role], ids, device);
                    tested_masks[kind][joined] = true;
                }
            }
            const std::array shared_gate_up{Tensor(cuda::full({width, width}, .01, options)),
                                            Tensor(cuda::full({width, width}, .015, options))};
            const Tensor shared_down(cuda::full({width, width}, .005, options));
            const Tensor shared_gate(cuda::full({1, width}, .01, options));
            const auto run = [&] {
                if (test.trace) {
                    const auto traced = ::tyloi::cuda::ops::routed_geglu(input, ids, gate_up[0], down, true);
                    require(traced.gate_up.defined() && traced.hidden.defined(),
                            "GEGLU trace omitted its intermediates");
                    return std::array{moe_weighted_reduce_cuda(traced.pairs.dense(), scores), traced.gate_up.dense(),
                                      traced.hidden.dense()};
                }
                weights::ExpertBatch batch(gate_up, down, Tensor(ids), 0, tokens, test.activation);
                if (test.shared)
                    return std::array{tyloi::ops::Ffn::routed_shared(Tensor(input), Tensor(scores), batch,
                                                                     shared_gate_up, shared_down, Tensor(input),
                                                                     shared_gate, {.activation = test.activation})
                                          .dense(),
                                      DenseTensor{}, DenseTensor{}};
                return std::array{tyloi::ops::Ffn::combine(tyloi::ops::Ffn::routed(Tensor(input), Tensor(scores), batch,
                                                                                   {.activation = test.activation}),
                                                           Tensor(scores), {})
                                      .dense(),
                                  DenseTensor{}, DenseTensor{}};
            };
            const auto observe_once = [&](auto work) {
                const std::array request_rows{tokens};
                weights::PrefillRouteJournal journal(request_rows);
                storage->attach_prefill(journal);
                try {
                    work();
                    executor.drain();
                } catch (...) {
                    storage->detach_prefill(journal);
                    throw;
                }
                storage->detach_prefill(journal);
                const auto heat = journal.refill_heat(0, false);
                require(heat.scores.size() == experts, "overlap route heat is missing or duplicated");
                const auto host = ids.cpu();
                for (int expert = 0; expert < experts; ++expert)
                    require(std::abs(heat.scores[expert] -
                                     engine::expert_prefill_usage(
                                         std::count(host.data_ptr<std::int32_t>(),
                                                    host.data_ptr<std::int32_t>() + host.numel(), expert),
                                         tokens)) < 1e-6f,
                            "resident and streamed branches sampled route heat separately");
            };
            // Capture while every streamed bank is cold. The same graph must later
            // accept any complete resident subset without pinning an all-hit plan.
            executor.drain();
            storage->resize(0);
            std::array<DenseTensor, 3> output{
                cuda::empty_like(input),
                test.trace ? cuda::empty({tokens, routes, 2 * width}, options.dtype(kFloat32)) : DenseTensor{},
                test.trace ? cuda::empty({tokens, routes, width}, options.dtype(kFloat32)) : DenseTensor{}};
            DecodeWindow window(mfq_current_cuda_stream());
            auto capture = window.begin_capture();
            while (capture->next()) {
                bool warm;
                try {
                    const auto values = run();
                    for (int role = 0; role < 3; ++role)
                        if (output[role].defined())
                            output[role].copy_(values[role]);
                    warm = capture->finish();
                } catch (...) {
                    if (!capture->retry(std::current_exception()))
                        throw;
                    warm = true;
                }
                if (warm) {
                    capture->pause();
                    capture->resume();
                }
            }
            capture->complete();
            capture.reset();
            require(window.valid() && window.nodes(), "resident overlap Graph was not captured");
            const auto& layers = RoutedGraphRegistry::of(window).layers;
            require(layers.size() == 1, "one expert layer created multiple Graph stage owners");
            const auto stage = layers.begin()->second;
            require(stage->count == banks.size() && stage->resident_table.has_value() == partitioned,
                    "Graph resident overlap disagrees with its option/trace contract");
            if (!partitioned)
                require(std::none_of(stage->resident_addresses.begin(), stage->resident_addresses.end(),
                                     [](const DenseTensor& value) { return value.defined(); }),
                        "disabled overlap retained resident address tables");
            struct Replay {
                std::vector<std::int64_t> resident;
                int shift;
                int missing_role = -1;
            };
            std::vector<Replay> replays{{{}, 0}, {{0, 1, 2}, 0}, {{0}, 0}, {{2}, 0}, {{1, 3}, 1}, {{}, 1}};
            // Expert 1 is missing exactly one non-permanent projection. Every
            // resident address for that expert must be masked, including permanent
            // roles; otherwise the two complete FFN branches double-count it.
            for (std::size_t role = 0; role < banks.size(); ++role)
                if (!banks[role]->resident.defined())
                    replays.push_back({{0}, 0, int(role)});
            for (std::size_t step = 0; step < replays.size(); ++step) {
                const auto& replay = replays[step];
                const auto selected = host_routes(replay.shift);
                ids.copy_(cuda::tensor(selected, options.dtype(kInt32)).reshape({tokens, routes}));
                input.fill_(.0125 + .001 * step);
                storage->resize(budget);
                std::array<DenseTensor, 3> expected;
                observe_once([&] {
                    const auto values = run();
                    for (int role = 0; role < 3; ++role)
                        if (values[role].defined())
                            expected[role] = values[role].clone();
                });
                if (test.trace) {
                    // Reference complete router-ordered intermediates independently
                    // of the activation callback and the two Graph address masks.
                    auto project = executor.projector(Executor::current_ffn());
                    const auto packed = project.run(gate_up[0], input, ids);
                    const auto hidden = moe_geglu_split_cuda(packed.to(kFloat16).contiguous());
                    close(expected[1], packed);
                    close(expected[2], hidden);
                    expected[1] = packed.to(kFloat32).clone();
                    expected[2] = hidden.to(kFloat32).clone();
                }
                executor.drain();
                storage->resize(0);
                storage->resize(budget);
                for (std::size_t role = 0; role < banks.size(); ++role) {
                    const auto* image = banks[role];
                    if (image->resident.defined())
                        continue;
                    auto warm = replay.resident;
                    if (replay.missing_role >= 0 && int(role) != replay.missing_role)
                        warm.push_back(1);
                    if (warm.empty())
                        continue;
                    auto prepared = storage->prepare(*image, warm);
                    prepared.wait();
                    prepared.retire();
                }
                executor.drain();
                const auto transferred = storage->streamed_bytes();
                observe_once([&] { window.run(); });
                for (int role = 0; role < 3; ++role)
                    if (output[role].defined())
                        close(output[role], expected[role]);
                auto unique = selected;
                std::sort(unique.begin(), unique.end());
                unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
                for (const auto expert : unique) {
                    const bool resident =
                        partitioned && std::ranges::find(replay.resident, expert) != replay.resident.end();
                    require(std::count(stage->resident_routes.begin(), stage->resident_routes.end(), expert) ==
                                    int(resident) &&
                                std::count(stage->selected.begin(), stage->selected.end(), expert) == int(!resident),
                            "Graph resident/streamed route partitions overlap, omit or retain stale experts");
                }
                require(stage->resident_routes.size() + stage->selected.size() == unique.size(),
                        "Graph route partitions include unselected experts");
                for (std::size_t role = 0; partitioned && role < banks.size(); ++role) {
                    require(stage->resident_addresses[role].defined(), "Graph omitted a resident address role");
                    const auto resident_table = stage->resident_addresses[role].cpu();
                    const auto streamed_table = stage->addresses[role].cpu();
                    for (const auto expert : unique) {
                        const bool resident = std::ranges::find(replay.resident, expert) != replay.resident.end();
                        require(bool(resident_table.data_ptr<std::uint64_t>()[expert]) == resident &&
                                    bool(streamed_table.data_ptr<std::uint64_t>()[expert]) == !resident,
                                "Graph address masks did not partition every projection by complete expert");
                    }
                }
                if (replay.resident.size() == unique.size())
                    require(storage->streamed_bytes() == transferred, "all-hit Graph uploaded expert weights");
            }
        }
    std::cout << "Mixed resident overlap: M1/M3, masked outputs, split/joined, permanent roles, all/partial/miss, "
                 "relocation, GEGLU trace, option/alias and one heat sample PASS\n";
}

} // namespace tyloi::cuda::test
