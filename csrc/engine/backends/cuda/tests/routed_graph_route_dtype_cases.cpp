#include "engine/residency.h"
#include "routed_graph_route_dtype_cases.h"

#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/weights/moe/metrics.h"
#include "engine/weights/moe/cost.h"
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

#include "routed_resident_overlap_cases.h"
#include "engine/backends/cuda/executor/graph/batch.h"

namespace tyloi::cuda::test {
namespace routed_graph_route_dtype_detail {
using resident_overlap_detail::close;
using resident_overlap_detail::experts;
using resident_overlap_detail::require;
using resident_overlap_detail::routes;
using resident_overlap_detail::width;

Setting::Setting(const char* key, const char* value) : name(key), previous(env_value(key)) { env_set(name, value); }
Setting::~Setting() {
    if (previous)
        env_set(name, previous->c_str());
    else
        env_clear(name);
}

Tensor gate_bank(const std::shared_ptr<weights::RoutedExpertCache>& cache, Device device, bool host_only) {
    auto bank = std::make_shared<GgmlExpertBank>();
    bank->cache = cache;
    bank->target = device;
    bank->experts = experts;
    bank->name = "model.block.0.mlp.experts.gate.weight";
    bank->placement = host_only ? weights::RoutedSourcePlacement::host_only : weights::RoutedSourcePlacement::automatic;
    bank->image.type = GGML_TYPE_Q8_0;
    bank->image.out = bank->image.neuron_len = width;
    bank->image.row_bytes = ggml_row_size(bank->image.type, width);
    bank->expert_bytes = width * bank->image.row_bytes;
    auto bytes = std::make_shared<std::vector<std::byte>>(bank->total_bytes());
    std::array<float, width> row;
    for (int expert = 0; expert < experts; ++expert)
        for (int output = 0; output < width; ++output) {
            for (int column = 0; column < width; ++column)
                row[column] = .015f + .001f * ((expert * 3 + output + column) % 11);
            quantize_row_q8_0_ref(row.data(),
                                  reinterpret_cast<block_q8_0*>(bytes->data() + expert * bank->expert_bytes +
                                                                output * bank->image.row_bytes),
                                  width);
        }
    bank->source_id = cache->register_source(bank,
                                             [bytes](std::uint64_t offset, std::byte* output, std::size_t count) {
                                                 if (offset > bytes->size() || count > bytes->size() - offset)
                                                     throw std::out_of_range("route dtype source read");
                                                 std::memcpy(output, bytes->data() + offset, count);
                                             },
                                             {});
    return Tensor(std::move(bank));
}

std::size_t host_bytes(const RoutedGraphRequirements& requirements) {
    std::size_t result = 0;
    for (const auto& [device, bytes] : requirements.tables)
        if (device.is_cpu())
            result += bytes;
    return result;
}

void verify_pinned_growth(Device device) {
    const auto bytes_on = [](const auto& growth, Device target) {
        std::size_t result = 0;
        for (const auto& [owner, bytes] : growth)
            if (owner == target)
                result += bytes;
        return result;
    };
    std::vector<std::pair<Device, std::size_t>> plain_pin, profiled_pin;
    const auto plain = DecodeWindow::fixed_growth(device, false, false, 3, &plain_pin);
    const auto profiled = DecodeWindow::fixed_growth(device, true, true, 3, &profiled_pin);
    require(plain_pin == profiled_pin && bytes_on(plain_pin, device) == bytes_on(plain, Device{kCPU}) &&
                bytes_on(profiled_pin, device) <= bytes_on(profiled, Device{kCPU}),
            "Graph pinned growth included pageable profiling storage or sampling control");

    std::array<weights::RoutedExpertBank, 3> banks;
    std::array<const weights::RoutedExpertBank*, 3> sources;
    for (std::size_t role = 0; role < banks.size(); ++role) {
        banks[role].experts = 4;
        banks[role].expert_bytes = 256;
        sources[role] = &banks[role];
    }
    RoutedGraphRequirements streamed, opaque;
    routed_stage_requirements(device, sources, 5, sizeof(int64_t), 2, false, 0, false, streamed, true);
    routed_stage_requirements(device, sources, 5, sizeof(int64_t), 2, false, 0, false, opaque, false);
    require(host_bytes(streamed) == host_bytes(opaque) &&
                bytes_on(streamed.pinned_growth, device) - bytes_on(opaque.pinned_growth, device) ==
                    2 * 3 * 4 * sizeof(int64_t),
            "opaque routed addresses were charged as pinned or lost their ordinary CPU growth");

    RoutedGraphRequirements requirements;
    requirements.add(Device{kCPU}, 4096);
    requirements.add_pinned(device, 8192);
    requirements.peak_images = 32768;
    std::vector<std::pair<Device, std::size_t>> pinned, history_pin;
    const auto fixed = batch_graph_fixed_growth(device, false, 7, requirements, &pinned);
    const auto history = batch_graph_fixed_growth(device, false, 7, requirements, &history_pin, true);
    require(bytes_on(pinned, device) == 8192 + 3 * 7 * sizeof(int64_t) &&
                bytes_on(fixed, Device{kCPU}) - bytes_on(pinned, device) == 4096 + 32768 &&
                bytes_on(history_pin, device) - bytes_on(pinned, device) == 7 * sizeof(int64_t) &&
                bytes_on(history, Device{kCPU}) - bytes_on(fixed, Device{kCPU}) == 7 * sizeof(int64_t),
            "batch Graph inputs charged an unshared upload packet or counted pageable bytes twice");

    // Exercise the actual coroutine request, including full replacement
    // cost while the smaller live packet still owns its pinned allocation.
    DecodeWindow window(mfq_current_cuda_stream());
    Tensor output;
    const auto request = [&](std::size_t bytes, std::size_t expected) {
        auto job = record_forward(window, output, [] {}, [] {}, {}, {}, bytes);
        const auto step = job.next();
        require(step.graph && step.graph->phase == GraphPhase::before_discovery &&
                    bytes_on(step.graph->pinned_growth, device) == expected &&
                    bytes_on(step.graph->growth, Device{kCPU}) == expected &&
                    bytes_on(step.graph->growth, device) == expected,
                "record_forward did not publish its actual pinned upload growth");
    };
    request(4096, 4096);
    window.reserve_routed_upload(4096, device);
    request(4096, 0);
    request(8192, 8192);
    request(0, 0);
    bool rejected = false;
    try {
        add_graph_pinned_growth(&pinned, Device{kCPU}, 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "pinned Graph growth accepted a CPU mapping device");
    std::vector<std::pair<Device, std::size_t>> overflow;
    add_graph_growth(overflow, device, SIZE_MAX);
    rejected = false;
    try {
        add_graph_growth(overflow, device, 1);
    } catch (const std::overflow_error&) {
        rejected = true;
    }
    require(rejected && bytes_on(overflow, device) == SIZE_MAX, "Graph growth overflow changed an admitted total");
}

} // namespace routed_graph_route_dtype_detail

void verify_routed_graph_route_dtypes(const std::shared_ptr<TqTable>& table, Executor& executor) {
    using namespace routed_graph_route_dtype_detail;
    constexpr int tokens = 3, slots = tokens * routes;
    const Device device(kCUDA, mfq_current_cuda_device());
    const auto options = TensorOptions{}.device(device).dtype(kFloat16);
    const Setting direct("TYLOINFER_MOE_DIRECT_RAM", "0");
    auto mode = Executor::current_ffn();
    mode.batch_serial = false;
    auto execution = executor.enter(mode);
    verify_pinned_growth(device);
    // Ordinary callback graphs have no indexed-publication fusion. Disabling
    // overlap also removes its resident snapshot, forcing the common publisher.
    for (const bool host_only : {false, true})
        for (const bool overlap : {false, true}) {
            const Setting enable_overlap("TYLOINFER_ROUTED_RESIDENT_OVERLAP", overlap ? "1" : "0");
            auto cache = std::make_shared<weights::RoutedExpertCache>(0, 8 << 20, 0);
            auto tq = std::make_shared<TqCache>(cache, executor.tq());
            constexpr int up_kind = 1;
            const std::array gate_up{
                gate_bank(cache, device, host_only),
                resident_overlap_detail::bank(cache, tq, table, device, up_kind, width, true, "up")};
            const auto down = resident_overlap_detail::bank(cache, tq, table, device, 1, width, false, "down");
            const std::array banks{weights::expert_images(gate_up[0], device),
                                   weights::expert_images(gate_up[1], device), weights::expert_images(down, device)};
            require(banks[0]->host_only() == host_only && banks[1]->resident_addresses.defined(),
                    "route dtype fixture lost its host-only/permanent placement");
            std::size_t budget = 0;
            for (const auto* bank : banks)
                if (!bank->host_only() && !bank->resident_addresses.defined())
                    for (int expert = 0; expert < experts; ++expert)
                        budget += weights::routed_upload_stride(bank->bytes(expert));

            RoutedGraphRequirements planned, narrow, wide;
            require(routed_graph_requirements(gate_up, down, std::nullopt, device, tokens, routes, 1, &planned),
                    "route dtype graph requirements rejected generic math");
            const auto views = overlap ? 3 * sizeof(std::uint64_t) : 0;
            routed_stage_requirements(device, banks, slots, sizeof(std::int32_t), 1, true, views, overlap, narrow);
            routed_stage_requirements(device, banks, slots, sizeof(std::int64_t), 1, true, views, overlap, wide);
            require(planned.tables == wide.tables && planned.peak_images == wide.peak_images &&
                        host_bytes(wide) == host_bytes(narrow) + slots * sizeof(std::int32_t),
                    "shape-only route plan did not reserve the complete INT64 mailbox");

            auto input = cuda::full({tokens, width}, .0125, options);
            const auto activate = [](const DenseTensor& gate, const DenseTensor& up) {
                return moe_swiglu_split_cuda(cuda::cat({gate, up}, -1).contiguous());
            };
            std::array<DenseTensor, 3> int32_results;
            for (const auto dtype : {kInt32, kInt64}) {
                const auto routes_for = [](int shift) {
                    std::vector<std::int64_t> ids{0, 1, 2, 2, 1, 0, 1, 0, 2};
                    for (auto& id : ids)
                        id = (id + shift) % experts;
                    return ids;
                };
                auto ids = cuda::tensor(routes_for(0), options.dtype(kInt64)).to(dtype).reshape({tokens, routes});
                const auto run = [&] {
                    return ::tyloi::ops::routed_activated_pairs(gate_up, down, ids, input, activate, 0, tokens);
                };
                executor.drain();
                cache->resize(0);
                auto output = cuda::empty({tokens, routes, width}, options);
                DecodeWindow window(mfq_current_cuda_stream());
                auto capture = window.begin_capture();
                while (capture->next()) {
                    bool warm;
                    try {
                        output.copy_(run());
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
                require(window.valid() && window.nodes(), "route dtype Graph was not captured");
                const auto& layers = RoutedGraphRegistry::of(window).layers;
                require(layers.size() == 1, "route dtype layer created multiple Graph stage owners");
                const auto stage = layers.begin()->second;
                require(stage->uses_staging() && stage->host_ids.scalar_type() == dtype &&
                            stage->host_ids.nbytes() ==
                                slots * (dtype == kInt64 ? sizeof(std::int64_t) : sizeof(std::int32_t)) &&
                            stage->resident_table.has_value() == overlap,
                        "route dtype mailbox or publication prerequisites disagree with the captured stage");

                for (int step = 0; step < 3; ++step) {
                    const auto selected = routes_for(step);
                    ids.copy_(cuda::tensor(selected, options.dtype(kInt64)).to(dtype).reshape({tokens, routes}));
                    input.fill_(.0125 + .001 * step);
                    const auto expected = run().clone();
                    executor.drain();
                    cache->resize(0);
                    cache->resize(budget);
                    // Keep only expert 1 complete in VRAM. A host-only Gate must
                    // prevent all three roles from entering the resident branch.
                    const std::array<std::int64_t, 1> warm_ids{1};
                    for (const auto* bank : banks)
                        if (!bank->host_only() && !bank->resident_addresses.defined()) {
                            const weights::PrefillExpertResidency preserve;
                            auto images = cache->prepare(*bank, warm_ids);
                            images.wait_for_uploads();
                            images.retire();
                        }
                    executor.drain();
                    const std::array request_rows{tokens};
                    weights::PrefillRouteJournal journal(request_rows);
                    cache->attach_prefill(journal);
                    try {
                        window.run();
                        executor.drain();
                    } catch (...) {
                        cache->detach_prefill(journal);
                        throw;
                    }
                    cache->detach_prefill(journal);
                    close(output, expected);
                    if (dtype == kInt32)
                        int32_results[step] = output.clone();
                    else
                        close(output, int32_results[step]);
                    const auto published = stage->host_ids.to(kInt64);
                    require(std::equal(selected.begin(), selected.end(), published.data_ptr<std::int64_t>()) &&
                                stage->route_ids == selected,
                            "route publisher truncated or misinterpreted INT32/INT64 IDs");
                    const auto heat = journal.refill_heat(0, false);
                    require(heat.scores.size() == experts, "route dtype Graph omitted route heat");
                    for (int expert = 0; expert < experts; ++expert) {
                        const bool used = std::ranges::find(selected, expert) != selected.end();
                        const bool resident = used && overlap && !host_only && expert == 1;
                        require(std::count(stage->resident_routes.begin(), stage->resident_routes.end(), expert) ==
                                        int(resident) &&
                                    std::count(stage->selected.begin(), stage->selected.end(), expert) ==
                                        int(used && !resident),
                                "route dtype changed resident/streamed expert membership");
                        require(std::abs(heat.scores[expert] -
                                         engine::expert_prefill_usage(
                                             std::count(selected.begin(), selected.end(), expert), tokens)) < 1e-6f,
                                "route dtype Graph sampled a request more than once");
                        if (overlap && used)
                            for (std::size_t role = 0; role < banks.size(); ++role) {
                                const auto hot = stage->resident_addresses[role].cpu();
                                const auto cold = stage->addresses[role].cpu();
                                require(bool(hot.data_ptr<std::uint64_t>()[expert]) == resident &&
                                            bool(cold.data_ptr<std::uint64_t>()[expert]) == !resident,
                                        "route dtype address tables do not cover each selected expert exactly once");
                            }
                    }
                }
            }
        }
    std::cout << "Routed Graph INT32/INT64 M3 publication, mailbox budget, mixed host/permanent placement, addresses "
                 "and one heat sample PASS\n";
}

} // namespace tyloi::cuda::test
