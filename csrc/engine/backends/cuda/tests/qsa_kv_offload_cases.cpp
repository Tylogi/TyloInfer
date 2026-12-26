#include "qsa_kv_offload_cases.h"

#include "engine/backends/cuda/executor/recurrent_copy_batch.h"
#include "attention_runtime_fixture.h"
#include "attention_window_fixture.h"
#include "qsa_placement_fixture.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/attention/kv/quantization.h"
#include "engine/state/kv/offload.h"
#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <optional>

namespace tyloi::cuda::test::qsa_offload {
namespace tb = ::tyloi::cuda;
using attention_window::Cell;
using attention_window::data;
using attention_window::equal;
using attention_window::linear;

tyloi::ops::QsaWeights make_weights(int hidden, const tyloi::ops::QsaConfig& config) {
    const auto norm = data({config.width}, 1, 0), inorm = data({config.index_width}, 1, 0);
    return qsa_weights(
        data({config.heads * 2 * config.width, hidden}, 1), data({config.kv_heads * config.width, hidden}, 2),
        data({config.kv_heads * config.width, hidden}, 3), data({hidden, config.heads * config.width}, 4),
        data({(config.index_heads + 1) * config.index_width, hidden}, 5), norm, norm, inorm, inorm);
}

void qsa_reserved_staging_case() {
    TestExecution execution;
    tyloi::engine::KvOptions policy;
    policy.placement = "ram";
    policy.qsa_ram_bits = 8;
    policy.qsa_fixed_precision = true;
    execution.executor.init_kv(policy, true);
    constexpr int hidden = 32, heads = 4, kv = 2, width = 256, iw = 8, ih = 2, pool = 4, maximum = 64, budget = 16;
    const tyloi::ops::QsaConfig cfg{heads, kv, width,  ih, iw,    pool, budget,           maximum,
                                    1e-6,  8,  10000., {}, false, {},   execution.device, cuda_kv_quantization()};
    auto weights = qsa_offload::make_weights(hidden, cfg);
    QsaFixture refused(execution.executor, weights, cfg), actual(execution.executor, weights, cfg);
    auto unplanned = std::make_unique<QsaFixture>(execution.executor, weights, cfg);
    execution.executor.finalize_kv(execution.weights);
    const auto inputs = data({1, maximum, hidden}, 17, .4f);
    const auto history = tb::arange(6, inputs.options().dtype(tyloi::kInt64));
    // Seed the same committed KV without an eager attention recall creating
    // a six-row decode arena before the optional reservation can be tested.
    for (auto* fixture : {&refused, &actual, unplanned.get()})
        fixture->forward(inputs.narrow(1, 0, 6), history, history, true, nullptr, {}, false, true);
    using Graph = tyloi::ops::Qsa::Graph;
    const auto plan = [&](QsaFixture& fixture, std::int64_t rows, bool independent, std::int64_t staging_width = 4) {
        Graph graph(
            {{{{fixture.operation.get(), fixture.state.get()}}, fixture.position(), maximum, 0, rows, staging_width}},
            independent);
        if (!graph.eligible(true))
            throw std::runtime_error("RAM QSA graph staging fixture is ineligible");
        graph.admit(independent ? 1 : rows);
        return graph;
    };
    const auto bytes_on = [](const auto& growth, tyloi::Device device) {
        std::size_t bytes = 0;
        for (const auto& [target, amount] : growth)
            if (target == device)
                bytes += amount;
        return bytes;
    };
    std::size_t one_row_view_bytes = 0;
    {
        auto first = plan(refused, 1, false);
        std::vector<std::pair<tyloi::Device, std::size_t>> pinned;
        const auto required = first.growth(&pinned);
        bool accepted = true;
        const auto reserve = first.preferred_staging_reservation(accepted);
        if (!reserve || accepted || reserve->phase != GraphPhase::admit || !reserve->prepared ||
            reserve->growth == required)
            throw std::runtime_error("QSA wider staging did not request optional budgeted growth");
        const auto narrow_pin = bytes_on(pinned, execution.device);
        const auto wider_pin = bytes_on(reserve->pinned_growth, execution.device);
        if (!narrow_pin || wider_pin <= narrow_pin ||
            bytes_on(reserve->growth, tyloi::Device(tyloi::kCPU)) <= wider_pin)
            throw std::runtime_error("QSA optional staging missed its pinned subset or counted pageable RAM");
        first.select_reserved_staging(accepted);
        std::vector<std::pair<tyloi::Device, std::size_t>> rejected;
        if (first.growth(&rejected) != required || rejected != pinned)
            throw std::runtime_error("QSA refused staging changed required growth");
        execution.budget.reserve_graph(required, false, pinned);
        first.materialize();
        one_row_view_bytes = first.storage().back()->nbytes();
        auto retry = plan(refused, 1, false);
        if (retry.preferred_staging_reservation(accepted) || accepted)
            throw std::runtime_error("QSA immediately retried the declined optional capacity");
    }
    tyloi::DenseTensor unplanned_output;
    {
        // The prompt's final M1 and the next M1 have the same KV capacity.
        // Omitting the upcoming verification width still replaces the staging
        // addresses, so retaining that first executable must be rejected.
        auto narrow = plan(*unplanned, 1, false, 0);
        bool accepted = false;
        if (narrow.preferred_staging_reservation(accepted) || accepted)
            throw std::runtime_error("QSA unplanned M1 unexpectedly reserved wider staging");
        std::vector<std::pair<tyloi::Device, std::size_t>> pinned;
        const auto required = narrow.growth(&pinned);
        execution.budget.reserve_graph(required, false, pinned);
        narrow.materialize();
        const auto capacity = narrow.rows().front().capacity;
        const auto* views = narrow.storage().back()->data_ptr();
        Cell single(1, hidden);
        single.pos.copy_(tb::arange(6, 7, history.options()));
        single.x.copy_(inputs.narrow(1, 6, 1));
        narrow.prepare(0, history);
        tyloi::cuda::test::capture_test_window(
            single.window, [&] { single.output = unplanned->forward_graph(single.x, single.pos, single.pos); }, [] {},
            [&] { single.output = {}; });
        single.window.retain(narrow.storage(), {});
        single.window.run();
        unplanned->advance_graph(1);
        unplanned_output = single.output.to(tyloi::kCPU);
        if (!single.window.matches(narrow.storage(), {}))
            throw std::runtime_error("QSA unplanned M1 was invalid before its staging grew");
        auto expanded = plan(*unplanned, 1, false, 4);
        const auto reserve = expanded.preferred_staging_reservation(accepted);
        if (!reserve || !reserve->prepared || expanded.rows().front().capacity != capacity)
            throw std::runtime_error("QSA unplanned staging test changed KV capacity or missed wider reservation");
        execution.budget.reserve_graph(reserve->growth, false, reserve->pinned_growth);
        *reserve->prepared = true;
        expanded.select_reserved_staging(accepted);
        expanded.materialize();
        if (expanded.storage().back()->data_ptr() == views || single.window.matches(expanded.storage(), {}))
            throw std::runtime_error("QSA wider M1 staging reused stale captured addresses");
    }
    // Stage arenas are shared by compatible live caches. Drop the control's
    // wider arena so the existing positive case still proves actual admission,
    // rather than borrowing an already materialized four-row arena.
    unplanned.reset();
    auto first = plan(actual, 1, false);
    bool accepted = false;
    const auto reserve = first.preferred_staging_reservation(accepted);
    if (!reserve || !reserve->prepared || reserve->growth == first.growth())
        throw std::runtime_error("QSA did not account for accepting the full requested staging capacity");
    execution.budget.reserve_graph(reserve->growth, false, reserve->pinned_growth);
    *reserve->prepared = true;
    first.select_reserved_staging(accepted);
    std::vector<std::pair<tyloi::Device, std::size_t>> pinned;
    if (first.growth(&pinned) != reserve->growth || pinned != reserve->pinned_growth)
        throw std::runtime_error("QSA accepted staging changed the reserved pinned subset");
    first.materialize();
    const auto* reserved_views = first.storage().back()->data_ptr();
    if (!one_row_view_bytes || first.storage().back()->nbytes() != 4 * one_row_view_bytes)
        throw std::runtime_error("QSA staging capacity did not match the requested four rows");
    Cell single(1, hidden);
    single.pos.copy_(tb::arange(6, 7, history.options()));
    single.x.copy_(inputs.narrow(1, 6, 1));
    first.prepare(0, history);
    if (first.rows().front().pending_kind != 1)
        throw std::runtime_error("QSA reserve changed the single-row operation");
    tyloi::cuda::test::capture_test_window(
        single.window, [&] { single.output = actual.forward_graph(single.x, single.pos, single.pos); }, [] {},
        [&] { single.output = {}; });
    single.window.retain(first.storage(), {});
    single.window.run();
    actual.advance_graph(1);
    const auto single_history = tb::arange(7, history.options());
    equal(single.output, refused.forward(single.x, single.pos, single_history, true),
          "QSA reserved staging first replay");
    equal(single.output, unplanned_output, "QSA reserved and unplanned M1 outputs");
    auto wide = plan(actual, 4, true);
    if (wide.preferred_staging_reservation(accepted) || wide.staging_rebind_required() ||
        wide.rows().front().pending_kind != 3)
        throw std::runtime_error("QSA wider verification requires replacing already admitted staging");
    const auto wide_growth = wide.growth(&pinned);
    if (!pinned.empty())
        throw std::runtime_error("QSA reused staging was counted as newly pinned");
    execution.budget.reserve_graph(wide_growth, false, pinned);
    wide.materialize();
    if (wide.storage().back()->data_ptr() != reserved_views)
        throw std::runtime_error("QSA reserved M4 replaced the pre-admitted staging address");
    Cell verified(4, hidden);
    verified.pos.copy_(tb::arange(7, 11, history.options()));
    verified.x.copy_(inputs.narrow(1, 7, 4));
    wide.prepare(0, single_history);
    tyloi::cuda::test::capture_test_window(
        verified.window, [&] { verified.output = actual.forward_graph(verified.x, verified.pos, verified.pos); }, [] {},
        [&] { verified.output = {}; });
    verified.window.run();
    actual.advance_graph(4);
    const auto verified_history = tb::arange(11, history.options());
    equal(verified.output, refused.forward(verified.x, verified.pos, verified_history, true),
          "QSA reserved staging wide replay");
    auto last = plan(actual, 1, false);
    if (!single.window.matches(last.storage(), {}) || last.staging_rebind_required() ||
        last.storage().back()->data_ptr() != reserved_views)
        throw std::runtime_error("QSA wider verification invalidated the existing single-row graph");
    last.materialize();
    single.pos.copy_(tb::arange(11, 12, history.options()));
    single.x.copy_(inputs.narrow(1, 11, 1));
    last.prepare(0, verified_history);
    single.window.run();
    actual.advance_graph(1);
    equal(single.output, refused.forward(single.x, single.pos, tb::arange(12, history.options()), true),
          "QSA reserved staging replay after a wide verification plan");
    const std::array<std::int64_t, 1> stale_position{11}, current_position{12};
    if (last.refresh(stale_position) || !last.refresh(current_position) || last.refresh(current_position))
        throw std::runtime_error("RAM QSA replay plan did not validate its committed position and consumption");
    last.materialize();
    actual.truncate(11);
    if (last.refresh(current_position))
        throw std::runtime_error("RAM QSA replay plan accepted a rolled-back cache position");
    std::cout << "QSA optional RAM staging admission, failure fallback and width reuse PASS\n";
}

void qsa_kv_offload_case() {
    tyloi::cuda::test::qsa_placement::Directory directory("qsa-kv-offload-test");
    const auto metric = [](const std::shared_ptr<tyloi::state::KvOffloadStore>& store, const char* key) {
        for (const auto& value : store->metrics())
            if (value.first == key)
                return value.second;
        throw std::runtime_error(std::string("missing KV metric ") + key);
    };
    tyloi::state::KvOffloadConfig config;
    config.gpu_budget_bytes = 16 << 10;
    config.buffer_bytes = 8 << 10;
    config.ram_budget_bytes = 16 << 10;
    config.directory = directory.path.string();
    config.device = tyloi::Device(tyloi::kCUDA, mfq_current_cuda_device());
    auto store = std::make_shared<tyloi::state::KvOffloadStore>(config);
    auto source = data({1024, 32}, 19, .4f);
    tyloi::state::KvOffloadSequence sequence(store, 32, 64);
    sequence.append(source.narrow(0, 0, 192));
    store->flush();
    if (metric(store, "qsa_kv_ram_bytes") != 4096 || metric(store, "qsa_kv_ssd_bytes") != 0)
        throw std::runtime_error("GPU eviction must enter RAM before SSD");
    sequence.append(source.narrow(0, 192, 832));
    store->flush();
    if (metric(store, "qsa_kv_resident_bytes") > 8192 || metric(store, "qsa_kv_ram_bytes") > 16384 ||
        metric(store, "qsa_kv_ssd_bytes") <= 0)
        throw std::runtime_error("KV tier limits or SSD overflow are incorrect");
    equal(sequence.gather({900, 1, 70, 900, 513}).dense(),
          source.index_select(0, tb::tensor(std::vector<int64_t>{900, 1, 70, 900, 513}).to(tyloi::kCUDA)),
          "KV three-tier gather", 0, 0);
    sequence.truncate(67);
    sequence.append(source.narrow(0, 67, 13));
    equal(sequence.range(0, 80).dense(), source.narrow(0, 0, 80), "KV truncate and partial-tail replay", 0, 0);
    sequence.reset();
    store->flush();
    if (sequence.position() || metric(store, "qsa_kv_resident_bytes") || metric(store, "qsa_kv_ram_bytes") ||
        metric(store, "qsa_kv_ssd_bytes"))
        throw std::runtime_error("KV reset must release all three tiers");
    config.ram_budget_bytes = 0;
    store = std::make_shared<tyloi::state::KvOffloadStore>(config);
    tyloi::state::KvOffloadSequence direct(store, 32, 64);
    direct.append(source.narrow(0, 0, 192));
    store->flush();
    if (metric(store, "qsa_kv_ram_bytes") || !metric(store, "qsa_kv_ssd_bytes"))
        throw std::runtime_error("zero RAM budget must spill directly to SSD");
    equal(direct.range(0, 64).dense(), source.narrow(0, 0, 64), "KV direct SSD restore", 0, 0);

    for (int width : {8, 256}) {
        std::weak_ptr<tyloi::state::KvOffloadStore> retired_store;
        {
            TestExecution execution;
            constexpr int hidden = 32, kv = 2, iw = 8, ih = 2, pool = 4, maximum = 384, budget = 64;
            const int heads = 4;
            tyloi::ops::QsaConfig cfg{heads,
                                      kv,
                                      width,
                                      ih,
                                      iw,
                                      pool,
                                      budget,
                                      maximum,
                                      1e-6,
                                      std::min(width, 8),
                                      10000.,
                                      {},
                                      false,
                                      {},
                                      execution.device,
                                      cuda_kv_quantization()};
            auto weights = qsa_offload::make_weights(hidden, cfg);
            tyloi::engine::KvOptions policy;
            policy.placement = "auto_ssd";
            policy.budget_policy = true;
            const auto layout = tyloi::cuda::test::qsa_placement::layout(cfg);
            policy.gpu_budget = layout.index_bytes() + 4 * layout.row_bytes();
            policy.ram_limit_set = true;
            policy.ram_limit = 8 << 10;
            policy.directory = directory.path.string();
            execution.executor.init_kv(policy, true);
            TestExecution reference_execution;
            auto owner_scope = execution.executor.enter();
            QsaFixture actual(execution.executor, weights, cfg), oracle(reference_execution.executor, weights, cfg);
            execution.executor.finalize_kv(execution.weights);
            store = execution.executor.kv_offload();
            if (!store)
                throw std::runtime_error("QSA parity requires the public SSD overflow owner");
            retired_store = store;
            const auto empty_gpu = metric(store, "qsa_kv_resident_bytes");
            const auto empty_ram = metric(store, "qsa_kv_ram_bytes");
            auto inputs = data({1, maximum, hidden}, 17, .4f);
            int64_t offset = 0;
            for (int tokens : {16, 49, 97, 128, 1}) {
                auto positions = tb::arange(offset, offset + tokens, inputs.options().dtype(tyloi::kInt64));
                auto history = tb::arange(offset + tokens, positions.options());
                auto x = inputs.narrow(1, offset, tokens);
                auto expected = oracle.forward(x, positions, history, true);
                auto result = actual.forward(x, positions, history, true);
                equal(result, expected, "QSA streamed dense/sparse prefill and decode");
                offset += tokens;
            }
            actual.truncate(67);
            oracle.truncate(67);
            auto positions = tb::arange(67, 80, inputs.options().dtype(tyloi::kInt64));
            auto history = tb::arange(80, positions.options());
            auto x = inputs.narrow(1, 67, 13);
            equal(actual.forward(x, positions, history, true), oracle.forward(x, positions, history, true),
                  "QSA streamed truncate/replay");
            store->flush();
            if (!metric(store, "qsa_kv_ssd_read_bytes") || !metric(store, "qsa_kv_h2d_bytes"))
                throw std::runtime_error("QSA parity must exercise RAM and SSD restoration: disk=" +
                                         std::to_string(metric(store, "qsa_kv_ssd_read_bytes")) +
                                         " h2d=" + std::to_string(metric(store, "qsa_kv_h2d_bytes")) +
                                         " width=" + std::to_string(width));
            actual.reset();
            store->flush();
            // Preallocated arenas belong to the session, while reset releases all
            // logical blocks and cold storage. The non-preallocated case above
            // still requires physical storage in every tier to return to zero.
            if (actual.position() || metric(store, "qsa_kv_resident_bytes") != empty_gpu ||
                metric(store, "qsa_kv_ram_bytes") != empty_ram || metric(store, "qsa_kv_ssd_bytes") ||
                metric(store, "qsa_kv_pending_bytes"))
                throw std::runtime_error("QSA reset did not restore its empty preallocated storage state");
            store.reset();
        }
        if (!retired_store.expired())
            throw std::runtime_error("QSA session teardown retained its KV storage owner");
    }
    std::cout << "CUDA KV GPU -> RAM LRU -> SSD overflow, exact block restore and QSA oracle parity PASS\n";
}

void selection_pipeline_case(const std::vector<std::int64_t>& widths) {
    const BatchTokenLayout layout(widths);
    TestExecution execution;
    tyloi::engine::KvOptions policy;
    policy.placement = "ram";
    policy.qsa_ram_bits = 8;
    policy.qsa_fixed_precision = true;
    execution.executor.init_kv(policy, true);
    auto owner = execution.executor.enter();
    constexpr int hidden = 32, heads = 4, kv = 2, width = 256, iw = 8, ih = 2, maximum = 128;
    const auto norm = data({width}, 1, .65f), inorm = data({iw}, 2, .65f);
    auto weights =
        qsa_weights(linear(hidden, heads * 2 * width, 1), linear(hidden, kv * width, 2), linear(hidden, kv * width, 3),
                    linear(heads * width, hidden, 4), linear(hidden, (ih + 1) * iw, 5), norm, norm, inorm, inorm);
    const tyloi::ops::QsaConfig config{heads,
                                       kv,
                                       width,
                                       ih,
                                       iw,
                                       4,
                                       16,
                                       maximum,
                                       1e-6,
                                       8,
                                       10000.,
                                       {},
                                       false,
                                       {},
                                       execution.device,
                                       cuda_kv_quantization()};
    using Qsa = tyloi::ops::Qsa;
    struct Batch {
        std::vector<std::unique_ptr<QsaFixture>> lanes;
        std::vector<Qsa::GraphRow> rows;
        std::optional<Qsa::Graph> plan;
        DenseTensor output;
        DecodeWindow window{mfq_current_cuda_stream()};
    } parallel, serial;
    for (auto* group : {&parallel, &serial})
        for (std::size_t i = 0; i < widths.size(); ++i)
            group->lanes.push_back(std::make_unique<QsaFixture>(execution.executor, weights, config));
    execution.executor.finalize_kv(execution.weights);

    auto input = data({layout.batch(), layout.width(), hidden}, 19, .7f);
    for (auto* group : {&parallel, &serial}) {
        std::vector<Qsa::Graph::Request> requests;
        std::vector<DenseTensor> histories;
        for (std::size_t i = 0; i < group->lanes.size(); ++i) {
            auto& lane = *group->lanes[i];
            const int n = 27 + 5 * int(i);
            const auto tokens = layout.width(i);
            const auto history = tb::arange(n, input.options().dtype(kInt64));
            const auto positions = tb::arange(n, n + tokens, history.options());
            lane.forward(data({1, n, hidden}, 31 + int(i), .7f), history, history, true, nullptr, {}, false, true);
            histories.push_back(history);
            requests.push_back({{{lane.operation.get(), lane.state.get()}}, n, maximum, 0, tokens, tokens});
            group->rows.push_back({lane.state.get(), positions, positions});
        }
        auto& plan = group->plan.emplace(std::move(requests), true);
        if (!plan.eligible(true))
            throw std::runtime_error("Independent RAM QSA graph is ineligible");
        plan.admit(1);
        std::vector<std::pair<Device, std::size_t>> pinned;
        const auto growth = plan.growth(&pinned);
        execution.budget.reserve_graph(growth, false, pinned);
        plan.materialize();
        for (std::size_t i = 0; i < histories.size(); ++i)
            plan.prepare(i, histories[i]);
        auto ffn = Executor::current_ffn();
        ffn.batch_serial = group == &serial;
        auto scope = execution.executor.enter(ffn);
        capture_test_window(
            group->window,
            [&] {
                group->output = group->lanes.front()->operation->forward_independent_graph(input, group->rows).dense();
            },
            [] {}, [&] { group->output = {}; });
    }
    for (int i = 0; i < 4; ++i) {
        input.copy_(data(input.sizes().vec(), 73 + i, .65f));
        parallel.window.run();
        serial.window.run();
        if (!parallel.output.is_contiguous() || parallel.output.dim() != 3 ||
            parallel.output.size(0) != layout.batch() || parallel.output.size(1) != layout.width() ||
            parallel.output.size(2) != heads * width)
            throw std::runtime_error("RAM QSA output lost its batch layout");
        equal(parallel.output, serial.output, "RAM QSA selection pipeline changed attention", 0.f, 0.f);
    }
}

} // namespace tyloi::cuda::test::qsa_offload
