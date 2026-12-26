#pragma once
#include "engine/backends/cuda/executor/recurrent_copy_batch.h"
#include "attention_runtime_fixture.h"
#include "attention_window_fixture.h"
#include "qsa_placement_fixture.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/attention/kv/quantization.h"
#include "engine/state/kv/offload.h"
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>

namespace tyloi::cuda::test::qsa_offload {

namespace tb = ::tyloi::cuda;
using attention_window::Cell;
using attention_window::data;
using attention_window::equal;
using attention_window::linear;

inline void qsa_reserved_staging_case() {
    TestExecution execution;
    tyloi::engine::KvOptions policy;
    policy.placement = "ram";
    policy.qsa_ram_bits = 8;
    policy.qsa_fixed_precision = true;
    execution.executor.init_kv(policy, true);
    constexpr int hidden = 32, heads = 4, kv = 2, width = 256, iw = 8, ih = 2, pool = 4, maximum = 64, budget = 16;
    const auto norm = data({width}, 1, 0), inorm = data({iw}, 1, 0);
    auto weights =
        qsa_weights(linear(hidden, heads * 2 * width, 1), linear(hidden, kv * width, 2), linear(hidden, kv * width, 3),
                    linear(heads * width, hidden, 4), linear(hidden, (ih + 1) * iw, 5), norm, norm, inorm, inorm);
    const tyloi::ops::QsaConfig cfg{heads, kv, width,  ih, iw,    pool, budget,           maximum,
                                    1e-6,  8,  10000., {}, false, {},   execution.device, cuda_kv_quantization()};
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

inline void qsa_streamed_graph_case() {
    for (int width : {32, 256}) {
        tyloi::cuda::test::qsa_placement::Directory directory("qsa-stream-graph-test");
        TestExecution execution;
        constexpr int hidden = 32, heads = 4, kv = 2, iw = 8, ih = 2, pool = 4, maximum = 128, budget = 16;
        auto norm = data({width}, 1, 0), inorm = data({iw}, 1, 0);
        auto weights = qsa_weights(linear(hidden, heads * 2 * width, 1), linear(hidden, kv * width, 2),
                                   linear(hidden, kv * width, 3), linear(heads * width, hidden, 4),
                                   linear(hidden, (ih + 1) * iw, 5), norm, norm, inorm, inorm);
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
        tyloi::engine::KvOptions policy;
        policy.placement = "auto_ssd";
        policy.budget_policy = true;
        const auto layout = tyloi::cuda::test::qsa_placement::layout(cfg);
        policy.gpu_budget = 2 * layout.index_bytes() + 4 * layout.row_bytes();
        policy.ram_limit_set = true;
        policy.ram_limit = 256;
        policy.directory = directory.path.string();
        execution.executor.init_kv(policy, true);
        auto memory = execution.executor.kv_memory();
        TestExecution reference_execution;
        auto owner_scope = execution.executor.enter();
        QsaFixture first(execution.executor, weights, cfg), second(execution.executor, weights, cfg);
        QsaFixture oracle_first(reference_execution.executor, weights, cfg),
            oracle_second(reference_execution.executor, weights, cfg);
        memory->finalize(execution.weights);
        if (!memory->offload())
            throw std::runtime_error("streamed graph oracle requires SSD overflow");
        auto inputs = data({1, maximum, hidden}, 17, .4f);
        auto history = tb::arange(6, inputs.options().dtype(tyloi::kInt64));
        const auto eager = [&](QsaFixture& a, QsaFixture& b, const DenseTensor& input, const DenseTensor& positions,
                               const DenseTensor& full) {
            return b.forward(a.forward(input, positions, full, true), positions, full, true);
        };
        equal(eager(first, second, inputs.narrow(1, 0, 6), history, history),
              eager(oracle_first, oracle_second, inputs.narrow(1, 0, 6), history, history), "streamed graph prompt");
        first.prepare_graph(history, maximum);
        second.prepare_graph(history, maximum);
        std::map<int, DenseTensor> first_outputs;
        std::map<int, std::unique_ptr<Cell>> cells;
        const auto run = [&](int tokens) {
            const auto start = first.position();
            auto positions = tb::arange(start, start + tokens, history.options());
            auto& cell = cells[tokens];
            if (!cell)
                cell = std::make_unique<Cell>(tokens, hidden);
            auto& first_output = first_outputs[tokens];
            if (!first_output.defined()) {
                const tyloi::cuda::ResidentAllocationScope resident;
                first_output = tb::empty({1, tokens, hidden}, inputs.options());
            }
            cell->x.copy_(inputs.narrow(1, start, tokens));
            cell->pos.copy_(positions);
            if (!cell->window.valid())
                tyloi::cuda::test::capture_test_window(
                    cell->window,
                    [&] {
                        auto branch = first.forward_graph(cell->x, cell->pos, cell->pos);
                        first_output.copy_(branch);
                        cell->output = second.forward_graph(branch, cell->pos, cell->pos);
                    },
                    [] {}, [&] { cell->output = {}; });
            if (cell->window.segments() != 3)
                throw std::runtime_error("two streamed layers did not split into three graphs");
            cell->window.run();
            first.advance_graph(tokens);
            second.advance_graph(tokens);
            history = tb::cat({history, positions}, -1);
            const auto label = "streamed QSA graph against resident eager oracle width=" + std::to_string(width) +
                               " start=" + std::to_string(start) + " tokens=" + std::to_string(tokens);
            const auto first_expected = oracle_first.forward(inputs.narrow(1, start, tokens), positions, history, true);
            equal(first_output, first_expected, (label + " layer=0").c_str());
            const auto expected = oracle_second.forward(first_expected, positions, history, true);
            equal(cell->output, expected, (label + " layer=1").c_str());
        };
        for (int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 1, 3, 6})
            run(tokens);
        for (auto* layer : {&first, &second, &oracle_first, &oracle_second})
            layer->truncate(13);
        history = history.narrow(0, 0, 13);
        run(6);
        run(1);
        bool disk_read = false;
        for (const auto& [name, value] : memory->offload()->metrics())
            if (name == "qsa_kv_ssd_reads")
                disk_read = value > 0;
        if (!disk_read)
            throw std::runtime_error("streamed QSA graph oracle did not read SSD");
    }
    std::cout << "Streamed QSA M=1..8, shared staging across layers, changing positions and rollback oracle PASS\n";
}

inline void qsa_tail_graph_case() {
    for (const std::string placement : {"vram", "ram", "auto_ssd", "vram_fp16"}) {
        tyloi::cuda::test::qsa_placement::Directory directory("qsa-tail-graph-test");
        TestExecution execution, reference_execution;
        constexpr int hidden = 32, heads = 4, kv = 2, width = 256, iw = 8, ih = 2, pool = 4, maximum = 128, budget = 16;
        const auto norm = data({width}, 1, 0), inorm = data({iw}, 1, 0);
        auto weights = qsa_weights(linear(hidden, heads * 2 * width, 1), linear(hidden, kv * width, 2),
                                   linear(hidden, kv * width, 3), linear(heads * width, hidden, 4),
                                   linear(hidden, (ih + 1) * iw, 5), norm, norm, inorm, inorm);
        const tyloi::ops::QsaConfig cfg{heads, kv, width,  ih, iw,    pool, budget,           maximum,
                                        1e-6,  8,  10000., {}, false, {},   execution.device, cuda_kv_quantization()};
        tyloi::engine::KvOptions policy;
        const bool resident_fp16 = placement == "vram_fp16";
        policy.placement = resident_fp16 ? "vram" : placement;
        if (!resident_fp16) {
            policy.qsa_ram_bits = 8;
            policy.qsa_fixed_precision = true;
        }
        if (placement == "auto_ssd") {
            const auto layout = tyloi::cuda::test::qsa_placement::layout(cfg);
            policy.budget_policy = true;
            policy.gpu_budget = layout.index_bytes() + 4 * layout.row_bytes();
            policy.ram_limit_set = true;
            policy.ram_limit = 256;
            policy.directory = directory.path.string();
            policy.qsa_directory = directory.path.string();
        }
        execution.executor.init_kv(policy, true);
        reference_execution.executor.init_kv(policy, true);
        auto owner_scope = execution.executor.enter();
        QsaFixture actual(execution.executor, weights, cfg), oracle(reference_execution.executor, weights, cfg);
        QsaFixture second(execution.executor, weights, cfg), second_oracle(reference_execution.executor, weights, cfg);
        execution.executor.finalize_kv(execution.weights);
        reference_execution.executor.finalize_kv(reference_execution.weights);
        const auto inputs = data({1, maximum, hidden}, 17, .4f);
        const auto second_inputs = data({1, maximum, hidden}, 29, .3f);
        auto history = tb::arange(6, inputs.options().dtype(tyloi::kInt64));
        for (auto* fixture : {&actual, &oracle})
            fixture->forward(inputs.narrow(1, 0, 6), history, history, true, nullptr, {}, false, true);
        for (auto* fixture : {&second, &second_oracle})
            fixture->forward(second_inputs.narrow(1, 0, 6), history, history, true, nullptr, {}, false, true);
        const auto run = [&](int tokens) {
            using Graph = tyloi::ops::Qsa::Graph;
            Graph plan({{{{actual.operation.get(), actual.state.get()}, {second.operation.get(), second.state.get()}},
                         actual.position(),
                         maximum,
                         0,
                         1,
                         tokens,
                         1}},
                       false);
            if (!plan.eligible(true))
                throw std::runtime_error("QSA tail graph is ineligible");
            plan.admit(tokens, 0, true);
            std::vector<std::pair<tyloi::Device, std::size_t>> pinned;
            const auto growth = plan.growth(&pinned);
            execution.budget.reserve_graph(growth, false, pinned);
            plan.materialize();
            plan.prepare(0, history);
            Cell cell(tokens, hidden);
            auto second_input = tb::empty_like(cell.x);
            DenseTensor second_output;
            const auto evaluate = [&] {
                const auto start = actual.position();
                auto positions = tb::arange(start, start + tokens, history.options());
                cell.x.copy_(inputs.narrow(1, start, tokens));
                cell.pos.copy_(positions);
                second_input.copy_(second_inputs.narrow(1, start, tokens));
                if (!cell.window.valid())
                    tyloi::cuda::test::capture_test_window(
                        cell.window,
                        [&] {
                            cell.output = actual.forward_graph(cell.x, cell.pos, cell.pos, {}, true, false, true);
                            second_output =
                                second.forward_graph(second_input, cell.pos, cell.pos, {}, true, false, true);
                        },
                        [] {},
                        [&] {
                            cell.output = {};
                            second_output = {};
                        });
                cell.window.run();
                actual.advance_graph(tokens, 1);
                second.advance_graph(tokens, 1);
                history = tb::arange(start + tokens, history.options());
                const auto expected = oracle.forward(cell.x, positions, history, true).narrow(1, tokens - 1, 1);
                const auto label =
                    "QSA history/tail projection reuse " + placement + " tokens=" + std::to_string(tokens);
                equal(cell.output, expected, label.c_str());
                equal(second_output,
                      second_oracle.forward(second_input, positions, history, true).narrow(1, tokens - 1, 1),
                      (label + " second layer").c_str());
                if (actual.position() != oracle.position())
                    throw std::runtime_error("QSA tail cache position mismatch");
            };
            evaluate();
            const std::array<std::int64_t, 1> positions{actual.position()};
            if (!plan.refresh(positions))
                throw std::runtime_error("QSA tail replay plan could not be refreshed");
            plan.materialize();
            plan.prepare(0, history);
            evaluate();
        };
        for (int tokens : {1, 2, 3, 4, 2, 7, 8}) {
            run(tokens);
            if (actual.position() % 4) {
                const auto keep = actual.position() - 1;
                {
                    tyloi::cuda::RecurrentCopyBatch copies;
                    actual.truncate(keep);
                    second.truncate(keep);
                    copies.flush();
                }
                oracle.truncate(keep);
                second_oracle.truncate(keep);
                history = history.narrow(0, 0, keep);
                run(1);
            }
        }
        for (auto* fixture : {&actual, &oracle, &second, &second_oracle})
            fixture->truncate(11);
        history = history.narrow(0, 0, 11);
        run(3);
        run(1);
        if (resident_fp16) {
            if (!actual.operation->managed_memory(*actual.state))
                throw std::runtime_error("Expected resident QSA graph storage");
            // Keep the captured addresses while replacing the sparse history twice.
            constexpr int prefix = 2 * budget;
            auto past = tb::arange(prefix, history.options());
            auto full = tb::arange(prefix + 1, history.options());
            const auto prime = [&](QsaFixture& fixture, const DenseTensor& source) {
                fixture.reset();
                fixture.forward(source.narrow(1, 0, prefix), past, past, true, nullptr, {}, false, true);
            };
            prime(actual, inputs);
            tyloi::ops::Qsa::Snapshot saved;
            std::size_t bytes = 0;
            actual.capture_session(saved, prefix, bytes);
            using Graph = tyloi::ops::Qsa::Graph;
            Graph plan({{{{actual.operation.get(), actual.state.get()}}, prefix, maximum}}, true);
            plan.admit();
            plan.layout();
            execution.budget.reserve_graph(plan.growth(), false);
            Cell cell(1, hidden);
            cell.x.copy_(inputs.narrow(1, prefix, 1));
            cell.pos.copy_(full.narrow(0, prefix, 1));
            const auto replay = [&](const DenseTensor& source, const char* label) {
                prime(oracle, source);
                if (cell.window.valid() && !plan.refresh(std::array<std::int64_t, 1>{prefix}))
                    throw std::runtime_error("Resident QSA replay lost its layout");
                plan.materialize();
                plan.prepare(0, past);
                if (!cell.window.valid())
                    tyloi::cuda::test::capture_test_window(
                        cell.window, [&] { cell.output = actual.forward_graph(cell.x, cell.pos, cell.pos); }, [] {},
                        [&] { cell.output = {}; });
                cell.window.run();
                actual.advance_graph(1);
                equal(cell.output, oracle.forward(cell.x, cell.pos, full, true), label);
            };
            replay(inputs, "Resident QSA first replay");
            prime(actual, second_inputs);
            replay(second_inputs, "Resident QSA replay after new prefill");
            actual.operation->restore_session(*actual.state, saved, prefix);
            replay(inputs, "Resident QSA replay after prefix restore");
        }
        std::cout << "QSA history/tail projection reuse, replay and rollback " << placement << " PASS\n";
    }
}

inline void qsa_kv_offload_case() {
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
            auto norm = data({width}, 1, 0), inorm = data({iw}, 1, 0);
            auto weights = qsa_weights(linear(hidden, heads * 2 * width, 1), linear(hidden, kv * width, 2),
                                       linear(hidden, kv * width, 3), linear(heads * width, hidden, 4),
                                       linear(hidden, (ih + 1) * iw, 5), norm, norm, inorm, inorm);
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

} // namespace tyloi::cuda::test::qsa_offload
