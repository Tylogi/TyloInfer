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
#include <stdexcept>

namespace tyloi::cuda::test::qsa_offload {
namespace tb = ::tyloi::cuda;
using attention_window::Cell;
using attention_window::data;
using attention_window::equal;

void qsa_streamed_graph_case(double quantization_bits) {
    if (!tyloi::state::kv_bits_valid(quantization_bits))
        throw std::invalid_argument("invalid QSA stream graph quantization bits");
    for (int width : {32, 256}) {
        tyloi::cuda::test::qsa_placement::Directory directory("qsa-stream-graph-test");
        TestExecution execution;
        constexpr int hidden = 32, heads = 4, kv = 2, iw = 8, ih = 2, pool = 4, maximum = 128, budget = 16;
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
                                  {quantization_bits}};
        auto weights = qsa_offload::make_weights(hidden, cfg);
        tyloi::memory::KvOptions policy;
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
        auto history = tb::arange(6, inputs.options().dtype(tensor::kInt64));
        const auto eager = [&](QsaFixture& a, QsaFixture& b, const tensor::DenseTensor& input,
                               const tensor::DenseTensor& positions, const tensor::DenseTensor& full) {
            return b.forward(a.forward(input, positions, full, true), positions, full, true);
        };
        equal(eager(first, second, inputs.narrow(1, 0, 6), history, history),
              eager(oracle_first, oracle_second, inputs.narrow(1, 0, 6), history, history), "streamed graph prompt");
        first.prepare_graph(history, maximum);
        second.prepare_graph(history, maximum);
        std::map<int, tensor::DenseTensor> first_outputs;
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

void qsa_tail_graph_case() {
    for (const std::string placement : {"vram", "ram", "auto_ssd", "vram_fp16"}) {
        tyloi::cuda::test::qsa_placement::Directory directory("qsa-tail-graph-test");
        TestExecution execution, reference_execution;
        constexpr int hidden = 32, heads = 4, kv = 2, width = 256, iw = 8, ih = 2, pool = 4, maximum = 128, budget = 16;
        const tyloi::ops::QsaConfig cfg{heads, kv, width,  ih, iw,    pool, budget,           maximum,
                                        1e-6,  8,  10000., {}, false, {},   execution.device, {}};
        auto weights = qsa_offload::make_weights(hidden, cfg);
        tyloi::memory::KvOptions policy;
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
        execution.executor.finalize_kv();
        reference_execution.executor.finalize_kv();
        const auto inputs = data({1, maximum, hidden}, 17, .4f);
        const auto second_inputs = data({1, maximum, hidden}, 29, .3f);
        auto history = tb::arange(6, inputs.options().dtype(tensor::kInt64));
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
            std::vector<std::pair<tensor::Device, std::size_t>> pinned;
            const auto growth = plan.growth(&pinned);
            execution.budget.reserve_graph(growth, false, pinned);
            plan.materialize();
            plan.prepare(0, history);
            Cell cell(tokens, hidden);
            auto second_input = tb::empty_like(cell.x);
            tensor::DenseTensor second_output;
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
            const auto prime = [&](QsaFixture& fixture, const tensor::DenseTensor& source) {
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
            const auto replay = [&](const tensor::DenseTensor& source, const char* label) {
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

} // namespace tyloi::cuda::test::qsa_offload
