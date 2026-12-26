#pragma once
#include "capture_fixture.h"
#include "execution_fixture.h"
#include "qsa_placement_fixture.h"
#include "engine/backends/cuda/native/env.h"
#include <filesystem>

void qsa_scalar_history_chain_case() {
    int cases = 0, scalar_replays = 0, chain_replays = 0;
    for (int mode : {0, 1, 2})
        for (int width : {32, 256}) {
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
            std::shared_ptr<KvMemoryManager> memory;
            if (mode) {
                tyloi::engine::KvOptions policy;
                policy.placement = mode == 1 ? "auto" : "auto_ssd";
                policy.budget_policy = true;
                policy.gpu_budget = 2 * (maximum + maximum / pool) * iw * 2 + 8 * kv * width * 4;
                policy.ram_limit_set = true;
                policy.ram_limit = mode == 1 ? 2 * maximum * kv * width * 4 : 256;
                policy.directory = (std::filesystem::current_path() / "qsa-scalar-history-chain-test").string();
                execution.executor.init_kv(policy, true);
                memory = execution.executor.kv_memory();
            }
            QsaFixture actual(execution.executor, weights, cfg), oracle(execution.executor, weights, cfg);
            if (memory)
                memory->finalize(execution.weights);
            auto inputs = data({1, maximum, hidden}, 17, .4f);
            auto history = tb::arange(6, inputs.options().dtype(tyloi::kInt64));
            actual.forward(inputs.narrow(1, 0, 6), history, history, true);
            oracle.forward(inputs.narrow(1, 0, 6), history, history, true);
            actual.prepare_graph(history, maximum);
            oracle.prepare_graph(history, maximum);
            std::map<int, std::unique_ptr<Cell>> chains;
            Cell scalar(1, hidden), next_actual(1, hidden), next_oracle(1, hidden);
            const auto compare_state = [&] {
                if (!actual.supports_session())
                    return;
                tyloi::ops::Qsa::Snapshot a, b;
                std::size_t bytes = 0;
                actual.capture_session(a, actual.position(), bytes);
                oracle.capture_session(b, oracle.position(), bytes);
                equal(a.keys ? a.keys.dense() : DenseTensor{}, b.keys ? b.keys.dense() : DenseTensor{},
                      "scalar-chain KV keys", 0, 0);
                equal(a.values ? a.values.dense() : DenseTensor{}, b.values ? b.values.dense() : DenseTensor{},
                      "scalar-chain KV values", 0, 0);
                equal(a.index ? a.index.dense() : DenseTensor{}, b.index ? b.index.dense() : DenseTensor{},
                      "scalar-chain indexer", 0, 0);
            };
            const auto run = [&](int tokens) {
                const auto start = actual.position();
                auto positions = tb::arange(start, start + tokens, history.options());
                auto& cell = chains[tokens];
                if (!cell)
                    cell = std::make_unique<Cell>(tokens, hidden);
                cell->x.copy_(inputs.narrow(1, start, tokens));
                cell->pos.copy_(positions);
                if (!cell->window.valid())
                    tyloi::cuda::test::capture_test_window(
                        cell->window,
                        [&] {
                            for (int row = 0; row < tokens; ++row)
                                actual.forward_graph(cell->x.narrow(1, row, 1), cell->pos.narrow(0, row, 1),
                                                     cell->pos.narrow(0, row, 1), {}, true, true);
                        },
                        [] {}, [] {});
                cell->window.run();
                actual.advance_graph(tokens);
                ++chain_replays;
                for (int row = 0; row < tokens; ++row) {
                    scalar.x.copy_(inputs.narrow(1, start + row, 1));
                    scalar.pos.copy_(positions.narrow(0, row, 1));
                    if (!scalar.window.valid())
                        tyloi::cuda::test::capture_test_window(
                            scalar.window,
                            [&] { oracle.forward_graph(scalar.x, scalar.pos, scalar.pos, {}, true, true); }, [] {},
                            [] {});
                    scalar.window.run();
                    oracle.advance_graph(1);
                    ++scalar_replays;
                }
                history = tb::cat({history, positions}, -1);
                compare_state();
                const auto next = actual.position();
                auto next_positions = tb::arange(next, next + 1, history.options());
                for (auto* next_cell : {&next_actual, &next_oracle}) {
                    next_cell->x.copy_(inputs.narrow(1, next, 1));
                    next_cell->pos.copy_(next_positions);
                }
                if (!next_actual.window.valid())
                    tyloi::cuda::test::capture_test_window(
                        next_actual.window,
                        [&] {
                            next_actual.output = actual.forward_graph(next_actual.x, next_actual.pos, next_actual.pos);
                        },
                        [] {}, [&] { next_actual.output = {}; });
                if (!next_oracle.window.valid())
                    tyloi::cuda::test::capture_test_window(
                        next_oracle.window,
                        [&] {
                            next_oracle.output = oracle.forward_graph(next_oracle.x, next_oracle.pos, next_oracle.pos);
                        },
                        [] {}, [&] { next_oracle.output = {}; });
                next_actual.window.run();
                actual.advance_graph(1);
                next_oracle.window.run();
                oracle.advance_graph(1);
                equal(next_actual.output, next_oracle.output, "scalar-chain next-token readout", 0, 0);
                history = tb::cat({history, next_positions}, -1);
                compare_state();
                ++cases;
            };
            for (int tokens : {2, 3, 4, 6, 8, 2, 3})
                run(tokens);
            actual.truncate(13);
            oracle.truncate(13);
            history = history.narrow(0, 0, 13);
            run(4);
            run(2);
        }
    std::cout << "QSA scalar history chain exact KV/index/readout, repeated graph, rollback, GPU/RAM/SSD PASS cases="
              << cases << " scalar_replays=" << scalar_replays << " chain_replays=" << chain_replays << '\n';
}

void qsa_history_prime_case() {
    int cases = 0;
    for (int mode : {0, 1, 2}) {
        tyloi::cuda::test::qsa_placement::Directory directory("qsa-history-prime-test");
        TestExecution execution;
        constexpr int hidden = 32, heads = 4, kv = 2, width = 32, iw = 8, ih = 2, pool = 4, maximum = 512, budget = 64;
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
        std::shared_ptr<KvMemoryManager> memory;
        if (mode) {
            tyloi::engine::KvOptions policy;
            policy.placement = mode == 1 ? "auto" : "auto_ssd";
            policy.budget_policy = true;
            const auto layout = tyloi::cuda::test::qsa_placement::layout(cfg);
            policy.gpu_budget = layout.index_bytes() + 4 * layout.row_bytes();
            policy.ram_limit_set = true;
            policy.ram_limit = mode == 1 ? layout.raw_bytes() : 256;
            policy.directory = directory.path.string();
            execution.executor.init_kv(policy, true);
            memory = execution.executor.kv_memory();
        }
        TestExecution reference_execution;
        auto owner_scope = execution.executor.enter();
        QsaFixture actual(execution.executor, weights, cfg), oracle(reference_execution.executor, weights, cfg);
        if (memory)
            memory->finalize(execution.weights);
        if (memory && bool(memory->offload()) != (mode == 2))
            throw std::runtime_error("history priming did not select the requested RAM/SSD placement");
        auto inputs = data({1, maximum, hidden}, 17, .4f);
        int64_t offset = 0;
        for (int tokens : {17, 128, 257}) {
            auto positions = tb::arange(offset, offset + tokens, inputs.options().dtype(tyloi::kInt64));
            auto full = tb::arange(offset + tokens, positions.options());
            auto x = inputs.narrow(1, offset, tokens);
            oracle.forward(x, positions, full, true);
            if (actual.forward(x, positions, full, true, nullptr, {}, true, true).defined())
                throw std::runtime_error("history priming computed an unused attention output");
            offset += tokens;
            if (actual.position() != offset)
                throw std::runtime_error("history priming did not advance KV");
            if (actual.supports_session()) {
                tyloi::ops::Qsa::Snapshot a, b;
                std::size_t bytes = 0;
                actual.capture_session(a, offset, bytes);
                oracle.capture_session(b, offset, bytes);
                equal(a.keys ? a.keys.dense() : DenseTensor{}, b.keys ? b.keys.dense() : DenseTensor{},
                      "history priming keys", 0, 0);
                equal(a.values ? a.values.dense() : DenseTensor{}, b.values ? b.values.dense() : DenseTensor{},
                      "history priming values", 0, 0);
                equal(a.index ? a.index.dense() : DenseTensor{}, b.index ? b.index.dense() : DenseTensor{},
                      "history priming index", 0, 0);
            }
            auto next = tb::arange(offset, offset + 1, positions.options());
            actual.prepare_graph(full, maximum);
            {
                auto next_x = inputs.narrow(1, offset, 1);
                DecodeWindow window(mfq_current_cuda_stream());
                tyloi::cuda::test::capture_test_window(
                    window, [&] { actual.forward_graph(next_x, next, next, {}, true, true); }, [] {}, [] {});
                window.run();
                actual.advance_graph(1);
            }
            oracle.forward(inputs.narrow(1, offset, 1), next, tb::arange(offset + 1, positions.options()), true);
            actual.leave_graph();
            ++offset;
            next = tb::arange(offset, offset + 1, positions.options());
            full = tb::arange(offset + 1, positions.options());
            x = inputs.narrow(1, offset, 1);
            equal(actual.forward(x, next, full, true), oracle.forward(x, next, full, true),
                  "history priming next-token readout");
            ++offset;
            ++cases;
        }
        actual.truncate(65);
        oracle.truncate(65);
        auto positions = tb::arange(65, 73, inputs.options().dtype(tyloi::kInt64));
        auto full = tb::arange(73, positions.options()), x = inputs.narrow(1, 65, 8);
        equal(actual.forward(x, positions, full, true), oracle.forward(x, positions, full, true),
              "history priming rollback and continuation");
        ++cases;
    }
    std::cout << "QSA cache-only priming cases=" << cases << " exact KV/index and continuation oracle PASS\n";
}

void qsa_prefill_fusion_case() {
    struct Setting {
        std::string old;
        Setting() {
            if (const auto* p = tyloi::cuda::env_lookup("TYLOINFER_QSA_PREFILL_FUSED"))
                old = p;
        }
        static void set(const char* p) {
            if (*p)
                tyloi::cuda::env_set("TYLOINFER_QSA_PREFILL_FUSED", p);
            else
                tyloi::cuda::env_clear("TYLOINFER_QSA_PREFILL_FUSED");
        }
        ~Setting() { set(old.c_str()); }
    } setting;
    int cases = 0, grouped_calls = 0;
    for (int width : {8, 256})
        for (bool grouped : {false, true}) {
            TestExecution execution;
            constexpr int hidden = 32, kv = 2, iw = 8, ih = 2, pool = 4, maximum = 2048, budget = 512;
            const int heads = width == 256 ? 24 : 4;
            auto norm = data({width}, 1, 0), inorm = data({iw}, 1, 0);
            auto weights = qsa_weights(linear(hidden, heads * 2 * width, 1), linear(hidden, kv * width, 2),
                                       linear(hidden, kv * width, 3), linear(heads * width, hidden, 4),
                                       linear(hidden, (ih + 1) * iw, 5), norm, norm, inorm, inorm);
            execution.executor.mode().compute.attention_grouped = grouped;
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
            QsaFixture actual(execution.executor, weights, cfg), oracle(execution.executor, weights, cfg);
            const auto projected = [&](const DenseTensor& input) {
                std::vector<tyloi::Tensor> result;
                if (grouped && input.size(1) > 1) {
                    result = actual.project_inputs(input);
                    if (result.size() != 4)
                        throw std::runtime_error("QSA public grouped projection lost an input role");
                    ++grouped_calls;
                }
                return result;
            };
            auto inputs = data({1, maximum, hidden}, 17, .4f);
            int64_t offset = 0;
            for (int tokens : {128, 257, 511, 512, 1}) {
                auto positions = tb::arange(offset, offset + tokens, inputs.options().dtype(tyloi::kInt64));
                auto history = tb::arange(offset + tokens, positions.options());
                auto x = inputs.narrow(1, offset, tokens);
                Setting::set("0");
                auto expected = oracle.forward(x, positions, history, true);
                Setting::set("1");
                auto result = actual.forward(x, positions, history, true, nullptr, projected(x));
                equal(result, expected, "QSA prefill fused projection/normalization/RoPE");
                ++cases;
                offset += tokens;
            }
            actual.truncate(385);
            oracle.truncate(385);
            auto positions = tb::arange(385, 642, inputs.options().dtype(tyloi::kInt64));
            auto history = tb::arange(642, positions.options());
            auto x = inputs.narrow(1, 385, 257);
            Setting::set("0");
            auto expected = oracle.forward(x, positions, history, true);
            Setting::set("1");
            auto result = actual.forward(x, positions, history, true, nullptr, projected(x));
            equal(result, expected, "QSA prefill cache truncation and replay");
            ++cases;
        }
    if (grouped_calls != 10)
        throw std::runtime_error("QSA prefill grouped projections were not used for every large chunk");
    std::cout << "QSA prefill fusion cases=" << cases << " grouped_calls=" << grouped_calls
              << " dense/sparse prefixes, changing chunk sizes, decode transition, cache truncation PASS\n";
}
