#include "decode_window_cases.h"

#include "capture_fixture.h"
#include "execution_fixture.h"
#include "qsa_placement_fixture.h"
#include "attention_runtime_fixture.h"
#include "attention_window_fixture.h"
#include "engine/backends/cuda/native/env.h"

#include <filesystem>
#include <iostream>

namespace tyloi::cuda::test::decode_qsa_prefill {
using namespace ::tyloi;
using namespace ::tyloi::cuda;
using namespace ::tyloi::cuda::test;
namespace tb = ::tyloi::cuda;
using attention_window::data;
using attention_window::equal;

void qsa_history_prime_case() {
    int cases = 0;
    for (int mode : {0, 1, 2}) {
        tyloi::cuda::test::qsa_placement::Directory directory("qsa-history-prime-test");
        TestExecution execution;
        constexpr int hidden = 32, heads = 4, kv = 2, width = 32, iw = 8, ih = 2, pool = 4, maximum = 512, budget = 64;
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

} // namespace tyloi::cuda::test::decode_qsa_prefill
