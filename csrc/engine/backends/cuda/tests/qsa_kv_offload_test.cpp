#include "qsa_kv_offload_test.h"
#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"

#include <exception>
#include <iostream>
#include <optional>

namespace tyloi::cuda::test::qsa_offload {
static void selection_pipeline_case(const std::vector<std::int64_t>& widths) {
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

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        return 77;
    TestExecution execution;
    const auto stream = mfq_current_cuda_stream();
    auto graph_pool =
        tyloi::cuda::GraphPoolLease::acquire(tyloi::cuda::default_context(mfq_current_cuda_device()), stream);
    tyloi::cuda::test::qsa_offload::qsa_kv_offload_case();
    tyloi::cuda::test::qsa_offload::qsa_reserved_staging_case();
    for (int tokens : {1, 2, 3, 4})
        tyloi::cuda::test::qsa_offload::selection_pipeline_case({tokens, tokens, tokens, tokens});
    tyloi::cuda::test::qsa_offload::selection_pipeline_case({1, 1});
    tyloi::cuda::test::qsa_offload::selection_pipeline_case({2, 1, 1});
    tyloi::cuda::test::qsa_offload::selection_pipeline_case({1, 4, 2, 1});
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::cout.flush();
    graph_pool.reset();
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
