#include "decode_window_cases.h"
#include "capture_fixture.h"
#include "attention_window_fixture.h"
#include "execution_fixture.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/models/source/model.h"
#include "attention_runtime_fixture.h"
#include "engine/backends/cuda/ops/attention/kv/quantization.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <cstdlib>
namespace tb = tyloi::cuda;
using tyloi::DenseTensor;
using namespace tyloi::cuda;
using namespace tyloi;
using namespace tyloi::models::qwen4_exp;
using tyloi::cuda::test::gdn_weights;
using tyloi::cuda::test::GdnFixture;
using tyloi::cuda::test::qsa_weights;
using tyloi::cuda::test::QsaFixture;
using tyloi::cuda::test::attention_window::Cell;
using tyloi::cuda::test::attention_window::data;
using tyloi::cuda::test::attention_window::equal;
namespace {
class GdnTileScope {
    std::string previous_;
    bool present_;
    static void set(const char* value) {
        if (*value)
            tyloi::cuda::env_set("TYLOINFER_GDN_DECODE_TILES", value);
        else
            tyloi::cuda::env_clear("TYLOINFER_GDN_DECODE_TILES");
    }

  public:
    explicit GdnTileScope(int tiles) : present_(tyloi::cuda::env_lookup("TYLOINFER_GDN_DECODE_TILES") != nullptr) {
        if (present_)
            previous_ = tyloi::cuda::env_lookup("TYLOINFER_GDN_DECODE_TILES");
        set(std::to_string(tiles).c_str());
    }
    ~GdnTileScope() {
        try {
            set(present_ ? previous_.c_str() : "");
        } catch (...) {
        }
    }
};
void segmented_sort_graph_case() {
    int ordinary = 0, changing = 0;
    for (const auto shape : std::vector<std::vector<int64_t>>{{1, 1024}, {3, 2051}, {256, 1}})
        for (bool descending : {false, true}) {
            const auto rows = shape[0], columns = shape[1];
            const auto make_values = [&](int salt) {
                std::vector<float> values(rows * columns);
                for (int64_t row = 0; row < rows; ++row)
                    for (int64_t column = 0; column < columns; ++column)
                        values[row * columns + column] = float((column * 37 + row * 13 + salt * 11) % 23 - 11) * .125f;
                return values;
            };
            auto input = tb::tensor(make_values(0)).reshape(shape).to(tyloi::kCUDA);
            const auto check = [&](const DenseTensor& keys, const DenseTensor& indices, int salt) {
                const auto values = make_values(salt);
                auto actual_keys = keys.contiguous().cpu(), actual_indices = indices.contiguous().cpu();
                if (actual_keys.sizes() != input.sizes() || actual_indices.sizes() != input.sizes() ||
                    actual_keys.scalar_type() != tyloi::kFloat32 || actual_indices.scalar_type() != tyloi::kInt64)
                    throw std::runtime_error("segmented sort output geometry differs");
                for (int64_t row = 0; row < rows; ++row) {
                    std::vector<int64_t> order(columns);
                    for (int64_t column = 0; column < columns; ++column)
                        order[column] = column;
                    std::stable_sort(order.begin(), order.end(), [&](int64_t left, int64_t right) {
                        return descending ? values[row * columns + left] > values[row * columns + right]
                                          : values[row * columns + left] < values[row * columns + right];
                    });
                    for (int64_t column = 0; column < columns; ++column) {
                        const auto offset = row * columns + column;
                        if (actual_indices.data_ptr<int64_t>()[offset] != order[column] ||
                            actual_keys.data_ptr<float>()[offset] != values[row * columns + order[column]])
                            throw std::runtime_error("segmented sort stable values/indices differ");
                    }
                }
            };
            auto result = tb::sort(input, -1, descending);
            check(std::get<0>(result), std::get<1>(result), 0);
            ++ordinary;
            DenseTensor keys, indices;
            DecodeWindow window(mfq_current_cuda_stream());
            tyloi::cuda::test::capture_test_window(
                window,
                [&] {
                    auto sorted = tb::sort(input, -1, descending);
                    keys = std::get<0>(sorted);
                    indices = std::get<1>(sorted);
                },
                [] {},
                [&] {
                    keys = {};
                    indices = {};
                });
            for (int salt : {1, 2, 3}) {
                input.copy_(tb::tensor(make_values(salt)).reshape(shape).to(tyloi::kCUDA));
                window.run();
                check(keys, indices, salt);
                ++changing;
            }
        }
    std::cout << "Native segmented sort ordinary=" << ordinary << " changing_graph=" << changing
              << " stable values/indices exact; ties, multiple rows, one-column final offset PASS\n";
}
void qsa_case(int width, int heads, int maximum, int budget = 8) {
    TestExecution execution;
    constexpr int hidden = 32, kv = 2, iw = 8, ih = 2, pool = 4;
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
    auto weights = tyloi::cuda::test::qsa_offload::make_weights(hidden, cfg);
    QsaFixture actual(execution.executor, weights, cfg), oracle(execution.executor, weights, cfg);
    // The maximum is a capacity limit. The replay sequence consumes at most 40 rows.
    auto inputs = data({1, 40, hidden}, 17, .4f);
    auto history = tb::arange(6, inputs.options().dtype(tyloi::kInt64));
    actual.forward(inputs.narrow(1, 0, 6), history, history, true);
    oracle.forward(inputs.narrow(1, 0, 6), history, history, true);
    int64_t capacity = std::min(maximum, 16);
    const auto allocation_before = default_context()->memory_stats().allocated;
    actual.prepare_graph(history, capacity);
    if (actual.resident_cache_tensors()[0].defined() || actual.resident_cache_tensors()[1].defined())
        throw std::runtime_error("QSA graph retained duplicate legacy KV storage");
    if (actual.growth_bytes(1) != 0)
        throw std::runtime_error("QSA growth ignored the active graph KV storage");
    if (default_context()->memory_stats().allocated > allocation_before + (1 << 20))
        throw std::runtime_error("small QSA graph allocated KV for the context ceiling");
    std::map<int, std::unique_ptr<Cell>> cells;
    for (int t : {1, 3, 8, 1, 3, 1, 8, 1, 3, 3, 1}) {
        const auto pos = actual.position();
        if (pos + t > maximum)
            continue;
        if (pos + t > capacity) {
            cells.clear();
            actual.leave_graph();
            capacity = std::min(maximum, int(capacity * 2));
            actual.prepare_graph(history, capacity);
        }
        auto positions = tb::arange(pos, pos + t, history.options());
        auto& cell = cells[t];
        if (!cell)
            cell = std::make_unique<Cell>(t, hidden);
        cell->x.copy_(inputs.narrow(1, pos, t));
        cell->pos.copy_(positions);
        if (!cell->window.valid())
            tyloi::cuda::test::capture_test_window(
                cell->window, [&] { cell->output = actual.forward_graph(cell->x, cell->pos, cell->pos); }, [] {},
                [&] { cell->output = {}; });
        cell->window.run();
        actual.advance_graph(t);
        history = tb::cat({history, positions}, -1);
        auto expected = oracle.forward(inputs.narrow(1, pos, t), positions, history, true);
        std::cout << "QSA width=" << width << " position=" << pos << " tokens=" << t
                  << " actual0=" << float(cell->output.to(tyloi::kCPU).data_ptr<mfq_half>()[0])
                  << " expected0=" << float(expected.to(tyloi::kCPU).data_ptr<mfq_half>()[0]) << std::endl;
        equal(cell->output, expected, "QSA changing-position graph");
    }
    actual.truncate(13);
    oracle.truncate(13);
    history = history.narrow(-1, 0, 13);
    auto& cell = cells[3];
    cell->x.copy_(inputs.narrow(1, 13, 3));
    cell->pos.copy_(tb::arange(13, 16, history.options()));
    cell->window.run();
    actual.advance_graph(3);
    history = tb::cat({history, cell->pos}, -1);
    equal(cell->output, oracle.forward(inputs.narrow(1, 13, 3), cell->pos, history, true), "QSA rollback replay");
    cells.clear();
    actual.leave_graph();
    auto pos = tb::arange(16, 17, history.options());
    history = tb::cat({history, pos}, -1);
    equal(actual.forward(inputs.narrow(1, 16, 1), pos, history, true),
          oracle.forward(inputs.narrow(1, 16, 1), pos, history, true), "QSA graph to ordinary cache");
}

void layer_profile_case() {
    auto input = data({1, 1, 2560}, 29);
    auto output = tb::empty_like(input);
    DecodeWindow window(mfq_current_cuda_stream(), true);
    tyloi::cuda::test::capture_test_window(
        window,
        [&] {
            window.mark(-1, "begin");
            window.mark(0, "copy_begin");
            output.copy_(input);
            window.mark(0, "copy_end");
        },
        [] {});
    for (int replay = 0; replay < 3; ++replay) {
        input.copy_(data({1, 1, 2560}, replay + 30));
        window.run();
        equal(output, input, "profiled replay output", 0);
    }
    const auto phases = window.gpu_phases();
    if (phases.size() != 2 || phases[0].from_layer != -1 || phases[1].to != "copy_end")
        throw std::runtime_error("GPU profile phase order changed in capture");
    for (const auto& phase : phases)
        if (phase.samples != 3 || phase.min_ns < 0 || phase.max_ns < phase.min_ns || phase.total_ns < phase.max_ns)
            throw std::runtime_error("GPU profile lost captured replay timing events");
}
void grouped_norm_case() {
    constexpr int hidden = 2560, streams = 4;
    for (auto dtype : {tyloi::kFloat16, tyloi::kFloat32}) {
        auto input = data({2, 3, hidden * streams}, 91, .4f).to(dtype);
        auto weight = data({hidden * streams}, 92, .3f).to(tyloi::kFloat32);
        auto shape = std::vector<int64_t>{2, 3, streams, hidden};
        auto source = input.to(tyloi::kFloat32).reshape(shape);
        auto expected = (source * tb::rsqrt((source * source).mean(-1, true) + 1e-6)).reshape(input.sizes());
        expected = (expected * (1.0 + weight)).to(dtype);
        equal(mfq_qwen4_exp::grouped_rms_norm(input, weight, hidden, 1e-6), expected, "four-stream grouped RMSNorm", 0,
              0);
        auto strided = input.transpose(0, 1);
        equal(mfq_qwen4_exp::grouped_rms_norm(strided, weight, hidden, 1e-6), expected.transpose(0, 1),
              "strided grouped RMSNorm");
    }
}
void gated_residual_case() {
    constexpr int hidden = 2560, streams = 4;
    for (auto dtype : {tyloi::kFloat16, tyloi::kFloat32, tyloi::kBFloat16})
        for (int width : {4, 320}) {
            auto projection = data({2, 3, width}, 103, 88.f).to(dtype);
            auto low = projection / streams;
            auto activated = low * tb::sigmoid(low), injected = 2.0 * tb::sigmoid(low);
            equal(mfq_qwen4_exp::gated_residual_bottleneck(projection, streams), activated, "GR bottleneck activation",
                  0, 0);
            equal(mfq_qwen4_exp::gated_residual_injection(projection, streams), injected, "GR injection activation", 0,
                  0);
            auto strided = projection.transpose(0, 1), strided_low = strided / streams;
            equal(mfq_qwen4_exp::gated_residual_bottleneck(strided, streams), strided_low * tb::sigmoid(strided_low),
                  "strided GR bottleneck activation", 0, 0);
            equal(mfq_qwen4_exp::gated_residual_injection(strided, streams), 2.0 * tb::sigmoid(strided_low),
                  "strided GR injection activation", 0, 0);
        }
    for (auto value_dtype : {tyloi::kFloat16, tyloi::kFloat32})
        for (auto gate_dtype : {tyloi::kFloat16, tyloi::kFloat32}) {
            auto normalized = data({2, 3, hidden * streams}, 97, .4f).to(value_dtype);
            auto gate = data({2, 3, hidden * streams}, 98, 7.f).to(gate_dtype);
            auto shape = std::vector<int64_t>{2, 3, streams, hidden};
            auto expected = (tb::sigmoid(gate).reshape(shape) * normalized.reshape(shape)).mean(-2);
            const bool fp32 = expected.scalar_type() == tyloi::kFloat32;
            equal(mfq_qwen4_exp::gated_residual_mix(gate, normalized, streams), expected, "GR gate/mix/reduce", 0, 0);
            equal(mfq_qwen4_exp::gated_residual_mix(gate.transpose(0, 1), normalized.transpose(0, 1), streams),
                  expected.transpose(0, 1), "strided GR mix", fp32 ? 2e-6f : 2e-4f, fp32 ? 2e-6f : 5e-3f);
        }
    for (auto dtype : {tyloi::kFloat16, tyloi::kFloat32}) {
        auto branch = data({2, 3, hidden}, 99, .4f).to(dtype);
        auto residual = data({2, 3, hidden * streams}, 100, .4f).to(dtype);
        auto injection = data({2, 3, streams}, 101, 1.3f).to(dtype);
        auto expected = residual + (branch.unsqueeze(-2) * injection.unsqueeze(-1)).reshape(residual.sizes());
        equal(mfq_qwen4_exp::gated_residual_post(branch, residual, injection, streams), expected,
              "GR residual injection", 0, 0);
        equal(mfq_qwen4_exp::gated_residual_post(branch.transpose(0, 1), residual.transpose(0, 1),
                                                 injection.transpose(0, 1), streams),
              expected.transpose(0, 1), "strided GR injection", 0, 0);
    }
}

} // namespace

int main(int argc, char** argv) try {
    TestExecution execution;
    const auto stream = mfq_current_cuda_stream();
    auto graph_pool = tyloi::cuda::GraphPoolLease::acquire(default_context(mfq_current_cuda_device()), stream);
    if (argc == 2 && std::string(argv[1]) == "--gdn-model-graph-check") {
        tyloi::cuda::test::decode_window_gdn::gdn_case();
        tyloi::cuda::test::decode_window_gdn::gdn_case(true);
    } else if (argc == 2 && std::string(argv[1]) == "--gdn-independent-check") {
        for (int tiles : {4, 2, 1}) {
            GdnTileScope setting(tiles);
            tyloi::cuda::test::decode_window_gdn::gdn_independent_state_case();
        }
    } else if (argc == 2 && std::string(argv[1]) == "--gdn-prefix-checkpoint-check")
        tyloi::cuda::test::decode_window_gdn::gdn_prefix_checkpoint_case();
    else if (argc == 2 && std::string(argv[1]) == "--ple-prefix-context-check")
        tyloi::cuda::test::decode_window_ple::ple_prefix_context_case();
    else if (argc == 2 && std::string(argv[1]) == "--ple-hash-lifecycle-check")
        tyloi::cuda::test::decode_window_ple::ple_hash_lifecycle_case();
    else if (argc == 2 && std::string(argv[1]) == "--gdn-short-check")
        tyloi::cuda::test::decode_window_gdn::gdn_short_preparation_case();
    else if (argc == 2 && std::string(argv[1]) == "--gdn-prefill-check")
        tyloi::cuda::test::decode_window_gdn::gdn_prefill_case();
    else if (argc == 2 && std::string(argv[1]) == "--qsa-request-projection-check")
        tyloi::cuda::test::decode_window_qsa::qsa_request_projection_graph_case();
    else if (argc == 2 && std::string(argv[1]) == "--qsa-history-prime-check")
        tyloi::cuda::test::decode_qsa_prefill::qsa_history_prime_case();
    else if (argc == 2 && std::string(argv[1]) == "--qsa-live-score-check")
        tyloi::cuda::test::decode_qsa_scores::qsa_live_scores_case();
    else if (argc == 2 && std::string(argv[1]) == "--qsa-pool-write-check")
        tyloi::cuda::test::decode_qsa_scores::qsa_live_pool_write_case();
    else if (argc == 2 && std::string(argv[1]) == "--qsa-stream-graph-check")
        tyloi::cuda::test::qsa_offload::qsa_streamed_graph_case();
    else if (argc == 2 && std::string(argv[1]) == "--qsa-tail-graph-check")
        tyloi::cuda::test::qsa_offload::qsa_tail_graph_case();
    else if (argc == 2 && std::string(argv[1]) == "--turboquant-kv-check")
        tyloi::cuda::test::decode_kv_quant::kv_quantization_case();
    else if (argc == 1) {
        tyloi::cuda::test::decode_qk::qk_prepare_case();
        layer_profile_case();
        grouped_norm_case();
        gated_residual_case();
        tyloi::cuda::test::decode_window_gdn::gdn_output_case();
        tyloi::cuda::test::decode_window_gdn::gdn_preparation_case();
        tyloi::cuda::test::decode_window_gdn::gdn_core_case();
        tyloi::cuda::test::decode_gdn_q8::gdn_core_q8_case();
        segmented_sort_graph_case();
        tyloi::cuda::test::decode_window_qsa::qsa_sparse_gate_case();
        tyloi::cuda::test::decode_window_qsa::qsa_selection_case();
        qsa_case(8, 4, 40);
        qsa_case(256, 24, 41);
        qsa_case(256, 24, 512, 2048);
        qsa_case(256, 24, 4096, 2048);
        qsa_case(256, 24, 262144, 2048);
        tyloi::cuda::test::decode_window_gdn::gdn_case();
        tyloi::cuda::test::decode_window_gdn::gdn_case(true);
    } else
        throw std::runtime_error("unknown attention test argument");
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::cout.flush();
    graph_pool.reset();
    if (argc == 1)
        std::cout << "MFQ window QSA/GDN changing-position, rollback and fixed-state checks PASS\n";
    else
        std::cout << "MFQ attention checks PASS\n";
    std::cout.flush();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
