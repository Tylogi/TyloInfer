#include "execution_fixture.h"
#include "engine/backends/cuda/native/env.h"

#include "engine/generation/mtp/generation.h"
#include "engine/models/causal_model.h"
#include "engine/models/common/mtp.h"
#include "engine/models/load.h"
#include "engine/models/source/model.h"
#include "engine/models/source/model_config.h"
#include "engine/weights/placement.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace tyloi;
using namespace tyloi::models;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

float close(const Tensor& actual, const Tensor& expected, bool masked_logits = false) {
    require(actual.defined() && expected.defined(), "Missing predictor result");
    const auto a = ops::cast(actual, kFloat32).dense().cpu().contiguous();
    const auto b = ops::cast(expected, kFloat32).dense().cpu().contiguous();
    require(a.sizes() == b.sizes(), "Predictor result shape differs");
    float error = 0;
    bool finite = false;
    for (std::int64_t i = 0; i < a.numel(); ++i) {
        const float x = a.data_ptr<float>()[i], y = b.data_ptr<float>()[i];
        // A reduced draft vocabulary masks absent tokens in both paths.
        if (masked_logits && x == -std::numeric_limits<float>::infinity() && x == y)
            continue;
        require(std::isfinite(x) && std::isfinite(y), "Non-finite predictor result");
        finite = true;
        error = std::max(error, std::abs(x - y));
        require(std::abs(x - y) <= .003f + .003f * std::abs(y), "Graph predictor differs from reference");
    }
    require(finite, "Predictor produced no finite results");
    return error;
}
} // namespace

int main(int argc, char** argv) try {
    bool fresh_graph = false;
    state::KvQuantization kv;
    while (argc > 1) {
        const std::string_view option(argv[argc - 1]);
        if (option == "--fresh-graph")
            fresh_graph = true;
        else if (option == "--int8-kv")
            kv.bits = 8;
        else
            break;
        --argc;
    }
    std::vector<std::filesystem::path> paths;
    for (int i = 1; i < argc; ++i)
        paths.push_back(std::filesystem::u8path(argv[i]));
    if (paths.empty()) {
        if (const auto path = tyloi::cuda::env_value("TYLOINFER_TEST_QSA_MTP_MODEL")) {
            paths.push_back(std::filesystem::u8path(*path));
            if (const auto head = tyloi::cuda::env_value("TYLOINFER_TEST_QSA_MTP_HEAD"))
                paths.push_back(std::filesystem::u8path(*head));
        }
    }
    if (paths.empty() || paths.size() > 2) {
        std::cout << "Supply a model with a native batched predictor [MTP companion] [--int8-kv] [--fresh-graph]\n";
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        return 77;
    // Keep expert placement fixed across both sides of the numerical comparison.
    tyloi::cuda::env_set("TYLOINFER_MOE_RAM_PCIE_FRACTION", "1");
    TestExecution execution;
    if (!mfq_cuda_graph_capture_supported())
        return 77;
    constexpr std::int64_t capacity = 64;
    std::vector<std::filesystem::path> companions;
    if (paths.size() == 2)
        companions.push_back(paths.back());
    const auto source = open_model_source(paths.front(), std::move(companions));
    const auto loader = execution.weights.loader(*source, {}, {.target = execution.device});
    LayerPlacementConfig placement{{execution.device.index}};
    auto model = tyloi::models::load(source, config_json(*source), loader, placement,
                                     {.context = capacity, .preallocate = true, .kv_quantization = kv});
    auto* predictor = model->predictor();
    require(predictor != nullptr, "Fixture has no native predictor");
    const ForwardOptions options{.kv_capacity = capacity, .primary = execution.device.index};
    const std::array<std::int64_t, 8> tokens{1, 5, 11, 7, 17, 2, 23, 13};
    const auto ids = ops::reshape(ops::tensor(tokens, execution.device), {1, 8});
    auto target = model->make_state();
    target->reset(1);
    Tensor hidden;
    Input input{.ids = ids, .raw_hidden = &hidden, .advance = true};
    execution.budget.reserve(target->growth(input, options));
    require(model->forward(input, *target, options).defined() && hidden.defined(), "Target hidden state missing");
    std::array<std::unique_ptr<MtpState>, 2> eager, graph;
    const auto prime = [&](std::unique_ptr<MtpState>& state, int lane) {
        state = predictor->make_state();
        execution.budget.reserve(predictor->reset_growth(*state, 1));
        predictor->reset(*state, 1);
        const auto h = ops::slice(hidden, 1, 0, 3 + 2 * lane);
        const auto t = ops::slice(ids, 1, 0, 3 + 2 * lane);
        execution.budget.reserve(predictor->growth(*state, h, t, {}, options));
        predictor->prefill(*state, h, t, {}, options);
    };
    for (int lane = 0; lane < 2; ++lane) {
        prime(eager[lane], lane);
        prime(graph[lane], lane);
    }

    // Quantized projections can round differently at different row counts.
    // Compare retained graphs to new captures at identical shapes on request.
    const auto reference = [&](std::span<const MtpRow> rows) {
        if (!fresh_graph)
            return predictor->batch_step(rows, options);
        for (const auto& row : rows)
            row.state->release_graphs();
        bool initialized = false;
        auto result =
            engine::mtp::run_predictor_batch_graph(*model, *predictor, rows, options, execution.executor,
                                                   execution.weights, execution.budget, execution.device, initialized);
        require(result && initialized, "Fresh reference graph was not captured");
        return std::move(*result);
    };
    int captures = 0, replays = 0;
    float maximum_error = 0;
    const auto check = [&](bool reverse, int count, ScalarType dtype) {
        std::vector<MtpRow> eager_rows, graph_rows;
        for (int index = 0; index < count; ++index) {
            const auto lane = reverse ? 1 - index : index;
            const auto h = ops::cast(ops::slice(hidden, 1, 5 + lane, 6 + lane), dtype);
            const auto t = ops::slice(ids, 1, 5 + lane, 6 + lane);
            eager_rows.push_back({eager[lane].get(), h, t, {}});
            graph_rows.push_back({graph[lane].get(), h, t, {}});
            execution.budget.reserve(predictor->growth(*eager[lane], h, t, {}, options));
        }
        const auto expected = reference(eager_rows);
        bool initialized = false;
        const auto actual =
            engine::mtp::run_predictor_batch_graph(*model, *predictor, graph_rows, options, execution.executor,
                                                   execution.weights, execution.budget, execution.device, initialized);
        require(actual && actual->size() == expected.size(), "Batched predictor graph was declined");
        captures += initialized;
        replays += !initialized;
        for (std::size_t row = 0; row < expected.size(); ++row) {
            maximum_error = std::max(maximum_error, close(actual->at(row).sample_hidden, expected[row].sample_hidden));
            maximum_error = std::max(maximum_error, close(actual->at(row).chain_hidden, expected[row].chain_hidden));
            const auto scores =
                expected[row].sample_logits ? expected[row].sample_logits : model->logits(expected[row].sample_hidden);
            maximum_error = std::max(
                maximum_error, close(actual->at(row).sample_logits, scores, expected[row].sample_logits.defined()));
            require(eager_rows[row].state->position() == graph_rows[row].state->position(),
                    "Predictor positions differ");
        }
    };
    for (const auto dtype : {kFloat32, kFloat16}) {
        for (int step = 0; step < 8; ++step)
            check(false, 2, dtype);
        for (int lane = 0; lane < 2; ++lane) {
            predictor->trim_cache_to(*eager[lane], 5 + 2 * lane);
            predictor->trim_cache_to(*graph[lane], 5 + 2 * lane);
        }
        check(false, 2, dtype);
        check(true, 2, dtype);
        // Destroy a participant while the other request still owns the batch graph.
        graph[1].reset();
        prime(eager[1], 1);
        prime(graph[1], 1);
        check(false, 2, dtype);
        check(false, 1, dtype);
        check(false, 2, dtype);
    }
    // Exercise both mixed history lengths and repeated layout reuse.
    for (const auto widths :
         {std::array{1, 2}, std::array{2, 1}, std::array{2, 2}, std::array{1, 2}, std::array{2, 1}, std::array{2, 2}}) {
        std::vector<MtpRow> rows;
        std::vector<MtpRow> tails;
        for (int lane = 0; lane < 2; ++lane) {
            const auto h = ops::slice(hidden, 1, 4, 4 + widths[lane]);
            const auto t = ops::slice(ids, 1, 4, 4 + widths[lane]);
            execution.budget.reserve(predictor->growth(*eager[lane], h, t, {}, options));
            if (fresh_graph) {
                tails.push_back({eager[lane].get(), h, t, {}});
            } else {
                if (widths[lane] > 1)
                    predictor->prefill(*eager[lane], ops::slice(h, 1, 0, widths[lane] - 1),
                                       ops::slice(t, 1, 0, widths[lane] - 1), {}, options);
                tails.push_back({eager[lane].get(),
                                 ops::slice(h, 1, widths[lane] - 1, widths[lane]),
                                 ops::slice(t, 1, widths[lane] - 1, widths[lane]),
                                 {}});
            }
            rows.push_back({graph[lane].get(), h, t, {}});
        }
        const auto expected = reference(tails);
        bool initialized = false;
        const auto actual =
            engine::mtp::run_predictor_batch_graph(*model, *predictor, rows, options, execution.executor,
                                                   execution.weights, execution.budget, execution.device, initialized);
        require(actual && actual->size() == expected.size(), "Combined predictor graph was declined");
        captures += initialized;
        replays += !initialized;
        for (std::size_t row = 0; row < rows.size(); ++row) {
            maximum_error = std::max(maximum_error, close(actual->at(row).sample_hidden, expected[row].sample_hidden));
            maximum_error = std::max(maximum_error, close(actual->at(row).chain_hidden, expected[row].chain_hidden));
            const auto scores =
                expected[row].sample_logits ? expected[row].sample_logits : model->logits(expected[row].sample_hidden);
            maximum_error = std::max(
                maximum_error, close(actual->at(row).sample_logits, scores, expected[row].sample_logits.defined()));
            require(eager[row]->position() == graph[row]->position(), "Combined predictor history position differs");
        }
    }
    // Replay the last committed anchor together with the next token after rejection.
    {
        std::vector<MtpRow> rows;
        std::vector<MtpRow> tails;
        for (int lane = 0; lane < 2; ++lane) {
            const auto h = ops::slice(hidden, 1, 5, 7);
            const auto t = ops::slice(ids, 1, 5, 7);
            if (fresh_graph) {
                predictor->trim_cache_to(*eager[lane], eager[lane]->position() - 1);
                tails.push_back({eager[lane].get(), h, t, {}});
            } else {
                tails.push_back({eager[lane].get(), ops::slice(h, 1, 1, 2), ops::slice(t, 1, 1, 2), {}});
            }
            predictor->trim_cache_to(*graph[lane], graph[lane]->position() - 1);
            rows.push_back({graph[lane].get(), h, t, {}});
        }
        const auto expected = reference(tails);
        bool initialized = false;
        const auto actual =
            engine::mtp::run_predictor_batch_graph(*model, *predictor, rows, options, execution.executor,
                                                   execution.weights, execution.budget, execution.device, initialized);
        require(actual && actual->size() == expected.size(), "Anchor replay graph was declined");
        for (std::size_t row = 0; row < rows.size(); ++row) {
            maximum_error = std::max(maximum_error, close(actual->at(row).sample_hidden, expected[row].sample_hidden));
            maximum_error = std::max(maximum_error, close(actual->at(row).chain_hidden, expected[row].chain_hidden));
            const auto scores =
                expected[row].sample_logits ? expected[row].sample_logits : model->logits(expected[row].sample_hidden);
            maximum_error = std::max(
                maximum_error, close(actual->at(row).sample_logits, scores, expected[row].sample_logits.defined()));
            require(eager[row]->position() == graph[row]->position(), "Replayed anchor changed predictor position");
        }
    }
    const auto previous_replays = replays;
    for (int round = 0; round < 3; ++round) {
        for (int lane = 0; lane < 2; ++lane) {
            predictor->reset(*eager[lane], 1);
            predictor->reset_for_request(*graph[lane], 1);
            const auto first = (round + lane) % 3;
            const auto h = ops::slice(hidden, 1, first, first + 3);
            const auto t = ops::slice(ids, 1, first, first + 3);
            for (auto* state : {eager[lane].get(), graph[lane].get()}) {
                execution.budget.reserve(predictor->growth(*state, h, t, {}, options));
                predictor->prefill(*state, h, t, {}, options);
            }
        }
        check(false, 2, kFloat32);
        check(false, 2, kFloat32);
        check(false, 1, kFloat32);
        check(true, 2, kFloat32);
    }
    require(replays > previous_replays, "Request reset did not retain a reusable predictor graph");
    require(captures > 0 && replays > 0, "Test did not exercise capture and replay");
    if (fresh_graph)
        require(maximum_error == 0, "Replayed predictor did not match fresh captures exactly");
    std::cout << "Batched predictor graph matches " << (fresh_graph ? "fresh captures" : "eager")
              << ": captures=" << captures << " replays=" << replays << " max_abs_error=" << maximum_error << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
