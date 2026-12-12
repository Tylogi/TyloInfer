#include "execution_fixture.h"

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
#include <stdexcept>

namespace {
using namespace tyloi;
using namespace tyloi::models;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

float close(const Tensor& actual, const Tensor& expected) {
    require(actual.defined() && expected.defined(), "Missing predictor result");
    const auto a = ops::cast(actual, kFloat32).dense().cpu().contiguous();
    const auto b = ops::cast(expected, kFloat32).dense().cpu().contiguous();
    require(a.sizes() == b.sizes(), "Predictor result shape differs");
    float error = 0;
    for (std::int64_t i = 0; i < a.numel(); ++i) {
        const float x = a.data_ptr<float>()[i], y = b.data_ptr<float>()[i];
        require(std::isfinite(x) && std::isfinite(y), "Non-finite predictor result");
        error = std::max(error, std::abs(x - y));
        require(std::abs(x - y) <= .003f + .003f * std::abs(y), "Graph predictor differs from eager batch");
    }
    return error;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) {
        std::cout << "Supply a model fixture with a native batched predictor\n";
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    TestExecution execution;
    if (!mfq_cuda_graph_capture_supported()) return 77;
    constexpr std::int64_t capacity = 64;
    const auto source = open_model_source(std::filesystem::u8path(argv[1]));
    const auto loader = execution.weights.loader(*source, {}, {.target = execution.device});
    LayerPlacementConfig placement{{execution.device.index}};
    auto model = tyloi::models::load(source, config_json(*source), loader, placement,
        {.context = capacity, .preallocate = true});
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
    for (int lane = 0; lane < 2; ++lane) { prime(eager[lane], lane); prime(graph[lane], lane); }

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
        const auto expected = predictor->batch_step(eager_rows, options);
        bool initialized = false;
        const auto actual = engine::mtp::run_predictor_batch_graph(*model, *predictor,
            graph_rows, options, execution.executor, execution.weights, execution.budget,
            execution.device, initialized);
        require(actual && actual->size() == expected.size(), "Batched predictor graph was declined");
        captures += initialized;
        replays += !initialized;
        for (std::size_t row = 0; row < expected.size(); ++row) {
            maximum_error = std::max(maximum_error, close(actual->at(row).sample_hidden, expected[row].sample_hidden));
            maximum_error = std::max(maximum_error, close(actual->at(row).chain_hidden, expected[row].chain_hidden));
            const auto scores = expected[row].sample_logits ? expected[row].sample_logits : model->logits(expected[row].sample_hidden);
            maximum_error = std::max(maximum_error, close(actual->at(row).sample_logits, scores));
            require(eager_rows[row].state->position() == graph_rows[row].state->position(), "Predictor positions differ");
        }
    };
    for (const auto dtype : {kFloat32, kFloat16}) {
        for (int step = 0; step < 8; ++step) check(false, 2, dtype);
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
    // Compare mixed accepted-history lengths against independently executed
    // history and next-token steps, including repeated layout reuse.
    for (const auto widths : {std::array{1, 2}, std::array{2, 1}, std::array{2, 2},
                              std::array{1, 2}, std::array{2, 1}, std::array{2, 2}}) {
        std::vector<MtpRow> rows;
        std::vector<MtpStep> expected;
        for (int lane = 0; lane < 2; ++lane) {
            const auto h = ops::slice(hidden, 1, 4, 4 + widths[lane]);
            const auto t = ops::slice(ids, 1, 4, 4 + widths[lane]);
            execution.budget.reserve(predictor->growth(*eager[lane], h, t, {}, options));
            if (widths[lane] > 1)
                predictor->prefill(*eager[lane], ops::slice(h, 1, 0, widths[lane] - 1),
                    ops::slice(t, 1, 0, widths[lane] - 1), {}, options);
            expected.push_back(predictor->step(*eager[lane],
                ops::slice(h, 1, widths[lane] - 1, widths[lane]),
                ops::slice(t, 1, widths[lane] - 1, widths[lane]), {}, options));
            rows.push_back({graph[lane].get(), h, t, {}});
        }
        bool initialized = false;
        const auto actual = engine::mtp::run_predictor_batch_graph(*model, *predictor, rows,
            options, execution.executor, execution.weights, execution.budget, execution.device, initialized);
        require(actual && actual->size() == expected.size(), "Combined predictor graph was declined");
        captures += initialized;
        replays += !initialized;
        for (std::size_t row = 0; row < rows.size(); ++row) {
            maximum_error = std::max(maximum_error, close(actual->at(row).sample_hidden, expected[row].sample_hidden));
            maximum_error = std::max(maximum_error, close(actual->at(row).chain_hidden, expected[row].chain_hidden));
            const auto scores = expected[row].sample_logits ? expected[row].sample_logits : model->logits(expected[row].sample_hidden);
            maximum_error = std::max(maximum_error, close(actual->at(row).sample_logits, scores));
            require(eager[row]->position() == graph[row]->position(), "Combined predictor history position differs");
        }
    }
    // A rejected proposal can replay the last committed anchor together with
    // the next token. It must reproduce advancing the untouched state once.
    {
        std::vector<MtpRow> rows;
        std::vector<MtpStep> expected;
        for (int lane = 0; lane < 2; ++lane) {
            const auto h = ops::slice(hidden, 1, 5, 7);
            const auto t = ops::slice(ids, 1, 5, 7);
            expected.push_back(predictor->step(*eager[lane], ops::slice(h, 1, 1, 2),
                ops::slice(t, 1, 1, 2), {}, options));
            predictor->trim_cache_to(*graph[lane], graph[lane]->position() - 1);
            rows.push_back({graph[lane].get(), h, t, {}});
        }
        bool initialized = false;
        const auto actual = engine::mtp::run_predictor_batch_graph(*model, *predictor, rows,
            options, execution.executor, execution.weights, execution.budget, execution.device, initialized);
        require(actual && actual->size() == expected.size(), "Anchor replay graph was declined");
        for (std::size_t row = 0; row < rows.size(); ++row) {
            maximum_error = std::max(maximum_error, close(actual->at(row).sample_hidden, expected[row].sample_hidden));
            maximum_error = std::max(maximum_error, close(actual->at(row).chain_hidden, expected[row].chain_hidden));
            const auto scores = expected[row].sample_logits ? expected[row].sample_logits : model->logits(expected[row].sample_hidden);
            maximum_error = std::max(maximum_error, close(actual->at(row).sample_logits, scores));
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
    std::cout << "Batched predictor graph matches eager: captures=" << captures
        << " replays=" << replays << " max_abs_error=" << maximum_error << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
