#include "qsa_ram_runtime_cases.h"
#include "engine/generation/batch/plan_cache.h"
#include "engine/backends/cuda/executor/graph/bindings.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/ops/qsa.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include <array>
#include <stdexcept>

static void check_verification_admission() {
    using namespace tyloi;
    using namespace tyloi::models;
    struct Probe {
        Probe(int&, const BatchConfig&) {}
        virtual BatchGrowth step_growth(std::span<const BatchGrowthRow> rows, const ForwardOptions&) const {
            return {{tyloi::tensor::Device(tyloi::tensor::kCPU), std::size_t(rows.front().tokens)}};
        }
        StepSequence<std::vector<Decoded>> verify(std::vector<BatchState*>, std::vector<tyloi::tensor::Tensor>,
                                                  std::span<const VerificationRow>) {
            co_yield std::vector<Decoded>(1);
        }
    };
    struct Planned : PlannedVerificationBatch<Probe> {
        using PlannedVerificationBatch<Probe>::PlannedVerificationBatch;
        using PlannedVerificationBatch<Probe>::verify_fallback;
    };
    int model = 0;
    BatchConfig config;
    const std::array<std::int64_t, 2> shape{1, 3};
    tyloi::tensor::Tensor ids =
        tyloi::tensor::DenseTensor(std::make_shared<tyloi::tensor::TensorStorage>(),
                                   tyloi::tensor::make_contiguous_view(nullptr, shape, tyloi::tensor::kInt64,
                                                                       tyloi::tensor::Device(tyloi::tensor::kCPU)));
    const std::array prompt{BatchGrowthRow{nullptr, 3}};
    const std::array target{BatchGrowthRow{nullptr, 3, &ids, 1}};
    std::array<VerificationRow, 1> rows{};
    for (bool enabled : {false, true}) {
        config.graph = enabled;
        Planned batch(model, config);
        if (batch.step_growth(prompt, {}).empty() || batch.step_growth(target, {}).empty() != enabled)
            throw std::runtime_error("incorrect verification checkpoint admission");
        auto job = batch.verify_fallback({nullptr}, {ids}, rows);
        if (enabled) {
            auto step = job.next();
            if (!step.graph || step.graph->phase != GraphPhase::admit ||
                step.graph->growth != BatchGrowth{{tyloi::tensor::Device(tyloi::tensor::kCPU), 3}})
                throw std::runtime_error("missing eager checkpoint admission");
        }
        if (!job.next().value || job.next())
            throw std::runtime_error("unexpected verification fallback sequence");
    }
}

void qsa_ram_runtime::check_batch_plan_reuse() {
    check_verification_admission();
    using namespace tyloi;
    const auto require = [](bool condition) {
        if (!condition)
            throw std::runtime_error("batch plan reuse check failed");
    };
    engine::BatchPlanCache cache;
    std::array<models::BatchRow, 2> rows{};
    for (auto& row : rows) {
        row.eligible = row.greedy = true;
        row.maximum_verification_width = 1;
    }
    bool backing_valid = true, fail_refresh = false;
    int refreshes = 0, completions = 0;
    const auto install = [&] {
        auto plan = std::make_unique<models::ReplayPlan<int>>();
        plan->refresh_layout = [&](int&, auto, bool) {
            ++refreshes;
            if (fail_refresh)
                throw std::runtime_error("injected plan refresh failure");
            return backing_valid;
        };
        plan->complete_layout = [&](int&) { ++completions; };
        cache.replace(std::move(plan), rows, true);
    };
    install();
    require(!cache.reuse(rows, true));
    cache.completed();
    rows[0].position = 19;
    rows[0].token = 43;
    rows[0].remaining = 90;
    require(cache.reuse(rows, true) && refreshes == 1);
    // An execution that never completes cannot reuse its consumed plan.
    require(!cache.reuse(rows, true));
    cache.completed();
    auto changed = rows;
    changed[0].eligible = false;
    require(!cache.reuse(changed, true));
    install();
    cache.completed();
    changed = rows;
    changed[0].maximum_verification_width = 4;
    require(!cache.reuse(changed, true));
    install();
    cache.completed();
    require(!cache.reuse(std::span(rows).first(1), true));
    install();
    cache.completed();
    require(!cache.reuse(rows, false));
    install();
    cache.completed();
    backing_valid = false;
    require(!cache.reuse(rows, true));
    backing_valid = true;
    install();
    cache.completed();
    changed = rows;
    changed[0].raw_output = reinterpret_cast<tyloi::tensor::Tensor*>(&cache);
    require(!cache.reuse(changed, true));
    install();
    cache.completed();
    changed = rows;
    changed[0].state = reinterpret_cast<models::BatchState*>(&cache);
    require(!cache.reuse(changed, true));
    install();
    cache.completed();
    fail_refresh = true;
    bool threw = false;
    try {
        (void)cache.reuse(rows, true);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw);
    fail_refresh = false;
    require(!cache.reuse(rows, true));
    backing_valid = true;
    install();
    cache.completed();
    cache.reset();
    require(!cache.reuse(rows, true));
    cache.replace(std::make_unique<models::Batch::Plan>(), rows, true);
    cache.completed();
    require(!cache.reuse(rows, true));
    require(completions >= 7);

    models::VerificationPlanCache<int, int> verification;
    std::array<int, 3> owners{};
    std::vector<int*> cohort{&owners[0], &owners[1]};
    const std::vector<std::int64_t> widths{2, 2}, bounds{4, 4};
    bool valid = true, fail = false;
    const auto refresh = [&](int&) {
        if (fail)
            throw std::runtime_error("injected verification refresh failure");
        return valid;
    };
    const auto complete = [](int& value) { ++value; };
    const auto replace = [&] { verification.replace(1, cohort, widths, bounds); };
    replace();
    require(!verification.reuse(cohort, widths, bounds, refresh));
    replace();
    verification.completed(complete);
    auto* live = verification.reuse(cohort, widths, bounds, refresh);
    require(live && *live == 2);
    require(!verification.reuse(cohort, widths, bounds, refresh));
    replace();
    verification.completed(complete);
    valid = false;
    require(!verification.reuse(cohort, widths, bounds, refresh));
    valid = true;
    replace();
    verification.completed(complete);
    auto changed_cohort = cohort;
    changed_cohort[1] = &owners[2];
    require(!verification.reuse(changed_cohort, widths, bounds, refresh));
    replace();
    verification.completed(complete);
    require(!verification.reuse(cohort, std::vector<std::int64_t>{2, 1}, bounds, refresh));
    replace();
    verification.completed(complete);
    require(!verification.reuse(cohort, widths, std::vector<std::int64_t>{3, 4}, refresh));
    replace();
    verification.completed(complete);
    fail = true;
    threw = false;
    try {
        (void)verification.reuse(cohort, widths, bounds, refresh);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw);
    fail = false;
    require(!verification.reuse(cohort, widths, bounds, refresh));

    using Graph = ops::Qsa::Graph;
    for (std::int64_t width = 1; width <= 8; ++width) {
        Graph::Request request;
        request.position = 4;
        request.maximum = 512;
        request.width = width;
        Graph graph({request}, true);
        require(graph.eligible(true));
        graph.admit();
        graph.layout();
        graph.materialize();
        std::array<std::int64_t, 1> positions{4 + width};
        require(graph.refresh(positions));
        require(!graph.refresh(positions));
        graph.materialize();
        positions[0] = 512;
        require(!graph.refresh(positions));
        positions[0] = -1;
        require(!graph.refresh(positions));
        require(!graph.refresh({}));
        require(!graph.matches_layer(0, 0, nullptr, nullptr));
    }
    auto matrix =
        cuda::empty({2, 3}, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
    std::array<tyloi::tensor::Tensor, 3> values{tyloi::tensor::Tensor{matrix}, tyloi::tensor::Tensor{},
                                                tyloi::tensor::Tensor{matrix.narrow(1, 1, 2)}};
    auto bindings = cuda::DenseGraphBindings::capture(values);
    require(bindings && bindings->size() == values.size());
    for (std::size_t i = 0; i < values.size(); ++i)
        require(bindings->matches(i, values[i]));
    require(!bindings->matches(0, matrix.transpose(0, 1)));
    require(!bindings->matches(0, matrix.reshape({6})));
    require(!bindings->matches(2, matrix.narrow(1, 0, 2)));
    require(!bindings->matches(1, matrix));
    require(!bindings->matches(3, matrix));
    auto other_owner =
        std::shared_ptr<tyloi::tensor::TensorStorage>(matrix.storage().get(), [](tyloi::tensor::TensorStorage*) {});
    require(
        !bindings->matches(0, tyloi::tensor::DenseTensor(other_owner, matrix.view_descriptor(), matrix.byte_offset())));
    values[0].dense() = matrix.transpose(0, 1);
    require(!bindings->matches(0, values[0]));
    values[0] = tyloi::tensor::Tensor{matrix};
    require(bindings->matches(0, values[0]));

    cuda::DecodeWindow first(false, false), second(false, false);
    require(first.binding_generation() && second.binding_generation() &&
            first.binding_generation() != second.binding_generation());
}
