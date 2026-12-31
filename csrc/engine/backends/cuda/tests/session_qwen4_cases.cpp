#include "session_capture_placement_cases.h"
#include "execution_fixture.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/generation/decode.h"
#include "engine/generation/session.h"
#include "engine/models/qwen4_exp/ops.h"
#include "engine/models/qwen4/ops.h"
#include "engine/models/qwen4/cuda.h"
#include "engine/models/qwen4_exp/cuda.h"
#include "engine/models/common/vision/grid_vision.h"
#include "engine/models/qwen4/components.h"
#include "engine/models/qwen4/session_codec.h"
#include "engine/models/qwen4_exp/components.h"
#include "engine/models/dflash2/model.h"
#include "engine/models/qwen4_exp/session_codec.h"
#include "engine/models/session/cache.h"
#include "engine/models/session/state.h"
#include "engine/requests/request.h"

#include <cmath>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

namespace tyloi::cuda::test::session_capture_placement_detail {
namespace ops = ::tyloi::ops;
template <class Model = models::qwen4_exp::Model, class Layer = models::qwen4_exp::Layer>
Model qwen4_test_model(TestExecution& test, int layers = 1) {
    constexpr std::int64_t hidden = 32, width = 128, kernel = 4, channels = 3 * width;
    constexpr std::int64_t vocab = 16, maximum = 512;
    const auto options = tensor::TensorOptions{}.device(test.device).dtype(tensor::kFloat32);
    const auto data = [&](std::vector<std::int64_t> shape, float phase) -> tensor::Tensor {
        auto host = cuda::empty(shape, options.device(tensor::kCPU));
        for (std::int64_t i = 0; i < host.numel(); ++i)
            host.data_ptr<float>()[i] = .03f * std::sin(float(i) * .037f + phase);
        return host.to(test.device);
    };

    Model model;
    model.device = test.device;
    model.config = {};
    model.config.hidden = hidden;
    model.config.maximum = maximum;
    model.config.layers = layers;
    model.config.streams = 1;
    model.config.key_heads = model.config.value_heads = 1;
    model.config.linear_width = width;
    model.config.kernel = kernel;
    model.metadata.hidden_size = hidden;
    model.metadata.max_position_embeddings = maximum;
    model.metadata.hc_mult = 1;
    model.metadata.vocab_size = vocab;
    model.embed = data({vocab, hidden}, .1f);
    model.lm_head = data({vocab, hidden}, .2f);
    const auto residual = [&](bool final = false) {
        return ops::Residual({.norm = cuda::ones({hidden}, options)}, {hidden, 1, 1e-6, final, test.device});
    };
    model.final_mixer = std::make_unique<ops::Residual>(residual(true));
    for (int i = 0; i < layers; ++i) {
        auto layer = std::make_unique<Layer>();
        layer->device = test.device;
        layer->config = model.config;
        layer->attention_gr = residual();
        layer->ffn_gr = residual();
        ops::GdnWeights gdn;
        gdn.input_projection = {data({channels, hidden}, .3f), data({width, hidden}, .4f), data({1, hidden}, .5f),
                                data({1, hidden}, .6f)};
        gdn.output = data({hidden, width}, .7f);
        gdn.conv = data({channels, kernel}, .8f);
        gdn.dt_bias = data({1}, .9f);
        gdn.a_log = data({1}, 1.f);
        gdn.norm = cuda::ones({width}, options);
        layer->gdn = std::make_unique<ops::Gdn>(std::move(gdn), 1, 1, width, kernel, 1e-6, false, test.device);
        auto& mlp = std::get<models::Mlp>(layer->ffn);
        mlp.gate_up() = {data({hidden, hidden}, 1.1f), data({hidden, hidden}, 1.2f)};
        mlp.down() = data({hidden, hidden}, 1.3f);
        model.layers.push_back(std::move(layer));
    }
    return model;
}

template <bool experimental> void qwen4_batch_restore() {
    using Model = std::conditional_t<experimental, models::qwen4_exp::Model, models::qwen4::Model>;
    using Layer = std::conditional_t<experimental, models::qwen4_exp::Layer, models::qwen4::Layer>;
    using State = std::conditional_t<experimental, models::qwen4_exp::State, models::qwen4::State>;
    using Graph = std::conditional_t<experimental, models::qwen4_exp::Qwen4BatchDecodeGraph,
                                     models::qwen4::Qwen4BatchDecodeGraph>;
    TestExecution test;
    auto model = qwen4_test_model<Model, Layer>(test);
    State first(model), second(model);
    const auto prefix =
        cuda::arange(1, 4, tensor::TensorOptions{}.device(test.device).dtype(tensor::kInt64)).reshape({1, 3});
    for (auto* state : {&first, &second})
        (void)model.forward({.ids = prefix, .advance = true}, *state);
    Graph graph(model);
    const std::vector<State*> rows{&first, &second};
    const tensor::Tensor ids = cuda::tensor(std::vector<std::int64_t>{4, 5}).reshape({2, 1});
    const auto decode = [&](bool greedy) {
        engine::Capture capture(test.executor, test.weights, test.budget, test.device);
        auto planner = graph.plan(rows, greedy);
        std::optional<typename Graph::Plan> plan;
        while (auto step = planner.next()) {
            if (step.graph)
                capture.step(*step.graph);
            if (step.value)
                plan = std::move(step.value);
        }
        require(plan.has_value(), "missing batch plan");
        test.budget.reserve_graph(plan->growth, false, plan->pinned_growth);
        auto job = graph.run(rows, ids, greedy, *plan, false);
        while (auto step = job.next())
            if (step.graph)
                capture.step(*step.graph);
        capture.finish();
    };
    decode(false);
    require(graph.pause(second), "could not pause batch before restore");
    {
        State replacement(model);
        (void)model.forward({.ids = prefix, .advance = true}, replacement);
        second.publish_restore(replacement);
    }
    const auto before = capture_session_tensor(second.layers.front()->gdn.conv, true);
    decode(true);
    const auto after = capture_session_tensor(second.layers.front()->gdn.conv, true);
    require(std::memcmp(before.dense().data_ptr(), after.dense().data_ptr(), before.nbytes()) != 0,
            "new batch variant wrote to the previous session's GDN state");
}

void qwen4_discovery_retry() {
    TestExecution test;
    auto model = qwen4_test_model(test);
    const auto options = tensor::TensorOptions{}.device(test.device).dtype(tensor::kFloat32);

    models::qwen4_exp::State retry(model), control(model);
    const auto prefix = cuda::arange(1, 4, options.dtype(tensor::kInt64)).reshape({1, 3});
    for (auto* state : {&retry, &control})
        (void)model.forward({.ids = prefix, .advance = true}, *state);
    const auto previous_position = retry.position();
    const auto& recurrent = retry.layers.front()->gdn;
    const auto before_conv = capture_session_tensor(recurrent.conv, true);
    const auto before_recurrent = capture_session_tensor(recurrent.recurrent, true);
    const auto before_positions = capture_session_tensor(retry.positions, true);

    struct DiscoveryRejected : std::runtime_error {
        DiscoveryRejected() : std::runtime_error("injected Qwen4 discovery admission failure") {}
    };
    std::vector<std::vector<std::pair<tensor::Device, std::size_t>>> discoveries;
    const models::ForwardOptions forward_options{};
    const models::DecodeOptions decode_options{};
    const auto decode = [&](models::qwen4_exp::State& state, std::int64_t token, bool reject) {
        discoveries.clear();
        engine::Capture capture(test.executor, test.weights, test.budget, test.device);
        auto job = model.decode({.ids = cuda::full({1, 1}, token, options.dtype(tensor::kInt64))}, state,
                                forward_options, decode_options);
        std::optional<models::Decoded> result;
        while (auto step = job.next()) {
            if (step.graph) {
                const auto& phase = *step.graph;
                if (phase.phase == GraphPhase::before_discovery) {
                    discoveries.push_back(phase.growth);
                    if (reject && discoveries.size() == 2) {
                        require(phase.growth.empty() && !DecodeWindow::recording(),
                                "Qwen4 discovery rejection did not reach the pre-recording boundary");
                        capture.drain();
                        throw DiscoveryRejected{};
                    }
                }
                capture.step(phase);
            } else if (step.value) {
                require(!result, "Qwen4 graph returned more than one decode result");
                result = std::move(step.value);
            }
        }
        capture.finish();
        require(result && result->hidden, "Qwen4 did not run the model-owned decode graph");
        return std::move(*result);
    };

    bool rejected = false;
    try {
        (void)decode(retry, 4, true);
    } catch (const DiscoveryRejected&) {
        rejected = true;
    }
    require(rejected && discoveries.size() == 2 && !discoveries[0].empty() && discoveries[1].empty() &&
                retry.position() == previous_position && retry.decode_graph_captures == 0,
            "Qwen4 advanced state or skipped fixed admission at the failed discovery boundary");
    const auto fixed_growth = discoveries.front();
    same(capture_session_tensor(recurrent.conv, true), before_conv);
    same(capture_session_tensor(recurrent.recurrent, true), before_recurrent);
    same(capture_session_tensor(retry.positions, true), before_positions);

    const auto recovered = decode(retry, 4, false);
    require(discoveries.size() == 2 && discoveries[0] == fixed_growth && discoveries[1].empty() &&
                retry.decode_graph_captures == 1 && retry.position() == previous_position + 1,
            "Qwen4 reused an unrecorded Cell without readmitting its fixed storage");
    const auto recovered_hidden = capture_session_tensor(recovered.hidden, true);
    const auto replay = decode(retry, 5, false);
    require(discoveries.empty() && retry.decode_graph_captures == 1 && retry.position() == previous_position + 2,
            "Qwen4 failed to reuse the newly admitted graph");
    const auto replay_hidden = capture_session_tensor(replay.hidden, true);

    const auto expected = decode(control, 4, false);
    same(recovered_hidden, capture_session_tensor(expected.hidden, true));
    const auto expected_replay = decode(control, 5, false);
    same(replay_hidden, capture_session_tensor(expected_replay.hidden, true));
    same(capture_session_tensor(recurrent.conv, true), capture_session_tensor(control.layers.front()->gdn.conv, true));
    same(capture_session_tensor(recurrent.recurrent, true),
         capture_session_tensor(control.layers.front()->gdn.recurrent, true));
    same(capture_session_tensor(retry.positions, true), capture_session_tensor(control.positions, true));
}

template <bool attention_input> void qwen4_draft_taps() {
    using Model = std::conditional_t<attention_input, models::qwen4::Model, models::qwen4_exp::Model>;
    using Layer = std::conditional_t<attention_input, models::qwen4::Layer, models::qwen4_exp::Layer>;
    using State = std::conditional_t<attention_input, models::qwen4::State, models::qwen4_exp::State>;
    using Components = std::conditional_t<attention_input, models::qwen4::Components, models::qwen4_exp::Components>;
    TestExecution test;
    auto model = qwen4_test_model<Model, Layer>(test, 2);
    models::dflash2::Config config{};
    config.target_layers = {0};
    config.window = 512;
    model.parts = std::make_unique<Components>();
    model.parts->mtp = std::make_unique<models::dflash2::Draft>(model, config, test.device);
    const auto options = tensor::TensorOptions{}.device(test.device).dtype(tensor::kInt64);
    const auto ids = cuda::full({1, 129}, std::int64_t(3), options);
    const char* phase = "reference";
    const auto close = [&](const tensor::Tensor& actual, const tensor::Tensor& expected) {
        const auto a = actual.dense().to(tensor::kFloat32).cpu().contiguous();
        const auto b = expected.dense().to(tensor::kFloat32).cpu().contiguous();
        require(a.sizes() == b.sizes(), "Qwen4 draft tap shape changed");
        for (std::int64_t i = 0; i < a.numel(); ++i) {
            const auto x = a.data_ptr<float>()[i], y = b.data_ptr<float>()[i];
            if (!(std::isfinite(x) && std::abs(x - y) < .003f + .003f * std::abs(y)))
                throw std::runtime_error(std::string(attention_input ? "Qwen4 " : "Flash-Next ") + phase +
                                         " draft tap mismatch at " + std::to_string(i) + ": " + std::to_string(x) +
                                         " vs " + std::to_string(y));
        }
    };
    // Compare a cold visual prefill with restoring the checkpoint just before B.
    {
        phase = "visual prefix";
        const std::vector<std::int64_t> tokens{1, 3, 3, 3, 3, 2, 4, 4, 4, 4, 5};
        const std::vector<MediaSpan> media{{1, 5, "A", 2}, {6, 10, "B", 2}};
        const auto axes = build_grid_mrope_positions(tokens, 3, 4, 2, {{1, 4, 4}}, {{1, 4, 4}});
        const auto positions = ops::reshape(ops::cast(ops::tensor(axes.values, test.device), tensor::kInt64), {3, -1});
        const auto input = ops::reshape(ops::tensor(tokens, test.device), {1, -1});
        const auto prefill = [&](State& state, int begin, int end) {
            return model.forward({.ids = ops::slice(input, 1, begin, end),
                                  .positions = ops::slice(positions, 1, begin, end),
                                  .advance = true},
                                 state);
        };
        State cold(model), first(model), resumed(model);
        const auto full = prefill(cold, 0, 11);
        prefill(first, 0, 6);
        engine::SessionCache cache({}, {});
        require(engine::save_session(first, cache, "AB", tokens, {}, nullptr, {}, media) == 6,
                "visual prefix was not captured");
        const auto hit = cache.restore_best(resumed, test.executor, test.weights, test.budget, nullptr, "AB", tokens,
                                            10, {}, {}, media);
        require(hit.tokens == 6 && resumed.decode_position_delta == -2, "A checkpoint includes B");
        const auto suffix = prefill(resumed, 6, 11);
        close(model.logits(ops::select(suffix, 1, -1)), model.logits(ops::select(full, 1, -1)));
        same(capture_session_tensor(resumed.positions, true), capture_session_tensor(cold.positions, true));
        require(axes.decode_delta == media_position_delta(media), "visual decode offset changed");
    }
    State eager(model);
    models::Input::Trace trace;
    tensor::Tensor raw;
    (void)model.forward({.ids = ids, .trace = &trace, .raw_hidden = &raw, .advance = true}, eager);
    if constexpr (attention_input)
        close(raw, model.layers[1]->attention_gr.pre(trace.at(1)).mixed);
    else
        close(raw, trace.at(1));
    const auto reference = ops::clone(raw);

    // Chunked prefill must expose the same features as the unchunked target.
    phase = "prefill";
    State layered(model);
    layered.reset(1);
    const models::ForwardOptions forward_options{};
    const models::DecodeOptions decode_options{};
    models::PrefillOptions policy{.tokens = 129, .compute = 64};
    require(model.prefill_plan(layered, policy).layered, "Qwen4 tap test did not select layered prefill");
    engine::Capture capture(test.executor, test.weights, test.budget, test.device);
    auto job = model.prefill({.ids = ids, .raw_hidden = &raw, .advance = true}, layered, forward_options, policy);
    bool completed = false;
    while (auto step = job.next()) {
        if (step.graph)
            capture.step(*step.graph);
        if (step.value && step.value->phase == models::Prefill::Phase::complete) {
            close(step.value->raw, reference);
            completed = true;
        }
    }
    capture.finish();
    require(completed, "Qwen4 layered prefill returned no draft taps");

    // Capture and replay must preserve each model's feature contract.
    for (int token : {4, 5}) {
        phase = token == 4 ? "capture" : "replay";
        const auto next = cuda::full({1, 1}, std::int64_t(token), options);
        trace.clear();
        (void)model.forward({.ids = next, .trace = &trace, .raw_hidden = &raw, .advance = true}, eager);
        const auto expected = ops::clone(raw);
        engine::Capture decode(test.executor, test.weights, test.budget, test.device);
        auto sequence = model.decode({.ids = next, .raw_hidden = &raw}, layered, forward_options, decode_options);
        bool produced = false;
        while (auto step = sequence.next()) {
            if (step.graph)
                decode.step(*step.graph);
            if (step.value) {
                close(step.value->raw, expected);
                produced = true;
            }
        }
        decode.finish();
        require(produced, "Qwen4 graph returned no draft taps");
    }
    require(layered.decode_graph_captures == 1, "Qwen4 tap graph did not replay");
    std::vector<std::int64_t> history(129, 3);
    history.push_back(4);
    history.push_back(5);
    const auto snapshot = layered.capture_host_text_session_state(history);
    const auto payload = models::SessionOps::encode(snapshot, history.size(), 0);
    require(!models::SessionOps::decodable_blocks({payload}, true), "target-only prefix satisfied a predictor lookup");
    const auto decoded = models::SessionOps::decode({payload}, history, history.size());
    require(decoded.kind() == (attention_input ? TextSessionStateKind::Qwen4 : TextSessionStateKind::Qwen4Exp),
            "prefix codec restored the other model's snapshot type");
    auto restore = layered.prepare_restore(decoded, nullptr);
    test.budget.reserve(restore->growth());
    restore->stage();
    test.executor.submit(restore->storage());
    test.executor.drain();
    restore->publish();
    require(layered.position() == static_cast<std::int64_t>(history.size()),
            "restored prefix changed its token boundary");
    using OtherModel = std::conditional_t<attention_input, models::qwen4_exp::Model, models::qwen4::Model>;
    using OtherLayer = std::conditional_t<attention_input, models::qwen4_exp::Layer, models::qwen4::Layer>;
    using OtherState = std::conditional_t<attention_input, models::qwen4_exp::State, models::qwen4::State>;
    auto other_model = qwen4_test_model<OtherModel, OtherLayer>(test, 2);
    OtherState other(other_model);
    bool rejected = false;
    try {
        (void)other.prepare_restore(decoded, nullptr);
    } catch (const std::exception&) {
        rejected = true;
    }
    require(rejected, "different model classes shared a prefix snapshot");
}

void qwen4_cases() {
    qwen4_batch_restore<false>();
    qwen4_batch_restore<true>();
    qwen4_discovery_retry();
    qwen4_draft_taps<false>();
    qwen4_draft_taps<true>();
}

} // namespace tyloi::cuda::test::session_capture_placement_detail
