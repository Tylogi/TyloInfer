#include "engine/backends/cuda/native/env.h"
#include "execution_fixture.h"

#include "engine/generation/decode.h"
#include "engine/models/causal_model.h"
#include "engine/models/common/mtp.h"
#include "engine/models/load.h"
#include "engine/models/source/model.h"
#include "engine/models/source/model_config.h"
#include "engine/weights/placement.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string_view>

namespace {

using namespace tyloi;
using namespace tyloi::models;

constexpr std::int64_t capacity = 64;
constexpr std::array<std::int64_t, 4> prefix_tokens{17, 29, 53, 71};

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

void exact(const Tensor& a, const Tensor& b, const char* message) {
    const auto x = a.dense().cpu().contiguous();
    const auto y = b.dense().cpu().contiguous();
    require(x.sizes() == y.sizes() && x.scalar_type() == y.scalar_type(), message);
    const auto* left = static_cast<const unsigned char*>(x.data_ptr());
    const auto* right = static_cast<const unsigned char*>(y.data_ptr());
    const auto bytes = x.nbytes();
    if (std::memcmp(left, right, bytes) == 0)
        return;
    const auto first = std::mismatch(left, left + bytes, right).first - left;
    std::size_t count = 0;
    for (std::size_t i = first; i < bytes; ++i)
        count += left[i] != right[i];
    std::cerr << "Differing bytes: " << count << '/' << bytes << ", first at " << first << " (" << int(left[first])
              << " vs " << int(right[first]) << ")\n";
    throw std::runtime_error(message);
}

template <class T> std::optional<T> execute(TestExecution& execution, StepSequence<T> job) {
    engine::Capture capture(execution.executor, execution.weights, execution.budget, execution.device);
    std::optional<T> result;
    while (auto step = job.next()) {
        if (step.graph)
            capture.step(std::move(*step.graph));
        if (step.value)
            result = std::move(*step.value);
    }
    capture.finish();
    return result;
}

Tensor final_row(const Tensor& hidden) { return ops::slice(hidden, 1, hidden.size(1) - 1, hidden.size(1)); }

std::vector<std::int64_t> scalar_draft(const CausalModel& model, Mtp& predictor, MtpState& state, const Tensor& hidden,
                                       const Tensor& ids, int depth, const ForwardOptions& options) {
    const auto rows = ids.size(1);
    if (rows > 1)
        predictor.prefill(state, ops::slice(hidden, 1, 0, rows - 1), ops::slice(ids, 1, 0, rows - 1), {}, options);
    auto step = predictor.step(state, final_row(hidden), final_row(ids), {}, options);
    std::vector<std::int64_t> expected{prefix_tokens[static_cast<std::size_t>(rows - 1)]};
    for (int i = 0; i < depth; ++i) {
        const auto logits = ops::reshape(model.logits(final_row(step.sample_hidden)), {1, -1});
        const auto token = ops::read_integers(ops::sample_greedy(ops::contiguous(logits))).at(0);
        expected.push_back(token);
        if (i + 1 < depth) {
            const std::array next{token};
            step = predictor.step(state, final_row(step.chain_hidden),
                                  ops::reshape(ops::tensor(next, ids.device()), {1, 1}), {}, options);
        }
    }
    return expected;
}

void check_cache(Mtp& predictor, const MtpState& reference, const MtpState& queued, const Tensor& hidden) {
    require(reference.position() == queued.position(), "Graph draft advanced predictor by a different amount");
    const auto position = reference.position() + 1;
    const auto a = predictor.capture_session_state(reference, position, hidden);
    const auto b = predictor.capture_session_state(queued, position, hidden);
    const auto& left = std::get<std::vector<KvSnapshot>>(a.payload);
    const auto& right = std::get<std::vector<KvSnapshot>>(b.payload);
    require(!left.empty() && left.size() == right.size(), "Predictor cache shape differs");
    for (std::size_t i = 0; i < left.size(); ++i) {
        exact(left[i].k, right[i].k, "Graph draft K cache differs");
        exact(left[i].v, right[i].v, "Graph draft V cache differs");
    }
}

void verify_on_target(TestExecution& execution, const CausalModel& model, MtpState& predictor, const Tensor& prefix,
                      const Tensor& draft, const std::vector<std::int64_t>& expected, const ForwardOptions& options) {
    const auto prime = [&](State& target) {
        target.reset(1);
        Input input{.ids = prefix, .advance = true};
        execution.budget.reserve(target.growth(input, options));
        require(model.forward(input, target, options).defined(), "Target prefix forward failed");
    };
    auto state = model.make_state();
    prime(*state);
    const auto start = state->position();
    Input input{.ids = draft, .advance = false, .confirmed = 1};
    execution.budget.reserve(state->growth(input, options));
    auto decode = engine::model_graph_policy(model.info(), true);
    decode.projection = DecodeOptions::Projection::hidden;
    decode.readout = DecodeOptions::Readout::verification;
    decode.reserve_until = capacity;
    const auto result =
        engine::decode(model, *state, execution.executor, execution.weights, execution.budget, options, input, decode);
    require(result && result->initialized && result->ids.device() == execution.device,
            "Target verification did not produce a device packet from a CUDA Graph");
    predictor.release_graphs();
    const auto packet = ops::read_integers(result->ids);
    const auto depth = static_cast<std::int64_t>(expected.size() - 1);
    require(packet.size() == static_cast<std::size_t>(2 * depth + 1) &&
                std::equal(expected.begin() + 1, expected.end(), packet.begin()),
            "Target verification packet changed the queued proposals");
    const auto target_ids =
        ops::read_integers(ops::sample_greedy(ops::contiguous(ops::reshape(result->logits, {depth + 1, -1}))));
    require(std::equal(target_ids.begin(), target_ids.end(), packet.begin() + depth, packet.end()),
            "Target verification packet changed the target predictions");
    require(state->position() == start + depth + 1 && state->speculating(),
            "Target verification did not start a suffix transaction");
    const auto kept = depth - 1;
    require(execute(execution, state->rollback_steps(kept)).has_value() && state->position() == start + 1 + kept &&
                !state->speculating(),
            "Target rollback did not retain the accepted prefix");

    prime(*state);
    execution.budget.reserve(state->growth(input, options));
    const auto reset =
        engine::decode(model, *state, execution.executor, execution.weights, execution.budget, options, input, decode);
    require(reset && !reset->initialized, "Same-size target reset discarded a compatible graph");
    require(ops::read_integers(reset->ids) == packet, "Target graph read stale data after reset");
    require(execute(execution, state->rollback_steps(kept)).has_value(),
            "Target replay could not roll back after reset");

    auto control = model.make_state();
    prime(*control);
    const std::span accepted(expected.data(), static_cast<std::size_t>(1 + kept));
    Input control_input{.ids = ops::reshape(ops::tensor(accepted, execution.device), {1, 1 + kept}), .advance = true};
    execution.budget.reserve(control->growth(control_input, options));
    require(model.forward(control_input, *control, options).defined() && control->position() == state->position(),
            "Target rollback control retained a different prefix");

    const std::array next{target_ids.at(static_cast<std::size_t>(kept))};
    Input follow{.ids = ops::reshape(ops::tensor(next, execution.device), {1, 1})};
    decode.readout = DecodeOptions::Readout::greedy;
    const auto replay = [&](State& target) {
        execution.budget.reserve(target.growth(follow, options));
        return engine::decode(model, target, execution.executor, execution.weights, execution.budget, options, follow,
                              decode);
    };
    const auto after = replay(*state);
    const auto clean = replay(*control);
    require(after && clean && ops::read_integers(after->ids) == ops::read_integers(clean->ids),
            "Target rollback changed the next prediction");
}

} // namespace

int main(int argc, char** argv) try {
    state::KvQuantization quantization;
    std::vector<std::filesystem::path> paths;
    for (int i = 1; i < argc; ++i) {
        const std::string_view argument{argv[i]};
        constexpr std::string_view prefix = "--kv-bits=";
        if (argument.starts_with(prefix)) {
            std::size_t consumed = 0;
            const auto text = std::string(argument.substr(prefix.size()));
            quantization.bits = std::stod(text, &consumed);
            require(consumed == text.size() && state::kv_bits_valid(quantization.bits),
                    "Invalid predictor test KV precision");
        } else
            paths.emplace_back(std::filesystem::u8path(argv[i]));
    }
    if (paths.empty()) {
        if (const auto path = tyloi::cuda::env_value("TYLOINFER_TEST_QWEN35_MTP_MODEL")) {
            paths.push_back(std::filesystem::u8path(*path));
            if (const auto head = tyloi::cuda::env_value("TYLOINFER_TEST_QWEN35_MTP_HEAD"))
                paths.push_back(std::filesystem::u8path(*head));
        }
    }
    if (paths.empty() || paths.size() > 2) {
        std::cout << "Supply a Qwen GGUF with native MTP or a separate MTP GGUF companion [--kv-bits=8]\n";
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        return 77;
    TestExecution execution;
    if (!mfq_cuda_graph_capture_supported())
        return 77;
    std::vector<std::filesystem::path> companions;
    if (paths.size() == 2)
        companions.push_back(paths[1]);
    const auto source = open_model_source(paths[0], std::move(companions));
    const auto weights = execution.weights.loader(*source, {}, {.target = execution.device});
    LayerPlacementConfig placement{{execution.device.index}};
    auto model = tyloi::models::load(source, config_json(*source), weights, placement,
                                     {.context = capacity, .preallocate = true, .kv_quantization = quantization});
    auto* predictor = model->predictor();
    require(predictor && model->capabilities().mtp && model->info().decode_graph,
            "Fixture lacks the native predictor and target Graph capabilities");
    const ForwardOptions options{.kv_capacity = capacity, .primary = execution.device.index};
    const auto ids = ops::reshape(ops::tensor(prefix_tokens, execution.device), {1, 4});
    const auto width = model->embedding(ids, execution.device.index).size(2);
    std::vector<float> values(static_cast<std::size_t>(ids.size(1) * width));
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = .3f * std::sin(float(i) * .017f);
    const auto hidden = ops::reshape(ops::tensor(values, execution.device), {1, ids.size(1), width});
    auto reference = predictor->make_state();
    auto queued = predictor->make_state();
    const auto prime = [&](MtpState& state) {
        execution.budget.reserve(predictor->reset_growth(state, 1));
        predictor->reset(state, 1);
        predictor->prefill(state, hidden, ids, {}, options);
    };
    prime(*reference);
    prime(*queued);
    if (quantization.enabled()) {
        const auto snapshot = predictor->capture_session_state(*queued, queued->position() + 1, final_row(hidden));
        const auto& blocks = std::get<std::vector<KvSnapshot>>(snapshot.payload);
        require(!blocks.empty() && std::all_of(blocks.begin(), blocks.end(),
                                               [](const auto& block) {
                                                   return block.k.scalar_type() == kInt32 &&
                                                          block.v.scalar_type() == kInt32;
                                               }),
                "Predictor ignored packed KV precision");
    }
    const auto base = reference->position();
    int cases = 0;
    for (const auto dtype : {kFloat16, kFloat32}) {
        for (const auto rows : {1, 2, 4}) {
            const auto h = ops::cast(ops::slice(hidden, 1, 0, rows), dtype);
            const auto input = ops::slice(ids, 1, 0, rows);
            for (const auto depth : {2, 3, 4, 7}) {
                const auto expected = scalar_draft(*model, *predictor, *reference, h, input, depth, options);
                const auto run = [&] {
                    return execute(execution,
                                   predictor->greedy_draft(*model, {queued.get(), h, input, {}}, depth, options));
                };
                auto draft = run();
                require(draft && draft->initialized && draft->ids.device() == execution.device &&
                            draft->ids.size(1) == depth + 1,
                        "CUDA graph did not produce a complete device draft");

                if (cases == 0) {
                    predictor->trim_cache_to(*queued, base);
                    draft = run();
                    require(draft && !draft->initialized, "Same-shape draft captured a second graph");
                    prime(*queued);
                    draft = run();
                    require(draft && !draft->initialized, "Same-size predictor reset discarded a compatible graph");
                    verify_on_target(execution, *model, *queued, ids, draft->ids, expected, options);
                }
                require(ops::read_integers(draft->ids) == expected, "Device draft differs from scalar draft");
                try {
                    check_cache(*predictor, *reference, *queued, final_row(hidden));
                } catch (...) {
                    std::cerr << "Predictor case " << cases << ", " << (dtype == kFloat16 ? "F16" : "F32")
                              << ", rows=" << rows << ", depth=" << depth << '\n';
                    throw;
                }
                const auto follow = [&](MtpState& state) {
                    const auto step = predictor->step(state, final_row(h), final_row(input), {}, options);
                    return model->logits(step.sample_hidden);
                };
                const auto expected_logits = follow(*reference);
                const auto queued_logits = follow(*queued);
                if (cases % 3 == 0)
                    queued->release_graphs();
                exact(expected_logits, queued_logits, "Follow-up logits differ after queued replay or graph release");
                predictor->trim_cache_to(*reference, base);
                predictor->trim_cache_to(*queued, base);
                ++cases;
            }

            const auto positions = ops::arange(11, 11 + rows, execution.device);
            require(
                !execute(execution, predictor->greedy_draft(*model, {queued.get(), h, input, positions}, 2, options)) &&
                    queued->position() == base,
                "Queue accepted explicit positions or changed state while declining");
            require(predictor->step(*queued, h, input, positions, options).sample_hidden.defined() &&
                        queued->position() == base + rows,
                    "Positioned predictor forward failed");
            predictor->trim_cache_to(*queued, base);
        }
    }

    require(!execute(execution, predictor->greedy_draft(*model, {queued.get(), hidden, ids, {}}, capacity, options)) &&
                queued->position() == base,
            "Queue accepted an invalid depth or changed state while declining");

    const auto row = final_row(hidden);
    const auto token = final_row(ids);
    auto previous =
        execute(execution, predictor->graph_step(*model, {queued.get(), row, token, {}}, MtpStepMode::full, options));
    require(previous && previous->sample_logits.device() == execution.device, "Predictor step did not run on device");
    prime(*queued);
    prime(*reference);
    const auto reset =
        execute(execution, predictor->graph_step(*model, {queued.get(), row, token, {}}, MtpStepMode::full, options));
    const auto control = execute(
        execution, predictor->graph_step(*model, {reference.get(), row, token, {}}, MtpStepMode::full, options));
    require(reset && control, "Predictor step failed after reset");
    exact(reset->sample_logits, control->sample_logits, "Reset with pending predictor work changed logits");
    check_cache(*predictor, *reference, *queued, row);
    std::cout << "PASS: " << cases << " predictor queue comparisons, target verification and rollback, pending reset\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
