#include "qwen35_native_fixture.h"

#include "engine/backends/metal/executor/executor.h"
#include "engine/backends/metal/native/stream.h"
#include "engine/models/batch.h"
#include "engine/models/qwen35/state.h"

#include <array>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

namespace {
namespace mx = mlx::core;
using tyloi::Tensor;
using tyloi::models::Batch;
using tyloi::models::BatchState;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

Tensor tokens(std::initializer_list<std::int64_t> values, int rows = 1) {
    return tyloi::metal::tensor(mx::array(values.begin(), {rows, int(values.size()) / rows}));
}

void compare(const Tensor& actual, const Tensor& expected, const char* label) {
    auto a = mx::contiguous(mx::astype(tyloi::metal::array(actual), mx::float32));
    auto b = mx::contiguous(mx::astype(tyloi::metal::array(expected), mx::float32));
    require(a.shape() == b.shape(), "native batch output geometry differs");
    a.eval(); b.eval();
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!std::isfinite(a.data<float>()[i]) || !std::isfinite(b.data<float>()[i]) ||
                std::abs(a.data<float>()[i] - b.data<float>()[i]) > 3e-3f)
            throw std::runtime_error(std::string(label) + " differs from independent serial inference");
}

std::vector<tyloi::models::Decoded> finish(tyloi::StepSequence<std::vector<tyloi::models::Decoded>> job) {
    std::optional<std::vector<tyloi::models::Decoded>> output;
    while (auto step = job.next()) {
        require(!step.graph && !step.workspace, "dense native Metal fixture requested unsupported graph/workspace work");
        if (step.value) {
            require(!output, "native batch emitted duplicate outputs");
            output = std::move(*step.value);
        }
    }
    require(output.has_value(), "native batch produced no numerical output");
    return std::move(*output);
}

Tensor serial(tyloi::models::qwen35::Model& model, tyloi::models::State& state, const Tensor& ids) {
    tyloi::models::Input input;
    input.ids = ids;
    return model.logits(model.forward(std::move(input), state));
}

Tensor decode(Batch& batch, std::span<BatchState* const> states,
        std::initializer_list<std::int64_t> values) {
    require(states.size() == values.size(), "native decode token count differs from active requests");
    const auto ids = tokens(values, int(states.size()));
    std::vector<tyloi::models::BatchRow> rows;
    std::size_t index = 0;
    for (auto* state : states)
        rows.push_back({state, values.begin()[index++], state->position(), 16, true, false});
    batch.prepare_decode(rows);
    return batch.decode(rows, ids, ids);
}

void check(bool paged) {
    auto model = tyloi::metal::test::qwen35_model();
    auto reference_first = model->make_state(), reference_second = model->make_state();
    auto batch = model->make_batch({.slots = 2, .paged = paged});
    require(bool(batch) && batch->supports_packed(), "Metal native Model factory did not enable shared batching");
    batch->initialize();
    auto first = batch->make_state(2), second = batch->make_state(3);
    first->initialize(); second->initialize();
    auto prompt = finish(batch->prefill({first.get(), second.get()}, {tokens({2, 5}), tokens({1, 3, 7})}));
    require(prompt.size() == 2 && first->position() == 2 && second->position() == 3,
        "ragged prefill mixed request lengths");
    auto first_prefill = serial(*model, *reference_first, tokens({2, 5}));
    auto second_prefill = serial(*model, *reference_second, tokens({1, 3, 7}));
    require(mx::max(mx::abs(tyloi::metal::array(tyloi::ops::slice(first_prefill, 1, 1, 2)) -
        tyloi::metal::array(tyloi::ops::slice(second_prefill, 1, 2, 3)))).item<float>() > 3e-3f,
        "native fixture does not distinguish its independent requests");
    compare(model->logits(prompt[0].hidden), tyloi::ops::slice(first_prefill, 1, 1, 2), "first prefill");
    compare(model->logits(prompt[1].hidden), tyloi::ops::slice(second_prefill, 1, 2, 3), "second prefill");
    batch->activate(*first); batch->activate(*second);

    const std::array requests{first.get(), second.get()};
    auto output = decode(*batch, requests, {3, 6});
    auto expected = tyloi::ops::cat(std::array{serial(*model, *reference_first, tokens({3})),
        serial(*model, *reference_second, tokens({6}))}, 0);
    compare(output, tyloi::ops::reshape(expected, {2, model->metadata.vocab_size}), "two-request decode");

    const std::array verification{
        tyloi::models::VerificationRow{{4, 5, 7}, 16}, tyloi::models::VerificationRow{{2}, 16}};
    auto verified = finish(batch->verify({first.get(), second.get()},
        {tokens({4, 5, 7}), tokens({2})}, verification));
    auto complete = model->make_state();
    auto full_logits = serial(*model, *complete, tokens({2, 5, 3, 4, 5, 7}));
    compare(verified.at(0).logits, tyloi::ops::slice(full_logits, 1, 3, 6), "ragged verification");
    compare(verified.at(1).logits, serial(*model, *reference_second, tokens({2})), "ordinary verification lane");
    require(first->target()->speculating() && !second->target()->speculating(),
        "verification journal escaped its request");
    first->target()->rollback_speculative(1);
    require(first->position() == 5 && second->position() == 5 && !first->target()->speculating(),
        "partial acceptance changed an independent request or retained rejected tokens");
    reference_first = model->make_state();
    (void)serial(*model, *reference_first, tokens({2, 5, 3, 4, 5}));
    output = decode(*batch, requests, {6, 4});
    expected = tyloi::ops::cat(std::array{serial(*model, *reference_first, tokens({6})),
        serial(*model, *reference_second, tokens({4}))}, 0);
    compare(output, tyloi::ops::reshape(expected, {2, model->metadata.vocab_size}), "decode after partial acceptance");

    batch->release(*second);
    second.reset();
    auto replacement = batch->make_state(1);
    replacement->initialize();
    (void)finish(batch->prefill({replacement.get()}, {tokens({7})}));
    batch->activate(*replacement);
    require(first->position() == 6 && replacement->position() == 1, "replacement reset the surviving request");
    auto reference_replacement = model->make_state();
    (void)serial(*model, *reference_replacement, tokens({7}));
    const std::array reordered{replacement.get(), first.get()};
    output = decode(*batch, reordered, {3, 2});
    expected = tyloi::ops::cat(std::array{serial(*model, *reference_replacement, tokens({3})),
        serial(*model, *reference_first, tokens({2}))}, 0);
    compare(output, tyloi::ops::reshape(expected, {2, model->metadata.vocab_size}), "reordered replacement decode");
    require(first->position() == 7 && replacement->position() == 2, "replacement positions were shared");
    bool reported_release = false;
    for (const auto& [name, value] : batch->metrics())
        if (name == "continuous_batching_request_releases") {
            require(value == 1, "native batch did not account for request release");
            reported_release = true;
        }
    require(reported_release, "native batch release metric is missing");
    batch->release(*first); batch->release(*replacement);
}
} // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        auto stream = std::make_shared<tyloi::metal::Stream>(mx::default_stream(mx::Device::gpu));
        tyloi::metal::Executor executor(stream);
        auto execution = executor.enter();
        check(false); check(true);
        executor.drain();
        std::cout << "Metal native Qwen3.5 factory: ragged requests, partial verify and replacement; paged on/off PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
