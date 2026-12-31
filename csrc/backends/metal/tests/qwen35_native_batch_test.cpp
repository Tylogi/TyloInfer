#include "qwen35_native_fixture.h"

#include "engine/backends/metal/executor/executor.h"
#include "engine/backends/metal/native/stream.h"
#include "engine/models/batch.h"
#include "engine/models/qwen35/state.h"
#include "engine/models/qwen35/mtp.h"
#include "engine/backends/metal/native/kernel_prepare.h"

#include <array>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

namespace {
namespace mx = mlx::core;
using tyloi::models::Batch;
using tyloi::models::BatchState;
using tyloi::tensor::Tensor;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

tyloi::tensor::Tensor tokens(std::initializer_list<std::int64_t> values, int rows = 1) {
    return tyloi::metal::tensor(mx::array(values.begin(), {rows, int(values.size()) / rows}));
}

void compare(const tyloi::tensor::Tensor& actual, const tyloi::tensor::Tensor& expected, const char* label) {
    auto a = mx::contiguous(mx::astype(tyloi::metal::as_array(actual), mx::float32));
    auto b = mx::contiguous(mx::astype(tyloi::metal::as_array(expected), mx::float32));
    require(a.shape() == b.shape(), "native batch output geometry differs");
    a.eval();
    b.eval();
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!std::isfinite(a.data<float>()[i]) || !std::isfinite(b.data<float>()[i]) ||
            std::abs(a.data<float>()[i] - b.data<float>()[i]) > 3e-3f)
            throw std::runtime_error(std::string(label) + " differs from independent serial inference at " +
                                     std::to_string(i) + ": " + std::to_string(a.data<float>()[i]) + " vs " +
                                     std::to_string(b.data<float>()[i]));
}

std::vector<tyloi::models::Decoded> finish(tyloi::StepSequence<std::vector<tyloi::models::Decoded>> job) {
    std::optional<std::vector<tyloi::models::Decoded>> output;
    while (auto step = job.next()) {
        require(!step.graph && !step.workspace,
                "dense native Metal fixture requested unsupported graph/workspace work");
        if (step.value) {
            require(!output, "native batch emitted duplicate outputs");
            output = std::move(*step.value);
        }
    }
    require(output.has_value(), "native batch produced no numerical output");
    return std::move(*output);
}

tyloi::tensor::Tensor serial(tyloi::models::qwen35::Model& model, tyloi::models::State& state,
                             const tyloi::tensor::Tensor& ids) {
    tyloi::models::Input input;
    input.ids = ids;
    return model.logits(model.forward(std::move(input), state));
}

tyloi::tensor::Tensor decode(Batch& batch, std::span<BatchState* const> states,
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

void check(bool paged, int hidden = 32) {
    auto model = tyloi::metal::test::qwen35_model(hidden);
    auto reference_first = model->make_state(), reference_second = model->make_state();
    auto batch = model->make_batch({.slots = 2, .paged = paged});
    require(bool(batch) && batch->supports_packed(), "Metal native Model factory did not enable shared batching");
    batch->initialize();
    auto first = batch->make_state(2), second = batch->make_state(3);
    first->initialize();
    second->initialize();
    auto prompt = finish(batch->prefill({first.get(), second.get()}, {tokens({2, 5}), tokens({1, 3, 7})}));
    require(prompt.size() == 2 && first->position() == 2 && second->position() == 3,
            "ragged prefill mixed request lengths");
    auto first_prefill = serial(*model, *reference_first, tokens({2, 5}));
    auto second_prefill = serial(*model, *reference_second, tokens({1, 3, 7}));
    require(
        mx::max(mx::abs(mx::astype(tyloi::metal::as_array(tyloi::ops::slice(first_prefill, 1, 1, 2)), mx::float32) -
                        mx::astype(tyloi::metal::as_array(tyloi::ops::slice(second_prefill, 1, 2, 3)), mx::float32)))
                .item<float>() > 3e-3f,
        "native fixture does not distinguish its independent requests");
    compare(model->logits(prompt[0].hidden), tyloi::ops::slice(first_prefill, 1, 1, 2), "first prefill");
    compare(model->logits(prompt[1].hidden), tyloi::ops::slice(second_prefill, 1, 2, 3), "second prefill");
    batch->activate(*first);
    batch->activate(*second);

    const std::array requests{first.get(), second.get()};
    auto output = decode(*batch, requests, {3, 6});
    auto expected = tyloi::ops::cat(
        std::array{serial(*model, *reference_first, tokens({3})), serial(*model, *reference_second, tokens({6}))}, 0);
    compare(output, tyloi::ops::reshape(expected, {2, model->metadata.vocab_size}), "two-request decode");

    const std::array verification{tyloi::models::VerificationRow{{4, 5, 7}, 16},
                                  tyloi::models::VerificationRow{{2}, 16}};
    auto verified = finish(batch->verify({first.get(), second.get()}, {tokens({4, 5, 7}), tokens({2})}, verification));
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
    expected = tyloi::ops::cat(
        std::array{serial(*model, *reference_first, tokens({6})), serial(*model, *reference_second, tokens({4}))}, 0);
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
    expected = tyloi::ops::cat(
        std::array{serial(*model, *reference_replacement, tokens({3})), serial(*model, *reference_first, tokens({2}))},
        0);
    compare(output, tyloi::ops::reshape(expected, {2, model->metadata.vocab_size}), "reordered replacement decode");
    require(first->position() == 7 && replacement->position() == 2, "replacement positions were shared");
    const std::array equal_window{tyloi::models::VerificationRow{{4, 5, 6}, 16},
                                  tyloi::models::VerificationRow{{3, 7, 8}, 16}};
    const auto equal =
        finish(batch->verify({replacement.get(), first.get()}, {tokens({4, 5, 6}), tokens({3, 7, 8})}, equal_window));
    compare(equal[0].logits, serial(*model, *reference_replacement, tokens({4, 5, 6})),
            "equal-window replacement verification");
    compare(equal[1].logits, serial(*model, *reference_first, tokens({3, 7, 8})),
            "equal-window surviving verification");
    replacement->target()->rollback_speculative(0);
    first->target()->rollback_speculative(1);
    auto retained_first = model->make_state(), retained_replacement = model->make_state();
    (void)serial(*model, *retained_first, tokens({2, 5, 3, 4, 5, 6, 2, 3, 7}));
    (void)serial(*model, *retained_replacement, tokens({7, 3, 4}));
    auto after_equal = decode(*batch, reordered, {2, 6});
    auto expected_equal = tyloi::ops::cat(
        std::array{serial(*model, *retained_replacement, tokens({2})), serial(*model, *retained_first, tokens({6}))},
        0);
    compare(after_equal, tyloi::ops::reshape(expected_equal, {2, model->metadata.vocab_size}),
            "independent rollback after fused verification");
    bool reported_release = false;
    for (const auto& [name, value] : batch->metrics())
        if (name == "continuous_batching_request_releases") {
            require(value == 1, "native batch did not account for request release");
            reported_release = true;
        }
    require(reported_release, "native batch release metric is missing");
    batch->release(*first);
    batch->release(*replacement);
}

void check_prefix_restore(bool paged, tyloi::metal::Executor& executor) {
    auto model = tyloi::metal::test::qwen35_model();
    auto batch = model->make_batch({.slots = 2, .paged = paged});
    batch->initialize();
    auto original = batch->make_state(3);
    original->initialize();
    (void)finish(batch->prefill({original.get()}, {tokens({2, 5, 3})}));
    for (bool host : {false, true}) {
        auto saved = host ? original->target()->capture_host_text_session_state({2, 5, 3})
                          : original->target()->capture_text_session_state({2, 5, 3});
        const auto& blocks = std::get<std::vector<HybridBlockSessionState>>(saved.payload);
        require(blocks.size() == 2, "Metal prefix omitted a hybrid layer");
        require(blocks[0].full_attention.k.device().is_cpu() == host && blocks[1].recurrent.device().is_cpu() == host,
                "host prefix retained Metal tensors");
        require(blocks[0].full_attention.target_device().is_metal(), "prefix lost Metal destination");
        auto restored = batch->make_state(3);
        restored->initialize();
        auto restore = restored->target()->prepare_restore(saved);
        require(!restore->growth().empty(), "prefix restore omitted its allocation demand");
        restore->stage();
        executor.submit(restore->storage());
        executor.drain();
        restore->publish();
        auto roundtrip = restored->target()->capture_text_session_state({2, 5, 3});
        const auto& restored_blocks = std::get<std::vector<HybridBlockSessionState>>(roundtrip.payload);
        const auto placement = tyloi::tensor::Device{tyloi::tensor::DeviceType::metal, 0};
        compare(restored_blocks[0].full_attention.k, tyloi::ops::copy(blocks[0].full_attention.k, placement),
                "restored prefix keys");
        compare(restored_blocks[0].full_attention.v, tyloi::ops::copy(blocks[0].full_attention.v, placement),
                "restored prefix values");
        compare(restored_blocks[1].convolution, tyloi::ops::copy(blocks[1].convolution, placement),
                "restored prefix convolution");
        compare(restored_blocks[1].recurrent, tyloi::ops::copy(blocks[1].recurrent, placement),
                "restored prefix recurrent state");
        batch->activate(*restored);
        const std::array rows{restored.get()};
        auto actual = decode(*batch, rows, {6});
        auto independent = model->make_state();
        (void)serial(*model, *independent, tokens({2, 5, 3}));
        auto expected = serial(*model, *independent, tokens({6}));
        compare(
            actual, tyloi::ops::reshape(expected, {1, model->metadata.vocab_size}),
            (std::string(paged ? "paged " : "contiguous ") + (host ? "host" : "device") + " prefix restore").c_str());
        require(original->position() == 3, "restored prefix changed the source request");
        batch->release(*restored);
    }
}

void check_paged_restore_rows(tyloi::metal::Executor& executor) {
    const auto device = tyloi::tensor::Device{tyloi::tensor::DeviceType::metal, 0};
    tyloi::state::PagedKv pool({{device, 3, 32}}, 64, 2, true);
    tyloi::state::PagedKv::Sequence first, second;
    pool.ensure_tokens(first, 17);
    pool.update(first);
    pool.ensure_tokens(second, 19);
    pool.update(second);
    auto sentinel = tyloi::metal::tensor(mx::full({1, 3, 17, 32}, .375f, mx::float16));
    auto values = tyloi::metal::tensor(mx::astype(mx::reshape(mx::arange(3 * 19 * 32), {1, 3, 19, 32}), mx::float16));
    pool.write(first, 0, sentinel, sentinel, 17);
    for (bool host : {false, true}) {
        auto source =
            host ? tyloi::ops::copy(values, tyloi::tensor::Device{tyloi::tensor::DeviceType::cpu, 0}) : values;
        pool.write(second, 0, source, source, 19);
        executor.drain();
        const auto restored = pool.read(second, 0, 19);
        compare(restored.first, values, "multihead paged restored keys");
        compare(restored.second, values, "multihead paged restored values");
        compare(pool.read(first, 0, 17).first, sentinel, "paged restore changed another request");
    }
    pool.release(first);
    pool.release(second);
}

void check_mtp_host_restore(tyloi::metal::Executor& executor) {
    namespace qwen = tyloi::models::qwen35;
    auto target = tyloi::metal::test::qwen35_model();
    auto& full = std::get<qwen::Full>(target->layers.front().weights);
    qwen::Predictor predictor;
    predictor.device = target->device;
    predictor.config = target->config;
    predictor.layers.push_back({full.attention, full.ffn_norm, std::move(std::get<tyloi::models::Mlp>(full.ffn))});
    qwen::Mtp owner(std::move(predictor), true);
    auto state = owner.make_state();
    owner.reset(*state, 1);
    auto& native = static_cast<qwen::MtpState&>(*state);
    for (auto& cache : native.views()) {
        tyloi::ops::copy_into(cache.physical_key, tyloi::metal::tensor(mx::full({1, 1, 128, 32}, .25f, mx::float16)));
        tyloi::ops::copy_into(cache.physical_value, tyloi::metal::tensor(mx::full({1, 1, 128, 32}, -.5f, mx::float16)));
    }
    native.advance(3);
    const auto hidden = tyloi::metal::tensor(mx::full({1, 1, 32}, .75f, mx::float16));
    for (bool host : {false, true}) {
        auto saved = native.capture(4, hidden, host);
        auto restored = owner.make_state();
        auto restore = restored->prepare_restore(saved);
        restore->stage();
        executor.submit(restore->storage());
        executor.drain();
        restore->publish();
        require(restored->position() == 3, "native MTP restore lost predictor position");
        compare(restore->target_hidden(), hidden, "native MTP restored hidden state");
        auto snapshot = static_cast<qwen::MtpState&>(*restored).capture(4, hidden);
        const auto& kv = std::get<std::vector<KvSnapshot>>(snapshot.payload).front();
        compare(kv.k, tyloi::metal::tensor(mx::full({1, 1, 3, 32}, .25f, mx::float16)), "native MTP restored keys");
        compare(kv.v, tyloi::metal::tensor(mx::full({1, 1, 3, 32}, -.5f, mx::float16)), "native MTP restored values");
    }
}

void check_mtp_activation() {
    namespace qwen = tyloi::models::qwen35;
    auto target = tyloi::metal::test::qwen35_model();
    auto& full = std::get<qwen::Full>(target->layers.front().weights);
    qwen::Predictor predictor;
    predictor.device = target->device;
    predictor.config = target->config;
    predictor.embedding = target->embed;
    predictor.embedding_norm = predictor.hidden_norm = predictor.output_norm = target->output_norm;
    predictor.rope = target->rope;
    predictor.fusion =
        tyloi::metal::tensor(mx::astype(mx::concatenate({mx::eye(32), mx::eye(32)}, 1) * .5f, mx::float16));
    predictor.layers.push_back({full.attention, full.ffn_norm, std::move(std::get<tyloi::models::Mlp>(full.ffn))});
    qwen::Mtp owner(std::move(predictor), false);
    std::array<std::unique_ptr<tyloi::models::MtpState>, 2> serial_states, batch_states;
    for (int i = 0; i < 2; ++i) {
        serial_states[i] = owner.make_state();
        batch_states[i] = owner.make_state();
        owner.reset(*serial_states[i], 1);
        owner.reset(*batch_states[i], 1);
    }
    for (int step = 0; step < 3; ++step) {
        std::vector<tyloi::models::MtpRow> rows;
        std::vector<tyloi::tensor::Tensor> expected;
        for (int lane = 0; lane < 2; ++lane) {
            const auto hidden = tyloi::metal::tensor(mx::full({1, 1, 32}, .2f + .1f * lane, mx::float16));
            const auto ids = tokens({2 + lane + step});
            auto serial = owner.step(*serial_states[lane], hidden, ids, {}, {});
            require(serial.sample_hidden.scalar_type() == tyloi::tensor::kFloat16,
                    "native MTP promoted model activations");
            expected.push_back(serial.sample_hidden);
            rows.push_back({batch_states[lane].get(), hidden, ids, {}});
        }
        const auto output = owner.batch_step(rows, {});
        for (int lane = 0; lane < 2; ++lane) {
            require(output[lane].sample_hidden.scalar_type() == tyloi::tensor::kFloat16,
                    "batched MTP promoted model activations");
            compare(output[lane].sample_hidden, expected[lane],
                    "MTP batch normalization differs from independent steps");
        }
    }
}

void check_page_boundaries() {
    auto model = tyloi::metal::test::qwen35_model();
    auto batch = model->make_batch({.slots = 3, .paged = true});
    batch->initialize();
    std::vector<std::unique_ptr<BatchState>> requests;
    std::vector<std::unique_ptr<tyloi::models::State>> references;
    std::vector<BatchState*> active;
    std::vector<tyloi::tensor::Tensor> prompts;
    for (int length : {17, 31, 33}) {
        auto state = batch->make_state(length);
        state->initialize();
        std::vector<std::int64_t> ids(length);
        for (int i = 0; i < length; ++i)
            ids[i] = (i + length) % 18;
        auto prompt = tyloi::metal::tensor(mx::array(ids.data(), {1, length}));
        auto reference = model->make_state();
        (void)serial(*model, *reference, prompt);
        references.push_back(std::move(reference));
        active.push_back(state.get());
        prompts.push_back(std::move(prompt));
        requests.push_back(std::move(state));
    }
    (void)finish(batch->prefill(active, prompts));
    for (auto* request : active)
        batch->activate(*request);
    for (int step = 0; step < 19; ++step) {
        auto output = decode(*batch, active, {step % 18, (step + 3) % 18, (step + 7) % 18});
        auto expected = tyloi::ops::cat(std::array{serial(*model, *references[0], tokens({step % 18})),
                                                   serial(*model, *references[1], tokens({(step + 3) % 18})),
                                                   serial(*model, *references[2], tokens({(step + 7) % 18}))},
                                        0);
        compare(output, tyloi::ops::reshape(expected, {3, model->metadata.vocab_size}),
                "three-request decode across fragmented pages");
    }
    for (auto* request : active)
        batch->release(*request);
}
} // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        auto stream = std::make_shared<tyloi::metal::Stream>(mx::default_stream(mx::Device::gpu));
        tyloi::metal::Executor executor(stream);
        auto execution = executor.enter();
        {
            auto model = tyloi::metal::test::qwen35_model(128);
            const auto& a = std::get<tyloi::models::qwen35::Linear>(model->layers[1].weights).attention;
            tyloi::metal::MlxKernelPreparation preparation(16, 16);
            tyloi::ops::prepare_linear_kernels(a.conv_weight, a.dt_bias, a.a_log, a.linear_norm, a.out_proj,
                                               a.key_heads, a.value_heads, a.value_dim, a.rms_norm_eps,
                                               a.tiled_v_heads);
            require(preparation.size() > 0, "linear preparation omitted decode and replay kernels");
            preparation.finish();
        }
        check(false);
        check(true);
        check(false, 128);
        check(true, 128);
        check_page_boundaries();
        check_prefix_restore(false, executor);
        check_prefix_restore(true, executor);
        check_mtp_host_restore(executor);
        check_mtp_activation();
        check_paged_restore_rows(executor);
        executor.drain();
        std::cout
            << "Metal native Qwen3.5 factory: ragged requests, partial verify and replacement; paged on/off PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
