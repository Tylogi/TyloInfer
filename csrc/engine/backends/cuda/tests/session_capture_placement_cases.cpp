#include "session_capture_placement_cases.h"

#include "execution_fixture.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/graph.h"
#include "engine/backends/cuda/ops/attention/kv/hot_cache.h"
#include "engine/generation/decode.h"
#include "engine/generation/session.h"
#include "engine/models/qwen4/model.h"
#include "engine/models/qwen4/state.h"
#include "engine/backends/cuda/executor/graph/qwen4/batch.h"
#include "engine/models/common/vision/grid_vision.h"
#include "engine/models/qwen4/components.h"
#include "engine/models/qwen4/session_codec.h"
#include "engine/models/dflash2/model.h"
#include "engine/models/qwen4/predictor.h"
#include "engine/models/session/cache.h"
#include "engine/models/session/codec.h"
#include "engine/models/session/state.h"
#include "engine/requests/request.h"
#include "engine/state/kv/qsa/session.h"

#include <cmath>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

namespace tyloi::cuda::test {
namespace session_capture_placement_detail {
namespace ops = ::tyloi::ops;

void same(const tensor::Tensor& actual, const tensor::Tensor& expected) {
    require(actual.device().is_cpu() && actual.scalar_type() == expected.scalar_type() &&
                actual.dim() == expected.dim() && actual.nbytes() == expected.nbytes(),
            "session host copy changed tensor metadata");
    for (std::int64_t axis = 0; axis < actual.dim(); ++axis)
        require(actual.size(axis) == expected.size(axis), "session host copy changed tensor shape");
    const auto a = ops::contiguous(actual), b = ops::contiguous(expected);
    require(!std::memcmp(a.dense().data_ptr(), b.dense().data_ptr(), a.nbytes()),
            "session host copy changed tensor values");
}

class Sink final : public state::Sessions {
  public:
    bool host = true, fail = false;
    std::optional<TextSessionState> saved;
    bool persistent_prefix_enabled() const noexcept override { return true; }
    bool prefer_host_capture() const noexcept override { return host; }
    state::SessionRestore restore_matching(models::State&, const RestoreSnapshot&, models::Mtp*, const std::string&,
                                           const std::vector<std::int64_t>&, std::size_t, const std::string&,
                                           const std::function<void()>&, std::span<const tyloi::MediaSpan>) override {
        return {};
    }
    void store(const std::string&, TextSessionState value) override {
        if (fail)
            throw std::runtime_error("injected session store failure");
        saved = std::move(value);
    }
    engine::SessionResult control(const engine::SessionCommand&) override { return {}; }
    engine::Metrics metrics() const override { return {}; }
    std::map<int, std::size_t> device_hot_bytes() const override { return {}; }
    std::uint64_t trim_hot(std::uint64_t) override { return 0; }
    void reserve_ram(std::uint64_t) override {}
};

class Replay final : public models::qwen4::DecodeGraph {
  public:
    Graph graph;
    int released = 0;
    bool reset(std::int64_t, bool) override { return graph.valid(); }
    bool begin_forward(bool) override { return graph.valid(); }
    void release() override {
        ++released;
        graph.reset();
    }
    engine::Metrics metrics() const override { return {}; }
    std::vector<tensor::Tensor> storage() const override { return {}; }
};

// Exercise the public optional-host contract with real native predictor state.
// Its numerical implementation and restore validation remain the Qwen4 ones.
class NativePredictor final : public models::Mtp {
    const models::qwen4::Predictor& model_;

  public:
    mutable int captures = 0;
    explicit NativePredictor(const models::qwen4::Predictor& model) : model_(model) {}
    std::unique_ptr<models::MtpState> make_state() const override { return model_.make_state(); }
    void reset(models::MtpState& value, std::int64_t batch) const override { model_.reset(value, batch); }
    models::MtpStep step(models::MtpState& value, const tensor::Tensor& hidden, const tensor::Tensor& ids,
                         const tensor::Tensor& positions, const models::ForwardOptions& options) const override {
        return model_.step(value, hidden, ids, positions, options);
    }
    void trim_cache_to(models::MtpState& value, std::int64_t position) const override {
        model_.trim_cache_to(value, position);
    }
    bool teacher_forced_prompt_prime() const noexcept override { return model_.teacher_forced_prompt_prime(); }
    bool target_bootstrap_decode() const noexcept override { return model_.target_bootstrap_decode(); }
    bool preserve_output_dtype() const noexcept override { return model_.preserve_output_dtype(); }
    MtpSessionState capture_session_state(const models::MtpState& value, std::int64_t position,
                                          const tensor::Tensor& hidden) const override {
        ++captures;
        return model_.capture_session_state(value, position, hidden);
    }
};

void placement() {
    engine::SessionCacheConfig sessions;
    engine::PrefixCacheConfig prefix;
    prefix.hot_bytes = 0;
    engine::SessionCache archive(sessions, prefix, {}, true, 0, true, false);
    require(archive.prefer_host_capture() && !archive.host_snapshots(),
            "disabled native hot snapshots still require device capture");
    prefix.hot_bytes = 4096;
    engine::SessionCache hot(sessions, prefix, {}, true, 0, true, false);
    require(!hot.prefer_host_capture(), "enabled native hot snapshots lost device placement");
    engine::SessionCommand command;
    command.kind = engine::SessionCommand::Kind::budget;
    command.bytes = 0;
    hot.control(command);
    require(hot.prefer_host_capture(), "online hot budget removal retained device capture");
    command.bytes = 4096;
    hot.control(command);
    require(!hot.prefer_host_capture(), "online hot budget restoration retained host capture");
    engine::SessionCache explicit_session(sessions, prefix);
    require(!explicit_session.prefer_host_capture(), "ordinary session snapshots changed placement");
    require(explicit_session.snapshot_enabled() && !explicit_session.persistent_prefix_enabled(),
            "Named sessions must still support private snapshots without a shared prefix cache");
    engine::SessionCache host(sessions, prefix, {}, true, 0, false, true);
    require(host.prefer_host_capture() && host.host_snapshots(), "explicit RAM snapshots lost host placement");
}

void host_capture() {
    TestExecution test;
    const auto options = tensor::TensorOptions{}.device(test.device).dtype(tensor::kFloat32);
    models::qwen4::Model model(models::qwen4::Variant::preview);
    model.device = test.device;
    model.config.maximum = 16;
    auto layer = std::make_unique<models::qwen4::Layer>();
    layer->device = test.device;
    layer->config = {};
    layer->config.kernel = 4;
    layer->config.key_heads = layer->config.value_heads = 1;
    layer->config.linear_width = 32;
    layer->gdn = std::make_unique<ops::Gdn>(ops::GdnWeights{}, 1, 1, 32, 4, 1e-6, true, test.device);
    model.layers.push_back(std::move(layer));
    models::qwen4::State target(model);
    target.batch = 1;
    target.cache_pos = 3;
    target.positions = cuda::arange(3, options.dtype(tensor::kInt64));
    auto& recurrent = target.layers.front()->gdn;
    recurrent.conv = cuda::arange(3 * 96, options).reshape({1, 3, 96});
    recurrent.recurrent = cuda::arange(32 * 32, options).reshape({1, 1, 32, 32}).transpose(2, 3);
    const auto wanted_conv = capture_session_tensor(recurrent.conv, true);
    const auto wanted_recurrent = capture_session_tensor(recurrent.recurrent, true);
    const auto wanted_positions = capture_session_tensor(target.positions, true);
    models::qwen4::Predictor predictor;
    predictor.device = test.device;
    predictor.config = model.config;
    predictor.hidden_norm = cuda::ones({32}, options);
    auto predictor_layer = std::make_unique<models::qwen4::Layer>();
    predictor_layer->device = test.device;
    predictor_layer->config = model.layers.front()->config;
    predictor_layer->gdn = std::make_unique<ops::Gdn>(ops::GdnWeights{}, 1, 1, 32, 4, 1e-6, true, test.device);
    predictor.layers.push_back(std::move(predictor_layer));
    auto predictor_state = std::make_unique<models::qwen4::PredictorState>(predictor);
    predictor_state->batch = 1;
    predictor_state->lengths[0] = 2;
    predictor_state->positions[0] = cuda::arange(6, options.dtype(tensor::kInt32)).reshape({3, 1, 2});
    predictor_state->layer_states[0]->gdn.conv = recurrent.conv;
    predictor_state->layer_states[0]->gdn.recurrent = recurrent.recurrent;
    target.predictor = std::move(predictor_state);
    tensor::Tensor hidden = cuda::arange(32, options).reshape({1, 1, 32});
    const auto wanted_hidden = capture_session_tensor(hidden, true);
    tensor::Tensor next = cuda::zeros({1, 1, 32, 32}, options);
    // Warm the strided numerical copy before the constrained capture.
    ops::copy_into(recurrent.recurrent, next);
    auto replay = std::make_unique<Replay>();
    auto* graph = replay.get();
    replay->graph.capture_begin();
    ops::copy_into(recurrent.recurrent, next);
    replay->graph.capture_end();
    target.graph_registry = std::move(replay);
    ops::copy_into(recurrent.recurrent, ops::copy(wanted_recurrent, test.device));

    Sink sink;
    const std::vector<std::int64_t> history{2, 3, 5};
    auto context = default_context(test.device.index);
    const auto limit = context->memory_stats().limit;
    context->reclaim_idle_memory();
    context->set_memory_limit(std::max(context->resident_memory_usage(), context->memory_stats().allocated));
    const auto owned = context->memory_stats().allocated;
    try {
        require(target.supports_host_text_session_state(), "Qwen4 did not advertise real host capture");
        engine::PrefixCacheConfig no_storage;
        no_storage.hot_bytes = no_storage.ram_bytes = no_storage.disk_bytes = 0;
        engine::SessionCache disabled({}, no_storage, {}, true, 0, true);
        require(engine::save_session(target, disabled, "named", history) == 0,
                "A named request saved a snapshot with all storage disabled");
        require(engine::save_session(target, sink, {}, history) == history.size() && sink.saved,
                "RAM archive capture failed at the live device allocation limit");
        require(context->memory_stats().allocated == owned && graph->released == 0 && graph->graph.valid(),
                "RAM archive capture allocated device copies or retired a reusable Graph");
        sink.saved->tensors([](const tensor::Tensor& value) {
            require(value.device().is_cpu(), "RAM archive retained a device tensor");
        });
        const auto& saved = std::get<models::qwen4::Snapshot>(sink.saved->payload);
        require(saved.positions_device == test.device && saved.layers[0].devices[3] == test.device &&
                    saved.layers[0].devices[4] == test.device,
                "host snapshot lost restore destinations");
        same(saved.positions, wanted_positions);
        same(saved.layers[0].convolution, wanted_conv);
        same(saved.layers[0].recurrent, wanted_recurrent);
        (void)target.prepare_restore(*sink.saved);
        Sink mtp_sink;
        require(engine::save_session(target, mtp_sink, {}, history, {}, &predictor, hidden) == history.size() &&
                    mtp_sink.saved && mtp_sink.saved->mtp,
                "host archive dropped the predictor checkpoint");
        const auto& mtp = *mtp_sink.saved->mtp;
        const auto& mtp_payload = std::get<models::qwen4::MtpSnapshot>(mtp.payload);
        require(mtp_payload.hidden_device == test.device && mtp_payload.positions_devices[0] == test.device &&
                    mtp_payload.layers[0].devices[4] == test.device,
                "predictor host capture lost restore destinations");
        mtp_sink.saved->tensors([](const tensor::Tensor& value) {
            require(value.device().is_cpu(), "predictor archive retained a device tensor");
        });
        same(mtp.last_target_hidden, wanted_hidden);
        same(mtp_payload.layers[0].recurrent, wanted_recurrent);
        (void)target.prepare_restore(*mtp_sink.saved, &predictor);
        const auto encoded = models::qwen4::encode_block(*mtp_sink.saved, history.size(), 0);
        const auto decoded =
            models::qwen4::decode_session(models::qwen4::Variant::preview, {encoded}, history, history.size());
        (void)target.prepare_restore(decoded, &predictor);
        same(std::get<models::qwen4::Snapshot>(decoded.payload).layers[0].recurrent, wanted_recurrent);
        same(decoded.mtp->last_target_hidden, wanted_hidden);
        require(context->memory_stats().allocated == owned, "host predictor/archive codec allocated GPU snapshots");

        // Original Graph addresses stay usable after capture; immutable CPU
        // copies must survive multiple later writes to the source state.
        for (int value : {7, 11}) {
            ops::fill(next, value);
            graph->graph.replay();
            const auto current = capture_session_tensor(recurrent.recurrent, true);
            const auto values = ops::read_floats(current);
            require(std::all_of(values.begin(), values.end(), [value](float x) { return x == float(value); }),
                    "session capture damaged later Graph replay");
            same(saved.layers[0].recurrent, wanted_recurrent);
        }
        sink.fail = true;
        require(engine::save_session(target, sink, {}, history) == 0 && target.position() == 3 &&
                    graph->released == 0 && graph->graph.valid(),
                "failed session store changed active state or Graph");
        sink.fail = false;
        require(engine::save_session(target, sink, {}, history) == history.size(),
                "session capture could not retry after a store failure");
        require(context->memory_stats().allocated == owned, "host capture retry leaked device storage");
        context->set_memory_limit(limit);
    } catch (...) {
        context->set_memory_limit(limit);
        throw;
    }
    sink.host = false;
    require(engine::save_session(target, sink, {}, history) == history.size(), "GPU hot capture failed");
    const auto& hot = std::get<models::qwen4::Snapshot>(sink.saved->payload);
    require(hot.positions.device() == test.device && hot.layers[0].recurrent.device() == test.device &&
                !hot.positions_device && !hot.layers[0].devices[4],
            "GPU hot snapshot was silently moved to RAM");
    sink.host = true;
    NativePredictor native(predictor);
    require(engine::save_session(target, sink, {}, history, {}, &native, hidden) == history.size() && sink.saved &&
                sink.saved->mtp && native.captures == 1,
            "host target capture discarded a predictor without host snapshot support");
    const auto& mixed = std::get<models::qwen4::Snapshot>(sink.saved->payload);
    const auto& native_mtp = std::get<models::qwen4::MtpSnapshot>(sink.saved->mtp->payload);
    require(mixed.positions.device().is_cpu() && mixed.layers[0].recurrent.device().is_cpu() &&
                sink.saved->mtp->last_target_hidden.device() == test.device &&
                native_mtp.layers[0].recurrent.device() == test.device && sink.saved->bytes > sink.saved->mtp->bytes,
            "native predictor fallback changed target placement or snapshot accounting");
    (void)target.prepare_restore(*sink.saved, &predictor);

    // A checkpoint inside A must keep A's identity and exclude B's position offset.
    const std::vector<std::int64_t> prompt{2, 3, 5, 5, 7, 5, 5, 5, 5};
    std::vector<MediaSpan> media{{0, 4, "A", 2}, {5, 9, "B", 2}};
    target.positions = cuda::arange(9, options.dtype(tensor::kInt64)).reshape({3, 3});
    const auto axes = capture_session_tensor(target.positions, true);
    for (bool use_mtp : {true, false}) {
        auto* draft = use_mtp ? &predictor : nullptr;
        engine::SessionCache cache({}, {});
        target.decode_position_delta = -4;
        require(engine::save_session(target, cache, "video", prompt, {}, draft, hidden, media) == 3,
                "visual checkpoint capture failed");
        const auto restore = [&] {
            return cache.restore_best(target, test.executor, test.weights, test.budget, draft, "video", prompt, 3, {},
                                      {}, media);
        };
        media[0].key = "replacement";
        require(!restore().tokens, "same-size replacement reused A's KV");
        media[0].key = "A";
        media[1].key = "C";
        const auto restored = cache.restore_best(
            target, test.executor, test.weights, test.budget, draft, "video", prompt, 3, {},
            [&] {
                engine::SessionCommand clear{};
                clear.kind = engine::SessionCommand::Kind::clear;
                require(cache.control(clear).count == 1, "graph exit did not evict the matched entry");
            },
            media);
        require(restored.tokens == 3 && target.decode_position_delta == -1,
                "visual restore retained a future position offset");
        same(capture_session_tensor(target.positions, true), axes);
        if (draft)
            same(capture_session_tensor(restored.mtp_last_target_hidden, true), wanted_hidden);
        engine::retain_live_session(target, cache, "video", prompt, {}, draft, hidden, media);
        require(engine::take_live_session(target, cache, "video", prompt, 3, {}, draft, media).tokens == 3,
                "live visual prefix was not reused");
    }
}

std::unique_ptr<models::qwen4::Layer> qsa_layer(tensor::Device device) {
    auto layer = std::make_unique<models::qwen4::Layer>();
    layer->device = device;
    layer->config = {};
    ops::QsaWeights weights;
    // Every input projection is supplied to forward below; only the real
    // normalization, rotary, cache and attention operators execute here.
    weights.input_projection.resize(4);
    const auto options = tensor::TensorOptions{}.device(device).dtype(tensor::kFloat32);
    weights.query_norm = weights.key_norm = cuda::zeros({32}, options);
    weights.index_query_norm = weights.index_key_norm = cuda::zeros({8}, options);
    ops::QsaConfig config{};
    config.heads = 2;
    config.kv_heads = config.index_heads = 1;
    config.width = 32;
    config.index_width = 8;
    config.pool = 4;
    config.budget = 8;
    config.maximum = 32;
    config.eps = 1e-6;
    config.rotary = 8;
    config.rope_base = 10000;
    config.device = device;
    layer->qsa = std::make_unique<ops::Qsa>(std::move(weights), config);
    return layer;
}

tensor::Tensor qsa_append(const models::qwen4::Layer& layer, models::qwen4::LayerState& state, std::int64_t begin,
                          std::int64_t count, int salt) {
    const auto options = tensor::TensorOptions{}.device(layer.device).dtype(tensor::kFloat32);
    const auto data = [&](std::int64_t width, int phase) -> tensor::Tensor {
        std::vector<float> values(std::size_t(count * width));
        for (std::int64_t row = 0; row < count; ++row)
            for (std::int64_t d = 0; d < width; ++d)
                values[std::size_t(row * width + d)] =
                    .2f * std::sin(float((begin + row) * width + d) * .017f + float(salt + phase));
        return cuda::tensor(values, options).reshape({1, count, width});
    };
    const auto hidden = cuda::zeros({1, count, 64}, options);
    const auto positions = cuda::arange(begin, begin + count, options.dtype(tensor::kInt64));
    const auto full = cuda::arange(begin + count, options.dtype(tensor::kInt64));
    return capture_session_tensor(layer.qsa->forward(*state.qsa, hidden, positions, full, true, nullptr,
                                                     {data(128, 0), data(32, 1), data(32, 2), data(16, 3)}, false),
                                  true);
}

void quantized_qsa_capture() {
    TestExecution test;
    tyloi::memory::KvOptions policy;
    policy.placement = "ram";
    policy.qsa_ram_bits = 8;
    policy.qsa_fixed_precision = false;
    test.executor.init_kv(policy, true);
    test.executor.bind_budget(&test.budget);
    const auto options = tensor::TensorOptions{}.device(test.device).dtype(tensor::kFloat32);
    constexpr std::int64_t prefix = 9;
    models::qwen4::Model model(models::qwen4::Variant::preview);
    model.device = test.device;
    model.config.maximum = 32;
    model.layers.push_back(qsa_layer(test.device));
    models::qwen4::Predictor predictor;
    predictor.device = test.device;
    predictor.config = model.config;
    predictor.hidden_norm = cuda::ones({64}, options);
    predictor.layers.push_back(qsa_layer(test.device));
    models::qwen4::Predictor other;
    auto foreign = other.make_state();
    models::MtpRow row;
    row.state = foreign.get();
    bool rejected = false;
    try {
        predictor.batch_step({&row, 1});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Qwen4 predictor accepted another model's state");
    models::qwen4::State target(model);
    target.batch = 1;
    target.cache_pos = prefix;
    target.positions = cuda::arange(prefix, options.dtype(tensor::kInt64));
    target.predictor = predictor.make_state();
    auto& draft = models::checked_state<models::qwen4::PredictorState>(*target.predictor, predictor);
    draft.batch = 1;
    draft.lengths[0] = prefix - 1;
    draft.positions[0] = cuda::arange(3 * (prefix - 1), options.dtype(tensor::kInt32)).reshape({3, 1, prefix - 1});
    (void)qsa_append(*model.layers[0], *target.layers[0], 0, prefix, 3);
    (void)qsa_append(*predictor.layers[0], *draft.layer_states[0], 0, prefix - 1, 7);
    tensor::Tensor hidden = cuda::arange(64, options).reshape({1, 1, 64});
    std::vector<std::int64_t> history(std::size_t(prefix), 5);
    // Finish previously submitted codecs before applying allocation pressure.
    // The second capture must reuse existing RAM images and copy only its CPU tail.
    (void)target.capture_host_text_session_state(history);
    (void)predictor.capture_host_session_state(draft, prefix, hidden);
    Sink sink;
    TextSessionState decoded;
    const auto context = default_context(test.device.index);
    const auto limit = context->memory_stats().limit;
    context->reclaim_idle_memory();
    context->set_memory_limit(std::max(context->resident_memory_usage(), context->memory_stats().allocated));
    const auto owned = context->memory_stats().allocated;
    try {
        require(engine::save_session(target, sink, {}, history, {}, &predictor, hidden) == history.size() &&
                    sink.saved && sink.saved->mtp,
                "quantized QSA host archive lost target or MTP state");
        const auto& target_saved = std::get<models::qwen4::Snapshot>(sink.saved->payload);
        const auto& draft_saved = std::get<models::qwen4::MtpSnapshot>(sink.saved->mtp->payload);
        for (const auto* layer : {&target_saved.layers[0], &draft_saved.layers[0]}) {
            require(layer->ram && layer->ram->ram_bits == 8 && layer->ram->kv && layer->ram->kv->blocks.size() == 2,
                    "session fixture did not execute quantized RAM QSA for target and predictor");
            require(std::all_of(layer->ram->kv->blocks.begin(), layer->ram->kv->blocks.end(),
                                [](const auto& block) { return block.tier == tyloinfer::qsa::RamKvTier::Affine8; }),
                    "session fixture retained unquantized QSA blocks");
        }
        sink.saved->tensors([](const tensor::Tensor& tensor) {
            require(tensor.device().is_cpu(), "quantized host archive retained GPU tensors");
        });
        const auto block = models::qwen4::encode_block(*sink.saved, prefix, 0);
        decoded = models::qwen4::decode_session(models::qwen4::Variant::preview, {block}, history, prefix);
        require(decoded.mtp && std::get<models::qwen4::Snapshot>(decoded.payload).layers[0].ram &&
                    std::get<models::qwen4::MtpSnapshot>(decoded.mtp->payload).layers[0].ram,
                "QSA codec discarded quantized target or predictor state");
        require(context->memory_stats().allocated == owned, "QSA host archive or codec added GPU backing");
        (void)target.prepare_restore(decoded, &predictor);
        context->set_memory_limit(limit);
    } catch (...) {
        context->set_memory_limit(limit);
        throw;
    }
    std::vector<tensor::Tensor> expected_target, expected_draft;
    for (int step = 0; step < 3; ++step) {
        expected_target.push_back(qsa_append(*model.layers[0], *target.layers[0], prefix + step, 1, 3));
        expected_draft.push_back(qsa_append(*predictor.layers[0], *draft.layer_states[0], prefix - 1 + step, 1, 7));
    }
    auto restore = target.prepare_restore(decoded, &predictor);
    test.budget.reserve(restore->growth());
    restore->stage();
    test.executor.submit(restore->storage());
    test.executor.drain();
    restore->publish();
    require(target.position() == prefix && draft.position() == prefix - 1,
            "QSA target/predictor restore changed committed positions");
    for (int step = 0; step < 3; ++step) {
        same(qsa_append(*model.layers[0], *target.layers[0], prefix + step, 1, 3), expected_target[step]);
        same(qsa_append(*predictor.layers[0], *draft.layer_states[0], prefix - 1 + step, 1, 7), expected_draft[step]);
    }
}

void physical_layouts() {
    TestExecution test;
    const auto context = default_context(test.device.index);
    const auto previous = context->memory_stats().limit;
    const auto options = tensor::TensorOptions{}.device(test.device).dtype(tensor::kFloat32);
    auto backing = cuda::arange(2 * 3 * 9 * 7, options).reshape({2, 3, 9, 7});
    const auto host_backing = backing.to(tensor::kCPU);
    const auto sliced = backing.narrow(2, 2, 4).permute({0, 3, 1, 2});
    const auto reference = host_backing.narrow(2, 2, 4).permute({0, 3, 1, 2}).contiguous();
    context->reclaim_idle_memory();
    context->set_memory_limit(std::max(context->resident_memory_usage(), context->memory_stats().allocated));
    const auto owned = context->memory_stats().allocated;
    try {
        std::optional<tensor::Device> destination;
        same(capture_session_tensor(sliced, true, &destination), reference);
        require(destination == test.device && context->memory_stats().allocated == owned,
                "strided snapshot used a temporary device image or lost its destination");
        context->set_memory_limit(previous);
    } catch (...) {
        context->set_memory_limit(previous);
        throw;
    }

    // Include opaque packed words: capture must preserve physical storage,
    // independent of the numerical interpretation used by attention.
    for (const auto type : {tensor::kFloat16, tensor::kInt32}) {
        constexpr std::int64_t heads = 2, count = 9, cells = 3, cold = 6, width = 7;
        const std::vector<std::int32_t> resident{1, 2, -1, -1, -1, -1, 0, -1, -1};
        const std::vector<std::int32_t> archived{-1, -1, 4, 5, 0, 1, -1, 2, 3};
        HotKvCache cache;
        const auto cpu_options = options.device(tensor::kCPU).dtype(type);
        const auto gpu_source = cuda::arange(heads * cells * width, cpu_options.dtype(tensor::kFloat32))
                                    .to(type)
                                    .reshape({1, heads, cells, width});
        const auto cold_source = cuda::arange(heads * cold * width, cpu_options.dtype(tensor::kFloat32))
                                     .to(type)
                                     .reshape({1, heads, cold, width});
        cache.keys = gpu_source.to(test.device);
        cache.values = (gpu_source.to(tensor::kFloat32) + 23).to(type).to(test.device);
        cache.cold_keys = cold_source;
        cache.cold_values = (cold_source.to(tensor::kFloat32) + 41).to(type);
        cache.mapping = cuda::tensor(resident, options.dtype(tensor::kInt32));
        cache.cold_mapping = cuda::tensor(archived, options.dtype(tensor::kInt32));
        auto expected_k = cuda::empty({1, heads, count, width}, cpu_options);
        auto expected_v = cuda::empty_like(expected_k);
        const auto gpu_values = cache.values.to(tensor::kCPU);
        for (std::int64_t head = 0; head < heads; ++head)
            for (std::int64_t row = 0; row < count; ++row) {
                const auto hot = resident[row] >= 0;
                const auto slot = hot ? resident[row] : archived[row];
                auto k = expected_k.select(1, head).select(1, row);
                auto v = expected_v.select(1, head).select(1, row);
                k.copy_((hot ? gpu_source : cold_source).select(1, head).select(1, slot));
                v.copy_((hot ? gpu_values : cache.cold_values).select(1, head).select(1, slot));
            }
        context->reclaim_idle_memory();
        context->set_memory_limit(std::max(context->resident_memory_usage(), context->memory_stats().allocated));
        const auto before = context->memory_stats().allocated;
        try {
            const auto result = cache.gather(count, true);
            same(result.first, expected_k);
            same(result.second, expected_v);
            require(!result.first.options().pinned() && !result.second.options().pinned() &&
                        context->memory_stats().allocated == before,
                    "host KV gather retained pinned staging or allocated VRAM");
            context->set_memory_limit(previous);
        } catch (...) {
            context->set_memory_limit(previous);
            throw;
        }
    }
}

} // namespace session_capture_placement_detail

void verify_session_capture_placement() {
    session_capture_placement_detail::placement();
    session_capture_placement_detail::host_capture();
    session_capture_placement_detail::quantized_qsa_capture();
    session_capture_placement_detail::physical_layouts();
    session_capture_placement_detail::qwen4_cases();
}

} // namespace tyloi::cuda::test
