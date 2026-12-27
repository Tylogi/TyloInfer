#include "dflash2_cases.h"
#include "engine/config.h"
#include "engine/models/dflash2/model.h"
#include "engine/plugins/dflash2/bridge.h"
#include "engine/models/common/target_taps.h"
#include "engine/models/causal_model.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/ops/sampling/launch.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/generation/decode.h"
#include "engine/memory/budget.h"
#include "engine/state/session/cache.h"
#include "engine/weights/memory.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <climits>
#include <cstring>
#include <fstream>
#include <iostream>
#include "engine/weights/source/metadata.h"

namespace dflash2_test {
void fixture(const std::filesystem::path& directory, int layers = 1, bool attention_sensitive = false) {
    using Json = tyloi::Metadata;
    std::filesystem::create_directories(directory);
    Json config{{"model_type", "qwen3"},
                {"hidden_size", 64},
                {"vocab_size", 1024},
                {"num_hidden_layers", layers},
                {"intermediate_size", 64},
                {"num_attention_heads", 3},
                {"num_key_value_heads", 1},
                {"head_dim", 64},
                {"sliding_window", 16},
                {"rms_norm_eps", 1e-6},
                {"rope_parameters", {{"rope_theta", 10000}}}};
    config["dflash_config"] = {{"block_size", 8},        {"conv_group_size", 16}, {"conv_kernel_size", 2},
                               {"mask_token_id", 1023},  {"selector_rank", 33},   {"selector_top_k", 16},
                               {"target_layer_ids", Json::Array{0}}};
    std::ofstream(directory / "config.json") << config.dump();
    Json header = Json::object();
    std::vector<std::uint16_t> bytes;
    const auto add = [&](const std::string& name, const std::vector<int64_t>& shape, float value = 0.f) {
        int64_t count = 1;
        for (auto size : shape)
            count *= size;
        const auto begin = bytes.size() * 2;
        bytes.insert(bytes.end(), count, std::uint16_t(std::bit_cast<std::uint32_t>(value) >> 16));
        if (attention_sensitive &&
            (name == "fc.weight" || (name.find("layers.") == 0 && name.find("norm.weight") == std::string::npos)))
            for (int64_t i = 0; i < count; ++i) {
                const float v = value + .025f * std::sin(float(i) * .17f + float(name.size()));
                bytes[begin / 2 + i] = std::uint16_t(std::bit_cast<std::uint32_t>(v) >> 16);
            }
        header[name] = {{"dtype", "BF16"}, {"shape", shape}, {"data_offsets", tyloi::Metadata::Array{begin, bytes.size() * 2}}};
    };
    add("fc.weight", {64, 64}, .01f);
    add("hidden_norm.weight", {64}, 1);
    add("norm.weight", {64}, 1);
    add("candidate_selector.hidden_projection.weight", {33, 64}, .01f);
    add("candidate_selector.predecessor_codebook", {1024, 33}, 1);
    const auto successor_begin = bytes.size();
    add("candidate_selector.successor_codebook", {1024, 33});
    std::fill_n(bytes.begin() + successor_begin + 777 * 33, 33, std::uint16_t(0x3f80));
    for (int layer = 0; layer < layers; ++layer) {
        const std::string p = "layers." + std::to_string(layer) + ".";
        for (const auto* name : {"input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"})
            add(p + name + ".weight", {64}, 1);
        for (const auto* name : {"attention_conv", "mlp_conv"}) {
            add(p + name + ".base_kernel", {2, 2, 64}, attention_sensitive ? .2f : 0.f);
            add(p + name + ".kernel_projection.weight", {16, 64});
        }
        add(p + "self_attn.q_proj.weight", {192, 64});
        add(p + "self_attn.k_proj.weight", {64, 64}, .02f);
        add(p + "self_attn.v_proj.weight", {64, 64}, .03f);
        add(p + "self_attn.o_proj.weight", {64, 192});
        for (const auto* name : {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"})
            add(p + name + ".weight", {64, 64});
    }
    auto encoded = header.dump();
    const std::uint64_t length = encoded.size();
    std::ofstream output(directory / "model.safetensors", std::ios::binary);
    output.write(reinterpret_cast<const char*>(&length), sizeof(length));
    output.write(encoded.data(), encoded.size());
    output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size() * 2);
}
struct GraphMode {
    bool present;
    std::string old;
    explicit GraphMode(const char* value) : present(tyloi::cuda::env_lookup("TYLOINFER_DFLASH2_GRAPH") != nullptr) {
        if (present)
            old = tyloi::cuda::env_lookup("TYLOINFER_DFLASH2_GRAPH");
        set(value);
    }
    static void set(const char* value) {
#ifdef _WIN32
        _putenv_s("TYLOINFER_DFLASH2_GRAPH", value ? value : "");
#else
        if (value)
            setenv("TYLOINFER_DFLASH2_GRAPH", value, 1);
        else
            unsetenv("TYLOINFER_DFLASH2_GRAPH");
#endif
    }
    ~GraphMode() { set(present ? old.c_str() : nullptr); }
};
struct ContextOverlapMode {
    bool present;
    std::string old;
    explicit ContextOverlapMode(const char* value)
        : present(tyloi::cuda::env_lookup("TYLOINFER_DFLASH2_CONTEXT_OVERLAP") != nullptr) {
        if (present)
            old = tyloi::cuda::env_lookup("TYLOINFER_DFLASH2_CONTEXT_OVERLAP");
        set(value);
    }
    static void set(const char* value) {
#ifdef _WIN32
        _putenv_s("TYLOINFER_DFLASH2_CONTEXT_OVERLAP", value ? value : "");
#else
        if (value)
            setenv("TYLOINFER_DFLASH2_CONTEXT_OVERLAP", value, 1);
        else
            unsetenv("TYLOINFER_DFLASH2_CONTEXT_OVERLAP");
#endif
    }
    ~ContextOverlapMode() { set(present ? old.c_str() : nullptr); }
};

using tyloi::DenseTensor;
using tyloi::Device;
using tyloi::Tensor;
namespace ops = tyloi::ops;
namespace draft_model = tyloi::models::dflash2;

class DraftTarget final : public tyloi::models::CausalModel {
  public:
    Tensor table, head;
    tyloi::models::Info info() const override { return {}; }
    MfqModelCapabilities capabilities() const override { return {}; }
    tyloi::engine::Metrics metrics() const override { return {}; }
    std::unique_ptr<tyloi::models::State> make_state() const override { return {}; }
    tyloi::StepSequence<tyloi::models::Prepared> prepare(const std::vector<std::int64_t>&, const MfqMultimodalInput&,
                                                         tyloi::models::State&) const override {
        return {};
    }
    Tensor embedding(const Tensor& ids, int) const override { return ops::embedding(ids, table); }
    Tensor normalize(const Tensor& hidden, std::int64_t, std::int64_t) const override { return hidden; }
    Tensor softcap(const Tensor& logits) const override { return logits; }
    Tensor logits(const Tensor& hidden, bool, tyloi::models::LogitPrecision) const override {
        return ops::project(hidden, head);
    }
    Tensor forward(tyloi::models::Input, tyloi::models::State&, const tyloi::models::ForwardOptions&) const override {
        throw std::logic_error("Draft fixture only exposes its embedding and output head");
    }
};

struct DraftExecution {
    tyloi::cuda::Executor& executor = tyloi::cuda::Executor::current();
    Device device{tyloi::kCUDA, mfq_current_cuda_device()};
    tyloi::engine::SessionCache sessions{{}, {}};
    tyloi::weights::Memory memory;
    tyloi::weights::Cache weights;
    tyloi::engine::Budget budget{executor, memory, weights, sessions, device};

    DraftExecution() { executor.bind_budget(&budget); }
    ~DraftExecution() { executor.bind_budget(nullptr); }

    template <class T> T run(tyloi::StepSequence<T> job, int& captures, std::size_t& workspace) {
        tyloi::engine::Capture capture(executor, weights, budget, device);
        std::optional<T> result;
        captures = 0;
        workspace = 0;
        while (auto step = job.next()) {
            if (step.graph) {
                captures += step.graph->phase == tyloi::GraphPhase::ready;
                for (const auto& [target, bytes] : step.graph->growth)
                    if (target == device)
                        workspace = std::max(workspace, bytes);
                capture.step(*step.graph);
            }
            if (step.value)
                result = std::move(*step.value);
        }
        capture.finish();
        require(result.has_value(), "Draft produced no numeric result");
        return std::move(*result);
    }
};

class DraftCase {
  public:
    DraftCase(DraftExecution& execution, const DraftTarget& target, const std::filesystem::path& directory,
              int hidden = 64, int vocabulary = 1024, int layers = 1)
        : execution_(execution), target_(target),
          draft_(draft_model::load(target, directory, execution.device, hidden, vocabulary, layers)),
          state_(draft_->make_state()) {
        reset();
    }

    const auto& model() const { return *draft_; }
    std::int64_t position() const { return state_->position(); }
    void seed(const Tensor& hidden, std::int64_t end) { draft_->seed_target_context(*state_, hidden, end); }
    void append(const Tensor& hidden, std::int64_t start) { draft_->append_target_context(*state_, hidden, start); }
    DenseTensor block(const Tensor& anchor, int depth, const Tensor& context = {}) {
        return execution_.run(draft_->draft_block(*state_, anchor, depth, true, context), captures, workspace).dense();
    }
    DenseTensor select(const Tensor& logits, const Tensor& previous) {
        return draft_->draft_next(*state_, logits, previous).dense();
    }
    void check_conditional(const Tensor& anchor) {
        require(tyloi::optimizations::dflash2::selected(*draft_) == bool(tyloi::optimizations::dflash2::resolve()),
                "DFlash2 model did not select the installed package");
        for (bool greedy : {false, true}) {
            (void)block(anchor, 3);
            auto scores = draft_->conditional_scores(*state_, anchor, 3, greedy);
            const auto ids = ops::read_integers(scores);
            if (greedy) {
                require(ids.size() == 3, "conditional greedy draft shape differs");
                for (auto word : ids)
                    require(uint32_t(word) == 777, "conditional greedy choice differs");
            } else {
                const auto k = draft_->config.candidates;
                require(ids.size() == size_t((1 + 2 * k) * k), "conditional edge shape differs");
                require(std::any_of(ids.begin(), ids.begin() + k, [](auto word) { return uint32_t(word) == 777; }),
                        "conditional candidate set differs");
            }
        }
    }
    std::vector<std::int64_t> greedy(const Tensor& anchor, int depth) {
        const auto draft =
            execution_.run(draft_->greedy_draft(target_, {state_.get(), {}, anchor}, depth, {}), captures, workspace);
        return ops::read_integers(ops::slice(draft.ids, 1, 1, depth + 1));
    }
    MtpSessionState snapshot(std::int64_t position, const Tensor& hidden) const {
        return draft_->capture_session_state(*state_, position, hidden);
    }
    MtpSessionState host_snapshot(std::int64_t position, const Tensor& hidden) const {
        return draft_->capture_host_session_state(*state_, position, hidden).value();
    }
    bool supports_prefix() const { return draft_->supports_session_state(*state_); }
    void restore(const MtpSessionState& snapshot) {
        auto restore = state_->prepare_restore(snapshot);
        execution_.budget.reserve(restore->growth());
        restore->stage();
        execution_.executor.submit(restore->storage());
        execution_.executor.drain();
        restore->publish();
    }
    void reset() {
        execution_.budget.reserve(draft_->reset_growth(*state_, 1));
        draft_->reset(*state_, 1);
    }

    int captures = 0;
    std::size_t workspace = 0;

  private:
    DraftExecution& execution_;
    const DraftTarget& target_;
    std::unique_ptr<draft_model::Draft> draft_;
    std::unique_ptr<tyloi::models::MtpState> state_;
};

decltype(auto) rings(auto& snapshot) { return std::get<std::vector<KvSnapshot>>(snapshot.payload); }

void batch_draft_reference(const std::filesystem::path& directory) {
    constexpr int hidden = 64, vocabulary = 1024, target_layers = 1, features = 64;
    fixture(directory, 3, true);
    DraftExecution execution;
    DraftTarget target;
    target.table = ::tyloi::cuda::zeros({vocabulary, hidden},
                                        ::tyloi::TensorOptions().device(execution.device).dtype(::tyloi::kFloat16));
    target.table.dense().narrow(0, 0, 32).copy_(pattern({32, hidden}, .3f).to(execution.device).to(::tyloi::kFloat16));
    target.head = pattern({vocabulary, hidden}, .7f).to(execution.device);
    GraphMode mode("1");
    auto model = draft_model::load(target, directory, execution.device, hidden, vocabulary, target_layers);
    const auto compare = [](const DenseTensor& actual, const DenseTensor& expected) {
        const auto a = actual.cpu().contiguous(), b = expected.cpu().contiguous();
        require(a.sizes() == b.sizes(), "Batched draft readout changed shape");
        for (std::int64_t i = 0; i < a.numel(); ++i) {
            const float x = a.data_ptr<float>()[i], y = b.data_ptr<float>()[i];
            require(x == y || (std::isfinite(x) && std::isfinite(y) && std::abs(x - y) <= 2e-4f * (1.f + std::abs(y))),
                    "Batched draft readout differs from serial requests");
        }
    };
    for (const int count : {2, 4}) {
        std::vector<std::unique_ptr<tyloi::models::MtpState>> serial, batched;
        std::vector<Tensor> anchors;
        for (int row = 0; row < count; ++row) {
            serial.push_back(model->make_state());
            batched.push_back(model->make_state());
            model->reset(*serial.back(), 1);
            model->reset(*batched.back(), 1);
            auto history = pattern({1, 33 + row, features}, .1f + .07f * row).to(execution.device);
            model->seed_target_context(*serial.back(), history, 33 + row);
            model->seed_target_context(*batched.back(), history, 33 + row);
            anchors.emplace_back(::tyloi::cuda::full({1, 1}, 3 + row, history.options().dtype(::tyloi::kInt64)));
        }
        for (int round = 0; round < 4; ++round) {
            if (round == 2)
                for (int row = 0; row < count; ++row) {
                    model->reset(*serial[row], 1);
                    model->reset(*batched[row], 1);
                    auto history = pattern({1, 37 + row, features}, .19f + .08f * row).to(execution.device);
                    model->seed_target_context(*serial[row], history, 37 + row);
                    model->seed_target_context(*batched[row], history, 37 + row);
                }
            if (round % 2) {
                std::vector<tyloi::models::MtpContextRow> context;
                for (int row = 0; row < count; ++row) {
                    auto added = pattern({1, row + 1, features}, .05f + .09f * row).to(execution.device);
                    model->append_target_context(*serial[row], added, serial[row]->position());
                    context.push_back({batched[row].get(), added, batched[row]->position()});
                }
                model->append_target_context_batch(context);
            }
            std::vector<tyloi::models::MtpBlockRow> rows;
            std::vector<DenseTensor> expected, selected;
            int captures = 0;
            std::size_t workspace = 0;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
            for (int row = 0; row < count; ++row) {
                const int depth = round ? 7 : 1 + 2 * row;
                expected.push_back(
                    execution.run(model->draft_block(*serial[row], anchors[row], depth, true, {}), captures, workspace)
                        .dense());
                selected.push_back(
                    model->draft_next(*serial[row], expected.back().narrow(1, 0, 1), anchors[row]).dense());
                rows.push_back({batched[row].get(), anchors[row], depth, {}});
            }
            TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
            const auto actual = execution.run(model->draft_blocks(rows, true), captures, workspace);
            TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
            if (round == 1) {
                auto invalid = rows;
                invalid.back().ids = ops::cast(invalid.back().ids, ::tyloi::kFloat32);
                bool rejected = false;
                try {
                    execution.run(model->draft_blocks(invalid, true), captures, workspace);
                } catch (const std::invalid_argument&) {
                    rejected = true;
                }
                require(rejected, "Batched draft accepted an invalid anchor after stream submission");
                const auto recovered = execution.run(model->draft_blocks(rows, true), captures, workspace);
                for (std::size_t row = 0; row < recovered.size(); ++row)
                    compare(recovered[row].dense(), expected[row]);
            }
            require(actual.size() == rows.size(), "Batched draft omitted a request");
            if (round)
                require(captures == 0, "Batched readout rebuilt stable draft graphs");
            for (int row = 0; row < count; ++row) {
                compare(actual[row].dense(), expected[row]);
                compare(model->draft_next(*batched[row], ops::slice(actual[row], 1, 0, 1), anchors[row]).dense(),
                        selected[row]);
                require(batched[row]->position() == serial[row]->position(), "Batched draft changed committed history");
                for (int next = 1; next < rows[row].depth; ++next)
                    compare(model->draft_next(*batched[row], ops::slice(actual[row], 1, next, next + 1), anchors[row])
                                .dense(),
                            model->draft_next(*serial[row], expected[row].narrow(1, next, 1), anchors[row]).dense());
            }
            (void)execution.run(model->draft_blocks(rows, true), captures, workspace);
            for (int row = 0; row < count; ++row) {
                const bool greedy = round % 2 != 0;
                const auto scores = model->conditional_scores(*batched[row], anchors[row], rows[row].depth, greedy);
                const auto packed = ops::read_integers(scores);
                if (tyloi::optimizations::dflash2::selected(*model)) {
                    // Replay the exact same candidate set, resetting only the consumed row cursor.
                    auto& state = static_cast<draft_model::State&>(*batched[row]);
                    require(state.row == rows[row].depth, "DFlash2 package did not consume the block");
                    state.row = 0;
                    const auto generic = model->Draft::conditional_scores(state, anchors[row], rows[row].depth, greedy);
                    require(packed == ops::read_integers(generic), "DFlash2 package changed a batched candidate");
                }
                const auto first = selected[row].cpu().contiguous();
                const auto* logits = first.data_ptr<float>();
                if (greedy) {
                    const auto best = std::max_element(logits, logits + vocabulary) - logits;
                    require(uint32_t(packed.front()) == best, "Batched greedy draft crossed request boundaries");
                } else {
                    for (int c = 0; c < model->config.candidates; ++c) {
                        const auto id = uint32_t(packed[c]);
                        require(id < uint32_t(vocabulary) &&
                                    uint32_t(uint64_t(packed[c]) >> 32) == std::bit_cast<uint32_t>(logits[id]),
                                "Batched candidate score differs from serial draft");
                    }
                }
            }
        }
    }
    std::cout << "DFlash2 B2/B4 ragged/full drafts, selectors and reused Graph parity PASS\n";
}

void context_overlap_reference(const std::filesystem::path& directory) {
    fixture(directory, 3, true);
    DraftExecution execution;
    DraftTarget target;
    target.table = pattern({1024, 64}, .3f).to(execution.device);
    target.head = pattern({1024, 64}, .7f).to(execution.device);
    GraphMode graphs("0");
    ContextOverlapMode overlap("0");
    auto eager = std::make_unique<DraftCase>(execution, target, directory);
    GraphMode::set("1");
    auto serial = std::make_unique<DraftCase>(execution, target, directory);
    ContextOverlapMode::set("1");
    auto parallel = std::make_unique<DraftCase>(execution, target, directory);
    const auto history = pattern({1, 35, 64}, .1f).to(::tyloi::kCUDA);
    GraphMode::set("0");
    eager->seed(history, 35);
    GraphMode::set("1");
    serial->seed(history, 35);
    parallel->seed(history, 35);
    const auto anchor = ::tyloi::cuda::full({1, 1}, 3, history.options().dtype(::tyloi::kInt64));
    const auto exact = [](const ::tyloi::DenseTensor& a, const ::tyloi::DenseTensor& b, const char* message) {
        const auto x = a.cpu().contiguous(), y = b.cpu().contiguous();
        require(x.scalar_type() == y.scalar_type() && x.sizes() == y.sizes() &&
                    !std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes()),
                message);
    };
    // Prompt splitting must not switch the draft's arithmetic. The same raw
    // features and absolute positions must produce the same committed rings.
    auto partitioned = std::make_unique<DraftCase>(execution, target, directory);
    for (int offset = 0; offset < history.size(1); offset += 8)
        partitioned->append(history.narrow(1, offset, std::min<int64_t>(8, history.size(1) - offset)), offset);
    const auto seed_last = history.narrow(1, history.size(1) - 1, 1);
    const auto bulk_state = serial->snapshot(history.size(1), seed_last);
    const auto split_state = partitioned->snapshot(history.size(1), seed_last);
    for (std::size_t layer = 0; layer < rings(bulk_state).size(); ++layer) {
        exact(rings(bulk_state)[layer].k.dense(), rings(split_state)[layer].k.dense(),
              "DFlash2 prompt splitting changed the committed K ring");
        exact(rings(bulk_state)[layer].v.dense(), rings(split_state)[layer].v.dense(),
              "DFlash2 prompt splitting changed the committed V ring");
    }
    partitioned.reset();
    int64_t position = 35;
    int step = 0;
    for (int rows : {1, 4, 2, 3, 8, 1, 7, 4, 2, 3, 1, 8, 5, 6, 2, 4}) {
        const auto features = pattern({1, rows, 64}, .31f * (++step)).to(::tyloi::kCUDA);
        GraphMode::set("0");
        eager->append(features, position);
        const auto expected = eager->block(anchor, 3).clone();
        GraphMode::set("1");
        ContextOverlapMode::set("0");
        serial->append(features, position);
        const auto baseline = serial->block(anchor, 3).clone();
        ContextOverlapMode::set("1");
        const auto actual = parallel->block(anchor, 3, features).clone();
        const bool graph = tyloi::cuda::default_context()->supports_async_allocations();
        require(parallel->captures == int(graph && (step == 1 || step == 5 || step == 10)),
                "DFlash2 graph reuse did not follow committed ring ownership");
        // No host copy between parallel append and block launch: the event
        // edges themselves must protect its attention reads of the KV rings.
        exact(expected, baseline, "DFlash2 serial graph changed the nonzero-attention eager result");
        exact(expected, actual, "DFlash2 overlapped block read stale or partially updated KV");
        position += rows;
        const auto last = features.narrow(1, rows - 1, 1);
        const auto saved = eager->snapshot(position, last);
        const auto state = parallel->snapshot(position, last);
        for (int layer = 0; layer < 3; ++layer) {
            exact(rings(saved)[layer].k.dense(), rings(state)[layer].k.dense(), "DFlash2 overlapped key ring differs");
            exact(rings(saved)[layer].v.dense(), rings(state)[layer].v.dense(),
                  "DFlash2 overlapped value ring differs");
        }
        if (step == 1) {
            auto empty = saved;
            for (auto& layer : rings(empty)) {
                layer.k = ::tyloi::cuda::zeros(layer.k.dense().sizes(), layer.k.dense().options());
                layer.v = ::tyloi::cuda::zeros(layer.v.dense().sizes(), layer.v.dense().options());
            }
            serial->restore(empty);
            const auto missing = serial->block(anchor, 3);
            require((missing - expected).abs().max().item<float>() > 1e-6f,
                    "DFlash2 overlap fixture failed to make logits depend on committed KV");
            serial->restore(saved);
        }
        if (step == 4 || step == 9) {
            {
                const MfqCudaStreamGuard other(mfq_get_stream_from_pool(false, 0));
                parallel->reset();
                if (step == 4) {
                    const auto host = eager->host_snapshot(position, last);
                    require(host.last_target_hidden.device().is_cpu() && rings(host).front().k.device().is_cpu(),
                            "DFlash2 host snapshot retained accelerator backing");
                    parallel->restore(host);
                } else
                    parallel->restore(saved);
            }
            // Restore writes ran on another stream; the next block must wait
            // for those writes even though its last update used per-layer gates.
            exact(expected, parallel->block(anchor, 3), "DFlash2 cross-stream prefix restore raced draft attention");
        }
        if (step == 7) {
            const auto next = pattern({1, 2, 64}, 1.7f).to(::tyloi::kCUDA);
            for (int row = 0; row < 2; ++row) {
                GraphMode::set("0");
                eager->append(next.narrow(1, row, 1), position + row);
                GraphMode::set("1");
                serial->append(next.narrow(1, row, 1), position + row);
            }
            (void)parallel->block(anchor, 3, next);
            position += 2;
        }
    }
    parallel.reset();
    serial.reset();
    eager.reset();
    std::cout << "DFlash2 three-layer context overlap exact eager/serial logits and KV, ring wraps, consecutive "
                 "commits, cross-stream prefix restore PASS\n";
}
void context_graph_reference(DraftExecution& execution, const DraftTarget& target,
                             const std::filesystem::path& directory) {
    GraphMode mode("0");
    auto eager = std::make_unique<DraftCase>(execution, target, directory);
    auto graphed = std::make_unique<DraftCase>(execution, target, directory);
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
    auto history = ::tyloi::cuda::full({1, 33, 64}, .2, options);
    const auto anchor = tyloi::cuda::full({1, 1}, 3, options.dtype(tyloi::kInt64));
    eager->seed(history, 33);
    graphed->seed(history, 33);
    int64_t position = 33;
    int step = 0;
    for (int rows : {1, 4, 2, 1, 4}) {
        auto features = ::tyloi::cuda::full({1, rows, 64}, (++step % 2) ? .3 : -.4, options);
        GraphMode::set("0");
        eager->append(features, position);
        GraphMode::set("1");
        (void)graphed->block(anchor, 1, features);
        position += rows;
        auto last = features.narrow(1, rows - 1, 1);
        const auto expected = eager->snapshot(position, last), actual = graphed->snapshot(position, last);
        const auto bits = [](const ::tyloi::DenseTensor& a, const ::tyloi::DenseTensor& b) {
            const auto x = a.cpu(), y = b.cpu();
            return x.nbytes() == y.nbytes() && !std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes());
        };
        require(bits(rings(expected)[0].k.dense(), rings(actual)[0].k.dense()) &&
                    bits(rings(expected)[0].v.dense(), rings(actual)[0].v.dense()),
                "DFlash2 context graph changed committed rings or reused stale positions/activations");
        require(rings(actual)[0].v.dense().abs().max().item<float>() > 0,
                "DFlash2 context graph fixture did not exercise nonzero KV writes");
        if (step == 2 || step == 3) {
            const auto expected_keys = rings(expected)[0].k.dense().cpu(),
                       expected_values = rings(expected)[0].v.dense().cpu();
            const tyloi::cuda::StreamGuard other(tyloi::cuda::stream_from_pool());
            const auto snapshot = graphed->snapshot(position, last);
            require(bits(rings(snapshot)[0].k.dense(), expected_keys) &&
                        bits(rings(snapshot)[0].v.dense(), expected_values),
                    "DFlash2 asynchronous context snapshot raced another stream");
            if (step == 3) {
                graphed->reset();
                graphed->restore(expected);
            }
        }
        if (step == 3)
            eager->restore(expected);
    }
    graphed.reset();
    eager.reset();
    std::cout << "DFlash2 changing context graphs M1/2/4 + restored prefix exact KV bytes PASS\n";
}
void run(const std::filesystem::path& directory, bool shared_pool) {
    fixture(directory);
    DraftExecution execution;
    DraftTarget target;
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
    target.table = ::tyloi::cuda::full({1024, 64}, .01, options);
    auto head = ::tyloi::cuda::full({1024, 64}, -1000. / 64, options.device(::tyloi::kCPU));
    for (int rank = 0; rank < 15; ++rank)
        head.select(0, 700 + rank).fill_((15.f - rank) / 64);
    head.select(0, 777).fill_(0);
    target.head = head.to(::tyloi::kCUDA);
    const auto graph_context = tyloi::cuda::default_context();
    const auto pool =
        shared_pool ? tyloi::cuda::GraphPoolLease::acquire(graph_context, mfq_current_cuda_stream()) : nullptr;
    context_graph_reference(execution, target, directory);
    auto draft = std::make_unique<DraftCase>(execution, target, directory);
    require(draft->model().blockwise_drafting(), "DFlash2 block adapter missing");
    auto history = ::tyloi::cuda::zeros({1, 33, 64}, options);
    draft->seed(history, 33);
    require(draft->position() == 33, "DFlash2 prompt tail did not advance");
    bool invalid = false;
    try {
        draft->append(history.narrow(1, 0, 1), 34);
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    require(invalid && draft->position() == 33, "DFlash2 accepted an uncommitted context gap");
    draft->append(history.narrow(1, 0, 1), 33);
    require(draft->supports_prefix(), "DFlash2 disabled prefix reuse");
    const auto saved = draft->snapshot(34, history.narrow(1, 0, 1));
    draft->append(history.narrow(1, 0, 1), 34);
    draft->restore(saved);
    if (draft->model().compact_kv) {
        auto legacy = saved;
        for (auto& layer : rings(legacy)) {
            layer.k = ops::cast(layer.k, tyloi::kFloat32);
            layer.v = ops::cast(layer.v, tyloi::kFloat32);
        }
        draft->restore(legacy);
    }
    auto incompatible = saved;
    for (auto& layer : rings(incompatible)) {
        layer.k = ops::cast(layer.k, tyloi::kFloat16);
        layer.v = ops::cast(layer.v, tyloi::kFloat16);
    }
    bool rejected = false;
    try {
        draft->restore(incompatible);
    } catch (const CudaSessionStateError&) {
        rejected = true;
    }
    require(rejected, "DFlash2 accepted a snapshot with a different KV format");
    const auto restored = draft->snapshot(34, saved.last_target_hidden);
    for (std::size_t i = 0; i < rings(restored).size(); ++i) {
        for (const auto& pair : {std::pair{rings(restored)[i].k.dense(), rings(saved)[i].k.dense()},
                                 std::pair{rings(restored)[i].v.dense(), rings(saved)[i].v.dense()}}) {
            const auto a = pair.first.cpu(), b = pair.second.cpu();
            require(a.scalar_type() == b.scalar_type() && a.nbytes() == b.nbytes() &&
                        !std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()),
                    "DFlash2 failed to restore committed KV");
        }
    }
    require(draft->position() == 34 && saved.bytes > 64 * sizeof(float), "DFlash2 prefix snapshot lost its KV rings");
    auto previous = ::tyloi::cuda::full({1, 1}, 3, options.dtype(::tyloi::kInt64));
    auto logits = draft->block(previous, 3);
    const auto* graph_setting = tyloi::cuda::env_lookup("TYLOINFER_DFLASH2_GRAPH");
    const bool graph_enabled =
        graph_context->supports_async_allocations() && (!graph_setting || graph_setting[0] != '0');
    require(draft->captures == int(graph_enabled) && (draft->workspace > 0) == graph_enabled,
            "DFlash2 capture did not publish its temporary allocation requirement");
    require(logits.sizes().vec() == std::vector<int64_t>({1, 3, 1024}), "DFlash2 draft shape differs");
    for (int row = 0; row < 3; ++row) {
        auto selected = draft->select(logits.narrow(1, row, 1), previous);
        require(sample_greedy_cuda(selected.reshape({1, 1024})).item<int64_t>() == 777,
                "DFlash2 selector ignored the predecessor/successor score");
        previous.fill_(777);
    }
    previous.fill_(3);
    draft->check_conditional(previous);
    (void)draft->block(previous, 3);
    require(draft->captures == 0 && draft->workspace == 0,
            "DFlash2 restored workspace during an unchanged graph replay");
    require(draft->greedy(previous, 3) == std::vector<std::int64_t>({777, 777, 777}),
            "DFlash2 module greedy walk lost the current compact block or anchor");
    for (int depth : {4, 6, 7}) {
        require(draft->block(previous, depth).size(1) == depth,
                "DFlash2 eight-row block truncated a supported draft depth");
        require(draft->greedy(previous, depth) == std::vector<std::int64_t>(depth, 777),
                "DFlash2 wide greedy walk lost a proposal or reused stale rows");
    }
    previous.fill_(777);
    draft->append(history.narrow(1, 0, 1), 34);
    require(draft->block(previous, 1).size(1) == 1, "DFlash2 cached graph failed to change draft depth");
    draft->restore(saved);
    require(draft->block(previous, 2).size(1) == 2, "DFlash2 cached graph lost restored prefix rings");
    draft->reset();
    require(draft->position() == 0, "DFlash2 reset retained context");
    draft->seed(history, 33);
    require(draft->block(previous, 3).size(1) == 3, "DFlash2 cached graph could not restart a fresh request");
    draft.reset();
    require(graph_context->has_graph_pool(mfq_current_cuda_stream()) == shared_pool,
            "DFlash2 released another model's graph pool or retained its own");
    const std::array<std::int64_t, 2> layers{0, 2};
    tyloi::models::TargetTaps capture(layers, 4, execution.device);
    const auto hidden = ::tyloi::cuda::arange(48, options).reshape({1, 2, 24});
    capture.capture(0, hidden);
    capture.capture(2, hidden + 10);
    const auto combined = capture.finish({}).dense();
    require(combined.sizes().vec() == std::vector<int64_t>({1, 2, 12}), "DFlash2 target feature width differs");
    const auto first = hidden.reshape({1, 2, 4, 6}).mean(2);
    require((combined.narrow(-1, 0, 6) - first).abs().max().item<float>() == 0.f &&
                (combined.narrow(-1, 6, 6) - first - 10).abs().max().item<float>() == 0.f,
            "DFlash2 target features are not the mean of the residual streams");
}
} // namespace dflash2_test
