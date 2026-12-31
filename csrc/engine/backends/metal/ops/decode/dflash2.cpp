#include "engine/backends/metal/native/device.h"
#include "engine/models/dflash2/metal.h"
#include "engine/backends/metal/native/kernel_prepare.h"
#include "engine/backends/metal/ops/decode/dflash2_tree_policy.h"
#include "engine/backends/metal/ops/decode/dflash2_sampling.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/models/causal_model.h"
#include "engine/ops/ops.h"
#include "engine/weights/source/formats.h"
#include "engine/backends/metal/ops/decode/mlx_dflash2.h"

#include <chrono>
#include <limits>
#include <sstream>

namespace tyloi::metal {
namespace {
namespace mx = mlx::core;
using namespace tyloi::models;
const tensor::Device device{tensor::DeviceType::metal};

class Draft;
struct Request final : MtpState {
    explicit Request(const Draft& draft);
    const Draft& draft;
    MlxDFlash2Context context;
    std::optional<MlxDFlash2Block> block;
    int row = 0;
    std::size_t tree_batch_width = 0;
    std::shared_ptr<dflash2::SampleHistory> sampling;
    std::int64_t position() const noexcept override { return context.position; }
    std::vector<tensor::Tensor> storage() const override {
        std::vector<tensor::Tensor> result;
        for (const auto& layer : context.layers) {
            if (layer.keys)
                result.push_back(tensor(*layer.keys));
            if (layer.values)
                result.push_back(tensor(*layer.values));
        }
        if (block) {
            result.push_back(tensor(block->logits));
            result.push_back(tensor(block->selector));
            result.push_back(tensor(block->candidates));
        }
        return result;
    }
    std::unique_ptr<Restore> prepare_restore(const MtpSessionState&) override;
};

class Draft final : public Mtp {
  public:
    Draft(const CausalModel& target, const std::filesystem::path& directory, std::int64_t hidden,
          std::int64_t vocabulary, std::int64_t target_layers)
        : target(target), core(MlxDFlash2::load(directory)) {
        const auto& c = core.config();
        if (c.hidden != hidden || c.vocabulary != vocabulary || c.target_layers.back() >= target_layers)
            throw std::invalid_argument("DFlash2 target geometry or capture layers differ");
        // The target FFNs register their plan while the model is loaded.
        // Draft dimensions alone cannot distinguish GGUF from affine weights.
        const auto* preparation = MlxKernelPreparation::current();
        compact_draft = preparation && preparation->gguf_verification_tiles() && c.hidden == 2048 &&
                        c.query_heads == 16 && c.kv_heads == 2 && c.block_size == 8 &&
                        mlx_apple_chip_is("Apple M5 Max");
        layers.assign(c.target_layers.begin(), c.target_layers.end());
        (void)context_bytes();
        core.track_weights();
        weights::Safetensors source(directory);
        auto files = source.paths();
        std::sort(files.begin(), files.end());
        files.push_back(source.root() / "config.json");
        std::ostringstream identity;
        identity << "-dflash2-metal-affine4-bf16-ring";
        for (const auto& file : files) {
            const auto path = std::filesystem::canonical(file);
            identity << '\n'
                     << path.string() << ':' << std::filesystem::file_size(path) << ':'
                     << std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::filesystem::last_write_time(path).time_since_epoch())
                            .count();
        }
        cache_key = identity.str();
        core.prepare([&](const mx::array& hidden) { return as_array(target.logits(tensor(hidden))); }, true);
    }
    std::size_t context_bytes() const {
        const auto& c = core.config();
        auto bytes = 2 * std::uint64_t(c.layers) * c.kv_heads * c.head_dimension;
        if (bytes > std::numeric_limits<std::size_t>::max() / 2 / c.window)
            throw std::overflow_error("DFlash2 context allocation overflow");
        return std::size_t(bytes * 2 * c.window);
    }
    std::unique_ptr<MtpState> make_state() const override { return std::make_unique<Request>(*this); }
    std::vector<std::pair<tensor::Device, std::size_t>> reset_growth(const MtpState& value,
                                                                     std::int64_t batch) const override {
        (void)state<Request>(value);
        if (batch != 1)
            throw std::invalid_argument("DFlash2 state owns one request");
        return {{device, context_bytes()}};
    }
    void reset(MtpState& value, std::int64_t batch) const override {
        (void)reset_growth(value, batch);
        auto& request = state<Request>(value);
        core.reset(request.context);
        request.block.reset();
        request.row = 0;
        request.tree_batch_width = 0;
        request.sampling.reset();
    }
    MtpStep step(MtpState&, const tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&,
                 const ForwardOptions&) const override {
        throw std::logic_error("DFlash2 uses block drafting");
    }
    void trim_cache_to(MtpState& value, std::int64_t position) const override {
        if (state<Request>(value).position() != position)
            throw std::invalid_argument("DFlash2 stores only committed target context");
    }
    bool teacher_forced_prompt_prime() const noexcept override { return false; }
    bool target_bootstrap_decode() const noexcept override { return false; }
    bool preserve_output_dtype() const noexcept override { return true; }
    bool blockwise_drafting() const noexcept override { return true; }
    bool queues_greedy_draft() const noexcept override { return true; }
    bool queues_greedy_tree() const noexcept override { return true; }
    bool queues_sampled_tree() const noexcept override { return core.config().block_size == 8; }
    std::unique_ptr<MtpTreePolicy> make_tree_policy() const override {
        return std::make_unique<DFlash2TreePolicy>(compact_draft);
    }
    bool calibrated_tree_costs() const noexcept override {
        return core.config().hidden == 2560 && core.config().target_layers.size() == 5 &&
               mlx_apple_chip_is("Apple M5 Max");
    }
    bool retains_partial_target_prefix() const noexcept override { return true; }
    bool supports_session_state(const MtpState& state) const noexcept override { return state.belongs_to(*this); }
    bool session_boundary(std::int64_t target, std::int64_t predictor) const noexcept override {
        return target > 0 && target == predictor;
    }
    int maximum_draft_depth() const noexcept override { return core.config().block_size - 1; }
    std::span<const std::int64_t> target_layers() const noexcept override { return layers; }
    std::int64_t target_context_window() const noexcept override { return core.config().window; }
    std::string_view session_cache_key() const noexcept override { return cache_key; }
    std::vector<std::pair<tensor::Device, std::size_t>> target_context_growth(const MtpState& value, std::int64_t start,
                                                                              std::int64_t tokens) const override {
        (void)state<Request>(value);
        if (start < 0 || tokens < 1 || start > INT32_MAX - tokens)
            throw std::invalid_argument("DFlash2 target context exceeds position range");
        const auto retained = std::min<std::int64_t>(tokens, core.config().window);
        return {{device, context_bytes() + std::size_t(retained) * core.config().hidden * (layers.size() + 4) * 4}};
    }
    void seed_target_context(MtpState& value, const tensor::Tensor& hidden, std::int64_t count) const override {
        auto& request = state<Request>(value);
        if (request.position() || !hidden || hidden.dim() != 3 || count < 1 || count > INT32_MAX ||
            hidden.size(1) < std::min<std::int64_t>(count, core.config().window) || hidden.size(1) > count)
            throw std::invalid_argument("DFlash2 prompt context is incomplete");
        const auto previous = request.context.position;
        request.context.position = int(count - hidden.size(1));
        try {
            append_target_context(value, hidden, request.position());
        } catch (...) {
            request.context.position = previous;
            throw;
        }
    }
    void append_target_context(MtpState& value, const tensor::Tensor& hidden, std::int64_t start) const override {
        auto& request = state<Request>(value);
        if (start < 0 || start > INT32_MAX)
            throw std::invalid_argument("DFlash2 position exceeds int32");
        core.append_context(request.context, as_array(hidden), int(start), false);
        request.block.reset();
        request.row = 0;
    }
    bool batches_target_context() const noexcept override { return true; }
    void append_target_context_batch(std::span<const MtpContextRow> rows) const override {
        std::vector<MlxDFlash2::ContextCommit> commits;
        for (const auto& row : rows) {
            if (!row.state || !row.state->belongs_to(*this) || row.start < 0 || row.start > INT32_MAX)
                throw std::invalid_argument("DFlash2 context batch row differs");
            auto& request = state<Request>(*row.state);
            commits.push_back({&request.context, as_array(row.hidden), int(row.start)});
        }
        core.append_context_batch(commits, false);
        for (const auto& row : rows) {
            auto& request = state<Request>(*row.state);
            request.block.reset();
            request.row = 0;
        }
    }
    void prepare_block(Request& request, const tensor::Tensor& anchor, int depth, const tensor::Tensor& context) const {
        if (depth < 1 || depth > maximum_draft_depth() || !anchor || anchor.numel() != 1 || !anchor.is_metal() ||
            anchor.scalar_type() != tensor::kInt64)
            throw std::invalid_argument("DFlash2 draft depth or anchor differs");
        if (context)
            append_target_context(request, context, request.position());
        if (!request.position())
            throw std::invalid_argument("DFlash2 target context is empty");
        auto ids = mx::concatenate({mx::reshape(as_array(anchor), {1, 1}),
                                    mx::full({1, core.config().block_size - 1}, core.config().mask_token, mx::int64)},
                                   1);
        auto embedding = target.embedding(tensor(std::move(ids)));
        request.block = core.block(request.context, as_array(embedding),
                                   [&](const mx::array& hidden) { return as_array(target.logits(tensor(hidden))); });
        request.row = 0;
    }
    StepSequence<tensor::Tensor> draft_block(MtpState& value, const tensor::Tensor& anchor, int depth, bool,
                                             const tensor::Tensor& context) const override {
        auto& request = state<Request>(value);
        prepare_block(request, anchor, depth, context);
        co_yield ops::slice(tensor(request.block->logits), 1, 0, depth);
    }
    tensor::Tensor draft_next(MtpState& value, const tensor::Tensor& logits,
                              const tensor::Tensor& previous) const override {
        auto& request = state<Request>(value);
        if (!request.block)
            throw std::logic_error("DFlash2 selector has no draft block");
        auto result = core.selector_logits(*request.block, request.row, as_array(previous), as_array(logits));
        ++request.row;
        return tensor(std::move(result));
    }
    StepSequence<MtpDraft> greedy_draft(const CausalModel& model, MtpRow row, int depth,
                                        const ForwardOptions&) const override {
        if (&model != &target || !row.state || !row.state->belongs_to(*this))
            co_return;
        auto& request = state<Request>(*row.state);
        prepare_block(request, row.ids, depth, row.context);
        auto proposal = core.select(*request.block, as_array(row.ids));
        auto tokens = mx::reshape(mx::astype(mx::slice(proposal.tokens, {0}, {depth}), mx::int64), {1, depth});
        request.row = depth;
        co_yield MtpDraft{tensor(mx::concatenate({mx::reshape(as_array(row.ids), {1, 1}), tokens}, 1))};
    }
    StepSequence<std::vector<MtpDraft>> greedy_draft_batch(const CausalModel& model, std::span<const MtpGreedyRow> rows,
                                                           const ForwardOptions&) const override {
        if (&model != &target || rows.empty())
            co_return;
        if (rows.size() > INT32_MAX)
            throw std::invalid_argument("DFlash2 draft batch exceeds int32");
        const auto& config = core.config();
        std::vector<const MlxDFlash2Context*> contexts;
        std::vector<std::int32_t> anchors;
        std::vector<int> depths;
        for (const auto& row : rows) {
            if (!row.state || !row.state->belongs_to(*this) || row.depth < 1 || row.depth > maximum_draft_depth() ||
                row.anchor < 0 || row.anchor >= config.vocabulary)
                throw std::invalid_argument("DFlash2 batched draft row differs");
            auto& request = state<Request>(*row.state);
            if (std::find(contexts.begin(), contexts.end(), &request.context) != contexts.end())
                throw std::invalid_argument("DFlash2 batched draft repeats a request");
            contexts.push_back(&request.context);
            anchors.push_back(std::int32_t(row.anchor));
            depths.push_back(row.depth);
        }
        for (const auto& row : rows) {
            auto& request = state<Request>(*row.state);
            if (row.context)
                append_target_context(request, row.context, request.position());
            if (!request.position())
                throw std::invalid_argument("DFlash2 target context is empty");
        }
        const auto count = int(rows.size());
        auto anchor_ids = mx::astype(mx::array(anchors.data(), {count, 1}), mx::int64);
        auto ids =
            mx::concatenate({anchor_ids, mx::full({count, config.block_size - 1}, config.mask_token, mx::int64)}, 1);
        auto embedding = target.embedding(tensor(std::move(ids)));
        auto proposal = core.propose_batch(
            contexts, anchors, as_array(embedding),
            [&](const mx::array& hidden) { return as_array(target.logits(tensor(hidden))); }, depths);
        auto tokens = mx::astype(proposal.tokens, mx::int64);
        std::vector<MtpDraft> result;
        for (int i = 0; i < count; ++i) {
            auto& request = state<Request>(*rows[std::size_t(i)].state);
            request.block.reset();
            request.row = depths[std::size_t(i)];
            auto prefix = mx::slice(anchor_ids, {i, 0}, {i + 1, 1});
            auto suffix = mx::slice(tokens, {i, 0}, {i + 1, depths[std::size_t(i)]});
            result.push_back({tensor(mx::concatenate({prefix, suffix}, 1))});
        }
        co_yield std::move(result);
    }
    StepSequence<std::vector<MtpTree>> greedy_tree_batch(const CausalModel& model, std::span<const MtpGreedyRow> rows,
                                                         std::span<const MtpTreeInput> input,
                                                         const ForwardOptions&) const override {
        if (&model != &target || rows.empty())
            co_return;
        if (rows.size() != input.size() || rows.size() > INT32_MAX)
            throw std::invalid_argument("DFlash2 tree draft batch count differs");
        const auto& config = core.config();
        std::vector<const MlxDFlash2Context*> contexts;
        std::vector<std::int32_t> anchors;
        std::vector<MlxDFlash2TreeInput> plans;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& row = rows[i];
            if (!row.state || !row.state->belongs_to(*this) || row.context || row.depth < 1 ||
                row.depth > maximum_draft_depth() || row.anchor < 0 || row.anchor >= config.vocabulary ||
                input[i].depth != row.depth || input[i].rows < 1 || input[i].rows > 16)
                throw std::invalid_argument("DFlash2 tree draft row differs");
            auto& request = state<Request>(*row.state);
            if (!request.position() || std::find(contexts.begin(), contexts.end(), &request.context) != contexts.end())
                throw std::invalid_argument("DFlash2 tree context is empty or repeated");
            contexts.push_back(&request.context);
            anchors.push_back(std::int32_t(row.anchor));
            plans.push_back({input[i].depth, input[i].rows, input[i].lookup, input[i].lookup_rates});
        }
        const auto count = int(rows.size());
        auto ids = mx::concatenate({mx::astype(mx::array(anchors.data(), {count, 1}), mx::int64),
                                    mx::full({count, config.block_size - 1}, config.mask_token, mx::int64)},
                                   1);
        auto embedding = as_array(target.embedding(tensor(std::move(ids))));
        auto head = [&](const mx::array& hidden) { return as_array(target.logits(tensor(hidden))); };
        std::vector<MtpTree> result;
        if (input.front().uniform) {
            // Rank the entire draft and evaluate predecessor-conditioned scores
            // in one GPU submission for all positions and lanes.
            auto lattice = core.tree_proposals(contexts, anchors, embedding, head, plans);
            eval(lattice.ids, lattice.edges);
            for (std::size_t i = 0; i < rows.size(); ++i) {
                auto& request = state<Request>(*rows[i].state);
                if (!request.sampling)
                    request.sampling = std::make_shared<dflash2::SampleHistory>();
                const std::size_t begin = lattice.offsets[i], count = lattice.offsets[i + 1] - begin;
                auto tree = dflash2::sampled_tree(
                    anchors[i], input[i], {lattice.ids.data<std::uint32_t>() + begin * 16, count * 16},
                    {lattice.edges.data<float>() + begin * 256, count * 256}, request.sampling);
                tree.initialized = request.tree_batch_width != rows.size();
                request.tree_batch_width = rows.size();
                request.block.reset();
                request.row = rows[i].depth;
                result.push_back(std::move(tree));
            }
            co_yield std::move(result);
            co_return;
        }
        auto proposals = core.propose_tree_batch(contexts, anchors, embedding, head, plans);
        for (std::size_t i = 0; i < proposals.size(); ++i) {
            auto& request = state<Request>(*rows[i].state);
            request.block.reset();
            request.row = rows[i].depth;
            auto& tree = proposals[i];
            const bool initializing = request.tree_batch_width != rows.size();
            request.tree_batch_width = rows.size();
            result.push_back({std::move(tree.tokens), std::move(tree.parents), std::move(tree.reach), initializing});
        }
        co_yield std::move(result);
    }
    MtpSessionState capture_session_state(const MtpState& value, std::int64_t position,
                                          const tensor::Tensor& hidden) const override {
        return snapshot(value, position, hidden, device);
    }
    std::optional<MtpSessionState> capture_host_session_state(const MtpState& value, std::int64_t position,
                                                              const tensor::Tensor& hidden) const override {
        return snapshot(value, position, hidden, tensor::Device{});
    }
    MtpSessionState snapshot(const MtpState& value, std::int64_t position, const tensor::Tensor& hidden,
                             tensor::Device destination) const {
        const auto& request = state<Request>(value);
        const auto& c = core.config();
        if (position <= 0 || request.position() != position || !hidden || hidden.dim() != 3 || hidden.size(0) != 1 ||
            hidden.size(1) != 1 || hidden.size(2) != c.hidden * std::int64_t(layers.size()))
            throw std::invalid_argument("DFlash2 session boundary or hidden geometry differs");
        MtpSessionState saved;
        saved.cache_pos = position;
        saved.last_target_hidden = ops::copy(hidden, destination);
        saved.last_target_hidden_destination = device;
        saved.bytes = saved.last_target_hidden.nbytes();
        auto& payload = std::get<std::vector<KvSnapshot>>(saved.payload);
        const auto add = [&](const mx::array& key, const mx::array& value) {
            auto k = ops::copy(tensor(key), destination), v = ops::copy(tensor(value), destination);
            saved.bytes += k.nbytes() + v.nbytes();
            payload.push_back({std::move(k), std::move(v), c.window, true, device});
        };
        for (const auto& layer : request.context.layers)
            add(*layer.keys, *layer.values);
        return saved;
    }
    const CausalModel& target;
    MlxDFlash2 core;
    bool compact_draft = false;
    std::vector<std::int64_t> layers;
    std::string cache_key;
};
Request::Request(const Draft& draft) : MtpState(draft), draft(draft) {}

class SessionRestore final : public Restore {
  public:
    SessionRestore(Request& request, const MtpSessionState& snapshot) : request(request), saved(snapshot) {
        const auto& c = request.draft.core.config();
        const auto* payload = std::get_if<std::vector<KvSnapshot>>(&saved.payload);
        const auto& hidden = saved.last_target_hidden;
        if (!payload || payload->size() != std::size_t(c.layers) || saved.cache_pos <= 0 ||
            saved.cache_pos > INT32_MAX - c.block_size || !hidden || hidden.dim() != 3 || hidden.size(0) != 1 ||
            hidden.size(1) != 1 || hidden.size(2) != c.hidden * std::int64_t(c.target_layers.size()) ||
            (!hidden.device().is_cpu() && hidden.device() != device) ||
            (hidden.scalar_type() != tensor::kFloat16 && hidden.scalar_type() != tensor::kBFloat16 &&
             hidden.scalar_type() != tensor::kFloat32) ||
            saved.last_target_hidden_destination.value_or(device) != device)
            throw std::invalid_argument("Metal DFlash2 session geometry differs");
        for (int layer = 0; layer < c.layers; ++layer) {
            const auto& entry = (*payload)[layer];
            for (const auto* value : {&entry.k, &entry.v})
                if (!*value || value->is_encoded() || value->dim() != 4 || value->scalar_type() != tensor::kBFloat16 ||
                    (!value->device().is_cpu() && value->device() != device) || value->size(0) != 1 ||
                    value->size(1) != c.kv_heads || value->size(2) != c.window || value->size(3) != c.head_dimension ||
                    !entry.ring || entry.capacity != c.window || entry.target_device() != device)
                    throw std::invalid_argument("Metal DFlash2 session ring differs");
        }
    }
    std::vector<std::pair<tensor::Device, std::size_t>> growth() const override {
        return {{device, request.draft.context_bytes() + saved.last_target_hidden.nbytes()}};
    }
    void stage() override {
        candidate = {};
        roots.clear();
        const auto& c = request.draft.core.config();
        const auto& payload = std::get<std::vector<KvSnapshot>>(saved.payload);
        for (int layer = 0; layer < c.layers; ++layer) {
            auto key = ops::copy(payload[layer].k, device), value = ops::copy(payload[layer].v, device);
            candidate.layers.push_back({as_array(key), as_array(value)});
            roots.push_back(std::move(key));
            roots.push_back(std::move(value));
        }
        candidate.position = int(saved.cache_pos);
        request.draft.core.restore_context(candidate);
        hidden = ops::copy(saved.last_target_hidden, device);
        roots.push_back(hidden);
        staged = true;
    }
    std::vector<tensor::Tensor> storage() const override { return roots; }
    tensor::Tensor target_hidden() const override { return hidden; }
    void publish() noexcept override {
        if (!staged)
            return;
        request.context = std::move(candidate);
        request.block.reset();
        request.row = 0;
        request.tree_batch_width = 0;
        request.sampling.reset();
        staged = false;
    }

  private:
    Request& request;
    MtpSessionState saved;
    MlxDFlash2Context candidate;
    std::vector<tensor::Tensor> roots;
    tensor::Tensor hidden;
    bool staged = false;
};
std::unique_ptr<Restore> Request::prepare_restore(const MtpSessionState& saved) {
    return std::make_unique<SessionRestore>(*this, saved);
}
} // namespace
std::unique_ptr<models::Mtp> load_dflash2(const models::CausalModel& target, const std::filesystem::path& directory,
                                          std::int64_t hidden, std::int64_t vocabulary, std::int64_t target_layers,
                                          std::string_view feature_key) {
    auto draft = std::make_unique<Draft>(target, directory, hidden, vocabulary, target_layers);
    draft->cache_key.append(feature_key);
    return draft;
}
} // namespace tyloi::metal
