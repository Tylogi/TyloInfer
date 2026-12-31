#include "dspark.h"
#include "config.h"

#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/kernels/attention/dflash2/attention.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/models/causal_model.h"
#include "engine/models/session/codec.h"
#include "engine/models/session/snapshot.h"
#include "engine/models/source/gguf.h"
#include "engine/models/source/gguf_source.h"
#include "engine/residency.h"
#include "engine/weights/loader.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include "engine/weights/source/meta.h"

namespace tyloi::models::inkling2 {
namespace {
namespace gpu = tyloi::cuda;
namespace raw = gpu::dflash2;

struct Geometry {
    int hidden, heads, kv_heads, width, window, rank, block;
    std::int64_t maximum;
    float epsilon, theta;
    std::vector<std::int64_t> taps;
    std::vector<bool> sliding;
};

Geometry geometry(const GgufSource& source, const Config& target, std::int64_t head_rows) {
    const auto metadata = tyloi::weights::Metadata::parse(source.metadata().at("gguf_metadata"));
    const auto read = [&](const char* name) -> const tyloi::weights::Metadata& {
        return metadata.at(std::string("dflash.") + name);
    };
    const auto& model = target.metadata;
    Geometry g{read("embedding_length").get<int>(),
               read("attention.head_count").get<int>(),
               read("attention.head_count_kv").get<int>(),
               read("attention.key_length").get<int>(),
               read("attention.sliding_window").get<int>(),
               read("dspark.markov_rank").get<int>(),
               read("block_size").get<int>(),
               std::min(model.max_position_embeddings, read("context_length").get<std::int64_t>()),
               read("attention.layer_norm_rms_epsilon").get<float>(),
               read("rope.freq_base").get<float>(),
               read("target_layers").get<std::vector<std::int64_t>>(),
               read("attention.sliding_window_pattern").get<std::vector<bool>>()};
    const auto layers = read("block_count").get<std::int64_t>();
    if (source.architecture() != "dflash" || g.hidden != model.hidden_size || g.hidden <= 0 || g.heads < 1 ||
        g.heads > 256 || g.kv_heads < 1 || g.heads % g.kv_heads || g.width <= 0 || g.width > 512 || g.width % 2 ||
        read("attention.value_length").get<int>() != g.width || read("rope.dimension_count").get<int>() != g.width ||
        !std::isfinite(g.epsilon) || g.epsilon <= 0 || !std::isfinite(g.theta) || g.theta <= 0 || g.block < 2 ||
        g.block > 1 + memory::kMaximumBlockwiseDraftDepth || g.window < 1 ||
        g.window >= std::numeric_limits<int>::max() || g.maximum < 2 ||
        g.maximum > std::numeric_limits<int>::max() - 1024 || g.rank < 1 || g.rank > g.hidden ||
        read("vocab_size").get<std::int64_t>() != head_rows ||
        read("vocab_size_unpadded").get<std::int64_t>() != model.vocab_size ||
        read("final_logit_softcapping").get<double>() != model.final_logit_softcapping || g.taps.empty() ||
        g.taps.front() < 1 || g.taps.back() > model.num_hidden_layers || !std::ranges::is_sorted(g.taps) ||
        std::ranges::adjacent_find(g.taps) != g.taps.end() || layers < 1 || std::size_t(layers) != g.sliding.size() ||
        read("has_confidence_head").get<bool>() != false || read("sample_from_anchor").get<bool>() != false)
        throw std::invalid_argument("Inkling DSpark checkpoint geometry differs from the target");
    return g;
}

struct DraftLayer {
    tensor::DenseTensor context_mix, context_norm, query_norm, key_norm, context_key_norm, attention_norm, ffn_norm;
    std::vector<tensor::Tensor> qkv, context_kv, gate_up;
    tensor::Tensor output, down;
};

struct DraftGraph {
    gpu::DecodeWindow window{false};
    tensor::DenseTensor anchor, positions;
    tensor::Tensor result;
};

struct DraftState final : MtpState {
    DraftState(const Mtp& owner, std::size_t layers) : MtpState(owner), kv(layers) {}
    std::int64_t position() const noexcept override { return cursor; }
    void release_graphs() noexcept override { graphs.clear(); }
    std::vector<tensor::Tensor> storage() const override {
        std::vector<tensor::Tensor> roots{features, markov};
        for (const auto& [key, value] : kv) {
            roots.push_back(key);
            roots.push_back(value);
        }
        std::erase_if(roots, [](const auto& value) { return !value.defined(); });
        return roots;
    }
    std::int64_t cursor = 0;
    std::vector<std::pair<tensor::DenseTensor, tensor::DenseTensor>> kv;
    tensor::DenseTensor features, markov;
    gpu::DecodeStream stream;
    std::map<int, std::unique_ptr<DraftGraph>> graphs;
};

struct Draft final : Mtp {
    Draft(const CausalModel& target, Geometry g, tensor::Device device, std::string cache_key)
        : target(target), g(std::move(g)), device(device), cache_key(std::move(cache_key)),
          layers(this->g.sliding.size()) {}

    std::unique_ptr<MtpState> make_state() const override { return std::make_unique<DraftState>(*this, layers.size()); }
    void reset(MtpState& value, std::int64_t batch) const override {
        if (batch != 1)
            throw std::invalid_argument("Inkling DSpark requires one sequence per state");
        state<DraftState>(value).cursor = 0;
    }
    MtpStep step(MtpState&, const tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&,
                 const ForwardOptions&) const override {
        throw std::logic_error("Inkling DSpark drafts in blocks");
    }
    void trim_cache_to(MtpState& value, std::int64_t position) const override {
        if (position != state<DraftState>(value).cursor)
            throw std::logic_error("Inkling DSpark retains committed context only");
    }
    bool teacher_forced_prompt_prime() const noexcept override { return false; }
    bool target_bootstrap_decode() const noexcept override { return false; }
    bool preserve_output_dtype() const noexcept override { return true; }
    bool blockwise_drafting() const noexcept override { return true; }
    int maximum_draft_depth() const noexcept override { return g.block - 1; }
    std::span<const std::int64_t> target_layers() const noexcept override { return g.taps; }
    bool session_boundary(std::int64_t target, std::int64_t predictor) const noexcept override {
        return target > 0 && predictor == target;
    }
    bool supports_session_state(const MtpState& value) const noexcept override { return value.belongs_to(*this); }
    std::string_view session_cache_key() const noexcept override { return cache_key; }
    MtpSessionState capture_session_state(const MtpState& value, std::int64_t position,
                                          const tensor::Tensor& hidden) const override {
        return capture_snapshot(value, position, hidden, device);
    }
    std::optional<MtpSessionState> capture_host_session_state(const MtpState& value, std::int64_t position,
                                                              const tensor::Tensor& hidden) const override {
        return capture_snapshot(value, position, hidden, tensor::Device{tensor::kCPU});
    }
    std::unique_ptr<Restore> prepare_restore(MtpState&, const MtpSessionState&) const override;

    std::int64_t capacity(std::size_t layer, std::int64_t end) const {
        if (g.sliding[layer])
            return std::min(g.maximum, std::int64_t(g.window) + 1);
        constexpr std::int64_t step = 1024;
        return std::min(g.maximum, ((end + step - 1) / step) * step);
    }
    std::vector<std::pair<tensor::Device, std::size_t>> target_context_growth(const MtpState& value, std::int64_t start,
                                                                              std::int64_t rows) const override {
        const auto& s = state<DraftState>(value);
        std::size_t bytes = 0;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const auto wanted = capacity(i, start + rows);
            if (!s.kv[i].first.defined() || s.kv[i].first.size(0) < wanted)
                bytes += std::size_t(wanted) * g.kv_heads * g.width * 2 * sizeof(std::uint16_t);
        }
        if (!s.features.defined())
            bytes += std::size_t(g.hidden) * sizeof(float);
        return {{device, bytes}};
    }
    tensor::DenseTensor mix(const tensor::DenseTensor& input, const tensor::DenseTensor& weights,
                            const tensor::DenseTensor& norm) const {
        const auto rows = input.reshape({1, input.size(1), std::int64_t(g.taps.size()), g.hidden});
        return rms_norm_cuda(gpu::sum(rows * weights, 2, false).contiguous(), norm, g.epsilon);
    }
    tensor::DenseTensor rotary(const tensor::DenseTensor& positions) const {
        auto table = gpu::empty({positions.numel(), g.width}, positions.options().dtype(tensor::kFloat32));
        raw::rotary_table(positions.data_ptr<std::int64_t>(), table.data_ptr<float>(), int(positions.numel()), g.width,
                          g.theta, gpu::current_stream(device.index).stream());
        return table;
    }
    void append_target_context(MtpState& value, const tensor::Tensor& hidden, std::int64_t start) const override {
        auto& s = state<DraftState>(value);
        if (start != s.cursor || !hidden.defined() || hidden.dim() != 3 || hidden.size(0) != 1 || hidden.size(1) <= 0 ||
            hidden.size(1) > g.maximum - start || hidden.size(2) != std::int64_t(g.taps.size()) * g.hidden)
            throw std::invalid_argument("Inkling DSpark target context is discontinuous");
        const auto features = hidden.dense().to(device, tensor::kFloat32);
        const auto count = features.size(1), end = start + count;
        const auto stream = gpu::current_stream(device.index).stream();
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const auto& layer = layers[i];
            auto& [key, val] = s.kv[i];
            const auto wanted = capacity(i, end);
            if (!key.defined() || key.size(0) < wanted) {
                s.release_graphs();
                const gpu::ResidentAllocationScope resident;
                auto next_key = gpu::empty({wanted, g.kv_heads, g.width}, features.options().dtype(tensor::kBFloat16));
                auto next_val = gpu::empty_like(next_key);
                if (key.defined() && start) {
                    next_key.narrow(0, 0, start).copy_(key.narrow(0, 0, start));
                    next_val.narrow(0, 0, start).copy_(val.narrow(0, 0, start));
                }
                key = std::move(next_key);
                val = std::move(next_val);
            }
            const auto rows = std::min(count, key.size(0));
            const auto input = mix(features.narrow(1, count - rows, rows), layer.context_mix, layer.context_norm);
            const auto projected = gpu::ops::project_group(input, layer.context_kv);
            const auto k = projected[0].to(tensor::kFloat32).contiguous();
            const auto v = projected[1].to(tensor::kFloat32).contiguous();
            const auto positions = gpu::arange(end - rows, end, features.options().dtype(tensor::kInt64));
            const auto table = rotary(positions);
            raw::store_context(k.data_ptr<float>(), v.data_ptr<float>(), layer.context_key_norm.data_ptr<float>(),
                               table.data_ptr<float>(), positions.data_ptr<std::int64_t>(), key.data_ptr(),
                               val.data_ptr(), int(rows), g.kv_heads, g.width, int(key.size(0)), g.epsilon, stream,
                               true);
        }
        s.features = mix(features.narrow(1, count - 1, 1), tail_mix, tail_norm);
        s.cursor = end;
    }
    tensor::Tensor block(const DraftState& s, const tensor::DenseTensor& anchor,
                         const tensor::DenseTensor& positions) const {
        const auto rows = int(positions.numel());
        auto hidden = gpu::cat({anchor, mask.reshape({1, 1, g.hidden}).expand({1, rows - 1, g.hidden})}, 1);
        const auto table = rotary(positions);
        const auto stream = gpu::current_stream(device.index).stream();
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const auto& layer = layers[i];
            const auto& [key, val] = s.kv[i];
            const auto qkv = gpu::ops::project_group(rms_norm_cuda(hidden, layer.attention_norm, g.epsilon), layer.qkv);
            const auto normalized = [&](tensor::DenseTensor value, const tensor::DenseTensor& norm, int heads) {
                value = value.to(tensor::kFloat32).contiguous();
                auto result = gpu::empty_like(value);
                raw::norm_rope_tabled(value.data_ptr<float>(), norm.data_ptr<float>(), table.data_ptr<float>(),
                                      result.data_ptr<float>(), rows, heads, g.width, g.epsilon, stream);
                return result;
            };
            const auto q = normalized(qkv[0], layer.query_norm, g.heads);
            const auto k = normalized(qkv[1], layer.key_norm, g.kv_heads);
            const auto v = qkv[2].to(tensor::kFloat32).contiguous();
            const auto window = int(key.size(0));
            const auto parts = (std::int64_t(window) - 1 + rows + 127) / 128;
            auto partial = gpu::empty({parts * rows * g.heads * (g.width + 2)}, hidden.options());
            auto attended = gpu::empty({1, rows, g.heads * g.width}, hidden.options());
            raw::attention(q.data_ptr<float>(), key.data_ptr(), val.data_ptr(), k.data_ptr<float>(),
                           v.data_ptr<float>(), partial.data_ptr<float>(), attended.data_ptr<float>(), rows, g.heads,
                           g.kv_heads, g.width, window, s.cursor, stream, positions.data_ptr<std::int64_t>(), true);
            hidden = hidden + gpu::ops::project(attended, layer.output);
            const auto parts_ffn =
                gpu::ops::project_group(rms_norm_cuda(hidden, layer.ffn_norm, g.epsilon), layer.gate_up);
            hidden = hidden + gpu::ops::project(gpu::silu(parts_ffn[0]) * parts_ffn[1], layer.down);
        }
        return rms_norm_cuda(hidden.narrow(1, 1, rows - 1).contiguous(), final_norm, g.epsilon);
    }
    StepSequence<tensor::Tensor> draft_block(MtpState& value, const tensor::Tensor& anchor, int depth, bool graph,
                                             const tensor::Tensor& features) const override {
        auto& s = state<DraftState>(value);
        if (features.defined())
            append_target_context(value, features, s.cursor);
        if (depth < 1 || depth > maximum_draft_depth() || s.cursor <= 0 || depth >= g.maximum - s.cursor ||
            anchor.numel() != 1)
            throw std::invalid_argument("invalid Inkling DSpark draft boundary");
        const auto embedded = target.embedding(ops::reshape(anchor, {1, 1}), device.index).dense().to(tensor::kFloat32);
        const auto positions = gpu::arange(s.cursor, s.cursor + depth + 1, embedded.options().dtype(tensor::kInt64));
        s.markov = gpu::zeros({1, 1, g.rank}, embedded.options());
        if (!graph || !gpu::default_context(device.index)->supports_async_allocations()) {
            co_yield block(s, embedded, positions);
            co_return;
        }
        auto& cell = s.graphs[depth];
        if (!cell) {
            co_yield GraphPhase::ready;
            {
                // Avoid GCC 11/12 coroutine lowering of an initializer list using this.
                GraphRequest admission{GraphPhase::admit};
                admission.growth.emplace_back(device, embedded.nbytes() + positions.nbytes());
                co_yield std::move(admission);
            }
        }
        const auto consumer = gpu::current_stream(device.index);
        auto scope = s.stream.enter();
        if (!cell) {
            const gpu::ResidentAllocationScope resident;
            cell = std::make_unique<DraftGraph>();
            cell->anchor = gpu::empty_like(embedded);
            cell->positions = gpu::empty_like(positions);
            cell->window.set_profile_geometry("dspark_draft", depth + 1);
        }
        cell->anchor.copy_(embedded);
        cell->positions.copy_(positions);
        if (!cell->window.valid()) {
            auto capture = gpu::record_batch_forward(
                cell->window, s.stream, scope, cell->result, [&] { return block(s, cell->anchor, cell->positions); },
                [] {});
            while (auto step = capture.next())
                if (step.graph)
                    co_yield *step.graph;
        }
        cell->window.replay_to(s.stream, consumer);
        scope.reset();
        co_yield cell->result;
    }
    tensor::Tensor draft_next(MtpState& value, const tensor::Tensor& hidden,
                              const tensor::Tensor& previous) const override {
        auto& s = state<DraftState>(value);
        const auto dense = hidden.dense();
        const auto token = ops::embedding(previous, markov).dense().reshape({1, 1, g.rank}).to(tensor::kFloat32);
        const auto gates = gpu::ops::project(gpu::cat({s.markov, token, dense, s.features}, -1), joint) + joint_bias;
        const auto candidate = gpu::tanh(gates.narrow(-1, g.rank, g.rank));
        s.markov = candidate + gpu::sigmoid(gates.narrow(-1, 0, g.rank)) * (s.markov - candidate);
        const auto delta = gpu::ops::project(gpu::tanh(gates.narrow(-1, 2 * g.rank, g.rank).contiguous()), correction);
        return target.logits(dense + delta + correction_bias);
    }

    const CausalModel& target;
    const Geometry g;
    tensor::Device device;
    const std::string cache_key;
    std::vector<DraftLayer> layers;
    tensor::DenseTensor mask, final_norm, tail_mix, tail_norm, joint_bias, correction_bias;
    tensor::Tensor markov, joint, correction;

  private:
    MtpSessionState capture_snapshot(const MtpState&, std::int64_t, const tensor::Tensor&, tensor::Device) const;
};

bool compatible_hidden(const Draft& model, const tensor::Tensor& hidden) {
    return hidden && hidden.representation<tensor::DenseTensor>() && !hidden.is_encoded() && hidden.dim() == 3 &&
           hidden.size(0) == 1 && hidden.size(1) == 1 &&
           hidden.size(2) == std::int64_t(model.g.taps.size()) * model.g.hidden &&
           hidden.scalar_type() == tensor::kFloat32;
}

MtpSessionState Draft::capture_snapshot(const MtpState& value, std::int64_t position, const tensor::Tensor& hidden,
                                        tensor::Device placement) const {
    const auto& current = state<DraftState>(value);
    if (!session_boundary(position, current.cursor) || position > g.maximum || !compatible_hidden(*this, hidden) ||
        hidden.device() != device)
        throw CudaSessionStateError("Inkling DSpark session is outside the committed context boundary");
    ops::DeviceScope scope(device);
    MtpSessionState saved;
    saved.cache_pos = position;
    saved.last_target_hidden = capture_session_tensor(hidden, placement.is_cpu());
    saved.last_target_hidden_destination = device;
    saved.bytes = session_tensor_bytes(saved.last_target_hidden);
    auto& payload = std::get<std::vector<KvSnapshot>>(saved.payload);
    payload.reserve(layers.size());
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto cap = capacity(i, position), rows = std::min(cap, position);
        const auto& [key, value] = current.kv[i];
        const bool ring = g.sliding[i] && position >= cap;
        payload.push_back({capture_token_major_kv(key, rows, placement), capture_token_major_kv(value, rows, placement),
                           cap, ring, device});
        saved.bytes += session_tensor_bytes(payload.back().k) + session_tensor_bytes(payload.back().v);
    }
    return saved;
}

class DraftRestore final : public Restore {
  public:
    DraftRestore(const Draft& model, DraftState& state, const MtpSessionState& saved)
        : model_(model), state_(state), saved_(saved), next_(model.layers.size()) {
        const auto* payload = std::get_if<std::vector<KvSnapshot>>(&saved_.payload);
        const auto& hidden = saved_.last_target_hidden;
        if (saved_.cache_pos <= 0 || saved_.cache_pos > model.g.maximum || !payload ||
            payload->size() != next_.size() || !compatible_hidden(model, hidden) ||
            (hidden.device() != model.device && !hidden.device().is_cpu()) ||
            saved_.last_target_hidden_destination.value_or(model.device) != model.device)
            throw CudaSessionStateError("Inkling DSpark session state is incompatible");
        for (std::size_t i = 0; i < payload->size(); ++i) {
            const auto& block = (*payload)[i];
            const auto cap = model.capacity(i, saved_.cache_pos);
            validate_kv(block);
            if (block.target_device() != model.device || block.capacity != cap ||
                block.ring != (model.g.sliding[i] && saved_.cache_pos >= cap) || block.k.size(1) != model.g.kv_heads ||
                block.k.size(2) != std::min(cap, saved_.cache_pos) || block.k.size(3) != model.g.width ||
                block.k.scalar_type() != tensor::kBFloat16 || !block.k.is_contiguous() || !block.v.is_contiguous())
                throw CudaSessionStateError("Inkling DSpark session KV is incompatible");
            add_kv_restore_growth(growth_, block);
            if (block.k.device().is_cpu())
                transfer_bytes_ += block.k.nbytes() + block.v.nbytes();
        }
    }

    BatchGrowth growth() const override {
        auto result = growth_;
        const auto& hidden = saved_.last_target_hidden;
        result.front().second += transfer_bytes_ + hidden.nbytes() * (1 + hidden.device().is_cpu()) +
                                 std::size_t(model_.g.hidden) * 2 * sizeof(float);
        return result;
    }
    void stage() override {
        ops::DeviceScope scope(model_.device);
        const gpu::ResidentAllocationScope resident;
        const auto& layers = std::get<std::vector<KvSnapshot>>(saved_.payload);
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const auto& block = layers[i];
            next_[i].first = stage_token_major_kv(block.k, block.capacity, model_.device, tensor::kBFloat16, staging_);
            next_[i].second = stage_token_major_kv(block.v, block.capacity, model_.device, tensor::kBFloat16, staging_);
        }
        hidden_ = ops::copy(saved_.last_target_hidden, model_.device);
        features_ = model_.mix(hidden_.dense(), model_.tail_mix, model_.tail_norm);
    }
    std::vector<tensor::Tensor> storage() const override {
        std::vector<tensor::Tensor> roots{hidden_, features_};
        for (const auto& [key, value] : next_) {
            roots.emplace_back(key);
            roots.emplace_back(value);
        }
        roots.insert(roots.end(), staging_.begin(), staging_.end());
        return roots;
    }
    tensor::Tensor target_hidden() const override { return hidden_; }
    void publish() noexcept override {
        state_.release_graphs();
        state_.kv.swap(next_);
        state_.features = std::move(features_);
        state_.markov = {};
        state_.cursor = saved_.cache_pos;
    }

  private:
    const Draft& model_;
    DraftState& state_;
    const MtpSessionState saved_;
    std::vector<std::pair<tensor::DenseTensor, tensor::DenseTensor>> next_;
    tensor::DenseTensor features_;
    BatchGrowth growth_;
    std::size_t transfer_bytes_ = 0;
    std::vector<tensor::Tensor> staging_;
    tensor::Tensor hidden_;
};

std::unique_ptr<Restore> Draft::prepare_restore(MtpState& value, const MtpSessionState& saved) const {
    return std::make_unique<DraftRestore>(*this, state<DraftState>(value), saved);
}
} // namespace

std::unique_ptr<Mtp> load_dspark(const CausalModel& target, const Config& config, std::int64_t head_rows,
                                 const weights::Loader& owner, const std::filesystem::path& file) {
    const GgufSource source(file);
    const auto device = owner.placement.target;
    auto draft = std::make_unique<Draft>(
        target, geometry(source, config, head_rows), device,
        prefix_cache_compatibility_key(source, config.metadata.max_position_embeddings, device, "dspark-kv"));
    const auto& g = draft->g;
    const auto loader = tyloi::weights::Loader(source, owner.residency, owner.options, owner.placement);
    const auto canonical = [&](const std::string& name) { return gguf_name(name, source.architecture()); };
    const auto norm = [&](const std::string& name, std::int64_t size) {
        auto tensor = loader.tensor(canonical(name)).dense();
        if (tensor.numel() != size)
            throw std::invalid_argument("invalid Inkling DSpark norm shape: " + name);
        return tensor.to(tensor::kFloat32).reshape({size}).contiguous();
    };
    const auto check_matrix = [&](const std::string& name, std::int64_t rows, std::int64_t columns) {
        const auto* tensor = source.find_tensor(canonical(name));
        if (!tensor || !tensor->shape || *tensor->shape != std::vector<std::int64_t>{rows, columns})
            throw std::invalid_argument("invalid Inkling DSpark projection shape: " + name);
    };
    const auto taps = std::int64_t(g.taps.size()), layers = std::int64_t(draft->layers.size());
    const auto mixing = gpu::softmax(norm("dspark_fuse.weight", (layers + 1) * taps).reshape({layers + 1, taps}), -1);
    const auto mix_row = [&](std::int64_t row) { return mixing.select(0, row).reshape({1, 1, taps, 1}).contiguous(); };
    draft->mask = norm("mask_embd.weight", g.hidden);
    draft->final_norm = norm("output_norm.weight", g.hidden);
    draft->tail_norm = norm("dspark_norm.weight", g.hidden);
    draft->tail_mix = mix_row(layers);
    draft->joint_bias = norm("joint_proj.bias", 3 * g.rank);
    draft->correction_bias = norm("dspark_hidden_out.bias", g.hidden);
    check_matrix("markov_w1.weight", head_rows, g.rank);
    check_matrix("joint_proj.weight", 3 * g.rank, 2 * (std::int64_t(g.hidden) + g.rank));
    check_matrix("dspark_hidden_out.weight", g.hidden, g.rank);
    draft->markov =
        loader.embedding(canonical("markov_w1.weight"), true, nullptr, weights::Loader::EmbeddingMode::device);
    draft->joint = loader.weight(canonical("joint_proj.weight"));
    draft->correction = loader.weight(canonical("dspark_hidden_out.weight"));
    for (std::size_t i = 0; i < draft->layers.size(); ++i) {
        const auto name = "blk." + std::to_string(i) + ".";
        auto& layer = draft->layers[i];
        layer.context_mix = mix_row(i);
        layer.context_norm = norm(name + "dflare_norm.weight", g.hidden);
        layer.attention_norm = norm(name + "attn_norm.weight", g.hidden);
        layer.query_norm = norm(name + "attn_q_norm.weight", g.width);
        layer.key_norm = norm(name + "attn_k_norm.weight", g.width);
        layer.context_key_norm = norm(name + "attn_k_ctx_norm.weight", g.width);
        layer.ffn_norm = norm(name + "ffn_norm.weight", g.hidden);
        check_matrix(name + "attn_q.weight", g.heads * g.width, g.hidden);
        for (const auto role : {"attn_k.weight", "attn_v.weight", "attn_k_ctx.weight", "attn_v_ctx.weight"})
            check_matrix(name + role, g.kv_heads * g.width, g.hidden);
        check_matrix(name + "attn_output.weight", g.hidden, g.heads * g.width);
        const auto get = [&](const char* role) { return canonical(name + role); };
        layer.qkv = loader.group({get("attn_q.weight"), get("attn_k.weight"), get("attn_v.weight")}, 3, nullptr, true);
        layer.context_kv = loader.group({get("attn_k_ctx.weight"), get("attn_v_ctx.weight")}, 2, nullptr, true);
        layer.output = loader.weight(get("attn_output.weight"));
        layer.down = loader.weight(get("ffn_down.weight"));
        layer.gate_up = loader.gate_up({get("ffn_gate.weight"), get("ffn_up.weight")}, layer.down, 2, true);
    }
    return draft;
}
} // namespace tyloi::models::inkling2
