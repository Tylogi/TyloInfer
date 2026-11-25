#include "config.h"
#include "dfly2.h"
#include "load.h"

#include "components/error.h"
#include "engine/backends/cpu/ops/attention/qsa_indexer.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/backends/cuda/kernels/ffn/independent_hc.h"
#include "engine/backends/cuda/kernels/hy4_flash/attention.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/attention/launch.h"
#include "engine/backends/cuda/ops/attention/kv/quantization.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/backends/cuda/ops/rope/rope.h"
#include "engine/models/causal_model.h"
#include "engine/models/common/load.h"
#include "engine/models/deepseek_v41/hash.h"
#include "engine/models/source/model.h"
#include "engine/generation/prefill/budget.h"
#include "engine/state/kv/offload.h"
#include "engine/weights/loader.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace tyloi::models::hy4_flash {
namespace {

namespace gpu = tyloi::cuda;
namespace kernels = tyloi::cuda::hy4_flash;
using Hash = tyloi::models::deepseek_v41::EngramHashState;
using HashBatch = tyloi::models::deepseek_v41::EngramHashBatch;

struct Route {
    DenseTensor function, scale, base;
};

struct Engram {
    int slot = -1;
    Tensor projection;
    DenseTensor lookup_norm, bias, gamma, gate, scale, unit;
};

struct Block {
    enum Attention { full, sliding, indexed };
    Attention attention = full;
    std::int64_t heads;
    Route attention_route, ffn_route;
    DenseTensor attention_norm, attention_output_norm, ffn_norm, ffn_output_norm, q_norm, kv_norm;
    DenseTensor key_b, value_b, sinks;
    Tensor q_a, q_b, kv_a, gate, output;
    Tensor index_q, index_k, index_score;
    std::vector<Tensor> index_pool;
    DenseTensor index_key_norm, index_bias, index_pool_norm;
    Ffn ffn;
    Engram engram;
    bool retain_selection = false;
};

struct Layer {
    DenseTensor kv, records, pending_values, pending_logits;
    DenseTensor selection;
    std::vector<state::KvOffloadSequence> sequences;
};

struct Verification {
    struct Layer {
        DenseTensor pending_values, pending_logits;
        DenseTensor values, logits, selections;
    };
    std::int64_t start = 0;
    DenseTensor positions;
    std::vector<Layer> layers;
};

struct Model;

struct Request final : State {
    explicit Request(const Model&);
    void preallocate() override;
    BatchGrowth preallocate_growth() const override;
    BatchGrowth growth(const Input&, const ForwardOptions&) const override;
    BatchGrowth growth_rows(std::int64_t count, std::int64_t tokens, std::int64_t reserve) const;
    void reset(std::int64_t count) override;
    bool speculating() const noexcept override { return verification.has_value(); }
    bool retains_partial_prefix(std::int64_t) const noexcept override { return speculating(); }
    void commit_speculative() override;
    void rollback_speculative(std::int64_t drafts) override;
    Dfly2::History gather(std::int64_t kv, std::int64_t index, std::int64_t position, std::int64_t recent) const;
    std::int64_t position() const noexcept override { return cursor; }
    void advance(std::int64_t count) noexcept override { cursor += count; }
    void set_position_delta(std::int64_t delta) noexcept override { position_delta = delta; }
    std::vector<Tensor> storage() const override;
    std::vector<Tensor*> graph_state() override { return {}; }
    bool supports_text_session_state() const override { return true; }
    bool supports_host_text_session_state() const noexcept override { return true; }
    bool supports_paged_text_session_state() const override { return false; }
    TextSessionState capture_text_session_state(const std::vector<std::int64_t>&) const override;
    std::unique_ptr<Restore> prepare_restore(const TextSessionState&, const Mtp*) override;
    tyloi::engine::Metrics metrics() const override;

    const Model& model;
    std::vector<Layer> layers;
    std::optional<Hash> hash;
    std::optional<Verification> verification;
    std::int64_t cursor = 0, batch = 0, position_delta = 0;
};

struct Model final : CausalModel {
    Config config;
    Device device;
    ModelGraph graph;
    RopeCache rope, sliding_rope;
    Tensor embed, head;
    DenseTensor output_norm;
    Route output_route;
    std::vector<Block> blocks;
    std::shared_ptr<const Hash::Parameters> engram_parameters;
    ModelSource::TensorBatchReader read_engram;
    std::unique_ptr<Dfly2> draft;
    std::shared_ptr<gpu::PackedKvAllocation> packed_kv;
    std::shared_ptr<state::KvOffloadStore> legacy_offload;
    int latent_bits = 8;

    const auto& metadata() const { return config.metadata; }
    Info info() const override {
        auto result = model_info(metadata());
        result.decode_graph = false;
        result.predictor_graph = draft != nullptr;
        result.streamed_kv = true;
        return result;
    }
    MfqModelCapabilities capabilities() const override {
        return {graph.architecture, true, false, false, false, false, false, draft != nullptr, "model"};
    }
    tyloi::engine::Metrics metrics() const override {
        return {{"kv_memory_supported", 1.0}, {"kv_quantization_supported", 1.0},
            {"kv_quantization_bits", offload() ? double(latent_bits) : 0.0},
            {"vision_available", 0.0}, {"mtp_available", double(draft != nullptr)}};
    }
    const std::shared_ptr<state::KvOffloadStore>& offload() const {
        return packed_kv ? packed_kv->offload : legacy_offload;
    }
    bool offloaded(const Block& block) const { return block.attention != Block::sliding && bool(offload()); }
    bool host_indexer() const { return packed_kv && packed_kv->host_indexer; }
    TensorOptions index_options() const {
        return TensorOptions{}.device(host_indexer() ? Device{kCPU, 0} : device).dtype(kInt16).pinned_memory(host_indexer());
    }
    std::int64_t stored_width() const {
        return gpu::cuda_kv_packed_width(int(config.kv_rank), latent_bits) +
            gpu::cuda_kv_packed_width(int(metadata().rotary_dim), latent_bits);
    }
    DenseTensor encode_kv(const DenseTensor& rows) const {
        return gpu::cuda_kv_encode_latent(rows, int(config.kv_rank), int(metadata().rotary_dim), latent_bits);
    }
    DenseTensor decode_kv(const DenseTensor& rows) const {
        return gpu::cuda_kv_decode_latent(rows, int(config.kv_rank), int(metadata().rotary_dim), latent_bits);
    }
    state::KvOffloadSequence sequence() const {
        return {offload(), stored_width(), config.group_size, kInt32};
    }
    std::unique_ptr<State> make_state() const override { return std::make_unique<Request>(*this); }
    Mtp* predictor() const noexcept override { return draft.get(); }
    bool supports_speculation() const override { return draft != nullptr; }
    StepSequence<Prepared> prepare(const std::vector<std::int64_t>&, const MfqMultimodalInput&, State&) const override {
        throw std::invalid_argument("Hy4 supports text input only");
    }
    Tensor embedding(const Tensor& ids, int) const override { return ops::embedding(ids, embed); }
    Tensor normalize(const Tensor& hidden, std::int64_t, std::int64_t) const override;
    Tensor softcap(const Tensor& scores) const override { return scores; }
    Tensor logits(const Tensor& hidden, bool, LogitPrecision) const override {
        return ops::slice(ops::project(hidden, head), -1, 0, metadata().vocab_size);
    }
    Tensor forward(Input, State&, const ForwardOptions&) const override;
    std::unique_ptr<Batch> make_batch(const BatchConfig&) const override;
};

std::int64_t round_capacity(std::int64_t rows, std::int64_t limit, std::int64_t chunk) {
    return std::min(limit, (rows - 1) / chunk * chunk + chunk);
}

std::int64_t kv_capacity(const Model& model, const Block& block, std::int64_t cursor,
        std::int64_t tokens, std::int64_t reserve) {
    const auto limit = model.metadata().max_position_embeddings;
    if (block.attention == Block::sliding) return std::min(limit, model.config.window + tokens - 1);
    return round_capacity(std::min(limit, std::max(cursor + tokens, reserve)), limit, 1024);
}

std::int64_t index_capacity(const Config& config, std::int64_t planned) {
    const auto group = config.group_size;
    return round_capacity((planned + group - 1) / group,
        (config.metadata.max_position_embeddings + group - 1) / group, 256);
}

std::int64_t latent_width(const Config& config) { return config.kv_rank + config.metadata.rotary_dim; }

void grow(DenseTensor& storage, std::int64_t batch, std::int64_t wanted, std::int64_t width,
        TensorOptions options, std::int64_t current, std::int64_t window = 0) {
    if (storage.defined() && storage.size(1) >= wanted) return;
    const gpu::ResidentAllocationScope resident;
    auto grown = gpu::empty({batch, wanted, width}, options);
    if (storage.defined() && current > 0) {
        if (window > 0) {
            const auto ids = gpu::arange(std::max(std::int64_t{0}, current - window + 1), current, options.dtype(kInt64));
            grown.index_copy_(1, gpu::remainder(ids, wanted),
                storage.index_select(1, gpu::remainder(ids, storage.size(1))));
        } else {
            const auto length = std::min(current, storage.size(1));
            grown.narrow(1, 0, length).copy_(storage.narrow(1, 0, length));
        }
    }
    storage = std::move(grown);
}

void grow_index(Layer& layer, const Model& model, std::int64_t batch, std::int64_t capacity,
        std::int64_t existing) {
    if (model.host_indexer() && existing && layer.records.defined() && layer.records.size(1) < capacity)
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
    grow(layer.records, batch, capacity, model.config.index_width + 2, model.index_options(), existing);
}

Request::Request(const Model& owner) : model(owner), layers(owner.blocks.size()) {
    if (owner.engram_parameters) hash.emplace(owner.engram_parameters);
    if (owner.draft) predictor = owner.draft->bind([this](auto kv, auto index, auto position, auto recent) {
        return gather(kv, index, position, recent);
    });
}

void Request::reset(std::int64_t count) {
    if (count <= 0 || count > 65535) throw std::invalid_argument("invalid Hy4 batch");
    if (count != batch) for (auto& layer : layers) layer = {};
    else for (auto& layer : layers) for (auto& sequence : layer.sequences) sequence.reset();
    if (hash) hash->reset(int(count));
    verification.reset();
    cursor = position_delta = 0;
    batch = count;
}

void Request::commit_speculative() {
    if (!verification) throw std::logic_error("Hy4 verification is not active");
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& journal = verification->layers[i];
        if (journal.selections.defined()) layers[i].selection =
            journal.selections.narrow(1, journal.selections.size(1) - 1, 1).contiguous().clone();
    }
    if (hash) hash->commit_speculative();
    verification.reset();
}

void Request::rollback_speculative(std::int64_t drafts) {
    if (!verification || drafts < 0 || drafts >= cursor - verification->start)
        throw std::invalid_argument("invalid Hy4 accepted draft boundary");
    const auto kept = drafts + 1;
    const auto pos = verification->start + kept;
    const auto& config = model.config;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        auto& layer = layers[i];
        const auto& journal = verification->layers[i];
        for (auto& sequence : layer.sequences) sequence.truncate(pos);
        if (journal.selections.defined())
            layer.selection = journal.selections.narrow(1, kept - 1, 1).contiguous().clone();
        if (pos % config.group_size == 0 || !journal.values.defined()) continue;
        layer.pending_values.copy_(journal.pending_values);
        layer.pending_logits.copy_(journal.pending_logits);
        // Completed IndexPool records remain valid. Reconstruct only the pending tail.
        const auto tail = verification->positions.narrow(0, 0, kept);
        (void)kernels::index_pool_append(journal.values.narrow(1, 0, kept).contiguous(),
            journal.logits.narrow(1, 0, kept).contiguous(), tail,
            layer.pending_values, layer.pending_logits, model.blocks[i].index_bias, model.blocks[i].index_pool_norm,
            model.rope.cos, model.rope.sin, int(layer.records.size(1)), float(config.metadata.rms_norm_eps));
    }
    if (hash) hash->rollback_speculative(pos);
    cursor = pos;
    verification.reset();
}

Dfly2::History Request::gather(std::int64_t kv_index, std::int64_t index_layer, std::int64_t position,
        std::int64_t recent) const {
    if (position != cursor || position <= 0 || batch != 1 || verification)
        throw std::invalid_argument("DFly2 target history is not committed at the draft boundary");
    const auto& layer = layers.at(kv_index);
    const auto& cache = layer.kv;
    const auto& selection = layers.at(index_layer).selection;
    if (!selection.defined())
        throw std::invalid_argument("DFly2 target Key/Value history is unavailable");
    const auto first_recent = std::max(std::int64_t{0}, position - recent);
    const auto slots = selection.reshape({-1}).to(kInt64);
    const auto valid = (slots >= 0.0) & (slots < double(first_recent));
    if (!layer.sequences.empty()) {
        const auto& sequence = layer.sequences.front();
        if (layer.sequences.size() != 1 || sequence.position() != position)
            throw std::invalid_argument("DFly2 streamed Key/Value history is unavailable");
        auto selected = gpu::where(valid, slots, -1).to(kInt32);
        if (position > first_recent)
            selected = gpu::cat({selected, gpu::arange(first_recent, position, selected.options())}, 0);
        auto [rows, picked] = sequence.gather_selected(selected.unsqueeze(0),
            reinterpret_cast<std::uintptr_t>(mfq_current_cuda_stream()), latent_width(model.config) * sizeof(std::uint16_t));
        return {model.decode_kv(rows.dense()).unsqueeze(0), picked.dense()};
    }
    if (!cache.defined() || cache.size(1) < position)
        throw std::invalid_argument("DFly2 target Key/Value history is unavailable");
    const auto safe = gpu::where(valid, slots, 0.0);
    auto values = cache.index_select(1, safe);
    const auto count = slots.size(0);
    auto indices = gpu::where(valid, gpu::arange(count, slots.options()), -1).to(kInt32).unsqueeze(0);
    if (const auto length = position - first_recent; length > 0) {
        values = gpu::cat({values, cache.narrow(1, first_recent, length)}, 1);
        indices = gpu::cat({indices, gpu::arange(count, count + length, indices.options()).unsqueeze(0)}, 1);
    }
    return {std::move(values), std::move(indices)};
}

BatchGrowth Request::growth(const Input& input, const ForwardOptions& options) const {
    const auto [count, tokens] = input.shape();
    auto required = growth_rows(count, tokens, options.kv_capacity);
    if (input.confirmed)
        for (const auto& layer : layers)
            if (layer.pending_values.defined()) required.front().second += layer.pending_values.nbytes() + layer.pending_logits.nbytes();
    return required;
}

BatchGrowth Request::growth_rows(std::int64_t count, std::int64_t tokens, std::int64_t reserve) const {
    const auto& config = model.config;
    if (count <= 0 || tokens <= 0 || (cursor && count != batch) || tokens > model.metadata().max_position_embeddings - cursor)
        throw std::invalid_argument("Hy4 state exceeds context or differs from input");
    const auto planned = std::min(model.metadata().max_position_embeddings, std::max(cursor + tokens, reserve));
    std::size_t bytes = 0, index_bytes = 0;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& block = model.blocks[i];
        const auto& layer = layers[i];
        const auto kv = kv_capacity(model, block, cursor, tokens, planned);
        if (!model.offloaded(block) && (batch != count || !layer.kv.defined() || layer.kv.size(1) < kv))
            bytes += std::size_t(count) * kv * latent_width(config) * sizeof(std::uint16_t);
        if (block.attention != Block::indexed) continue;
        const auto records = index_capacity(config, planned);
        if (batch != count || !layer.records.defined() || layer.records.size(1) < records)
            index_bytes += std::size_t(count) * records * (config.index_width + 2) * sizeof(std::int16_t);
        if (batch != count || !layer.pending_values.defined())
            bytes += std::size_t(count) * 2 * config.group_size * config.index_width * sizeof(float);
    }
    if (model.host_indexer()) return {{model.device, bytes}, {Device{kCPU, 0}, index_bytes}};
    return {{model.device, bytes + index_bytes}};
}

BatchGrowth Request::preallocate_growth() const {
    // Indexed and full cache rows can be reserved before the first token.
    const auto& config = model.config;
    const auto count = batch ? batch : 1;
    const auto limit = model.metadata().max_position_embeddings;
    std::size_t bytes = 0, index_bytes = 0;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& block = model.blocks[i];
        const auto& layer = layers[i];
        const auto wanted = block.attention == Block::sliding ? std::min(limit, config.window) : limit;
        if (!model.offloaded(block) && (!layer.kv.defined() || layer.kv.size(1) < wanted))
            bytes += std::size_t(count) * wanted * latent_width(config) * sizeof(std::uint16_t);
        const auto records = index_capacity(config, limit);
        if (block.attention == Block::indexed && (!layer.records.defined() || layer.records.size(1) < records))
            index_bytes += std::size_t(count) * records * (config.index_width + 2) * sizeof(std::int16_t);
    }
    if (model.host_indexer()) return {{model.device, bytes}, {Device{kCPU, 0}, index_bytes}};
    return {{model.device, bytes + index_bytes}};
}

void Request::preallocate() {
    if (cursor) throw std::logic_error("Hy4 preallocation requires an idle state");
    if (!batch) reset(1);
    const auto& config = model.config;
    const auto limit = model.metadata().max_position_embeddings;
    const auto options = TensorOptions{}.device(model.device);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& block = model.blocks[i];
        auto& layer = layers[i];
        if (!model.offloaded(block))
            grow(layer.kv, batch, block.attention == Block::sliding ? std::min(limit, config.window) : limit,
                latent_width(config), options.dtype(kFloat16), 0);
        if (block.attention == Block::indexed)
            grow_index(layer, model, batch, index_capacity(config, limit), 0);
    }
}

std::vector<Tensor> layer_storage(const std::vector<Layer>& layers) {
    std::vector<Tensor> roots;
    for (const auto& layer : layers)
        for (const auto* storage : {&layer.kv, &layer.records, &layer.pending_values, &layer.pending_logits, &layer.selection})
            if (storage->defined()) roots.emplace_back(*storage);
    return roots;
}

std::vector<Tensor> Request::storage() const {
    auto roots = layer_storage(layers);
    if (verification) {
        roots.emplace_back(verification->positions);
        for (const auto& layer : verification->layers)
            for (const auto* storage : {&layer.pending_values, &layer.pending_logits, &layer.values, &layer.logits, &layer.selections})
                if (storage->defined()) roots.emplace_back(*storage);
    }
    return roots;
}

TextSessionState Request::capture_text_session_state(const std::vector<std::int64_t>& tokens) const {
    if (batch != 1 || cursor <= 0 || verification || tokens.size() != std::size_t(cursor))
        throw std::invalid_argument("Hy4 session requires a committed text sequence");
    TextSessionState result;
    result.tokens = tokens;
    result.cache_pos = cursor;
    result.decode_position_delta = position_delta;
    Snapshot saved;
    saved.layers.reserve(layers.size());
    const auto host = [&](const DenseTensor& value) -> Tensor {
        DenseTensor copied;
        if (value.is_cpu()) {
            copied = gpu::empty(value.sizes(), value.options().pinned_memory(false));
            copied.copy_(value);
        } else copied = value.contiguous().to(Device{kCPU});
        result.bytes += copied.nbytes();
        return copied;
    };
    if (model.host_indexer()) TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = layers[i];
        const auto& block = model.blocks[i];
        auto& state = saved.layers.emplace_back();
        if (model.offloaded(block)) {
            if (layer.sequences.size() != 1 || layer.sequences.front().position() != cursor)
                throw std::invalid_argument("Hy4 session requires a committed streamed sequence");
            state.kv_capacity = cursor;
            state.kv_bits = model.latent_bits;
            state.backing = layer.sequences.front().bookmark();
            state.kv = ops::reshape(layer.sequences.front().range_host(0, cursor), {1, cursor, model.stored_width()});
            result.bytes += state.kv.nbytes();
        } else {
            state.kv_capacity = layer.kv.size(1);
            state.kv = host(layer.kv.narrow(1, 0, block.attention == Block::sliding ? state.kv_capacity : cursor));
        }
        if (block.attention == Block::indexed) {
            state.index_capacity = layer.records.size(1);
            if (const auto records = cursor / model.config.group_size; records > 0)
                state.records = host(layer.records.narrow(1, 0, records));
            state.pending_values = host(layer.pending_values);
            state.pending_logits = host(layer.pending_logits);
        }
        if (layer.selection.defined()) state.selection = host(layer.selection);
    }
    if (hash) {
        saved.engram_context = hash->snapshot().context;
        result.bytes += saved.engram_context.size() * sizeof(std::int64_t);
    }
    result.payload = std::move(saved);
    return result;
}

class SessionRestore final : public Restore {
public:
    SessionRestore(Request& request, const TextSessionState& snapshot)
        : request_(request), saved_(snapshot), next_(request.layers.size()) {
        const auto* payload = std::get_if<Snapshot>(&saved_.payload);
        const auto& model = request.model;
        const auto& config = model.config;
        const auto& meta = config.metadata;
        const auto position = saved_.cache_pos;
        if (!payload || position <= 0 || position > meta.max_position_embeddings ||
                saved_.tokens.size() != std::size_t(position) || payload->layers.size() != next_.size())
            throw std::invalid_argument("invalid Hy4 snapshot");
        for (std::size_t i = 0; i < next_.size(); ++i) {
            const auto& layer = payload->layers[i];
            const auto& weights = model.blocks[i];
            const auto length = weights.attention == Block::sliding ? layer.kv_capacity : position;
            const auto streamed = model.offloaded(weights);
            const auto width = streamed ? model.stored_width() : latent_width(config);
            const auto dtype = streamed ? kInt32 : kFloat16;
            if (layer.kv_capacity < length || layer.kv_capacity > meta.max_position_embeddings ||
                    layer.kv_capacity < std::min(position, weights.attention == Block::sliding ? config.window : position) ||
                    layer.kv_bits != (streamed ? model.latent_bits : 0) || !compatible(layer.kv, dtype, length, width))
                throw std::invalid_argument("invalid Hy4 session KV layout");
            if (weights.attention == Block::indexed) {
                const auto count = position / config.group_size;
                if (layer.index_capacity < count || layer.index_capacity > index_capacity(config, meta.max_position_embeddings) ||
                        (count ? !compatible(layer.records, kInt16, count, config.index_width + 2) : bool(layer.records)) ||
                        !compatible(layer.pending_values, kFloat32, config.group_size, config.index_width) ||
                        !compatible(layer.pending_logits, kFloat32, config.group_size, config.index_width))
                    throw std::invalid_argument("invalid Hy4 session IndexPool layout");
            } else if (layer.records || layer.pending_values || layer.pending_logits || layer.index_capacity) {
                throw std::invalid_argument("unexpected Hy4 session IndexPool state");
            }
            if (bool(layer.selection) != weights.retain_selection || (layer.selection &&
                    (!compatible(layer.selection, kInt32, 1, layer.selection.size(-1)) ||
                     layer.selection.size(-1) > config.index_budget)))
                throw std::invalid_argument("invalid Hy4 session expert draft selection");
        }
        if (request.hash) {
            hash_.emplace(model.engram_parameters);
            hash_->restore({1, position, payload->engram_context});
        } else if (!payload->engram_context.empty()) {
            throw std::invalid_argument("unexpected Hy4 Engram session state");
        }
    }

    BatchGrowth growth() const override {
        const auto& config = request_.model.config;
        std::size_t bytes = 0, index_bytes = 0;
        for (const auto& layer : std::get<Snapshot>(saved_.payload).layers) {
            if (!layer.kv_bits) bytes += std::size_t(layer.kv_capacity) * latent_width(config) * sizeof(std::uint16_t);
            index_bytes += std::size_t(layer.index_capacity) * (config.index_width + 2) * sizeof(std::int16_t);
            for (const auto* tensor : {&layer.pending_values, &layer.pending_logits, &layer.selection})
                if (*tensor) bytes += tensor->nbytes();
        }
        if (request_.model.host_indexer()) return {{request_.model.device, bytes}, {Device{kCPU, 0}, index_bytes}};
        return {{request_.model.device, bytes + index_bytes}};
    }

    void stage() override {
        const auto device = request_.model.device;
        const auto& config = request_.model.config;
        const auto& saved = std::get<Snapshot>(saved_.payload);
        const gpu::ResidentAllocationScope resident;
        const auto transfer = [](const Tensor& value, std::int64_t capacity, std::int64_t width, TensorOptions options) {
            if (!capacity) return DenseTensor{};
            auto target = gpu::empty({1, capacity, width}, options);
            if (value) ops::copy_into(target.narrow(1, 0, value.size(1)), value);
            return target;
        };
        for (std::size_t i = 0; i < next_.size(); ++i) {
            const auto& source = saved.layers[i];
            auto& target = next_[i];
            if (source.kv_bits) {
                target.sequences.push_back(request_.model.sequence());
                target.sequences.front().restore_host(
                    ops::reshape(source.kv, {saved_.cache_pos, request_.model.stored_width()}), source.backing);
            } else {
                target.kv = transfer(source.kv, source.kv_capacity, latent_width(config), TensorOptions{}.device(device).dtype(kFloat16));
            }
            target.records = transfer(source.records, source.index_capacity, config.index_width + 2, request_.model.index_options());
            if (source.pending_values) target.pending_values = source.pending_values.dense().to(device);
            if (source.pending_logits) target.pending_logits = source.pending_logits.dense().to(device);
            if (source.selection) target.selection = source.selection.dense().to(device);
        }
    }

    std::vector<Tensor> storage() const override { return layer_storage(next_); }
    void publish() noexcept override {
        request_.layers = std::move(next_);
        request_.cursor = saved_.cache_pos;
        request_.position_delta = saved_.decode_position_delta;
        request_.batch = 1;
        request_.hash = std::move(hash_);
        request_.verification.reset();
    }

private:
    static bool compatible(const Tensor& tensor, ScalarType type, std::int64_t rows, std::int64_t width) {
        return tensor && tensor.device().is_cpu() && tensor.is_contiguous() && tensor.dim() == 3 &&
            tensor.scalar_type() == type && tensor.size(0) == 1 && tensor.size(1) == rows && tensor.size(2) == width;
    }
    Request& request_;
    TextSessionState saved_;
    std::vector<Layer> next_;
    std::optional<Hash> hash_;
};

std::unique_ptr<Restore> Request::prepare_restore(const TextSessionState& saved, const Mtp*) {
    return std::make_unique<SessionRestore>(*this, saved);
}

tyloi::engine::Metrics Request::metrics() const {
    std::size_t kv = 0, records = 0, packed = 0, host_index = 0;
    for (const auto& layer : layers) {
        if (layer.kv.defined()) kv += layer.kv.nbytes();
        for (const auto& sequence : layer.sequences)
            packed += std::size_t(sequence.position()) * model.stored_width() * sizeof(std::int32_t);
        if (layer.records.defined() && layer.records.is_cpu()) host_index += layer.records.nbytes();
        for (const auto* tensor : {&layer.records, &layer.pending_values, &layer.pending_logits})
            if (tensor->defined()) records += tensor->nbytes();
    }
    return {{"kv_cache_bytes", double(kv + records + packed)}, {"indexer_cache_bytes", double(records)},
        {"kv_indexer_ram_bytes", double(host_index)}, {"kv_indexer_vram_bytes", double(records - host_index)},
        {"kv_cache_contexts", double(cursor > 0)}};
}

DenseTensor rotary(const DenseTensor& value, const DenseTensor& positions, const RopeCache& rope) {
    return dsv4_tail_rope_cuda(value.transpose(1, 2), positions, rope.cos, rope.sin, rope.rotary_dim);
}

DenseTensor select_groups_on_host(const DenseTensor& records, const DenseTensor& query, const DenseTensor& learned,
        const DenseTensor& positions, const Config& config, std::int64_t choices) {
    const auto stream = mfq_current_cuda_stream();
    const auto host = TensorOptions{}.device(kCPU).pinned_memory(true);
    const auto query_rows = query.contiguous(), weights = learned.contiguous(), offsets = positions.contiguous();
    auto q = gpu::empty(query_rows.sizes(), host.dtype(kFloat32));
    auto w = gpu::empty(weights.sizes(), host.dtype(kFloat32));
    auto p = gpu::empty(offsets.sizes(), host.dtype(kInt64));
    for (const auto& [dst, src] : {std::pair{&q, &query_rows}, std::pair{&w, &weights}, std::pair{&p, &offsets}})
        TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(dst->data_ptr(), src->data_ptr(), dst->nbytes(), cudaMemcpyDeviceToHost, stream));
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto batch = q.size(0), tokens = q.size(1), heads = q.size(2), width = q.size(3), pools = records.size(1);
    auto selected = gpu::empty({batch, tokens, choices}, host.dtype(kInt32));
    for (int64_t i = 0; i < batch; ++i) {
        const auto* keys = records.data_ptr<std::int16_t>() + i * pools * (width + 2);
        const auto* at = p.data_ptr<std::int64_t>() + (p.dim() == 2 ? i * tokens : 0);
        for (int64_t first = 0; first < tokens; first += 16) {
            const auto row = i * tokens + first;
            cpu::weighted_indexer_topk(q.data_ptr<float>() + row * heads * width, w.data_ptr<float>() + row * heads,
                at + first, int(std::min<int64_t>(tokens - first, 16)), int(heads), int(width), keys, int(pools),
                int(config.group_size), config.keep_tail, int(choices), mfq_get_num_threads(),
                selected.data_ptr<std::int32_t>() + row * choices);
        }
    }
    return selected.to(query.device());
}

DenseTensor select_groups(Layer& state, const Block& weights, const Model& model, const DenseTensor& input,
        const DenseTensor& low_query, const DenseTensor& cache_positions, const DenseTensor& positions,
        std::int64_t start, std::int64_t planned, Verification::Layer* journal) {
    const auto& config = model.config;
    const auto batch = input.size(0), tokens = input.size(1), width = config.index_width, group = config.group_size;
    const auto options = input.options().dtype(kFloat32);
    grow_index(state, model, batch, index_capacity(config, planned), start / group);
    const auto capacity = state.records.size(1);
    if (!state.pending_values.defined()) {
        const gpu::ResidentAllocationScope resident;
        state.pending_values = gpu::zeros({batch, group, width}, options);
        state.pending_logits = gpu::zeros({batch, group, width}, options);
    }
    const auto encoded = rms_norm_cuda(gpu::ops::project(input, weights.index_k).contiguous(), weights.index_key_norm,
        config.metadata.rms_norm_eps);
    const auto pool = gpu::ops::project_group(encoded, weights.index_pool);
    const auto values = pool[0].to(kFloat32).contiguous(), logits = pool[1].to(kFloat32).contiguous();
    if (journal) *journal = {state.pending_values.clone(), state.pending_logits.clone(), values, logits};
    const auto complete = kernels::index_pool_append(values, logits,
        cache_positions, state.pending_values, state.pending_logits, weights.index_bias, weights.index_pool_norm,
        model.rope.cos, model.rope.sin, int(capacity), float(config.metadata.rms_norm_eps));
    const auto stream = mfq_current_cuda_stream();
    void* records_device = state.records.data_ptr();
    if (model.host_indexer())
        TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&records_device, state.records.data_ptr(), 0));
    TYLOINFER_CUDA_CHECK(static_cast<cudaError_t>(tyloinfer::qsa::indexer_affine16_pack_at(
        complete.keys.data_ptr(), false, width, static_cast<std::int16_t*>(records_device), complete.record_positions.data_ptr(),
        true, int(complete.record_positions.numel()), int(width), int(batch * capacity), stream)));
    if (start + tokens <= config.index_budget) return {};
    const auto heads = config.index_heads;
    const auto query = rotary(gpu::ops::project(low_query, weights.index_q).to(kFloat32).reshape({batch, tokens, heads, width}),
        positions, model.rope).transpose(1, 2);
    const auto learned = gpu::ops::project(input, weights.index_score).to(kFloat32);
    const auto choices = std::min(capacity, config.index_budget / group - int(config.keep_tail));
    auto score_records = state.records;
    auto score_workspace = gpu::options::workspace_reserve_bytes() / 2;
    if (model.host_indexer()) {
        auto context = gpu::default_context(model.device.index);
        const auto active = std::min(capacity, (start + tokens) / group);
        const auto bytes = std::size_t(active * (width + 2)) * sizeof(std::int16_t);
        const auto minimum_scores = std::size_t(active) * sizeof(float) +
            tyloinfer::qsa::indexer_affine16_score_scratch(1, int(heads), int(width));
        const auto available = context->available_memory();
        DenseTensor staged;
        if (tokens > 8 && active >= choices &&
                context->workspace_allocations_fit({bytes * std::size_t(batch), minimum_scores * std::size_t(batch)}, available, stream)) {
            try {
                staged = gpu::empty({batch, active, width + 2}, options.dtype(kInt16));
            } catch (const MfqResourceExhausted&) {
                (void)cudaGetLastError();
            }
        }
        if (!staged.defined()) return select_groups_on_host(state.records, query, learned, cache_positions, config, choices);
        const auto pitch = std::size_t(capacity * (width + 2)) * sizeof(std::int16_t);
        TYLOINFER_CUDA_CHECK(cudaMemcpy2DAsync(staged.data_ptr(), bytes, state.records.data_ptr(), pitch,
            bytes, batch, cudaMemcpyHostToDevice, stream));
        score_records = std::move(staged);
        score_workspace = std::min(score_workspace,
            engine::prefill_budget_add(context->available_memory(), context->workspace_available()));
    }
    const auto score_capacity = score_records.size(1);
    const auto expanded_positions = cache_positions.reshape({1, tokens}).expand({batch, tokens});
    // Keep the score tensor bounded as the prompt or cached history grows.
    const auto row_bytes = std::size_t(score_capacity) * sizeof(float) + tyloinfer::qsa::indexer_affine16_score_scratch(1, int(heads), int(width));
    const auto tile = std::clamp<std::int64_t>(score_workspace / row_bytes / batch, 1, tokens);
    const auto bytes = tyloinfer::qsa::indexer_affine16_score_scratch(int(batch * tile), int(heads), int(width));
    auto scratch = gpu::empty({int64_t(bytes)}, options.dtype(kUInt8));
    auto score_buffer = gpu::empty({1, batch * tile, score_capacity}, options);
    DenseTensor groups;
    if (tile < tokens) groups = gpu::empty({batch, tokens, choices}, options.dtype(kInt32));
    for (std::int64_t first = 0; first < tokens; first += tile) {
        const auto count = std::min(tokens - first, tile);
        const auto at = expanded_positions.narrow(1, first, count).contiguous();
        const auto queries = query.narrow(1, first, count).contiguous();
        const auto scores = learned.narrow(1, first, count).contiguous();
        auto output = score_buffer.narrow(1, 0, batch * count);
        TYLOINFER_CUDA_CHECK(static_cast<cudaError_t>(tyloinfer::qsa::index_pool_affine16_scores(
            queries.data_ptr<float>(), score_records.data_ptr<int16_t>(), scores.data_ptr<float>(), at.data_ptr<int64_t>(),
            output.data_ptr<float>(), int(count), int(heads), int(width), int(score_capacity), int(group), config.keep_tail,
            stream, scratch.data_ptr(), bytes, int(batch))));
        auto selected = mfq_qwen4_exp::live_topk_blocks(output, at.reshape({batch * count}), group, choices)
            .to(kInt32).reshape({batch, count, choices});
        if (!groups.defined()) return selected;
        groups.narrow(1, first, count).copy_(selected);
    }
    return groups;
}

struct AttentionProjection {
    DenseTensor query_a, query_b, kv, gate;

    AttentionProjection row(std::int64_t index) const {
        return {query_a.narrow(0, index, 1), query_b.narrow(0, index, 1),
            kv.narrow(0, index, 1), gate.narrow(0, index, 1)};
    }
};

AttentionProjection project_attention(const DenseTensor& input, const Block& weights, double epsilon) {
    const std::array shared{weights.q_a, weights.kv_a, weights.gate};
    auto projected = gpu::ops::project_group(input, shared);
    auto latent = rms_norm_cuda(projected[0].contiguous(), weights.q_norm, epsilon);
    auto query = gpu::ops::project(latent, weights.q_b).to(kFloat32);
    return {std::move(latent), std::move(query), projected[1].to(kFloat32), gpu::sigmoid(projected[2])};
}

DenseTensor streamed_attention(Layer& layer, const Model& model, const Block& block,
        const DenseTensor& queries, const DenseTensor& rows, const DenseTensor& selection,
        std::int64_t start, double scale) {
    auto& sequences = layer.sequences;
    const auto batch = rows.size(0);
    if (sequences.empty())
        for (int64_t i = 0; i < batch; ++i) sequences.push_back(model.sequence());
    if (sequences.size() != std::size_t(batch)) throw std::logic_error("invalid streamed KV batch");
    const auto encoded = model.encode_kv(rows);
    for (int64_t i = 0; i < batch; ++i) {
        auto& part = sequences.at(i);
        if (part.position() > start) part.truncate(start);
        if (part.position() != start) throw std::logic_error("streamed KV append is not contiguous");
        part.append(encoded.select(0, i));
    }
    if (!start)
        return kernels::selected_attention(queries, rows, selection, block.sinks, model.config.kv_rank, scale);

    std::vector<DenseTensor> outputs;
    outputs.reserve(batch);
    const auto stream = reinterpret_cast<std::uintptr_t>(mfq_current_cuda_stream());
    for (int64_t i = 0; i < batch; ++i) {
        std::vector<DenseTensor> windows;
        const auto q = queries.narrow(0, i, 1);
        sequences[i].gather_selected_windows(selection.narrow(0, i, 1), stream,
            latent_width(model.config) * sizeof(std::uint16_t), [&](Tensor packed, Tensor selected, int64_t first) {
                auto compact = model.decode_kv(packed.dense()).unsqueeze(0);
                auto query = q.narrow(2, first, selected.size(1)).contiguous();
                windows.push_back(kernels::selected_attention(query, compact, selected.dense(),
                    block.sinks, model.config.kv_rank, scale));
            });
        outputs.push_back(windows.size() == 1 ? std::move(windows.front()) : gpu::cat(windows, 1));
    }
    return outputs.size() == 1 ? std::move(outputs.front()) : gpu::cat(outputs, 0);
}

DenseTensor attend(Layer& state, const Block& weights, const Model& model, const DenseTensor& input,
        const AttentionProjection& projection,
        const DenseTensor& cache_positions, const DenseTensor& positions, std::int64_t start, std::int64_t reserve,
        Verification::Layer* journal) {
    const auto& config = model.config;
    const auto& meta = config.metadata;
    const auto batch = input.size(0), tokens = input.size(1), heads = weights.heads;
    const auto sliding = weights.attention == Block::sliding;
    const auto& rope = sliding ? model.sliding_rope : model.rope;
    const auto epsilon = meta.rms_norm_eps;
    const auto query = projection.query_b.reshape({batch, tokens, heads, meta.head_dim});
    const auto plain = meta.head_dim - meta.rotary_dim;
    const auto q_rope = rotary(query.narrow(3, plain, meta.rotary_dim).contiguous(), positions, rope);
    const auto q_plain = query.narrow(3, 0, plain).transpose(1, 2).to(weights.key_b.scalar_type());
    const auto& packed = projection.kv;
    const auto k = rms_norm_cuda(packed.narrow(2, 0, config.kv_rank).contiguous(), weights.kv_norm, epsilon);
    const auto k_rope = rotary(packed.narrow(2, config.kv_rank, meta.rotary_dim).contiguous().unsqueeze(2), positions, rope).squeeze(1);
    const auto rows = gpu::cat({k, k_rope}, -1).to(kFloat16).contiguous();
    const bool stream = model.offloaded(weights);
    if (!stream) {
        const auto wanted = kv_capacity(model, weights, start, tokens, reserve);
        grow(state.kv, batch, wanted, latent_width(config), rows.options(), start, sliding ? config.window : 0);
        const auto slots = sliding ? gpu::remainder(cache_positions, state.kv.size(1)) : cache_positions;
        state.kv.index_copy_(1, slots, rows);
    }
    const auto groups = weights.attention == Block::indexed ? select_groups(state, weights, model, input, projection.query_a,
        cache_positions, positions, start, std::min(meta.max_position_embeddings, std::max(start + tokens, reserve)), journal) : DenseTensor{};
    const auto q = gpu::cat({gpu::matmul(q_plain, weights.key_b.transpose(1, 2)).to(kFloat32), q_rope}, -1).contiguous();
    DenseTensor selection;
    const auto window = sliding ? std::min(config.window, start + tokens) : start + tokens;
    const auto scale = 1.0 / std::sqrt(double(meta.head_dim));
    auto result = [&] {
        if (!stream)
            return kernels::latent_attention(q, state.kv, groups, cache_positions, weights.sinks, config.group_size,
                window, sliding, config.keep_tail, config.kv_rank, scale, weights.retain_selection ? &selection : nullptr);
        selection = kernels::latent_indices(q, groups, cache_positions, config.group_size, window, 0, config.keep_tail);
        return streamed_attention(state, model, weights, q, rows, selection, start, scale);
    }();
    if (weights.retain_selection && selection.defined()) {
        if (journal) journal->selections = std::move(selection);
        else state.selection = selection.narrow(1, tokens - 1, 1).contiguous().clone();
    }
    result = gpu::matmul(result.transpose(1, 2).to(weights.value_b.scalar_type()), weights.value_b.transpose(1, 2))
        .transpose(1, 2).reshape({batch, tokens, heads * config.value_head_dim});
    return result * projection.gate;
}

auto mix(const Model& model, const DenseTensor& input, const Route& route) {
    const auto& config = model.config;
    return gpu::independent_hc_prepare(input, route.function, route.scale, route.base,
        float(config.metadata.rms_norm_eps), float(config.metadata.hc_eps), float(config.hc_magnitude));
}

Tensor Model::normalize(const Tensor& hidden, std::int64_t, std::int64_t) const {
    return rms_norm_cuda(mix(*this, hidden.dense(), output_route).branch, output_norm, metadata().rms_norm_eps);
}

DenseTensor engram(const Model& model, const Engram& weights, const HashBatch& hashes, DenseTensor streams) {
    const auto& config = *model.config.engram;
    const auto batch = streams.size(0), tokens = streams.size(1), channels = streams.size(2), hidden = streams.size(3);
    const auto* ids = hashes.layer_data(weights.slot);
    const auto count = std::size_t(batch * tokens) * hashes.columns;
    const auto width = std::size_t(config.row_width);
    if (count > std::numeric_limits<std::size_t>::max() / width)
        throw std::overflow_error("Hy4 Engram packet is too large");
    std::vector<std::byte> packed(count * width);
    std::vector<ReadSpan> spans;
    spans.reserve(count);
    std::vector<std::size_t> source_rows(batch > 1 ? count : 0);
    std::unordered_map<std::int64_t, std::size_t> first_rows;
    if (!source_rows.empty()) first_rows.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (ids[i] < 0) continue;
        if (!source_rows.empty()) {
            // A duplicate can reuse the decoded row of its first occurrence.
            const auto [entry, first] = first_rows.try_emplace(ids[i], i);
            source_rows[i] = entry->second;
            if (!first) continue;
        }
        spans.push_back({std::uint64_t(ids[i]) * width, packed.data() + i * width, width});
    }
    if (!spans.empty()) model.read_engram(spans);
    static const auto e4m3 = [] {
        std::array<float, 256> values{};
        for (int i = 0; i < 256; ++i) {
            const auto exponent = (i >> 3) & 15, fraction = i & 7;
            const auto value = (i & 127) == 127 ? std::numeric_limits<float>::quiet_NaN() :
                exponent ? std::ldexp(1.f + fraction / 8.f, exponent - 7) : std::ldexp(float(fraction), -9);
            values[i] = std::copysign(value, i & 128 ? -1.f : 1.f);
        }
        return values;
    }();
    const auto host = TensorOptions{}.device(kCPU).dtype(kFloat32).pinned_memory(true);
    auto rows = gpu::empty({batch, tokens, hashes.columns, config.row_width}, host);
    auto* values = rows.data_ptr<float>();
    const auto decode = [](std::byte value) { return e4m3[std::to_integer<unsigned>(value)]; };
    if (source_rows.empty()) {
        std::transform(packed.begin(), packed.end(), values, decode);
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            auto* destination = values + i * width;
            if (ids[i] >= 0 && source_rows[i] != i) {
                std::copy_n(values + source_rows[i] * width, width, destination);
            } else {
                std::transform(packed.data() + i * width, packed.data() + (i + 1) * width, destination, decode);
            }
        }
    }
    auto valid = gpu::empty({batch, tokens, 1, 1}, host);
    for (std::size_t i = 0; i < std::size_t(batch * tokens); ++i)
        valid.data_ptr<float>()[i] = ids[i * hashes.columns] >= 0 ? 1.f : 0.f;
    constexpr double epsilon = 1e-6;
    rows = rows.to(model.device);
    const auto normalized = rows * gpu::rsqrt(gpu::sum(rows * rows, -1, true) / rows.size(-1) + epsilon) * weights.lookup_norm;
    const auto projected = gpu::ops::project(normalized.reshape({batch, tokens, -1}), weights.projection).to(kFloat32)
        .reshape({batch, tokens, channels + 1, hidden}) + weights.bias;
    const auto keys = projected.narrow(2, 0, channels).contiguous();
    const auto signal = rms_norm_cuda(projected.narrow(2, channels, 1).contiguous(), weights.gamma, epsilon);
    const auto dot = gpu::sum(rms_norm_cuda(streams, weights.unit, epsilon) *
        rms_norm_cuda(keys, weights.unit, epsilon) * weights.gate, -1, true) / std::sqrt(double(hidden));
    const auto magnitude = gpu::sqrt(gpu::clamp_min(dot.abs(), epsilon));
    const auto sign = (dot >= 0.0).to(kFloat32) * 2.0 - 1.0;
    const auto scale = gpu::sigmoid(magnitude * sign) + weights.scale;
    return streams + (signal * scale * valid.to(model.device)).to(streams.scalar_type());
}

struct Lane {
    Request* state;
    DenseTensor cache_positions, rope_positions;
};

Tensor run_layers(const Model& model, DenseTensor streams, const Tensor& ids,
        std::span<const Lane> lanes, const std::optional<HashBatch>& hashes, const ForwardOptions& options) {
    const auto batch = streams.size(0), tokens = streams.size(1), hidden = streams.size(3);
    const auto epsilon = model.metadata().rms_norm_eps;
    for (std::size_t i = 0; i < model.blocks.size(); ++i) {
        const auto& block = model.blocks[i];
        if (block.engram.slot >= 0) streams = engram(model, block.engram, *hashes, std::move(streams));
        const auto attention_mix = mix(model, streams, block.attention_route);
        const auto attention_in = rms_norm_cuda(attention_mix.branch, block.attention_norm, epsilon);
        const auto projection = project_attention(attention_in, block, epsilon);
        DenseTensor attention;
        if (lanes.size() == 1) {
            const auto& lane = lanes.front();
            auto* journal = lane.state->verification ? &lane.state->verification->layers.at(i) : nullptr;
            attention = attend(lane.state->layers[i], block, model, attention_in, projection,
                lane.cache_positions, lane.rope_positions, lane.state->cursor, options.kv_capacity, journal);
        } else {
            std::vector<DenseTensor> rows;
            rows.reserve(lanes.size());
            for (std::size_t j = 0; j < lanes.size(); ++j) {
                const auto& lane = lanes[j];
                rows.push_back(attend(lane.state->layers[i], block, model, attention_in.narrow(0, j, 1),
                    projection.row(j), lane.cache_positions, lane.rope_positions, lane.state->cursor, options.kv_capacity, nullptr));
            }
            attention = gpu::cat(rows, 0);
        }
        attention = rms_norm_cuda(gpu::ops::project(attention, block.output).contiguous(), block.attention_output_norm, epsilon);
        streams = gpu::independent_hc_merge(streams, attention.to(streams.scalar_type()).contiguous(), attention_mix.post);
        const auto ffn_mix = mix(model, streams, block.ffn_route);
        const auto row = rms_norm_cuda(ffn_mix.branch, block.ffn_norm, epsilon);
        const auto flat = row.reshape({batch * tokens, hidden});
        const auto projected = std::visit([&](const auto& ffn) {
            using Kind = std::decay_t<decltype(ffn)>;
            if constexpr (std::is_same_v<Kind, Moe>) return moe(ffn, flat, options.serial_experts, ids);
            else return mlp(ffn, flat);
        }, block.ffn).dense().reshape(row.sizes());
        const auto ffn = rms_norm_cuda(projected.contiguous(), block.ffn_output_norm, epsilon);
        streams = gpu::independent_hc_merge(streams, ffn.to(streams.scalar_type()).contiguous(), ffn_mix.post);
    }
    return model.normalize(streams, batch, tokens);
}

Tensor Model::forward(Input input, State& state, const ForwardOptions& options) const {
    auto* request = dynamic_cast<Request*>(&state);
    if (!request || &request->model != this) throw std::invalid_argument("Hy4 state belongs to another model");
    const auto [batch, tokens] = input.shape();
    const auto cursor = request->cursor, hidden = metadata().hidden_size;
    if ((input.confirmed && (!draft || input.confirmed != 1 || !cursor || batch != 1 || tokens <= 1 || input.positions)) ||
            request->verification || input.suffix || input.lengths || input.cache_positions || input.image_mask ||
            input.bidirectional_prefix || (cursor && batch != request->batch) ||
            tokens > metadata().max_position_embeddings - cursor)
        throw std::invalid_argument("unsupported Hy4 forward geometry");
    if (!cursor) request->reset(batch);
    const auto positions = gpu::arange(cursor, cursor + tokens, TensorOptions{}.device(device).dtype(kInt64));
    const auto rope_positions = input.positions ? input.positions.dense().to(device, kInt64).reshape({tokens}).contiguous()
        : (request->position_delta ? positions + request->position_delta : positions);
    if (input.confirmed) {
        request->verification = Verification{cursor, positions, std::vector<Verification::Layer>(blocks.size())};
        if (request->hash) request->hash->begin_speculative();
    }
    const auto ids = input.ids ? ops::reshape(input.ids, {batch, tokens}) : Tensor{};
    auto streams = (input.embeddings ? input.embeddings : embedding(ops::copy(ids, device), options.primary)).dense().to(kFloat16)
        .unsqueeze(2).expand({batch, tokens, metadata().hc_mult, hidden}).contiguous();
    std::optional<HashBatch> hashes;
    if (request->hash) {
        if (!ids) throw std::invalid_argument("Hy4 Engram requires token IDs");
        const auto host = (input.host_ids ? input.host_ids : ids).dense().to(Device{kCPU}, kInt64).contiguous();
        hashes = request->hash->forward(host.data_ptr<int64_t>(), int(batch), int(tokens), cursor);
    }
    const Lane lane{request, positions, rope_positions};
    auto result = run_layers(*this, std::move(streams), ids, std::span{&lane, 1}, hashes, options);
    if (input.raw_hidden) *input.raw_hidden = result;
    if (!input.positions || input.advance) request->advance(tokens);
    return result;
}

class ContinuousBatch final : public Batch {
    struct Row final : BatchState {
        explicit Row(const ContinuousBatch& owner) : request(owner.model_), owner(owner) {}
        State* target() noexcept override { return &request; }
        std::int64_t position() const override { return request.position(); }
        std::vector<Tensor> storage() const override { return request.storage(); }
        std::size_t resident_bytes() const override {
            std::vector<std::shared_ptr<TensorStorage>> handles;
            for (const auto& tensor : storage()) {
                const auto more = tensor.backings();
                handles.insert(handles.end(), more.begin(), more.end());
            }
            return backing_bytes(handles);
        }
        BatchGrowth initial_growth_bytes() const override {
            return owner.config_.preallocate ? request.preallocate_growth() : BatchGrowth{};
        }
        void initialize() override {
            request.reset(1);
            if (owner.config_.preallocate) request.preallocate();
        }
        BatchGrowth prefill_growth_bytes(std::int64_t tokens) const override {
            return request.growth_rows(1, tokens, owner.config_.forward.kv_capacity);
        }

        Request request;
        const ContinuousBatch& owner;
    };

    Row& row(BatchState* state) const {
        auto* candidate = dynamic_cast<Row*>(state);
        if (!candidate || &candidate->owner != this) throw std::invalid_argument("Hy4 row belongs to another batch");
        return *candidate;
    }

public:
    ContinuousBatch(const Model& model, const BatchConfig& config) : model_(model), config_(config) {
        if (!config.slots || config.cpu_offload)
            throw std::invalid_argument("invalid Hy4 continuous batching configuration");
    }

    std::unique_ptr<BatchState> make_state(std::int64_t tokens) override {
        if (tokens <= 0 || tokens > model_.metadata().max_position_embeddings)
            throw std::invalid_argument("invalid Hy4 batch prompt length");
        return std::make_unique<Row>(*this);
    }
    bool supports_sessions() const noexcept override { return true; }
    std::size_t prefill_row_bytes() const override { return model_.info().prefill_row_bytes; }
    StepSequence<std::vector<Decoded>> prefill(std::vector<BatchState*> states, std::vector<Tensor> ids) override {
        if (states.empty() || states.size() != ids.size()) throw std::invalid_argument("invalid Hy4 batch prompt");
        std::vector<Decoded> result;
        result.reserve(states.size());
        for (std::size_t i = 0; i < states.size(); ++i) {
            Input input;
            input.ids = std::move(ids[i]);
            const auto hidden = model_.forward(std::move(input), row(states[i]).request, config_.forward);
            result.push_back({.hidden = ops::slice(hidden, 1, hidden.size(1)-1, hidden.size(1))});
        }
        co_yield std::move(result);
    }

    Tensor decode(std::span<const BatchRow> rows, Tensor ids, const Tensor& host_ids) override {
        const auto [batch, tokens] = Input{.ids = ids}.shape();
        if (tokens != 1) throw std::invalid_argument("Hy4 batch decode requires one token per active row");
        const auto device = model_.device;
        const auto positions = TensorOptions{}.device(device).dtype(kInt64);
        std::vector<Lane> lanes;
        lanes.reserve(batch);
        for (const auto& item : rows) if (item.eligible) {
            auto& request = row(item.state).request;
            if (request.position() != item.position || request.batch != 1)
                throw std::invalid_argument("Hy4 batch decode row has a different position");
            const auto slot = gpu::full({1}, request.cursor, positions);
            lanes.push_back({&request, slot, request.position_delta ? slot + request.position_delta : slot});
        }
        if (lanes.size() != std::size_t(batch)) throw std::invalid_argument("Hy4 active row count check failed");
        std::optional<HashBatch> hashes;
        if (model_.engram_parameters) {
            const auto host = (host_ids ? host_ids : ids).dense().to(Device{kCPU}, kInt64).contiguous();
            for (std::int64_t i = 0; i < batch; ++i) {
                const auto item = lanes[i].state->hash->forward(host.data_ptr<int64_t>() + i, 1, 1,
                    lanes[i].state->position());
                if (!hashes) {
                    hashes.emplace(HashBatch{int(batch), 1, item.layers, item.columns});
                    hashes->values.resize(std::size_t(batch) * item.layers * item.columns);
                }
                for (int layer = 0; layer < item.layers; ++layer)
                    std::copy_n(item.layer_data(layer), item.columns,
                        hashes->values.data() + (std::size_t(layer) * batch + i) * item.columns);
            }
        }
        const auto hidden = model_.metadata().hidden_size;
        auto streams = model_.embedding(ids, config_.forward.primary).dense().to(kFloat16).unsqueeze(2)
            .expand({batch, 1, model_.metadata().hc_mult, hidden}).contiguous();
        auto result = run_layers(model_, std::move(streams), ids, lanes, hashes, config_.forward);
        for (const auto& lane : lanes) lane.state->advance(1);
        return ops::reshape(model_.logits(result, true, LogitPrecision::model), {batch, -1});
    }

    StepSequence<std::unique_ptr<Plan>> plan(std::span<const BatchRow>, bool) override { co_return; }
    StepSequence<std::optional<Tensor>> capture(std::span<const BatchRow>, const Tensor&, bool, const Plan&) override { co_return; }
    void clear() override {}
    tyloi::engine::Metrics metrics() const override { return {}; }

private:
    const Model& model_;
    BatchConfig config_;
};

std::unique_ptr<Batch> Model::make_batch(const BatchConfig& config) const {
    return std::make_unique<ContinuousBatch>(*this, config);
}

Route load_route(const weights::Loader& loader, const std::string& prefix) {
    return {loader.tensor(prefix + "function").dense(), loader.tensor(prefix + "scale").dense(),
        loader.tensor(prefix + "base").dense()};
}

Block load_layer(const Model& model, const weights::Loader& loader, int index) {
    const auto& config = model.config;
    const auto& type = config.metadata.layer_types.at(index);
    Block block;
    if (type == "sliding_attention") block.attention = Block::sliding;
    else if (type == "index_pool_attention") block.attention = Block::indexed;
    else if (type != "full_attention") throw std::invalid_argument("unknown Hy4 attention type");
    block.heads = config.heads.at(index);
    const auto root = "model.block." + std::to_string(index) + ".";
    const auto a = root + "attention.", m = root + "mlp.";
    const auto dense = [&](const std::string& name) { return loader.tensor(name).dense().contiguous(); };
    block.attention_route = load_route(loader, a + "mhc.pre.");
    block.ffn_route = load_route(loader, m + "mhc.pre.");
    block.attention_norm = dense(a + "norm.weight");
    block.attention_output_norm = dense(a + "output_norm.weight");
    block.ffn_norm = dense(m + "norm.weight");
    block.ffn_output_norm = dense(m + "output_norm.weight");
    block.q_a = loader.weight(a + "query_a.weight");
    block.q_b = loader.weight(a + "query_b.weight");
    block.q_norm = dense(a + "query_a_norm.weight");
    block.kv_a = loader.weight(a + "key_value_a.weight");
    block.kv_norm = dense(a + "key_value_norm.weight");
    block.key_b = loader.native(a + "key_b.weight").dense();
    block.value_b = loader.native(a + "value_b.weight").dense();
    block.gate = loader.weight(a + "gate.weight");
    block.output = loader.weight(a + "output.weight");
    block.sinks = dense(a + "sink");
    if (block.attention == Block::indexed) {
        const auto ix = a + "indexer.";
        block.index_q = loader.weight(ix + "query.weight");
        block.index_k = loader.weight(ix + "key.weight");
        block.index_score = loader.weight(ix + "score.weight");
        block.index_key_norm = dense(ix + "key_norm.weight");
        block.index_bias = dense(ix + "pool.position_bias");
        block.index_pool_norm = dense(ix + "pool.norm.weight");
        block.index_pool = loader.group({ix + "pool.value.weight", ix + "pool.gate.weight"});
    }
    if (index < config.dense_layers) {
        TransformerWeightLoader weights{loader};
        ModelConfig shape;
        shape.hidden_size = config.metadata.hidden_size;
        shape.intermediate_size = config.dense_width;
        block.ffn = load_dense_ffn(weights, shape, m);
    } else {
        auto moe = ::load_moe_weights(loader, m, {.layer = index});
        moe.routing = config.routing;
        moe.top_k = config.expert_top_k;
        moe.swiglu_limit = config.swiglu_limit.at(index);
        block.ffn = std::move(moe);
    }
    if (config.engram) {
        const auto& layers = config.engram->layers;
        const auto layer = std::find(layers.begin(), layers.end(), index);
        if (layer != layers.end()) {
            const auto prefix = root + "associative_memory.";
            auto& engram = block.engram;
            engram.slot = int(layer - layers.begin());
            engram.projection = loader.weight(prefix + "projection.weight");
            engram.bias = dense(prefix + "projection.bias");
            engram.lookup_norm = dense(prefix + "lookup_norm.weight");
            engram.gate = dense(prefix + "gate.weight");
            engram.scale = dense(prefix + "hc_scale.weight");
            engram.gamma = dense(prefix + "output_norm.weight");
            engram.unit = gpu::ones({config.metadata.hidden_size}, engram.gamma.options());
        }
    }
    return block;
}

void load_engram(Model& model, const ModelSource& source, const EngramConfig& config) {
    constexpr auto name = "model.associative_memory.embedding.weight";
    const auto* table = source.find_tensor(name);
    if (!table || !table->shape || table->shape->size() != 2 || table->shape->at(0) <= 0 ||
            table->shape->at(1) != config.row_width || table->nbytes % std::uint64_t(config.row_width) ||
            table->nbytes / std::uint64_t(config.row_width) != std::uint64_t(table->shape->at(0)))
        throw std::invalid_argument("Hy4 FP8 Engram table has an incompatible shape");
    model.read_engram = source.mapped_tensor_batch_reader(name);
    if (!model.read_engram) model.read_engram = source.tensor_batch_reader(name);
    if (!model.read_engram) throw std::invalid_argument("Hy4 Engram requires row-addressable weights");
    auto parameters = std::make_shared<Hash::Parameters>();
    parameters->vocabulary = int(config.remap.size());
    parameters->max_ngram_size = int(config.ngram);
    parameters->heads = int(config.heads);
    parameters->pad_id = config.remap.at(config.pad);
    parameters->layer_ids = config.layers;
    parameters->table_rows.assign(config.layers.size(), table->shape->at(0));
    parameters->primes.assign(config.vocab_sizes.begin(), config.vocab_sizes.end());
    parameters->offsets.assign(config.offsets.begin(), config.offsets.end());
    parameters->multipliers.assign(config.multipliers.begin(), config.multipliers.end());
    parameters->unsigned_modulo = true;
    for (const auto id : config.remap) {
        if (id < -1 || id >= parameters->vocabulary) throw std::invalid_argument("invalid Hy4 Engram token mapping");
        parameters->token_map.push_back(int(id));
    }
    for (std::size_t i = 0; i < config.offsets.size(); ++i)
        if (config.offsets[i] + config.vocab_sizes[i] > std::uint64_t(table->shape->at(0)))
            throw std::invalid_argument("Hy4 Engram bucket exceeds the table");
    model.engram_parameters = std::move(parameters);
}

void configure_kv(Model& model, bool packed_requested) {
    const auto& config = model.config;
    const auto maximum = model.metadata().max_position_embeddings;
    if (maximum <= 0) throw std::invalid_argument("invalid Hy4 context");
    const auto multiply = [](std::size_t count, std::size_t bytes) {
        if (bytes && count > std::numeric_limits<std::size_t>::max() / bytes)
            throw std::overflow_error("Hy4 cache geometry exceeds the address space");
        return count * bytes;
    };
    const auto raw = multiply(latent_width(config), sizeof(std::uint16_t));
    const auto packed = multiply(model.stored_width(), sizeof(std::int32_t));
    const auto grouped = index_capacity(config, maximum);
    auto layout = gpu::PackedKvLayout{.device = model.device, .maximum = maximum, .packed_requested = packed_requested};
    const auto add = [](std::size_t& sum, std::size_t bytes) { sum = engine::prefill_budget_add(sum, bytes); };
    const auto index_row = multiply(config.index_width + 2, sizeof(std::int16_t));
    std::int64_t max_selected = 0;
    for (const auto& block : model.blocks) {
        if (block.attention == Block::sliding) {
            add(layout.fixed_device_bytes, multiply(std::min(maximum, config.window), raw));
            continue;
        }
        add(layout.resident_bytes, multiply(maximum, raw));
        add(layout.packed_bytes, multiply(maximum, packed));
        if (block.attention == Block::indexed) {
            add(layout.index_bytes, multiply(grouped, index_row));
            add(layout.fixed_device_bytes, multiply(config.group_size, multiply(config.index_width, 2 * sizeof(float))));
        }
        max_selected = std::max(max_selected,
            block.attention == Block::indexed ? std::min(maximum, config.index_budget) : maximum);
    }
    if (!layout.resident_bytes) {
        if (packed_requested) throw std::invalid_argument("packed latent KV requires at least one non-sliding attention layer");
        return;
    }
    auto& executor = gpu::Executor::current();
    if (model.draft)
        max_selected = std::min(maximum, max_selected + std::min(model.draft->recent_window(), maximum - max_selected));
    const auto gather_rows = std::bit_ceil(std::size_t(max_selected));
    if (gather_rows > std::size_t(std::numeric_limits<std::int64_t>::max()))
        throw std::overflow_error("Hy4 KV gather exceeds the address space");
    layout.staging_bytes = std::max({std::size_t(4096), multiply(config.group_size, multiply(2, packed)),
        engine::prefill_budget_add(state::KvOffloadStore::gather_layout(gather_rows, model.stored_width(), kInt32).gpu_bytes(),
            multiply(gather_rows, raw))});
    layout.block_bytes = multiply(config.group_size, packed);
    if (auto memory = executor.kv_memory()) {
        model.packed_kv = memory->add_packed(layout);
    } else {
        model.legacy_offload = executor.kv_offload();
        if (model.legacy_offload && model.legacy_offload->config().buffer_bytes / 2 < multiply(config.group_size, packed))
            throw std::invalid_argument("kv_memory_insufficient: streamed KV budget cannot stage one latent block");
    }
}

} // namespace

void load(std::unique_ptr<CausalModel>& owner, std::shared_ptr<const ModelSource> source,
        std::string_view definition, const weights::Loader& loader, LayerPlacementConfig& placement,
        const LoadOptions& options) {
    validate_model_source(*source);
    auto model = std::make_unique<Model>();
    model->graph = graph(*source);
    model->config = Config::from_json(definition);
    model->device = loader.placement.target;
    auto& config = model->config;
    auto& meta = config.metadata;
    if (model->graph.backbone != meta.model_type || model->graph.topology.text_layers != meta.num_hidden_layers)
        throw std::invalid_argument("Hy4 model graph and config differ");
    if (!model->device.is_cuda() || placement.enabled() || loader.placement.tensor.enabled() ||
            options.gpu_layers >= 0 || !options.cpu_offload_layers.empty())
        throw std::invalid_argument("Hy4 requires one CUDA device for dense computation");
    if (options.kv_quantization.enabled()) model->latent_bits = options.kv_quantization.key_bits();
    if (options.context > meta.max_position_embeddings) throw std::invalid_argument("--ctx-size exceeds the Hy4 context");
    if (options.context > 0) meta.max_position_embeddings = options.context;
    placement.prepare(meta.num_hidden_layers);
    model->rope = RopeCache(meta.max_position_embeddings, meta.rotary_dim, meta.rope_base, 0, -1, model->device);
    model->sliding_rope = RopeCache(meta.max_position_embeddings, meta.rotary_dim, config.sliding_rope_base, 0, -1, model->device);
    const auto independent_output = !meta.tie_word_embeddings && loader.has("model.output.weight");
    model->embed = loader.embedding("model.token_embedding.weight", independent_output);
    model->head = independent_output ? loader.weight("model.output.weight") : model->embed;
    model->output_norm = loader.tensor("model.output_norm.weight").dense();
    model->output_route = load_route(loader, "model.mhc.pre.");
    if (config.engram) load_engram(*model, *source, *config.engram);
    model->blocks.reserve(meta.num_hidden_layers);
    for (int index = 0; index < meta.num_hidden_layers; ++index) model->blocks.push_back(load_layer(*model, loader, index));
    if (options.optional_components && !options.dflash2_draft_path.empty()) {
        model->draft = load_dfly2(*model, config, model->rope, *source, loader,
            std::filesystem::u8path(options.dflash2_draft_path));
        for (const auto layer : model->draft->index_layers()) model->blocks.at(layer).retain_selection = true;
    }
    configure_kv(*model, options.kv_quantization.enabled());
    owner = std::move(model);
}

} // namespace tyloi::models::hy4_flash
