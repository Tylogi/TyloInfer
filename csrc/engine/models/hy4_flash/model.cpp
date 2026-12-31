#include "config.h"
#include "dfly2.h"
#include "load.h"

#include "engine/error.h"
#if TYLOINFER_HAS_CUDA
#include "engine/ops/host_attention.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/backends/cuda/kernels/ffn/independent_hc.h"
#include "engine/backends/cuda/kernels/hy4_flash/attention.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/executor/graph/decode.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/attention/launch.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/attention/kv/quantization.h"
#include "engine/backends/cuda/ops/attention/kv/storage.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/backends/cuda/ops/rope/rope.h"

#endif
#include "engine/models/causal_model.h"
#include "engine/models/common/load.h"
#include "engine/models/deepseek_v41/hash.h"
#include "engine/models/source/model.h"
#include "engine/generation/prefill/budget.h"
#include "engine/io/path.h"
#include "engine/state/kv/offload.h"
#include "engine/state/kv/ring.h"
#include "engine/weights/loader.h"
#include "engine/weights/moe/spec.h"
#include "engine/weights/tables/rows.h"
#include "engine/ops/latent.h"
#include "engine/ops/independent_hc.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <tuple>

namespace tyloi::models::hy4_flash {
namespace {

#if TYLOINFER_HAS_CUDA
namespace gpu = tyloi::cuda;
namespace kernels = tyloi::cuda::hy4_flash;
#endif

tensor::ScalarType stream_type(tensor::Device device) {
    return device.is_metal() ? tensor::kBFloat16 : tensor::kFloat16;
}
tensor::Tensor norm(const tensor::Tensor& input, const tensor::Tensor& weight, double epsilon) {
    return ops::rms_norm(input, weight, epsilon, 0, input.device().is_metal() ? input.scalar_type() : tensor::kFloat32);
}
bool recording() {
#if TYLOINFER_HAS_CUDA
    return gpu::DecodeWindow::recording();
#else
    return false;
#endif
}
using Hash = tyloi::models::deepseek_v41::EngramHashState;
using HashBatch = tyloi::models::deepseek_v41::EngramHashBatch;

using Route = std::unique_ptr<ops::IndependentHc>;

struct Engram {
    int slot = -1;
    tensor::Tensor projection;
    tensor::Tensor lookup_norm, bias, gamma, gate, scale, unit;
};

struct Block {
    enum Attention { full, sliding, indexed };
    Attention attention = full;
    std::int64_t heads;
    Route attention_route, ffn_route;
    tensor::Tensor attention_norm, attention_output_norm, ffn_norm, ffn_output_norm, q_norm, kv_norm;
    tensor::Tensor key_b, value_b, sinks;
    tensor::Tensor q_a, q_b, kv_a, gate, output;
    tensor::Tensor index_q, index_k, index_score;
    std::vector<tensor::Tensor> index_pool;
    tensor::Tensor index_key_norm, index_bias, index_pool_norm;
    Ffn ffn;
    Engram engram;
    bool retain_selection = false;
};

struct Layer {
    tensor::Tensor kv, records, pending_values, pending_logits;
    tensor::Tensor selection;
    std::vector<state::KvOffloadSequence> sequences;
};

struct Verification {
    struct Layer {
        tensor::Tensor pending_values, pending_logits;
        tensor::Tensor values, logits, selections;
    };
    std::int64_t start = 0;
    tensor::Tensor positions;
    std::vector<Layer> layers;
};

struct Model;
class ContinuousBatch;

struct Request final : State {
    explicit Request(const Model&);
    std::unique_ptr<MtpState> make_predictor(const Mtp&) override;
    void preallocate() override;
    BatchGrowth preallocate_growth() const override;
    BatchGrowth growth(const Input&, const ForwardOptions&) const override;
    BatchGrowth growth_rows(std::int64_t count, std::int64_t tokens, std::int64_t reserve) const;
    void reset(std::int64_t count) override;
    void release_graphs() override;
    bool speculating() const noexcept override { return verification.has_value(); }
    bool retains_partial_prefix(std::int64_t) const noexcept override { return speculating(); }
    void commit_speculative() override;
    void rollback_speculative(std::int64_t drafts) override;
    Dfly2::History gather(std::int64_t kv, std::int64_t index, std::int64_t position, std::int64_t recent) const;
    std::int64_t position() const noexcept override { return cursor; }
    void advance(std::int64_t count) noexcept override { cursor += count; }
    void set_position_delta(std::int64_t delta) noexcept override { position_delta = delta; }
    std::vector<tensor::Tensor> storage() const override;
    std::vector<tensor::Tensor*> graph_state() override { return {}; }
    bool supports_text_session_state() const override { return true; }
    bool supports_host_text_session_state() const noexcept override { return true; }
    bool supports_paged_text_session_state() const override { return true; }
    std::string session_cache_key() const override;
    TextSessionState capture_text_session_state(const std::vector<std::int64_t>&) const override;
    std::unique_ptr<Restore> prepare_restore(const TextSessionState&, const Mtp*) override;
    tyloi::engine::Metrics metrics() const override;

    const Model& model;
    std::vector<Layer> layers;
    std::optional<Hash> hash;
    std::optional<Verification> verification;
    std::shared_ptr<ContinuousBatch> decode_graphs;
    std::int64_t cursor = 0, batch = 0, position_delta = 0;
};

struct Model final : CausalModel {
    Config config;
    tensor::Device device;
    ModelGraph graph;
    ops::RopeTable rope, sliding_rope;
    tensor::Tensor embed, head;
    tensor::Tensor output_norm;
    Route output_route;
    std::vector<Block> blocks;
    std::shared_ptr<const Hash::Parameters> engram_parameters;
    ModelSource::TensorBatchReader read_engram;
    bool parallel_engram_reads = false;
    std::unique_ptr<Dfly2> draft;
#if TYLOINFER_HAS_CUDA
    std::shared_ptr<gpu::PackedKvAllocation> packed_kv;
#endif

    std::shared_ptr<state::KvOffloadStore> legacy_offload;
    int latent_bits = 8;

    const auto& metadata() const { return config.metadata; }
    Info info() const override {
        auto result = model_info(metadata());
        result.decode_graph = device.is_cuda() && !host_indexer();
        result.graph = GraphOwner::model;
        result.batch_graph_weights = GraphWeights::native;
        result.batch_decode_graph = device.is_cuda();
        result.predictor_graph = device.is_cuda() && draft != nullptr;
        result.streamed_kv = device.is_cuda();
        return result;
    }
    ModelCapabilities capabilities() const override {
        return {graph.architecture, true, false, false, false, false, false, draft != nullptr, "model"};
    }
    tyloi::engine::Metrics metrics() const override {
        return {{"kv_memory_supported", 1.0},
                {"kv_quantization_supported", double(device.is_cuda())},
                {"kv_quantization_bits", offload() ? double(latent_bits) : 0.0},
                {"vision_available", 0.0},
                {"mtp_available", double(draft != nullptr)}};
    }
    const std::shared_ptr<state::KvOffloadStore>& offload() const {
#if TYLOINFER_HAS_CUDA
        return packed_kv ? packed_kv->offload : legacy_offload;
#else
        return legacy_offload;
#endif
    }
    bool offloaded(const Block& block) const { return block.attention != Block::sliding && bool(offload()); }
    bool host_indexer() const {
#if TYLOINFER_HAS_CUDA
        return packed_kv && packed_kv->host_indexer;
#else
        return false;
#endif
    }
    tensor::TensorOptions index_options() const {
        return tensor::TensorOptions{}
            .device(host_indexer() ? tensor::Device{tensor::kCPU, 0} : device)
            .dtype(ops::pool_record_type())
            .pinned_memory(host_indexer());
    }
#if TYLOINFER_HAS_CUDA
    std::int64_t stored_width() const {
        return gpu::cuda_kv_packed_width(int(config.kv_rank), latent_bits) +
               gpu::cuda_kv_packed_width(int(metadata().rotary_dim), latent_bits);
    }
    tensor::Tensor encode_kv(const tensor::Tensor& rows) const {
        return gpu::cuda_kv_encode_latent(rows.dense(), int(config.kv_rank), int(metadata().rotary_dim), latent_bits);
    }
    tensor::Tensor decode_kv(const tensor::Tensor& rows, const tensor::Tensor& lengths = {}) const {
        return gpu::cuda_kv_decode_latent(rows.dense(), int(config.kv_rank), int(metadata().rotary_dim), latent_bits,
                                          lengths ? lengths.dense() : tensor::DenseTensor{});
    }

#else
    std::int64_t stored_width() const { return config.kv_rank + metadata().rotary_dim; }
    tensor::Tensor encode_kv(const tensor::Tensor& rows) const { return rows; }
    tensor::Tensor decode_kv(const tensor::Tensor& rows, const tensor::Tensor& = {}) const { return rows; }

#endif
    state::KvOffloadSequence sequence() const { return {offload(), stored_width(), config.group_size, tensor::kInt32}; }
    std::unique_ptr<State> make_state() const override { return std::make_unique<Request>(*this); }
    Mtp* predictor() const noexcept override { return draft.get(); }
    bool supports_speculation() const override { return draft != nullptr; }
    StepSequence<Prepared> prepare(const std::vector<std::int64_t>&, const engine::MultimodalInput&,
                                   State&) const override {
        throw std::invalid_argument("Hy4 supports text input only");
    }
    tensor::Tensor embedding(const tensor::Tensor& ids, int) const override { return ops::embedding(ids, embed); }
    tensor::Tensor normalize(const tensor::Tensor& hidden, std::int64_t, std::int64_t) const override;
    tensor::Tensor softcap(const tensor::Tensor& scores) const override { return scores; }
    tensor::Tensor logits(const tensor::Tensor& hidden, bool, LogitPrecision) const override {
        return ops::slice(ops::project(hidden, head), -1, 0, metadata().vocab_size);
    }
    tensor::Tensor forward(Input, State&, const ForwardOptions&) const override;
    StepSequence<Decoded> decode(Input, State&, const ForwardOptions&, const DecodeOptions&) const override;
    StepSequence<tensor::Tensor> forward_pass(Input, State&, const ForwardOptions&, bool layer_boundaries,
                                              RouteRows = {}) const;
    std::unique_ptr<Batch> make_batch(const BatchConfig&) const override;
};

std::int64_t kv_capacity(const Model& model, const Block& block, std::int64_t cursor, std::int64_t tokens,
                         std::int64_t reserve) {
    return state::kv_pass_capacity(cursor, tokens, reserve, model.metadata().max_position_embeddings,
                                   block.attention == Block::sliding ? model.config.window : 0);
}

std::int64_t index_capacity(const Config& config, std::int64_t planned) {
    const auto group = config.group_size;
    return state::round_kv_capacity((planned + group - 1) / group,
                                    (config.metadata.max_position_embeddings + group - 1) / group, 256);
}

std::int64_t latent_width(const Config& config) { return config.kv_rank + config.metadata.rotary_dim; }

void grow(tensor::Tensor& storage, std::int64_t batch, std::int64_t wanted, std::int64_t width,
          tensor::TensorOptions options, std::int64_t current, std::int64_t window = 0) {
    if (storage.defined() && storage.size(1) >= wanted)
        return;

#if TYLOINFER_HAS_CUDA
    const gpu::ResidentAllocationScope resident;
#endif

    auto grown = ops::empty({batch, wanted, width}, options);
    if (storage.defined() && current > 0) {
        const auto keep = window > 0 ? state::kv_window_history(current, window) : std::min(current, storage.size(1));
        grown = state::copy_ring_rows(grown, storage, 1, window > 0 ? current : keep, keep);
    }
    storage = std::move(grown);
}

void grow_index(Layer& layer, const Model& model, std::int64_t batch, std::int64_t capacity, std::int64_t existing) {
#if TYLOINFER_HAS_CUDA
    if (model.host_indexer() && existing && layer.records.defined() && layer.records.size(1) < capacity)
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
#endif

    grow(layer.records, batch, capacity, ops::pool_record_width(model.config.index_width), model.index_options(),
         existing);
}

Request::Request(const Model& owner) : model(owner), layers(owner.blocks.size()) {
    if (owner.engram_parameters)
        hash.emplace(owner.engram_parameters);
    if (owner.draft)
        predictor = make_predictor(*owner.draft);
}

std::unique_ptr<MtpState> Request::make_predictor(const Mtp& draft) {
    if (&draft != model.draft.get())
        throw std::invalid_argument("Hy4 predictor belongs to another model");
    return model.draft->bind(
        [this](auto kv, auto index, auto position, auto recent) { return gather(kv, index, position, recent); });
}

std::string Request::session_cache_key() const {
    return std::string(model.device.is_metal() ? ";hy4-latent-metal=" : ";hy4-latent=") +
           (model.offload() ? std::to_string(model.latent_bits) : "fp16");
}

void Request::reset(std::int64_t count) {
    if (count <= 0 || count > 65535)
        throw std::invalid_argument("invalid Hy4 batch");
    release_graphs();
    if (count != batch)
        for (auto& layer : layers)
            layer = {};
    else
        for (auto& layer : layers)
            for (auto& sequence : layer.sequences)
                sequence.reset();
    if (hash)
        hash->reset(int(count));
    verification.reset();
    cursor = position_delta = 0;
    batch = count;
}

void Request::commit_speculative() {
    if (!verification)
        throw std::logic_error("Hy4 verification is not active");
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& journal = verification->layers[i];
        if (journal.selections.defined())
            layers[i].selection = ops::clone(ops::contiguous(ops::slice(
                journal.selections, 1, journal.selections.size(1) - 1, (journal.selections.size(1) - 1) + (1))));
    }
    if (hash)
        hash->commit_speculative();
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
        for (auto& sequence : layer.sequences)
            sequence.truncate(pos);
        if (journal.selections.defined())
            layer.selection =
                ops::clone(ops::contiguous(ops::slice(journal.selections, 1, kept - 1, (kept - 1) + (1))));
        if (pos % config.group_size == 0 || !journal.values.defined())
            continue;
        ops::copy_into(layer.pending_values, journal.pending_values);
        ops::copy_into(layer.pending_logits, journal.pending_logits);
        // Completed IndexPool records remain valid. Reconstruct only the pending tail.
        const auto tail = ops::slice(verification->positions, 0, 0, (0) + (kept));
        (void)ops::pool_append(ops::slice(journal.values, 1, 0, (0) + (kept)),
                               ops::slice(journal.logits, 1, 0, (0) + (kept)), tail, layer.pending_values,
                               layer.pending_logits, model.blocks[i].index_bias, model.blocks[i].index_pool_norm,
                               model.rope, layer.records.size(1), config.metadata.rms_norm_eps, verification->start);
    }
    if (hash)
        hash->rollback_speculative(pos);
    cursor = pos;
    verification.reset();
}

Dfly2::History Request::gather(std::int64_t kv_index, std::int64_t index_layer, std::int64_t position,
                               std::int64_t recent) const {
    if (position != cursor || position <= 0 || batch != 1 || verification)
        throw std::invalid_argument("DFly2 target history is not committed at the draft boundary");
    const auto& layer = layers.at(kv_index);
    const auto& selection = layers.at(index_layer).selection;
    if (!selection)
        throw std::invalid_argument("DFly2 target selection is unavailable");
    if (!layer.sequences.empty()) {
#if TYLOINFER_HAS_CUDA
        const auto& sequence = layer.sequences.front();
        if (layer.sequences.size() != 1 || sequence.position() != position)
            throw std::invalid_argument("invalid streamed draft history");
        const auto selected = ops::latent_history_indices(selection, position, recent);
        auto [rows, picked] =
            sequence.gather_selected(selected, reinterpret_cast<std::uintptr_t>(mfq_current_cuda_stream()),
                                     latent_width(model.config) * sizeof(std::uint16_t));
        return {ops::unsqueeze(model.decode_kv(rows), 0), picked};
#else
        throw std::logic_error("streamed latent history is unavailable on this backend");
#endif
    }
    if (!layer.kv || layer.kv.size(1) < position)
        throw std::invalid_argument("DFly2 target Key/Value history is unavailable");
    return ops::latent_history(layer.kv, selection, position, recent);
}

BatchGrowth Request::growth(const Input& input, const ForwardOptions& options) const {
    const auto [count, tokens] = input.shape();
    auto required = growth_rows(count, tokens, options.kv_capacity);
    if (input.confirmed)
        for (const auto& layer : layers)
            if (layer.pending_values.defined())
                required.front().second += layer.pending_values.nbytes() + layer.pending_logits.nbytes();
    return required;
}

BatchGrowth Request::growth_rows(std::int64_t count, std::int64_t tokens, std::int64_t reserve) const {
    const auto& config = model.config;
    if (count <= 0 || tokens <= 0 || (cursor && count != batch) ||
        tokens > model.metadata().max_position_embeddings - cursor)
        throw std::invalid_argument("Hy4 state exceeds context or differs from input");
    const auto planned = std::min(model.metadata().max_position_embeddings, std::max(cursor + tokens, reserve));
    std::size_t bytes = 0, index_bytes = 0;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& block = model.blocks[i];
        const auto& layer = layers[i];
        const auto kv = kv_capacity(model, block, cursor, tokens, planned);
        if (!model.offloaded(block) && (batch != count || !layer.kv.defined() || layer.kv.size(1) < kv))
            bytes += std::size_t(count) * kv * latent_width(config) * sizeof(std::uint16_t);
        if (block.attention != Block::indexed)
            continue;
        const auto records = index_capacity(config, planned);
        if (batch != count || !layer.records.defined() || layer.records.size(1) < records)
            index_bytes +=
                std::size_t(count) * records * (ops::pool_record_width(config.index_width)) * sizeof(std::int16_t);
        if (batch != count || !layer.pending_values.defined())
            bytes += std::size_t(count) * 2 * config.group_size * config.index_width * sizeof(float);
    }
    if (model.host_indexer())
        return {{model.device, bytes}, {tensor::Device{tensor::kCPU, 0}, index_bytes}};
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
            index_bytes +=
                std::size_t(count) * records * (ops::pool_record_width(config.index_width)) * sizeof(std::int16_t);
    }
    if (model.host_indexer())
        return {{model.device, bytes}, {tensor::Device{tensor::kCPU, 0}, index_bytes}};
    return {{model.device, bytes + index_bytes}};
}

void Request::preallocate() {
    if (cursor)
        throw std::logic_error("Hy4 preallocation requires an idle state");
    if (!batch)
        reset(1);
    const auto& config = model.config;
    const auto limit = model.metadata().max_position_embeddings;
    const auto options = tensor::TensorOptions{}.device(model.device);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& block = model.blocks[i];
        auto& layer = layers[i];
        if (!model.offloaded(block))
            grow(layer.kv, batch, block.attention == Block::sliding ? std::min(limit, config.window) : limit,
                 latent_width(config), options.dtype(tensor::kFloat16), 0);
        if (block.attention == Block::indexed)
            grow_index(layer, model, batch, index_capacity(config, limit), 0);
    }
}

std::vector<tensor::Tensor> layer_storage(const std::vector<Layer>& layers) {
    std::vector<tensor::Tensor> roots;
    for (const auto& layer : layers)
        for (const auto* storage :
             {&layer.kv, &layer.records, &layer.pending_values, &layer.pending_logits, &layer.selection})
            if (storage->defined())
                roots.emplace_back(*storage);
    return roots;
}

std::vector<tensor::Tensor> Request::storage() const {
    auto roots = layer_storage(layers);
    if (verification) {
        roots.emplace_back(verification->positions);
        for (const auto& layer : verification->layers)
            for (const auto* storage :
                 {&layer.pending_values, &layer.pending_logits, &layer.values, &layer.logits, &layer.selections})
                if (storage->defined())
                    roots.emplace_back(*storage);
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
    saved.device = model.device;
    saved.layers.reserve(layers.size());
    const auto host = [&](const tensor::Tensor& value) -> tensor::Tensor {
        tensor::Tensor copied;
        if (value.is_cpu()) {
            copied = ops::empty(value.dense().sizes(), value.options().pinned_memory(false));
            ops::copy_into(copied, value);
        } else
            copied = ops::copy(ops::contiguous(value), tensor::Device{tensor::kCPU});
        result.bytes += copied.nbytes();
        return copied;
    };
#if TYLOINFER_HAS_CUDA
    if (model.host_indexer())
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
#endif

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
            state.ring = block.attention == Block::sliding;
            if (state.ring) {
                state.kv_capacity = std::min(state.kv_capacity, model.config.window);
                auto compact = ops::zeros({1, state.kv_capacity, layer.kv.size(2)}, layer.kv.options());
                compact = state::copy_ring_rows(compact, layer.kv, 1, cursor, std::min(cursor, state.kv_capacity));
                state.kv = host(compact);
            } else
                state.kv = host(ops::slice(layer.kv, 1, 0, (0) + (cursor)));
        }
        if (block.attention == Block::indexed) {
            state.index_group_size = model.config.group_size;
            state.index_capacity = layer.records.size(1);
            if (const auto records = cursor / model.config.group_size; records > 0)
                state.records = host(ops::slice(layer.records, 1, 0, (0) + (records)));
            state.pending_values = host(layer.pending_values);
            state.pending_logits = host(layer.pending_logits);
        }
        if (layer.selection.defined())
            state.selection = host(layer.selection);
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
            const auto dtype = streamed ? tensor::kInt32 : tensor::kFloat16;
            if (layer.ring != (weights.attention == Block::sliding) || layer.kv_capacity < length ||
                layer.kv_capacity > meta.max_position_embeddings ||
                layer.kv_capacity <
                    std::min(position, weights.attention == Block::sliding ? config.window : position) ||
                layer.kv_bits != (streamed ? model.latent_bits : 0) || !compatible(layer.kv, dtype, length, width))
                throw std::invalid_argument("invalid Hy4 session KV layout");
            if (weights.attention == Block::indexed) {
                const auto count = position / config.group_size;
                if (layer.index_group_size != config.group_size || layer.index_capacity < count ||
                    layer.index_capacity > index_capacity(config, meta.max_position_embeddings) ||
                    (count ? !compatible(layer.records, ops::pool_record_type(), count,
                                         ops::pool_record_width(config.index_width))
                           : bool(layer.records)) ||
                    !compatible(layer.pending_values, tensor::kFloat32, config.group_size, config.index_width) ||
                    !compatible(layer.pending_logits, tensor::kFloat32, config.group_size, config.index_width))
                    throw std::invalid_argument("invalid Hy4 session IndexPool layout");
            } else if (layer.records || layer.pending_values || layer.pending_logits || layer.index_capacity ||
                       layer.index_group_size) {
                throw std::invalid_argument("unexpected Hy4 session IndexPool state");
            }
            if (bool(layer.selection) != weights.retain_selection ||
                (layer.selection && (!compatible(layer.selection, tensor::kInt32, 1, layer.selection.size(-1)) ||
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
            if (!layer.kv_bits)
                bytes += std::size_t(layer.kv_capacity) * latent_width(config) * sizeof(std::uint16_t);
            index_bytes +=
                std::size_t(layer.index_capacity) * (ops::pool_record_width(config.index_width)) * sizeof(std::int16_t);
            for (const auto* tensor : {&layer.pending_values, &layer.pending_logits, &layer.selection})
                if (*tensor)
                    bytes += tensor->nbytes();
        }
        if (request_.model.host_indexer())
            return {{request_.model.device, bytes}, {tensor::Device{tensor::kCPU, 0}, index_bytes}};
        return {{request_.model.device, bytes + index_bytes}};
    }

    void stage() override {
        const auto device = request_.model.device;
        const auto& config = request_.model.config;
        const auto& saved = std::get<Snapshot>(saved_.payload);

#if TYLOINFER_HAS_CUDA
        const gpu::ResidentAllocationScope resident;
#endif

        const auto transfer = [](const tensor::Tensor& value, std::int64_t capacity, std::int64_t width,
                                 tensor::TensorOptions options) {
            if (!capacity)
                return tensor::Tensor{};
            auto target = ops::empty({1, capacity, width}, options);
            if (value) {
                if (target.device().is_metal())
                    target = ops::update_slice(target, ops::copy(value, target.device()), 1, 0);
                else
                    ops::copy_into(ops::slice(target, 1, 0, value.size(1)), value);
            }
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
                target.kv = transfer(source.kv, source.kv_capacity, latent_width(config),
                                     tensor::TensorOptions{}.device(device).dtype(tensor::kFloat16));
            }
            target.records = transfer(source.records, source.index_capacity, ops::pool_record_width(config.index_width),
                                      request_.model.index_options());
            if (source.pending_values)
                target.pending_values = ops::copy(source.pending_values, device);
            if (source.pending_logits)
                target.pending_logits = ops::copy(source.pending_logits, device);
            if (source.selection)
                target.selection = ops::copy(source.selection, device);
        }
    }

    std::vector<tensor::Tensor> storage() const override { return layer_storage(next_); }
    void publish() noexcept override {
        request_.release_graphs();
        request_.layers = std::move(next_);
        request_.cursor = saved_.cache_pos;
        request_.position_delta = saved_.decode_position_delta;
        request_.batch = 1;
        request_.hash = std::move(hash_);
        request_.verification.reset();
    }

  private:
    static bool compatible(const tensor::Tensor& tensor, tensor::ScalarType type, std::int64_t rows,
                           std::int64_t width) {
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
        if (layer.kv.defined())
            kv += layer.kv.nbytes();
        for (const auto& sequence : layer.sequences)
            packed += std::size_t(sequence.position()) * model.stored_width() * sizeof(std::int32_t);
        if (layer.records.defined() && layer.records.is_cpu())
            host_index += layer.records.nbytes();
        for (const auto* tensor : {&layer.records, &layer.pending_values, &layer.pending_logits})
            if (tensor->defined())
                records += tensor->nbytes();
    }
    return {{"kv_cache_bytes", double(kv + records + packed)},
            {"indexer_cache_bytes", double(records)},
            {"kv_indexer_ram_bytes", double(host_index)},
            {"kv_indexer_vram_bytes", double(records - host_index)},
            {"kv_cache_contexts", double(cursor > 0)}};
}

tensor::Tensor rotary(const tensor::Tensor& value, const tensor::Tensor& positions, const ops::RopeTable& rope) {
    return ops::pool_rotary(ops::transpose(value, 1, 2), positions, rope);
}

tensor::Tensor select_groups(Layer& state, const Block& weights, const Model& model, const tensor::Tensor& input,
                             const tensor::Tensor& low_query, const tensor::Tensor& cache_positions,
                             const tensor::Tensor& positions, std::int64_t start, std::int64_t planned,
                             Verification::Layer* journal) {
    const auto& config = model.config;
    const auto batch = input.size(0), tokens = input.size(1), width = config.index_width, group = config.group_size;
    grow_index(state, model, batch, index_capacity(config, planned), start / group);
    if (!state.pending_values) {
#if TYLOINFER_HAS_CUDA
        const gpu::ResidentAllocationScope resident;
#endif
        state.pending_values = ops::zeros({batch, group, width}, input.options().dtype(tensor::kFloat32));
        state.pending_logits = ops::zeros({batch, group, width}, input.options().dtype(tensor::kFloat32));
    }
    const auto encoded =
        norm(ops::project(input, weights.index_k), weights.index_key_norm, config.metadata.rms_norm_eps);
    const auto pool = ops::project_group(encoded, weights.index_pool);
    const auto values = ops::contiguous(ops::cast(pool[0], tensor::kFloat32)),
               logits = ops::contiguous(ops::cast(pool[1], tensor::kFloat32));
    if (journal)
        *journal = {ops::clone(state.pending_values), ops::clone(state.pending_logits), values, logits};
    const auto complete = ops::pool_append(values, logits, cache_positions, state.pending_values, state.pending_logits,
                                           weights.index_bias, weights.index_pool_norm, model.rope,
                                           state.records.size(1), config.metadata.rms_norm_eps, start);
    ops::pool_pack(state.records, complete);
    if ((recording() ? planned : start + tokens) <= config.index_budget)
        return {};
    const auto query =
        ops::transpose(rotary(ops::reshape(ops::cast(ops::project(low_query, weights.index_q), tensor::kFloat32),
                                           {batch, tokens, config.index_heads, width}),
                              positions, model.rope),
                       1, 2);
    const auto learned = ops::cast(ops::project(input, weights.index_score), tensor::kFloat32);
    return ops::pool_select(state.records, query, learned, cache_positions,
                            {group, config.index_budget, config.index_heads, width, config.keep_tail}, start);
}

struct AttentionProjection {
    tensor::Tensor query_a, query_b, kv, gate;
    bool prepared_kv = false;
    tensor::Tensor absorbed, prepared_gate;

    AttentionProjection row(std::int64_t index) const {
        return {ops::slice(query_a, 0, index, (index) + (1)),
                ops::slice(query_b, 0, index, (index) + (1)),
                ops::slice(kv, 0, index, index + 1),
                gate ? ops::slice(gate, 0, index, index + 1) : tensor::Tensor{},
                prepared_kv,
                absorbed ? ops::slice(absorbed, 0, index, index + 1) : tensor::Tensor{},
                prepared_gate ? ops::slice(prepared_gate, 0, index, index + 1) : tensor::Tensor{}};
    }
};

AttentionProjection project_attention(const tensor::Tensor& input, const Block& weights, double epsilon,
                                      const tensor::Tensor& positions, const ops::RopeTable& rope, std::int64_t rank) {
    const std::array shared{weights.q_a, weights.kv_a, weights.gate};
    auto projected = ops::project_group(input, shared);
    auto normalized = positions ? ops::normalize_latent_projection(projected[0], projected[1], weights.q_norm,
                                                                   weights.kv_norm, positions, rope, rank, epsilon)
                                : std::nullopt;
    auto latent = normalized ? normalized->first : norm(ops::contiguous(projected[0]), weights.q_norm, epsilon);
    auto query = ops::project(latent, weights.q_b);
    auto absorbed = positions && input.device().is_metal()
                        ? ops::latent_query_projection(ops::reshape(query, {input.size(0), input.size(1), weights.heads,
                                                                            weights.key_b.size(2) + rope.rotary_dim}),
                                                       weights.key_b, positions, rope)
                        : tensor::Tensor{};
    return {std::move(latent),
            std::move(query),
            normalized
                ? normalized->second
                : ops::cast(projected[1], input.device().is_cuda() ? tensor::kFloat32 : projected[1].scalar_type()),
            input.device().is_cuda() ? tensor::Tensor{} : ops::cast(projected[2], tensor::kFloat32),
            bool(normalized),
            std::move(absorbed),
            ops::prepare_latent_gate(projected[2])};
}

#if TYLOINFER_HAS_CUDA
tensor::Tensor streamed_attention(Layer& layer, const Model& model, const Block& block, const tensor::Tensor& queries,
                                  const tensor::Tensor& rows, const tensor::Tensor& selection, std::int64_t start,
                                  double scale, const tensor::Tensor& positions, std::int64_t planned) {
    auto& sequences = layer.sequences;
    const auto batch = rows.size(0);
    if (sequences.empty())
        for (int64_t i = 0; i < batch; ++i)
            sequences.push_back(model.sequence());
    if (sequences.size() != std::size_t(batch))
        throw std::logic_error("invalid streamed KV batch");
    const auto encoded = model.encode_kv(rows);
    if (recording() && batch == 1) {
        const auto capacity = std::min(planned, selection.numel());
        const auto stage = gpu::ops::stage_selected_kv(sequences.front(), ops::select(encoded, 0, 0).dense(),
                                                       selection.dense(), capacity, 1, 0, positions.dense());
        return ops::selected_latent_attention(queries, ops::unsqueeze(model.decode_kv(stage.rows), 0), stage.indices,
                                              block.sinks, model.config.kv_rank, scale);
    }
    for (int64_t i = 0; i < batch; ++i) {
        auto& part = sequences.at(i);
        if (part.position() > start)
            part.truncate(start);
        if (part.position() != start)
            throw std::logic_error("streamed KV append is not contiguous");
        part.append(ops::select(encoded, 0, i));
    }
    if (!start)
        return ops::selected_latent_attention(queries, rows, selection, block.sinks, model.config.kv_rank, scale);

    std::vector<tensor::Tensor> outputs;
    outputs.reserve(batch);
    const auto stream = reinterpret_cast<std::uintptr_t>(mfq_current_cuda_stream());
    for (int64_t i = 0; i < batch; ++i) {
        std::vector<tensor::Tensor> windows;
        const auto q = ops::slice(queries, 0, i, i + 1);
        sequences[i].gather_selected_windows(
            ops::slice(selection, 0, i, i + 1), stream, latent_width(model.config) * sizeof(std::uint16_t),
            [&](tensor::Tensor packed, tensor::Tensor selected, int64_t first) {
                auto compact = ops::unsqueeze(model.decode_kv(packed), 0);
                auto query = ops::contiguous(ops::slice(q, 2, first, first + selected.size(1)));
                windows.push_back(
                    ops::selected_latent_attention(query, compact, selected, block.sinks, model.config.kv_rank, scale));
            });
        outputs.push_back(windows.size() == 1 ? std::move(windows.front()) : ops::cat(windows, 1));
    }
    return outputs.size() == 1 ? std::move(outputs.front()) : ops::cat(outputs, 0);
}

#else
tensor::Tensor streamed_attention(Layer&, const Model&, const Block&, const tensor::Tensor&, const tensor::Tensor&,
                                  const tensor::Tensor&, std::int64_t, double, const tensor::Tensor&, std::int64_t) {
    throw std::logic_error("streamed latent attention is unavailable on this backend");
}

#endif
struct LatentInputs {
    tensor::Tensor query, rows, groups;
    std::int64_t planned, window;
};

LatentInputs prepare_latent(Layer& state, const Block& weights, const Model& model, const tensor::Tensor& input,
                            const AttentionProjection& projection, const tensor::Tensor& cache_positions,
                            const tensor::Tensor& positions, std::int64_t start, std::int64_t reserve,
                            Verification::Layer* journal) {
    const auto& config = model.config;
    const auto& meta = config.metadata;
    const auto batch = input.size(0), tokens = input.size(1), heads = weights.heads;
    const auto sliding = weights.attention == Block::sliding;
    const auto& rope = sliding ? model.sliding_rope : model.rope;
    const auto epsilon = meta.rms_norm_eps;
    const auto query = ops::reshape(projection.query_b, {batch, tokens, heads, meta.head_dim});
    const auto plain = meta.head_dim - meta.rotary_dim;
    tensor::Tensor q_rope, q_plain;
    if (!projection.absorbed) {
        q_rope = rotary(ops::contiguous(ops::cast(ops::slice(query, 3, plain, meta.head_dim), tensor::kFloat32)),
                        positions, rope);
        q_plain = ops::cast(ops::transpose(ops::slice(query, 3, 0, plain), 1, 2), weights.key_b.scalar_type());
    }
    const auto& packed = projection.kv;
    auto rows = projection.prepared_kv ? packed : [&] {
        const auto k = norm(ops::contiguous(ops::slice(packed, 2, 0, config.kv_rank)), weights.kv_norm, epsilon);
        const auto k_rope = ops::select(
            rotary(ops::unsqueeze(
                       ops::contiguous(ops::slice(packed, 2, config.kv_rank, config.kv_rank + meta.rotary_dim)), 2),
                   positions, rope),
            1, 0);
        return ops::contiguous(ops::cast(ops::cat(std::array{k, k_rope}, -1), tensor::kFloat16));
    }();
    const bool stream = model.offloaded(weights);
    if (!stream) {
        const auto wanted = kv_capacity(model, weights, start, tokens, reserve);
        grow(state.kv, batch, wanted, latent_width(config), rows.options(), start, sliding ? config.window : 0);
        const auto slots = sliding ? ops::remainder(cache_positions, state.kv.size(1)) : cache_positions;
        ops::index_copy(state.kv, 1, slots, rows);
    }
    const auto planned = std::min(meta.max_position_embeddings, std::max(start + tokens, reserve));
    auto groups = weights.attention == Block::indexed
                      ? ops::measure("prefill.index_pool",
                                     [&] {
                                         return select_groups(state, weights, model, input, projection.query_a,
                                                              cache_positions, positions, start, planned, journal);
                                     })
                      : tensor::Tensor{};
    auto q = ops::measure("prefill.query_absorption", [&] {
        if (projection.absorbed)
            return projection.absorbed;
        return ops::contiguous(
            ops::cat(std::array{ops::cast(ops::matmul(q_plain, ops::transpose(weights.key_b, 1, 2)), tensor::kFloat16),
                                ops::cast(q_rope, tensor::kFloat16)},
                     -1));
    });
    const auto span = recording() ? planned : start + tokens;
    return {std::move(q), std::move(rows), std::move(groups), planned, sliding ? std::min(config.window, span) : span};
}

tensor::Tensor latent_readout(const Model& model, const Block& weights, const AttentionProjection& projection,
                              const tensor::Tensor& attended) {
    return ops::measure("prefill.value_projection", [&] {
        return ops::latent_value_projection(attended, weights.value_b, projection.gate,
                                            model.device.is_cuda() ? tensor::kFloat32 : stream_type(model.device),
                                            projection.prepared_gate);
    });
}

tensor::Tensor attend(Layer& state, const Block& weights, const Model& model, const tensor::Tensor& input,
                      const AttentionProjection& projection, const tensor::Tensor& cache_positions,
                      const tensor::Tensor& positions, std::int64_t start, std::int64_t reserve,
                      Verification::Layer* journal) {
    const auto& config = model.config;
    const auto latent =
        prepare_latent(state, weights, model, input, projection, cache_positions, positions, start, reserve, journal);
    tensor::Tensor selection;
    const auto scale = 1.0 / std::sqrt(double(model.metadata().head_dim));
    auto result = ops::measure("prefill.latent_attention", [&] {
        if (!model.offloaded(weights))
            return ops::latent_attention(latent.query, state.kv, latent.groups, cache_positions, weights.sinks,
                                         config.group_size, latent.window, weights.attention == Block::sliding,
                                         config.keep_tail, config.kv_rank, scale,
                                         weights.retain_selection ? &selection : nullptr);
        selection = ops::latent_indices(latent.query, latent.groups, cache_positions, config.group_size, latent.window,
                                        0, config.keep_tail);
        return streamed_attention(state, model, weights, latent.query, latent.rows, selection, start, scale,
                                  cache_positions, latent.planned);
    });
    if (weights.retain_selection && selection.defined()) {
        if (journal)
            journal->selections = std::move(selection);
        else {
            // The selection is a replay output. Warmup must reserve its
            // storage in the graph pool along with the other outputs.

#if TYLOINFER_HAS_CUDA
            const gpu::ResidentAllocationScope resident(!gpu::DecodeWindow::recording());
#endif

            state.selection =
                ops::clone(ops::contiguous(ops::slice(selection, 1, input.size(1) - 1, (input.size(1) - 1) + (1))));
        }
    }
    return latent_readout(model, weights, projection, result);
}

auto mix(const Model&, const tensor::Tensor& input, const Route& route) { return route->pre(input); }

tensor::Tensor Model::normalize(const tensor::Tensor& hidden, std::int64_t, std::int64_t) const {
    return output_route->pre(hidden, output_norm).branch;
}

struct EngramRows {
    tensor::Tensor values, valid;
};

EngramRows read_engram(const Model& model, const Engram& weights, const HashBatch& hashes, std::int64_t batch,
                       std::int64_t tokens, const tyloi::weights::PackedRowRead* prefetched = nullptr) {
    const auto width = std::size_t(model.config.engram->row_width);
    const auto* ids = hashes.layer_data(weights.slot);
    const auto count = std::size_t(batch * tokens) * hashes.columns;
    const auto offset = prefetched ? std::size_t(weights.slot) * count : 0;
    const auto local = prefetched ? tyloi::weights::PackedRowRead{}
                                  : tyloi::weights::read_packed_rows(model.read_engram, {ids, count}, width);
    const auto& packet = prefetched ? *prefetched : local;
    static const auto e4m3 = [] {
        std::array<float, 256> values{};
        for (int i = 0; i < 256; ++i) {
            const auto exponent = (i >> 3) & 15, fraction = i & 7;
            const auto value = (i & 127) == 127 ? std::numeric_limits<float>::quiet_NaN()
                               : exponent       ? std::ldexp(1.f + fraction / 8.f, exponent - 7)
                                                : std::ldexp(float(fraction), -9);
            values[i] = std::copysign(value, i & 128 ? -1.f : 1.f);
        }
        return values;
    }();
    const auto host =
        tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kFloat32).pinned_memory(model.device.is_cuda());
    auto rows = ops::empty({batch, tokens, hashes.columns, std::int64_t(width)}, host);
    auto* values = rows.dense().data_ptr<float>();
    const auto decode = [](std::byte value) { return e4m3[std::to_integer<unsigned>(value)]; };
    for (std::size_t i = 0; i < count; ++i) {
        const auto row = packet.source_rows[offset + i];
        auto* destination = values + i * width;
        if (row >= offset && row < offset + i) {
            std::copy_n(values + (row - offset) * width, width, destination);
        } else {
            const auto* encoded = packet.packed.data() + row * width;
            std::transform(encoded, encoded + width, destination, decode);
        }
    }
    auto valid = ops::empty({batch, tokens, 1, 1}, host);
    for (std::size_t i = 0; i < std::size_t(batch * tokens); ++i)
        valid.dense().data_ptr<float>()[i] = ids[i * hashes.columns] >= 0 ? 1.f : 0.f;
    return {ops::copy(rows, model.device), ops::copy(valid, model.device)};
}

tensor::Tensor engram(const Engram& weights, const EngramRows& rows, const tensor::Tensor& streams) {
    const auto batch = streams.size(0), tokens = streams.size(1), channels = streams.size(2), hidden = streams.size(3);
    const auto normalized = ops::engram_lookup(rows.values, weights.lookup_norm);
    const auto projected =
        ops::add(ops::reshape(ops::cast(ops::project(ops::reshape(normalized, {batch, tokens, -1}), weights.projection),
                                        tensor::kFloat32),
                              {batch, tokens, channels + 1, hidden}),
                 weights.bias);
    return ops::engram_residual(streams, projected, rows.valid, weights.gamma, weights.gate, weights.scale,
                                weights.unit);
}

struct Lane {
    Request* state;
    tensor::Tensor cache_positions, rope_positions;
};

#if TYLOINFER_HAS_CUDA
tensor::Tensor attend_streamed_rows(const Model& model, const Block& block, std::size_t index,
                                    std::span<const Lane> lanes, const tensor::Tensor& input,
                                    const AttentionProjection& projection, std::int64_t reserve) {
    const auto& config = model.config;
    std::vector<state::KvOffloadSequence*> sequences;
    std::vector<tensor::Tensor> queries, rows, selections, positions;
    sequences.reserve(lanes.size());
    queries.reserve(lanes.size());
    rows.reserve(lanes.size());
    selections.reserve(lanes.size());
    positions.reserve(lanes.size());
    std::int64_t capacity = 0, columns = 0;
    const auto tokens = input.size(1);
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        auto& layer = lane.state->layers[index];
        if (layer.sequences.empty())
            layer.sequences.push_back(model.sequence());
        auto* journal = lane.state->verification ? &lane.state->verification->layers.at(index) : nullptr;
        auto latent = prepare_latent(layer, block, model, ops::slice(input, 0, i, i + 1), projection.row(i),
                                     lane.cache_positions, lane.rope_positions, lane.state->cursor, reserve, journal);
        auto selected = ops::latent_indices(latent.query, latent.groups, lane.cache_positions, config.group_size,
                                            latent.window, 0, config.keep_tail);
        columns = std::max(columns, selected.size(2));
        capacity = std::max(capacity, std::min(latent.planned, selected.numel()));
        if (block.retain_selection) {
            if (journal)
                journal->selections = selected;
            else
                layer.selection = ops::clone(ops::slice(selected, 1, tokens - 1, tokens));
        }
        sequences.push_back(&layer.sequences.front());
        queries.push_back(std::move(latent.query));
        rows.push_back(std::move(latent.rows));
        selections.push_back(std::move(selected));
        positions.push_back(ops::unsqueeze(lane.cache_positions, 0));
    }
    for (auto& selected : selections)
        if (selected.size(2) < columns)
            selected = ops::cat(
                std::array{selected,
                           ops::cast(ops::full(std::array<std::int64_t, 3>{1, tokens, columns - selected.size(2)}, -1,
                                               selected.device()),
                                     selected.scalar_type())},
                2);
    const auto encoded = model.encode_kv(ops::cat(rows, 0));
    const auto staged = gpu::ops::stage_selected_kv(sequences, encoded.dense(), ops::cat(selections, 0).dense(),
                                                    capacity, 1, 0, ops::cat(positions, 0).dense());
    const auto attended = ops::selected_latent_attention(
        ops::cat(queries, 0), model.decode_kv(staged.rows, staged.lengths), staged.indices, block.sinks, config.kv_rank,
        1.0 / std::sqrt(double(model.metadata().head_dim)));
    return latent_readout(model, block, projection, attended);
}

#else
tensor::Tensor attend_streamed_rows(const Model&, const Block&, std::size_t, std::span<const Lane>,
                                    const tensor::Tensor&, const AttentionProjection&, std::int64_t) {
    throw std::logic_error("streamed latent attention is unavailable on this backend");
}

#endif
struct PendingResidual {
    tensor::Tensor update;
    ops::IndependentHc::Result mixer;
    tensor::Tensor norm;
};

tensor::Tensor run_layer(const Model& model, tensor::Tensor streams, const tensor::Tensor& ids,
                         std::span<const Lane> lanes, const std::optional<HashBatch>& hashes,
                         const ForwardOptions& options, std::size_t i, const EngramRows* staged = nullptr,
                         const weights::PackedRowRead* prefetched = nullptr, RouteRows routes = {},
                         std::optional<PendingResidual>* deferred = nullptr) {
    const auto batch = streams.size(0), tokens = streams.size(1), hidden = streams.size(3);
    const auto epsilon = model.metadata().rms_norm_eps;
    const auto& block = model.blocks[i];
    if (block.engram.slot >= 0) {
        if (deferred && *deferred) {
            streams =
                ops::IndependentHc::post(streams, (*deferred)->update, (*deferred)->mixer, (*deferred)->norm, epsilon);
            deferred->reset();
        }
        ops::ProfileRange profile("prefill.engram");
        const auto rows = staged ? *staged : read_engram(model, block.engram, *hashes, batch, tokens, prefetched);
        streams = engram(block.engram, rows, streams);
        profile.finish();
    }
    ops::IndependentHc::Result ffn_mix;
    tensor::Tensor attention_update;
    ops::IndependentHc::Result attention_result;
    {
        ops::ProfileRange attention_profile("prefill.attention");
        const auto attention_mix = [&] {
            if (deferred && *deferred) {
                auto next = block.attention_route->pre_after(streams, (*deferred)->update, (*deferred)->mixer,
                                                             block.attention_norm, (*deferred)->norm);
                streams = std::move(next.first);
                deferred->reset();
                return std::move(next.second);
            }
            return block.attention_route->pre(streams, block.attention_norm);
        }();
        const auto& attention_in = attention_mix.branch;
        tensor::Tensor positions;
        if (model.device.is_metal()) {
            std::vector<tensor::Tensor> position_rows;
            for (const auto& lane : lanes)
                position_rows.push_back(ops::reshape(lane.rope_positions, {1, tokens}));
            positions = ops::cat(position_rows, 0);
        }
        const auto projection = ops::measure("prefill.attention_projections", [&] {
            return project_attention(attention_in, block, epsilon, positions,
                                     block.attention == Block::sliding ? model.sliding_rope : model.rope,
                                     model.config.kv_rank);
        });
        tensor::Tensor attention;
        if (lanes.size() == 1) {
            const auto& lane = lanes.front();
            auto* journal = lane.state->verification ? &lane.state->verification->layers.at(i) : nullptr;
            attention = attend(lane.state->layers[i], block, model, attention_in, projection, lane.cache_positions,
                               lane.rope_positions, lane.state->cursor, options.kv_capacity, journal);
        } else if (model.offloaded(block) && recording()) {
            attention = attend_streamed_rows(model, block, i, lanes, attention_in, projection, options.kv_capacity);
        } else if (!model.offloaded(block) && model.device.is_metal()) {
            std::vector<ops::LatentAttentionRow> rows;
            std::vector<tensor::Tensor> selections(lanes.size());
            for (std::size_t j = 0; j < lanes.size(); ++j) {
                const auto& lane = lanes[j];
                auto& state = lane.state->layers[i];
                auto* journal = lane.state->verification ? &lane.state->verification->layers[i] : nullptr;
                auto latent = prepare_latent(state, block, model, ops::slice(attention_in, 0, j, j + 1),
                                             projection.row(j), lane.cache_positions, lane.rope_positions,
                                             lane.state->cursor, options.kv_capacity, journal);
                rows.push_back({latent.query, state.kv, latent.groups, lane.cache_positions, latent.window,
                                block.retain_selection ? &selections[j] : nullptr});
            }
            auto attended = ops::latent_attention_batch(
                rows, block.sinks, model.config.group_size, block.attention == Block::sliding, model.config.keep_tail,
                model.config.kv_rank, 1.0 / std::sqrt(double(model.metadata().head_dim)));
            if (block.retain_selection)
                for (std::size_t j = 0; j < lanes.size(); ++j) {
                    auto& state = *lanes[j].state;
                    if (state.verification)
                        state.verification->layers[i].selections = std::move(selections[j]);
                    else
                        state.layers[i].selection = ops::clone(ops::slice(selections[j], 1, tokens - 1, tokens));
                }
            attention = latent_readout(model, block, projection, attended);
        } else {
            std::vector<tensor::Tensor> rows;
            for (std::size_t j = 0; j < lanes.size(); ++j) {
                const auto& lane = lanes[j];
                auto* journal = lane.state->verification ? &lane.state->verification->layers.at(i) : nullptr;
                rows.push_back(attend(lane.state->layers[i], block, model, ops::slice(attention_in, 0, j, j + 1),
                                      projection.row(j), lane.cache_positions, lane.rope_positions, lane.state->cursor,
                                      options.kv_capacity, journal));
            }
            attention = ops::cat(rows, 0);
        }
        attention_update = ops::contiguous(ops::project(attention, block.output));
        attention_result.post = attention_mix.post;
        attention_profile.finish();
    }
    {
        // Release attention projections before allocating the next branch.
        auto next = block.ffn_route->pre_after(streams, attention_update, attention_result, block.ffn_norm,
                                               block.attention_output_norm);
        streams = std::move(next.first);
        ffn_mix = std::move(next.second);
        attention_update = {};
        attention_result = {};
    }
    ops::ProfileRange ffn_profile("prefill.ffn");
    const auto& row = ffn_mix.branch;
    const auto flat = ops::reshape(row, {batch * tokens, hidden});
    const auto projected = ops::reshape(std::visit(
                                            [&](const auto& ffn) {
                                                using Kind = std::decay_t<decltype(ffn)>;
                                                if constexpr (std::is_same_v<Kind, Moe>)
                                                    return moe(ffn, flat, options.serial_experts, ids, {}, routes);
                                                else
                                                    return mlp(ffn, flat);
                                            },
                                            block.ffn),
                                        {row.size(0), row.size(1), row.size(2)});
    const auto update = ops::contiguous(projected);
    if (deferred)
        deferred->emplace(update, std::move(ffn_mix), block.ffn_output_norm);
    else
        streams = ops::IndependentHc::post(streams, update, ffn_mix, block.ffn_output_norm, epsilon);
    ffn_profile.finish();
    ops::schedule_layer(deferred ? update : streams, i);
    return streams;
}

tensor::Tensor run_layers(const Model& model, tensor::Tensor streams, const tensor::Tensor& ids,
                          std::span<const Lane> lanes, const std::optional<HashBatch>& hashes,
                          const ForwardOptions& options, std::span<const EngramRows> staged_engram = {},
                          RouteRows routes = {}) {
    const auto batch = streams.size(0), tokens = streams.size(1);
    std::optional<PendingResidual> deferred;
    for (std::size_t i = 0; i < model.blocks.size(); ++i)
        streams = run_layer(model, std::move(streams), ids, lanes, hashes, options, i,
                            staged_engram.empty() ? nullptr : &staged_engram[i], nullptr, routes,
                            model.device.is_metal() ? &deferred : nullptr);
    if (deferred)
        streams = ops::IndependentHc::post(streams, deferred->update, deferred->mixer, deferred->norm,
                                           model.metadata().rms_norm_eps);
    return model.normalize(streams, batch, tokens);
}

tensor::Tensor Model::forward(Input input, State& state, const ForwardOptions& options) const {
    auto pass = forward_pass(std::move(input), state, options, false);
    auto step = pass.next();
    if (!step.value)
        throw std::logic_error("Hy4 forward produced no output");
    return std::move(*step.value);
}

StepSequence<tensor::Tensor> Model::forward_pass(Input input, State& state, const ForwardOptions& options,
                                                 bool layer_boundaries, RouteRows routes) const {
    auto* request = dynamic_cast<Request*>(&state);
    if (!request || &request->model != this)
        throw std::invalid_argument("Hy4 state belongs to another model");
    const auto [batch, tokens] = input.shape();
    const auto cursor = request->cursor, hidden = metadata().hidden_size;
    if ((input.confirmed &&
         (!draft || input.confirmed != 1 || !cursor || batch != 1 || tokens <= 1 || input.positions)) ||
        request->verification || input.suffix || input.lengths || input.cache_positions || input.image_mask ||
        input.bidirectional_prefix || (cursor && batch != request->batch) ||
        tokens > metadata().max_position_embeddings - cursor)
        throw std::invalid_argument("unsupported Hy4 forward geometry");
    if (!cursor)
        request->reset(batch);
    const auto positions = ops::arange(cursor, cursor + tokens, device);
    const auto rope_positions =
        input.positions ? ops::contiguous(ops::reshape(ops::cast(input.positions, tensor::kInt64, device), {tokens}))
                        : (request->position_delta ? ops::add(positions, request->position_delta) : positions);
    if (input.confirmed) {
        request->verification = Verification{cursor, positions, std::vector<Verification::Layer>(blocks.size())};
        if (request->hash)
            request->hash->begin_speculative();
    }
    const auto ids = input.ids ? ops::reshape(input.ids, {batch, tokens}) : tensor::Tensor{};
    auto streams = ops::contiguous(ops::expand(
        ops::unsqueeze(
            ops::cast((input.embeddings ? input.embeddings : embedding(ops::copy(ids, device), options.primary)),
                      stream_type(device)),
            2),
        {batch, tokens, metadata().hc_mult, hidden}));
    std::optional<HashBatch> hashes;
    std::future<weights::PackedRowRead> pending;
    if (request->hash) {
        if (!ids)
            throw std::invalid_argument("Hy4 Engram requires token IDs");
        const auto host = ops::contiguous(
            ops::cast((input.host_ids ? input.host_ids : ids), tensor::kInt64, tensor::Device{tensor::kCPU}));
        hashes = request->hash->forward(host.dense().data_ptr<int64_t>(), int(batch), int(tokens), cursor);
        if (parallel_engram_reads && tokens > 1)
            pending = weights::prefetch_packed_rows(read_engram, hashes->values, config.engram->row_width);
    }
    std::optional<weights::PackedRowRead> prefetched;
    const Lane lane{request, positions, rope_positions};
    std::optional<PendingResidual> deferred;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        if (layer_boundaries)
            co_yield LayerEvent{LayerEvent::Phase::begin, LayerEvent::Mode::single};
        if (blocks[i].engram.slot >= 0 && pending.valid())
            prefetched = pending.get();
        streams = run_layer(*this, std::move(streams), ids, std::span{&lane, 1}, hashes, options, i, nullptr,
                            prefetched ? &*prefetched : nullptr, routes, device.is_metal() ? &deferred : nullptr);
        if (layer_boundaries)
            co_yield LayerEvent{LayerEvent::Phase::end, LayerEvent::Mode::single};
    }
    if (deferred)
        streams = ops::IndependentHc::post(streams, deferred->update, deferred->mixer, deferred->norm,
                                           metadata().rms_norm_eps);
    auto result = normalize(streams, batch, tokens);
    if (input.raw_hidden)
        *input.raw_hidden = result;
    if (!input.positions || input.advance)
        request->advance(tokens);
    co_yield std::move(result);
}

class ContinuousBatch final : public Batch {
#if TYLOINFER_HAS_CUDA
    struct GraphPlan : Plan {
        std::vector<Request*> states;
        std::int64_t reserve = 0, width = 1;
        std::size_t routed_upload_bytes = 0;
        RouteRows routes;
        std::vector<std::shared_ptr<tyloi::ops::KvGatherWorkspace>> gathers;
    };
    struct GraphOutput {
        Decoded decoded;
        std::vector<Verification> journals;
        std::vector<std::pair<Layer*, tensor::Tensor>> selections;
    };
    struct GraphCell {
        std::int64_t reserve = 0;
        std::vector<Request*> states;
        gpu::BatchDecodeInputs inputs;
        std::vector<EngramRows> engram;
        GraphOutput output;
        std::unique_ptr<gpu::DecodeWindow> window;
    };

#endif
    struct Row final : BatchState {
        explicit Row(const ContinuousBatch& owner) : request(owner.model_), owner(owner) {}
        State* target() noexcept override { return &request; }
        std::int64_t position() const override { return request.position(); }
        std::vector<tensor::Tensor> storage() const override { return request.storage(); }
        std::size_t resident_bytes() const override {
            std::vector<std::shared_ptr<tensor::TensorStorage>> handles;
            for (const auto& tensor : storage()) {
                const auto more = tensor.backings();
                handles.insert(handles.end(), more.begin(), more.end());
            }
            return tensor::backing_bytes(handles);
        }
        BatchGrowth initial_growth_bytes() const override {
            return owner.config_.preallocate ? request.preallocate_growth() : BatchGrowth{};
        }
        void initialize() override {
            request.reset(1);
            if (owner.config_.preallocate)
                request.preallocate();
        }
        BatchGrowth prefill_growth_bytes(std::int64_t tokens) const override {
            return request.growth_rows(1, tokens, owner.config_.forward.kv_capacity);
        }
        engine::PrefillWorkspaceBytes prefill_workspace_bytes(std::int64_t tokens) const override {
            const auto& config = owner.model_.config;
            const auto heads = *std::max_element(config.heads.begin(), config.heads.end());
            const auto query_bytes = latent_width(config) * sizeof(std::uint16_t);
            const auto output_bytes = config.kv_rank * sizeof(float);
            const auto row_bytes = heads * std::max(query_bytes, output_bytes);
            return {.contiguous_scratch = std::size_t(tokens) * row_bytes};
        }

        Request request;
        const ContinuousBatch& owner;
    };

    Row& row(BatchState* state) const {
        auto* candidate = dynamic_cast<Row*>(state);
        if (!candidate || &candidate->owner != this)
            throw std::invalid_argument("Hy4 row belongs to another batch");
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
    bool supports_mtp() const noexcept override { return bool(model_.draft); }
    bool prefers_uniform_verification() const noexcept override {
        return (model_.device.is_metal() || config_.graph) && !model_.host_indexer();
    }
    bool supports_decode_raw() const noexcept override { return true; }
    bool supports_prefill_workspace_loan() const override { return true; }
    std::size_t prefill_row_bytes() const override { return model_.info().prefill_row_bytes; }
    StepSequence<std::vector<Decoded>> prefill(std::vector<BatchState*> states,
                                               std::vector<tensor::Tensor> ids) override {
        if (states.empty() || states.size() != ids.size())
            throw std::invalid_argument("invalid Hy4 batch prompt");
        std::vector<Decoded> result;
        result.reserve(states.size());
        for (std::size_t i = 0; i < states.size(); ++i) {
            Input input;
            input.ids = std::move(ids[i]);
            auto pass = model_.forward_pass(std::move(input), row(states[i]).request, config_.forward, true);
            while (auto step = pass.next()) {
                if (step.layer)
                    co_yield *step.layer;
                else if (step.value) {
                    const auto& hidden = *step.value;
                    auto tail = ops::slice(hidden, 1, hidden.size(1) - 1, hidden.size(1));
                    result.push_back({.hidden = tail, .raw = model_.draft ? tail : tensor::Tensor{}});
                }
            }
        }
        co_yield std::move(result);
    }

    tensor::Tensor decode(std::span<const BatchRow> rows, tensor::Tensor ids, const tensor::Tensor& host_ids) override {
        const auto states = active(rows);
        const auto count = std::int64_t(states.size());
        if (ids.dim() != 2 || ids.size(0) != count || ids.size(1) != 1)
            throw std::invalid_argument("Hy4 batch decode requires one token per active row");
        std::vector<Lane> lanes;
        lanes.reserve(states.size());
        for (auto* request : states) {
            const auto slot = ops::full(std::array<std::int64_t, 1>{1}, request->cursor, model_.device);
            lanes.push_back({request, slot, request->position_delta ? ops::add(slot, request->position_delta) : slot});
        }
        const auto hashes = pack_hashes(states, host_ids ? host_ids : ops::copy(ids, tensor::Device{tensor::kCPU}));
        auto hidden = evaluate(std::move(ids), lanes, hashes, config_.forward);
        publish_raw(rows, hidden);
        auto result = model_.logits(hidden, true, LogitPrecision::model);
        for (auto* state : states)
            state->advance(1);
        return ops::reshape(result, {count, -1});
    }

#if TYLOINFER_HAS_CUDA
    StepSequence<std::unique_ptr<Plan>> plan(std::span<const BatchRow> rows, bool greedy) override {
        auto job = plan_graph(rows, active(rows), greedy, 1);
        while (auto step = job.next()) {
            if (step.graph)
                co_yield *step.graph;
            else if (step.value)
                co_yield std::move(*step.value);
        }
    }

    StepSequence<std::unique_ptr<Plan>> plan_graph(std::span<const BatchRow> rows, std::vector<Request*> states,
                                                   bool greedy, std::int64_t width, RouteRows routes = {}) {
        if (!config_.graph || model_.host_indexer() || !mfq_cuda_graph_capture_supported())
            co_return;
        if (states.empty())
            co_return;
        std::int64_t past = model_.metadata().max_position_embeddings, required = 0;
        for (const auto& item : rows)
            if (item.eligible) {
                const auto maximum = model_.metadata().max_position_embeddings;
                required = std::max(required, item.position + std::min(item.remaining, maximum - item.position));
                past = std::min(past, item.position);
            }
        const bool indexed =
            std::ranges::any_of(model_.blocks, [](const auto& block) { return block.attention == Block::indexed; });
        if (indexed && past + width <= model_.config.index_budget && required > model_.config.index_budget)
            co_return;
        auto reserved = ::decode_graph_bucket(required, model_.metadata().max_position_embeddings);
        if (indexed && required <= model_.config.index_budget)
            reserved = std::min(reserved, model_.config.index_budget);
        const auto cell = graphs_.find({width, greedy, routes.offset, routes.total});
        const bool reuse = cell != graphs_.end() && cell->second.states == states && cell->second.reserve == reserved &&
                           cell->second.window->matches(storage(states));
        auto result = std::make_unique<GraphPlan>();
        result->states = std::move(states);
        result->reserve = reserved;
        result->width = width;
        result->routes = routes;
        result->rebuild = !reuse;
        if (!reuse) {
            if (!batch_graph_has_runway(rows, config_.minimum))
                co_return;
            gpu::RoutedGraphRequirements experts;
            for (const auto& block : model_.blocks)
                if (const auto* moe = std::get_if<Moe>(&block.ffn)) {
                    if (!gpu::routed_graph_requirements(moe->gate_up, moe->down, moe->activation, model_.device,
                                                        result->states.size() * width, moe->top_k, 1, &experts))
                        co_return;
                }
            co_yield GraphRequest{GraphPhase::ready};
            result->growth = gpu::batch_graph_fixed_growth(model_.device, false, result->states.size() * width, experts,
                                                           &result->pinned_growth);
            result->routed_upload_bytes = experts.peak_images;
            for (const auto* state : result->states) {
                const auto growth = state->growth_rows(1, width, reserved);
                result->growth.insert(result->growth.end(), growth.begin(), growth.end());
                for (const auto& layer : state->layers)
                    for (const auto* tensor : {&layer.pending_values, &layer.pending_logits})
                        if (tensor->defined())
                            result->growth.emplace_back(tensor->device(), tensor->nbytes());
            }
            if (const auto& store = model_.offload()) {
                const auto encoded_width = model_.stored_width();
                auto stage_bytes = std::size_t{0};
                auto metadata_bytes = std::size_t{0};
                std::vector<std::int64_t> staged_lengths;
                for (const auto& block : model_.blocks)
                    if (model_.offloaded(block)) {
                        const auto columns = block.attention == Block::indexed
                                                 ? std::min(reserved, model_.config.index_budget)
                                                 : reserved;
                        const auto slots = std::min(reserved, width * columns);
                        stage_bytes = engine::prefill_budget_add(
                            stage_bytes, (std::size_t(width * (encoded_width + columns)) + 1) * sizeof(std::int32_t));
                        metadata_bytes = engine::prefill_budget_add(
                            metadata_bytes,
                            (std::size_t(width * columns) + 1) * sizeof(std::int32_t) + width * sizeof(std::int64_t));
                        if (std::ranges::find(staged_lengths, slots) != staged_lengths.end())
                            continue;
                        staged_lengths.push_back(slots);
                        const auto rows = slots * std::ssize(result->states);
                        const auto layout = state::KvOffloadStore::gather_layout(rows, encoded_width, tensor::kInt32);
                        if (auto gather = store->find_graph_gather(layout)) {
                            result->gathers.push_back(std::move(gather));
                        } else {
                            result->growth.emplace_back(model_.device, layout.gpu_bytes());
                            result->growth.emplace_back(tensor::Device{tensor::kCPU}, layout.host_bytes());
                            gpu::add_graph_pinned_growth(&result->pinned_growth, model_.device, layout.host_bytes());
                        }
                    }
                result->growth.emplace_back(model_.device, stage_bytes * result->states.size());
                result->growth.emplace_back(tensor::Device{tensor::kCPU}, metadata_bytes * result->states.size());
                gpu::add_graph_pinned_growth(&result->pinned_growth, model_.device, metadata_bytes,
                                             result->states.size());
            }
            result->restores_routed_on_install = true;
        }
        co_yield std::unique_ptr<Plan>(std::move(result));
    }

    StepSequence<std::optional<tensor::Tensor>> capture(std::span<const BatchRow> rows, const tensor::Tensor& host_ids,
                                                        bool greedy, const Plan& candidate) override {
        if (active(rows) != static_cast<const GraphPlan&>(candidate).states)
            throw std::logic_error("Hy4 graph membership changed before capture");
        auto job = capture_graph(host_ids, greedy, candidate);
        while (auto step = job.next()) {
            if (step.graph)
                co_yield *step.graph;
            else if (step.value) {
                auto& result = *step.value;
                publish_raw(rows, result.hidden);
                co_yield std::optional<tensor::Tensor>(greedy ? std::move(result.ids) : std::move(result.logits));
            }
        }
    }

    StepSequence<Decoded> capture_graph(const tensor::Tensor& host_ids, bool greedy, const Plan& candidate) {
        const auto& plan = static_cast<const GraphPlan&>(candidate);
        const auto& states = plan.states;
        const auto count = std::int64_t(states.size());
        const auto width = plan.width, rows = count * width;
        const bool verify = width > 1;
        if (!host_ids.device().is_cpu() || host_ids.scalar_type() != tensor::kInt64 || host_ids.numel() != rows ||
            !host_ids.dense().is_contiguous())
            throw std::invalid_argument("invalid Hy4 graph token packet");
        if (!stream_)
            stream_ = std::make_unique<gpu::DecodeStream>();
        const auto consumer = gpu::current_stream(model_.device.index);
        auto scope = stream_->enter();
        const auto key = std::tuple{width, greedy, plan.routes.offset, plan.routes.total};
        if (plan.rebuild) {
            graphs_.erase(key);
            if (plan.routes.total)
                std::erase_if(graphs_, [&](const auto& entry) {
                    return std::get<0>(entry.first) == width && std::get<3>(entry.first);
                });
            for (auto* state : states)
                prepare_state(*state, plan.reserve, width);
            std::erase_if(graphs_, [&](const auto& entry) {
                return !entry.second.window->matches(storage(entry.second.states));
            });
            auto& cell = graphs_[key];
            cell.reserve = plan.reserve;
            cell.states = states;
            cell.window = std::make_unique<gpu::DecodeWindow>(false, count > 1);
            cell.window->set_profile_geometry(verify ? "hy4_verify" : "batch_decode", int(rows));
            for (const auto& [other, entry] : graphs_)
                if (other != key) {
                    cell.window->share_pool(*entry.window);
                    break;
                }
            cell.window->prepare_pool();
            cell.inputs.allocate(*cell.window, model_.device, rows);
        }
        auto& cell = graphs_.at(key);
        const auto* ids = host_ids.dense().data_ptr<std::int64_t>();
        for (std::int64_t lane = 0; lane < count; ++lane) {
            for (std::int64_t token = 0; token < width; ++token) {
                const auto at = lane * width + token;
                const auto position = states[lane]->position() + token;
                cell.inputs.set(at, ids[at], position + states[lane]->position_delta, position + 1);
            }
        }
        cell.inputs.upload();
        std::vector<std::pair<Hash*, decltype(std::declval<Hash&>().snapshot())>> hashes;
        for (auto* state : states)
            if (state->hash)
                hashes.emplace_back(&*state->hash, state->hash->snapshot());
        try {
            if (verify)
                for (auto* state : states)
                    if (state->hash)
                        state->hash->begin_speculative();
            if (const auto packet = pack_hashes(states, host_ids, width)) {
                if (cell.engram.empty())
                    cell.engram.resize(model_.blocks.size());
                for (std::size_t i = 0; i < model_.blocks.size(); ++i) {
                    const auto& block = model_.blocks[i];
                    if (block.engram.slot < 0)
                        continue;
                    auto data = read_engram(model_, block.engram, *packet, count, width);
                    auto& fixed = cell.engram[i];
                    if (!fixed.values.defined())
                        fixed = std::move(data);
                    else {
                        ops::copy_into(fixed.values, data.values);
                        ops::copy_into(fixed.valid, data.valid);
                    }
                }
            }
            if (!cell.window->valid()) {
                struct SavedLayer {
                    Layer* layer;
                    tensor::Tensor values, logits, selection;
                    std::vector<std::int64_t> positions;
                };
                std::vector<SavedLayer> saved;
                for (auto* state : states)
                    for (auto& layer : state->layers) {
                        SavedLayer item{
                            &layer,
                            layer.pending_values.defined() ? ops::clone(layer.pending_values) : tensor::Tensor{},
                            layer.pending_logits.defined() ? ops::clone(layer.pending_logits) : tensor::Tensor{},
                            layer.selection,
                            {}};
                        for (const auto& sequence : layer.sequences)
                            item.positions.push_back(sequence.position());
                        saved.push_back(std::move(item));
                    }
                const auto restore = [&] {
                    if (verify)
                        for (auto* state : states)
                            state->verification.reset();
                    for (const auto& item : saved) {
                        auto& layer = *item.layer;
                        if (item.values.defined())
                            ops::copy_into(layer.pending_values, item.values);
                        if (item.logits.defined())
                            ops::copy_into(layer.pending_logits, item.logits);
                        layer.selection = item.selection;
                        for (std::size_t i = 0; i < item.positions.size(); ++i)
                            if (layer.sequences[i].position() > item.positions[i])
                                layer.sequences[i].truncate(item.positions[i]);
                    }
                };
                auto recording = gpu::record_batch_forward(
                    *cell.window, *stream_, scope, cell.output,
                    [&] {
                        const auto& data = cell.inputs.tensor().dense();
                        const auto position = data.select(0, 1), slots = data.select(0, 2) - 1.0;
                        std::vector<Lane> lanes;
                        lanes.reserve(states.size());
                        for (std::size_t i = 0; i < states.size(); ++i)
                            lanes.push_back(
                                {states[i], slots.narrow(0, i * width, width), position.narrow(0, i * width, width)});
                        auto options = config_.forward;
                        options.kv_capacity = plan.reserve;
                        if (verify)
                            for (const auto& lane : lanes) {
                                lane.state->verification =
                                    Verification{lane.state->cursor, lane.cache_positions,
                                                 std::vector<Verification::Layer>(model_.blocks.size())};
                            }
                        GraphOutput result;
                        result.decoded.hidden = evaluate(data.select(0, 0).reshape({count, width}), lanes, {}, options,
                                                         cell.engram, plan.routes);
                        auto logits = model_.logits(result.decoded.hidden, true, LogitPrecision::model);
                        if (greedy) {
                            result.decoded.ids = gpu::batch_graph_readout(ops::reshape(logits, {rows, -1}), true);
                        } else {
                            result.decoded.logits = verify ? std::move(logits) : ops::reshape(logits, {count, -1});
                        }
                        if (verify)
                            for (auto* state : states)
                                result.journals.push_back(std::move(*state->verification));
                        for (auto* state : states)
                            for (auto& layer : state->layers)
                                if (layer.selection.defined())
                                    result.selections.emplace_back(&layer, layer.selection);
                        return result;
                    },
                    restore, {}, {},
                    [&] {
                        for (auto& item : saved) {
                            item.values = {};
                            item.logits = {};
                        }
                    },
                    plan.routed_upload_bytes);
                while (auto step = recording.next())
                    if (step.graph)
                        co_yield *step.graph;
                cell.window->retain(storage(states));
                ++captures_;
                scope.reset();
                co_yield GraphRequest{GraphPhase::installed};
                scope = stream_->enter();
            }
            cell.window->replay_to(*stream_, consumer);
        } catch (...) {
            for (auto& [hash, saved] : hashes)
                hash->restore(saved);
            for (auto* state : states)
                for (auto& layer : state->layers)
                    for (auto& sequence : layer.sequences)
                        if (sequence.position() > state->cursor)
                            sequence.truncate(state->cursor);
            clear();
            throw;
        }
        for (const auto& [layer, selection] : cell.output.selections)
            layer->selection = selection;
        if (verify)
            for (std::size_t i = 0; i < states.size(); ++i) {
                auto& state = *states[i];
                state.verification = cell.output.journals[i];
                state.verification->start = state.cursor;
            }
        for (auto* state : states)
            state->advance(width);
        ++replays_;
        scope.reset();
        auto result = cell.output.decoded;
        result.initialized = plan.rebuild;
        co_yield std::move(result);
    }

#else
    StepSequence<std::unique_ptr<Plan>> plan(std::span<const BatchRow>, bool) override { co_return; }
    StepSequence<std::optional<tensor::Tensor>> capture(std::span<const BatchRow>, const tensor::Tensor&, bool,
                                                        const Plan&) override {
        co_return;
    }

#endif
    StepSequence<std::vector<Decoded>> verify(std::vector<BatchState*> batch, std::vector<tensor::Tensor> ids,
                                              std::span<const VerificationRow> window) override {
        if (batch.empty() || batch.size() != ids.size() || batch.size() != window.size())
            throw std::invalid_argument("invalid Hy4 verification batch");
        std::vector<BatchRow> rows;
        std::vector<std::int64_t> host;
        const auto maximum = model_.metadata().max_position_embeddings;
        for (std::size_t i = 0; i < batch.size(); ++i) {
            auto& request = row(batch[i]).request;
            if (request.cursor <= 0 || request.verification || ids[i].numel() <= 0 ||
                ids[i].numel() > maximum - request.cursor || ids[i].numel() != std::ssize(window[i].tokens))
                throw std::invalid_argument("invalid Hy4 verification window");
            rows.push_back({batch[i], 0, request.cursor, window[i].remaining, true, false});
            host.insert(host.end(), window[i].tokens.begin(), window[i].tokens.end());
        }

        std::vector<Decoded> result;
        result.reserve(rows.size());
        const bool uniform = verification_group_size(window) == rows.size();
        std::int64_t offset = 0;
        for (std::size_t first = 0; first < rows.size();) {
            const auto end = first + verification_group_size(window.subspan(first));
            const std::span group{rows.data() + first, end - first};
            const auto width = ids[first].numel();
            const auto count = std::int64_t(group.size());
            const RouteRows routes = uniform ? RouteRows{} : RouteRows{offset, std::ssize(host)};
#if TYLOINFER_HAS_CUDA
            std::unique_ptr<Plan> plan;
            auto planning = plan_graph(group, active(group), false, width, routes);
            while (auto step = planning.next()) {
                if (step.graph)
                    co_yield *step.graph;
                else if (step.value)
                    plan = std::move(*step.value);
            }
            if (plan) {
                if (plan->rebuild)
                    co_yield GraphRequest{GraphPhase::admit, nullptr, plan->growth, false, plan->pinned_growth};
                auto tokens = ops::tensor(std::span<const std::int64_t>{host}.subspan(offset, count * width),
                                          tensor::Device{tensor::kCPU});
                auto graph = capture_graph(tokens, false, *plan);
                while (auto step = graph.next()) {
                    if (step.graph)
                        co_yield *step.graph;
                    else if (step.value) {
                        auto& output = *step.value;
                        for (std::int64_t i = 0; i < count; ++i)
                            result.push_back({.raw = ops::slice(output.hidden, 0, i, i + 1),
                                              .logits = ops::slice(output.logits, 0, i, i + 1),
                                              .initialized = output.initialized});
                        if (width > 1) {
                            ++verification_replays_;
                            verification_tokens_ += count * width;
                            if (count > 1)
                                ++joint_verification_replays_;
                        }
                    }
                }
            } else {
                graphs_.erase({width, false, routes.offset, routes.total});
#endif
                if (model_.device.is_cuda()) {
                    std::size_t workspace = 0;
                    for (auto i = first; i < end; ++i)
                        workspace = std::max(workspace, batch[i]->prefill_workspace_bytes(width).contiguous_scratch);
                    {
                        // Avoid GCC 11/12 coroutine lowering of an initializer list using this.
                        GraphRequest admission{GraphPhase::admit};
                        admission.growth.emplace_back(model_.device, workspace);
                        co_yield std::move(admission);
                    }
                    auto fallback_offset = offset;
                    for (auto i = first; i < end; ++i) {
                        auto& request = row(batch[i]).request;
                        Input input{.ids = ops::copy(ids[i], model_.device),
                                    .confirmed = width > 1 ? 1 : 0,
                                    .host_ids = ids[i]};
                        auto pass = model_.forward_pass(std::move(input), request, config_.forward, true,
                                                        {fallback_offset, std::ssize(host)});
                        while (auto step = pass.next()) {
                            if (step.layer)
                                co_yield *step.layer;
                            else if (step.value) {
                                auto logits = model_.logits(*step.value, true, LogitPrecision::model);
                                result.push_back({.raw = std::move(*step.value), .logits = std::move(logits)});
                            }
                        }
                        fallback_offset += width;
                    }
                } else {
                    std::size_t workspace = 0;
                    for (auto i = first; i < end; ++i)
                        workspace = engine::prefill_budget_add(
                            workspace, batch[i]->prefill_workspace_bytes(width).contiguous_scratch);
                    {
                        GraphRequest admission{GraphPhase::admit};
                        admission.growth.emplace_back(model_.device, workspace);
                        co_yield std::move(admission);
                    }
                    std::vector<Lane> lanes;
                    auto states = active(group);
                    for (auto* request : states) {
                        auto positions = ops::arange(request->cursor, request->cursor + width, model_.device);
                        if (width > 1) {
                            request->verification = Verification{
                                request->cursor, positions, std::vector<Verification::Layer>(model_.blocks.size())};
                            if (request->hash)
                                request->hash->begin_speculative();
                        }
                        lanes.push_back(
                            {request, positions,
                             request->position_delta ? ops::add(positions, request->position_delta) : positions});
                    }
                    const auto host_ids =
                        ops::reshape(ops::tensor(std::span<const std::int64_t>{host}.subspan(offset, count * width),
                                                 tensor::Device{tensor::kCPU}),
                                     {count, width});
                    const auto hashes = pack_hashes(states, host_ids, width);
                    const auto packed = ops::copy(host_ids, model_.device);
                    auto hidden = evaluate(packed, lanes, hashes, config_.forward, {}, routes);
                    auto logits = model_.logits(hidden, true, LogitPrecision::model);
                    for (std::int64_t i = 0; i < count; ++i) {
                        states[i]->advance(width);
                        result.push_back(
                            {.raw = ops::slice(hidden, 0, i, i + 1), .logits = ops::slice(logits, 0, i, i + 1)});
                    }
                }
#if TYLOINFER_HAS_CUDA
            }
#endif
            if (result.size() != end)
                throw std::logic_error("Hy4 verification returned an invalid row count");
            offset += count * width;
            first = end;
        }
        co_yield std::move(result);
    }

#if TYLOINFER_HAS_CUDA
    void release(BatchState& state) override {
        const auto* request = &row(&state).request;
        std::erase_if(graphs_, [request](const auto& entry) {
            const auto& states = entry.second.states;
            return std::ranges::find(states, request) != states.end();
        });
    }
    bool release_verification_workspace() override {
        return std::erase_if(graphs_, [](const auto& entry) {
                   const auto& [width, greedy, offset, total] = entry.first;
                   return width > 1 || total != 0;
               }) != 0;
    }
    bool pause_decode(BatchState& state) override {
        const auto* target = &row(&state).request;
        return std::ranges::any_of(graphs_, [&](const auto& entry) {
            return entry.second.states.size() == 1 && entry.second.states.front() == target;
        });
    }
    void recover() override { clear(); }
    void clear() override { graphs_.clear(); }

#else
    void release(BatchState& state) override { (void)row(&state); }
    bool release_verification_workspace() override { return false; }
    void recover() override {}
    void clear() override {}

#endif
    tyloi::engine::Metrics metrics() const override {
        return {{"continuous_batching_cuda_graph_captures", double(captures_)},
                {"continuous_batching_cuda_graph_replays", double(replays_)},
                {"continuous_batching_mtp_target_graph_replays", double(verification_replays_)},
                {"continuous_batching_mtp_target_graph_tokens", double(verification_tokens_)},
                {"continuous_batching_mtp_joint_target_graph_replays", double(joint_verification_replays_)}};
    }

  private:
    static void publish_raw(std::span<const BatchRow> rows, const tensor::Tensor& hidden) {
        std::int64_t index = 0;
        for (const auto& row : rows)
            if (row.eligible) {
                if (row.raw_output)
                    *row.raw_output = ops::slice(hidden, 0, index, index + 1);
                ++index;
            }
    }
    std::vector<Request*> active(std::span<const BatchRow> rows) const {
        std::vector<Request*> result;
        for (const auto& item : rows)
            if (item.eligible) {
                auto& request = row(item.state).request;
                if (request.position() != item.position || request.batch != 1)
                    throw std::invalid_argument("Hy4 batch decode row has a different position");
                result.push_back(&request);
            }
        return result;
    }
    static std::vector<tensor::Tensor> storage(const std::vector<Request*>& states) {
        std::vector<tensor::Tensor> result;
        for (const auto* state : states)
            for (const auto& layer : state->layers)
                for (const auto* tensor : {&layer.kv, &layer.records, &layer.pending_values, &layer.pending_logits})
                    if (tensor->defined())
                        result.emplace_back(*tensor);
        return result;
    }
    void prepare_state(Request& state, std::int64_t planned, std::int64_t tokens) const {
        const auto& config = model_.config;
        const auto options = tensor::TensorOptions{}.device(model_.device).dtype(tensor::kFloat16);
        for (std::size_t i = 0; i < model_.blocks.size(); ++i) {
            const auto& block = model_.blocks[i];
            auto& layer = state.layers[i];
            if (!model_.offloaded(block))
                grow(layer.kv, 1, kv_capacity(model_, block, state.cursor, tokens, planned), latent_width(config),
                     options, state.cursor, block.attention == Block::sliding ? config.window : 0);
            else if (layer.sequences.empty())
                layer.sequences.push_back(model_.sequence());
            if (block.attention != Block::indexed)
                continue;
            grow_index(layer, model_, 1, index_capacity(config, planned), state.cursor / config.group_size);
            if (!layer.pending_values.defined()) {

#if TYLOINFER_HAS_CUDA
                const gpu::ResidentAllocationScope resident;
#endif

                layer.pending_values =
                    ops::zeros({1, config.group_size, config.index_width}, options.dtype(tensor::kFloat32));
                layer.pending_logits =
                    ops::zeros({1, config.group_size, config.index_width}, options.dtype(tensor::kFloat32));
            }
        }
    }
    std::optional<HashBatch> pack_hashes(const std::vector<Request*>& states, const tensor::Tensor& host_ids,
                                         std::int64_t tokens = 1) const {
        const auto batch = std::int64_t(states.size());
        std::optional<HashBatch> hashes;
        if (model_.engram_parameters) {
            const auto host = host_ids;
            for (std::int64_t i = 0; i < batch; ++i) {
                const auto item = states[i]->hash->forward(host.dense().data_ptr<int64_t>() + i * tokens, 1,
                                                           int(tokens), states[i]->position());
                const auto columns = tokens * item.columns;
                if (!hashes) {
                    hashes.emplace(HashBatch{int(batch), int(tokens), item.layers, item.columns});
                    hashes->values.resize(std::size_t(batch) * item.layers * columns);
                }
                for (int layer = 0; layer < item.layers; ++layer)
                    std::copy_n(item.layer_data(layer), columns,
                                hashes->values.data() + (std::size_t(layer) * batch + i) * columns);
            }
        }
        return hashes;
    }
    tensor::Tensor evaluate(tensor::Tensor ids, std::span<const Lane> lanes, const std::optional<HashBatch>& hashes,
                            const ForwardOptions& options, std::span<const EngramRows> staged = {},
                            RouteRows routes = {}) const {
        const auto batch = std::int64_t(lanes.size());
        const auto hidden = model_.metadata().hidden_size, tokens = ids.size(1);
        auto streams = ops::contiguous(ops::expand(
            ops::unsqueeze(ops::cast(model_.embedding(ids, options.primary), stream_type(model_.device)), 2),
            {batch, tokens, model_.metadata().hc_mult, hidden}));
        return run_layers(model_, std::move(streams), ids, lanes, hashes, options, staged, routes);
    }
    const Model& model_;
    BatchConfig config_;
#if TYLOINFER_HAS_CUDA
    std::unique_ptr<gpu::DecodeStream> stream_;
    std::map<std::tuple<std::int64_t, bool, std::int64_t, std::int64_t>, GraphCell> graphs_;

#endif
    std::uint64_t captures_ = 0, replays_ = 0;
    std::uint64_t verification_replays_ = 0, verification_tokens_ = 0, joint_verification_replays_ = 0;
};

void Request::release_graphs() { decode_graphs.reset(); }

#if TYLOINFER_HAS_CUDA
StepSequence<Decoded> Model::decode(Input input, State& value, const ForwardOptions& forward,
                                    const DecodeOptions& options) const {
    auto* state = dynamic_cast<Request*>(&value);
    if (!state || &state->model != this || !options.enabled || !input.ids || !input.ids.is_cuda() || input.positions ||
        input.cache_positions || input.lengths || input.suffix || state->cursor <= 0 || state->batch != 1 ||
        state->verification)
        co_return;
    const auto [batch, width] = input.shape();
    const auto limit = metadata().max_position_embeddings;
    if (batch != 1 || width < 1 || width > limit - state->cursor ||
        (width == 1 ? input.confirmed != 0
                    : !draft || input.confirmed != 1 || width > draft->maximum_draft_depth() + 1))
        co_return;
    if (!state->decode_graphs) {
        BatchConfig config;
        config.slots = 1;
        config.graph = true;
        config.forward = forward;
        state->decode_graphs = std::make_shared<ContinuousBatch>(*this, config);
    }
    const auto end = std::clamp(options.reserve_until, state->cursor + width, limit);
    const bool greedy = width == 1 && (options.projection == DecodeOptions::Projection::greedy ||
                                       options.readout == DecodeOptions::Readout::greedy);
    const std::array<BatchRow, 1> rows{{{nullptr, 0, state->cursor, end - state->cursor, true, greedy}}};
    auto owner = state->decode_graphs;
    std::unique_ptr<Batch::Plan> plan;
    auto planning = owner->plan_graph(rows, {state}, greedy, width);
    while (auto step = planning.next()) {
        if (step.graph)
            co_yield *step.graph;
        else if (step.value)
            plan = std::move(*step.value);
    }
    if (!plan)
        co_return;
    auto host = ops::contiguous(ops::cast(
        input.host_ids ? input.host_ids : ops::copy(input.ids, tensor::Device{tensor::kCPU}), tensor::kInt64));
    auto graph = owner->capture_graph(host, greedy, *plan);
    while (auto step = graph.next()) {
        if (step.graph)
            co_yield *step.graph;
        else if (step.value) {
            auto& result = *step.value;
            if (input.raw_hidden)
                result.raw = ops::clone(result.hidden);
            co_yield std::move(result);
        }
    }
}

#else
StepSequence<Decoded> Model::decode(Input, State&, const ForwardOptions&, const DecodeOptions&) const { co_return; }

#endif
std::unique_ptr<Batch> Model::make_batch(const BatchConfig& config) const {
    return std::make_unique<ContinuousBatch>(*this, config);
}

Route load_route(const Model& model, const weights::Loader& loader, const std::string& prefix) {
    const auto& config = model.config;
    return std::make_unique<ops::IndependentHc>(
        loader.tensor(prefix + "function"), loader.tensor(prefix + "scale"), loader.tensor(prefix + "base"),
        ops::IndependentHcConfig{config.metadata.hc_mult, config.metadata.rms_norm_eps, config.metadata.hc_eps,
                                 config.hc_magnitude});
}

Block load_layer(const Model& model, const weights::Loader& loader, int index) {
    const auto& config = model.config;
    const auto& type = config.metadata.layer_types.at(index);
    Block block;
    if (type == "sliding_attention")
        block.attention = Block::sliding;
    else if (type == "index_pool_attention")
        block.attention = Block::indexed;
    else if (type != "full_attention")
        throw std::invalid_argument("unknown Hy4 attention type");
    block.heads = config.heads.at(index);
    const auto root = "model.block." + std::to_string(index) + ".";
    const auto a = root + "attention.", m = root + "mlp.";
    const auto dense = [&](const std::string& name) { return ops::contiguous(loader.tensor(name)); };
    block.attention_route = load_route(model, loader, a + "mhc.pre.");
    block.ffn_route = load_route(model, loader, m + "mhc.pre.");
    block.attention_norm = dense(a + "norm.weight");
    block.attention_output_norm = dense(a + "output_norm.weight");
    block.ffn_norm = dense(m + "norm.weight");
    block.ffn_output_norm = dense(m + "output_norm.weight");
    std::vector<tensor::Tensor> projections;
    if (model.device.is_metal())
        projections = loader.group({a + "query_a.weight", a + "key_value_a.weight", a + "gate.weight"});
    block.q_a = projections.empty() ? loader.weight(a + "query_a.weight") : projections[0];
    block.q_b = loader.weight(a + "query_b.weight");
    block.q_norm = dense(a + "query_a_norm.weight");
    block.kv_a = projections.empty() ? loader.weight(a + "key_value_a.weight") : projections[1];
    block.kv_norm = dense(a + "key_value_norm.weight");
    block.key_b = loader.native(a + "key_b.weight");
    block.value_b = loader.native(a + "value_b.weight");
    block.gate = projections.empty() ? loader.weight(a + "gate.weight") : projections[2];
    if (model.device.is_metal()) {
        block.key_b = ops::cast(block.key_b, tensor::kFloat16);
        block.value_b = ops::cast(block.value_b, tensor::kFloat16);
    }
    std::tie(block.key_b, block.value_b) = ops::prepare_latent_weights(block.key_b, block.value_b);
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
        block.ffn = load_dense_ffn(weights, shape, m, DenseFfnRole::target_layer);
    } else {
        auto moe = ::load_moe_weights(loader, m, {.layer = index});
        moe.routing = config.routing;
        moe.top_k = config.expert_top_k;
        moe.swiglu_limit = config.swiglu_limit.at(index);
        if (model.device.is_metal()) {
            moe.shared = assemble_mlp(loader, std::move(moe.shared), DenseFfnRole::shared_expert);
            tyloi::weights::prepare_experts(moe.gate_up, moe.down, moe.top_k, moe.swiglu_limit);
            prepare_moe(moe);
        }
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
            engram.unit =
                ops::cast(ops::full(std::array{config.metadata.hidden_size}, 1, model.device), tensor::kFloat32);
        }
    }
    ops::prepare_latent_projection(block.q_norm, block.kv_norm, block.key_b, block.value_b,
                                   block.attention == Block::sliding ? model.sliding_rope : model.rope, config.kv_rank,
                                   config.metadata.rms_norm_eps);
    block.attention_route->prepare(block.attention_norm, stream_type(model.device));
    block.ffn_route->prepare(block.ffn_norm, stream_type(model.device));
    return block;
}

void load_engram(Model& model, const ModelSource& source, const EngramConfig& config) {
    constexpr auto name = "model.associative_memory.embedding.weight";
    const auto* table = source.find_tensor(name);
    if (!table || !table->shape || table->shape->size() != 2 || table->shape->at(0) <= 0 ||
        table->shape->at(1) != config.row_width || table->nbytes % std::uint64_t(config.row_width) ||
        table->nbytes / std::uint64_t(config.row_width) != std::uint64_t(table->shape->at(0)))
        throw std::invalid_argument("Hy4 FP8 Engram table has an incompatible shape");
    auto reader = weights::retain_row_reader(source, name, model.device.is_metal());
    model.read_engram = std::move(reader.read);
    model.parallel_engram_reads = reader.parallel;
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
        if (id < -1 || id >= parameters->vocabulary)
            throw std::invalid_argument("invalid Hy4 Engram token mapping");
        parameters->token_map.push_back(int(id));
    }
    for (std::size_t i = 0; i < config.offsets.size(); ++i)
        if (config.offsets[i] + config.vocab_sizes[i] > std::uint64_t(table->shape->at(0)))
            throw std::invalid_argument("Hy4 Engram bucket exceeds the table");
    model.engram_parameters = std::move(parameters);
}

#if TYLOINFER_HAS_CUDA
void configure_kv(Model& model, bool packed_requested) {
    const auto& config = model.config;
    const auto maximum = model.metadata().max_position_embeddings;
    if (maximum <= 0)
        throw std::invalid_argument("invalid Hy4 context");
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
    const auto index_row = multiply(ops::pool_record_width(config.index_width), sizeof(std::int16_t));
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
            add(layout.fixed_device_bytes,
                multiply(config.group_size, multiply(config.index_width, 2 * sizeof(float))));
        }
        max_selected = std::max(max_selected,
                                block.attention == Block::indexed ? std::min(maximum, config.index_budget) : maximum);
    }
    if (!layout.resident_bytes) {
        if (packed_requested)
            throw std::invalid_argument("packed latent KV requires at least one non-sliding attention layer");
        return;
    }
    auto& executor = gpu::Executor::current();
    if (model.draft)
        max_selected = std::min(maximum, max_selected + std::min(model.draft->recent_window(), maximum - max_selected));
    const auto gather_rows = std::bit_ceil(std::size_t(max_selected));
    if (gather_rows > std::size_t(std::numeric_limits<std::int64_t>::max()))
        throw std::overflow_error("Hy4 KV gather exceeds the address space");
    layout.staging_bytes = std::max(
        {std::size_t(4096), multiply(config.group_size, multiply(2, packed)),
         engine::prefill_budget_add(
             state::KvOffloadStore::gather_layout(gather_rows, model.stored_width(), tensor::kInt32).gpu_bytes(),
             multiply(gather_rows, raw))});
    layout.block_bytes = multiply(config.group_size, packed);
    if (auto memory = executor.kv_memory()) {
        model.packed_kv = memory->add_packed(layout);
    } else {
        model.legacy_offload = executor.kv_offload();
        if (model.legacy_offload &&
            model.legacy_offload->config().buffer_bytes / 2 < multiply(config.group_size, packed))
            throw std::invalid_argument("kv_memory_insufficient: streamed KV budget cannot stage one latent block");
    }
}
#else
void configure_kv(Model&, bool packed) {
    if (packed)
        throw std::invalid_argument("Metal latent KV requires FP16 storage");
}
#endif

} // namespace

void load(std::unique_ptr<CausalModel>& owner, std::shared_ptr<const ModelSource> source, std::string_view definition,
          const weights::Loader& loader, weights::LayerPlacementConfig& placement, const LoadOptions& options) {
    validate_model_source(*source);
    auto model = std::make_unique<Model>();
    model->graph = graph(*source);
    model->config = Config::from_json(definition);
    model->device = loader.placement.target;
    auto& config = model->config;
    auto& meta = config.metadata;
    if (model->graph.backbone != meta.model_type || model->graph.topology.text_layers != meta.num_hidden_layers)
        throw std::invalid_argument("Hy4 model graph and config differ");
    if (model->device.is_cpu() || placement.enabled() || loader.placement.tensor.enabled() || options.gpu_layers >= 0 ||
        !options.cpu_offload_layers.empty())
        throw std::invalid_argument("Hy4 requires one GPU device for dense computation");
    if (options.kv_quantization.enabled())
        model->latent_bits = options.kv_quantization.key_bits();
    if (options.context > meta.max_position_embeddings)
        throw std::invalid_argument("--ctx-size exceeds the Hy4 context");
    if (options.context > 0)
        meta.max_position_embeddings = options.context;
    placement.prepare(meta.num_hidden_layers);
    model->rope = ops::rope_table(meta.max_position_embeddings, meta.rotary_dim, meta.rope_base, model->device);
    model->sliding_rope =
        ops::rope_table(meta.max_position_embeddings, meta.rotary_dim, config.sliding_rope_base, model->device);
    const auto independent_output = !meta.tie_word_embeddings && loader.has("model.output.weight");
    model->embed = loader.embedding("model.token_embedding.weight", independent_output);
    model->head = independent_output ? loader.weight("model.output.weight") : model->embed;
    model->output_norm = loader.tensor("model.output_norm.weight");
    model->output_route = load_route(*model, loader, "model.mhc.pre.");
    if (config.engram)
        load_engram(*model, *source, *config.engram);
    model->blocks.reserve(meta.num_hidden_layers);
    for (int index = 0; index < meta.num_hidden_layers; ++index) {
        const auto progress = loader.track_layer(index, meta.num_hidden_layers);
        model->blocks.push_back(load_layer(*model, loader, index));
    }
    if (options.optional_components && !options.dflash2_draft_path.empty()) {
        model->draft =
            load_dfly2(*model, config, model->rope, *source, loader, io::path_from_utf8(options.dflash2_draft_path));
        for (const auto layer : model->draft->index_layers())
            model->blocks.at(layer).retain_selection = true;
    }
    configure_kv(*model, options.kv_quantization.enabled());
    owner = std::move(model);
}

} // namespace tyloi::models::hy4_flash
