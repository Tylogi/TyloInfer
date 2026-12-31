#include "engine/models/deepseek_v41/state.h"
#include "engine/models/deepseek_v41/ops.h"
#include "engine/models/session/snapshot.h"
#include "engine/models/deepseek_v41/snapshot.h"
#include "engine/models/session/state.h"
#include "engine/weights/layout/prefetch.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace tyloi::cuda::deepseek_v41_runtime {
SharedState::SharedState(const CommonConfig& config, const ModelTables& tables)
    : config(config), tables(tables), layers(static_cast<std::size_t>(config.n_layers)),
      engram_hash(std::make_unique<EngramHashState>(tables.engram_parameters)),
      engram_states(static_cast<std::size_t>(config.n_layers)) {
    for (const auto* memory : tables.engram_prefetch)
        engram_states.at(static_cast<std::size_t>(memory->layer_id())) = memory->make_state();
}
} // namespace tyloi::cuda::deepseek_v41_runtime

namespace tyloi::cuda::deepseek_v41 {

using deepseek_v41_runtime::Block;

namespace {
bool session_tensor(const tensor::Tensor& value, int64_t tokens, int64_t width, tensor::ScalarType dtype, int original,
                    int target) {
    if (!value || !value.defined())
        return false;
    const bool device = original == -1 ? value.device() == tensor::Device(tensor::kCUDA, target)
                                       : original == target && value.device() == tensor::Device(tensor::kCPU);
    return device && !value.is_encoded() && (original == -1 || value.is_contiguous()) && value.dim() == 3 &&
           value.size(0) == 1 && value.size(1) == tokens && value.size(2) == width && value.scalar_type() == dtype &&
           value.representation<tensor::DenseTensor>();
}

void validate_layer(const Block& block, const tyloi::models::deepseek_v41::BlockSnapshot& saved, int64_t position) {
    const auto& config = block.config;
    const auto tensor = [&](const tensor::Tensor& value, int64_t rows, int64_t width, tensor::ScalarType dtype) {
        return session_tensor(value, rows, width, dtype, saved.original_device, block.cuda_device);
    };
    const bool local = tensor(saved.local_kv, config.sliding_window, config.head_dim, tensor::kFloat16);
    bool global = saved.compressed_length == 0 && saved.partial_length == 0 && !saved.compressed_kv && !saved.index_k &&
                  !saved.partial_kv && !saved.partial_score;
    if (block.kv_source()) {
        global = block.ratio > 0 && saved.compressed_length == position / block.ratio &&
                 saved.compressed_length <= std::max<int64_t>(1, block.max_context / block.ratio) &&
                 saved.partial_length == (block.ratio > 1 ? position % block.ratio : 0) &&
                 tensor(saved.compressed_kv, saved.compressed_length, config.head_dim, tensor::kFloat16) &&
                 tensor(saved.index_k, saved.compressed_length, config.index_head_dim, tensor::kFloat16);
        if (block.ratio > 1)
            global = global && tensor(saved.partial_kv, block.ratio, config.head_dim, tensor::kFloat32) &&
                     tensor(saved.partial_score, block.ratio, config.head_dim, tensor::kFloat32);
        else
            global = global && !saved.partial_kv && !saved.partial_score;
    }
    if (!local || !global)
        throw CudaSessionStateError("DeepSeek-V4.1 session layer geometry is incompatible");
}
} // namespace

tyloi::models::SnapshotSize snapshot_size(const State& state, const tyloi::models::Mtp* mtp) {
    std::size_t incoming = 256; // Rolling Engram history and scalar metadata.
    const auto prefix_bytes = [](const auto& tensor, int64_t rows) -> std::size_t {
        return tensor.defined() ? std::size_t(tensor.size(0)) * rows * tensor.size(2) * tensor.element_size() : 0;
    };
    for (const auto& item : state.model_.blocks) {
        if (!(state.shared && item->layer >= 0 && item->layer < std::int64_t(state.shared->layers.size())))
            throw std::runtime_error("DeepSeek-V4.1 layer state is not allocated");
        const auto& layer = state.shared->layers[static_cast<std::size_t>(item->layer)];
        incoming += session_tensor_bytes(layer.local_kv) + session_tensor_bytes(layer.partial_kv) +
                    session_tensor_bytes(layer.partial_score) +
                    prefix_bytes(layer.compressed_kv, layer.compressed_length) +
                    prefix_bytes(layer.index_k, layer.compressed_length);
    }
    if (mtp) {
        const auto& c = state.shared->config;
        incoming += std::size_t(c.sliding_window) * sizeof(mfq_half) *
                    (c.n_mtp_layers * c.head_dim + c.hidden * c.dspark_target_layer_ids.size());
    }
    return {incoming, incoming};
}

State::State(Model& model)
    : shared(std::make_unique<deepseek_v41_runtime::SharedState>(model.config, model.tables)), model_(model) {}

State::~State() = default;

void State::set_image_mask(tensor::Tensor mask) {
    auto& state = *shared;
    if (!mask) {
        state.image_mask = {};
        state.text_rows = {};
        state.routing_mask = {};
        state.text_row_ids.clear();
        return;
    }
    const auto& dense = mask.dense();
    if (!(dense.is_cpu() && dense.dim() == 2 && dense.is_contiguous() && dense.scalar_type() == tensor::kUInt8))
        throw std::runtime_error("DeepSeek-V4.1 image mask must be contiguous CPU uint8 [B,T]");
    std::vector<int64_t> images;
    state.text_row_ids.clear();
    const auto* flags = dense.data_ptr<uint8_t>();
    for (int64_t i = 0; i < dense.numel(); ++i)
        (flags[i] ? images : state.text_row_ids).push_back(i);
    if (images.empty()) {
        set_image_mask({});
        return;
    }
    auto options = tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kInt64);
    auto text = ::tyloi::cuda::tensor(state.text_row_ids, options);
    auto routing = dense.reshape({-1, 1}).to(tensor::kCUDA).to(tensor::kBool);
    state.image_mask = dense;
    state.text_rows = std::move(text);
    state.routing_mask = std::move(routing);
}

void State::begin_forward(bool capture_raw_hidden) {
    shared->capture_dspark_targets = capture_raw_hidden;
    shared->dspark_target_hiddens.clear();
    if (capture_raw_hidden)
        shared->dspark_target_hiddens.resize(model_.config.dspark_target_layer_ids.size());
}

std::vector<std::pair<tensor::Device, std::size_t>> State::reset_growth(std::int64_t batch) const {
    if (batch <= 0 || batch > std::numeric_limits<int>::max())
        throw std::invalid_argument("DeepSeek-V4.1 Engram batch must be positive and fit in int");
    const auto bytes = shared->engram_hash->reset_growth(static_cast<int>(batch));
    return bytes ? std::vector<std::pair<tensor::Device, std::size_t>>{{tensor::Device(tensor::kCPU), bytes}}
                 : std::vector<std::pair<tensor::Device, std::size_t>>{};
}

void State::reset(std::int64_t next_batch) {
    cache_pos = decode_position_delta = 0;
    speculative_start = -1;
    speculative_confirmed = 0;
    speculative_suffix_forward = false;
    batch = next_batch;
    for (auto& layer : shared->layers)
        layer = {};
    shared->reset_session(next_batch);
}

void State::allocate() {
    const weights::Resident resident;
    for (auto& block : model_.blocks)
        block->reset(*shared, batch);
}

namespace {
std::size_t block_allocation_bytes(const Block& block, std::int64_t batch, tensor::Device device) {
    const auto bytes = [&](std::int64_t rows, std::int64_t width, tensor::ScalarType dtype) {
        if (rows <= 0 || width <= 0)
            throw std::invalid_argument("invalid DeepSeek-V4.1 cache dimensions");
        const std::array<std::int64_t, 3> shape{batch, rows, width};
        return tensor::make_contiguous_view(nullptr, shape, dtype, device).nbytes();
    };
    auto total = bytes(block.config.sliding_window, block.config.head_dim, tensor::kFloat16);
    const auto add = [&](std::size_t value) {
        if (total > std::numeric_limits<std::size_t>::max() - value)
            throw std::overflow_error("DeepSeek-V4.1 state byte count overflow");
        total += value;
    };
    if (block.kv_source()) {
        if (block.ratio <= 0 || block.max_context <= 0)
            throw std::invalid_argument("invalid DeepSeek-V4.1 compressed cache dimensions");
        const auto capacity = std::max<std::int64_t>(1, block.max_context / block.ratio);
        add(bytes(capacity, block.config.head_dim, tensor::kFloat16));
        add(bytes(capacity, block.config.index_head_dim, tensor::kFloat16));
        if (block.ratio > 1) {
            add(bytes(block.ratio, block.config.head_dim, tensor::kFloat32));
            add(bytes(block.ratio, block.config.head_dim, tensor::kFloat32));
        }
    }
    return total;
}

std::size_t engram_allocation_bytes(const deepseek_v41_runtime::SharedState& shared, const Block& block,
                                    std::int64_t batch, std::int64_t tokens, tensor::Device device) {
    const auto& engram = shared.engram_states.at(static_cast<std::size_t>(block.layer));
    if (!engram)
        return 0;
    const auto columns = shared.config.engram_max_ngram_size - 1;
    const auto heads = shared.config.engram_n_heads;
    const auto limit = std::numeric_limits<std::int64_t>::max();
    if (columns <= 0 || heads <= 0 || batch > limit / tokens || batch * tokens > limit / columns ||
        batch * tokens * columns > limit / heads)
        throw std::overflow_error("DeepSeek-V4.1 Engram row count overflow");
    return engram->growth(static_cast<std::size_t>(batch * tokens * columns * heads), device);
}

void add_device_bytes(std::vector<std::pair<tensor::Device, std::size_t>>& result, tensor::Device device,
                      std::size_t bytes) {
    auto entry =
        std::find_if(result.begin(), result.end(), [device](const auto& item) { return item.first == device; });
    if (entry == result.end())
        result.emplace_back(device, bytes);
    else {
        if (entry->second > std::numeric_limits<std::size_t>::max() - bytes)
            throw std::overflow_error("DeepSeek-V4.1 state byte count overflow");
        entry->second += bytes;
    }
}
} // namespace

std::vector<std::pair<tensor::Device, std::size_t>> State::allocation_growth() const {
    if (batch <= 0 || cache_pos != 0 || speculative_start >= 0)
        throw std::invalid_argument("invalid DeepSeek-V4.1 initial allocation request");
    std::vector<std::pair<tensor::Device, std::size_t>> result;
    for (const auto& block : model_.blocks) {
        if (block->cuda_device < 0)
            throw std::invalid_argument("invalid DeepSeek-V4.1 state device");
        const tensor::Device device(tensor::kCUDA, block->cuda_device);
        add_device_bytes(result, device, block_allocation_bytes(*block, batch, device));
    }
    return result;
}

std::vector<std::pair<tensor::Device, std::size_t>>
State::ced_growth(std::int64_t position, std::int64_t tokens, std::int64_t first_layer, std::int64_t last_layer) const {
    if (batch <= 0 || position < 0 || tokens <= 0 || speculative_start >= 0 ||
        position > model_.max_position_embeddings() || tokens > model_.max_position_embeddings() - position ||
        first_layer < 0 || last_layer < first_layer || static_cast<std::uint64_t>(last_layer) > model_.blocks.size())
        throw std::invalid_argument("invalid DeepSeek-V4.1 CED allocation request");
    std::vector<std::pair<tensor::Device, std::size_t>> result;
    for (auto index = first_layer; index < last_layer; ++index) {
        const auto& block = *model_.blocks[static_cast<std::size_t>(index)];
        if (block.cuda_device < 0)
            throw std::invalid_argument("invalid DeepSeek-V4.1 state device");
        const tensor::Device device(tensor::kCUDA, block.cuda_device);
        if (shared->engram_states.at(static_cast<std::size_t>(block.layer)))
            add_device_bytes(result, device, engram_allocation_bytes(*shared, block, batch, tokens, device));
    }
    return result;
}

std::vector<std::pair<tensor::Device, std::size_t>> State::growth(const tyloi::models::Input& input,
                                                                  const tyloi::models::ForwardOptions&) const {
    const auto [input_batch, tokens] = input.shape();
    if (batch <= 0 || input_batch != batch || tokens <= 0 || cache_pos < 0 || speculative_start >= 0 ||
        cache_pos > std::numeric_limits<std::int64_t>::max() - tokens)
        throw std::invalid_argument("invalid DeepSeek-V4.1 state allocation request");
    if (cache_pos + tokens > model_.max_position_embeddings() || input.positions || input.cache_positions ||
        input.confirmed < 0 ||
        (input.suffix &&
         (input.confirmed != 0 || batch != 1 || cache_pos <= 0 || !model_.supports_suffix_speculation())) ||
        (input.confirmed > 0 &&
         (input.confirmed >= tokens || batch != 1 || cache_pos <= 0 || !model_.supports_speculation())))
        throw std::invalid_argument("invalid DeepSeek-V4.1 forward allocation geometry");
    struct Growth {
        tensor::Device device;
        std::size_t retained = 0, peak = 0;
    };
    std::vector<Growth> growth;
    const auto add = [&](tensor::Device device, std::size_t bytes, std::size_t temporary = 0) {
        auto entry =
            std::find_if(growth.begin(), growth.end(), [device](const auto& item) { return item.device == device; });
        if (entry == growth.end()) {
            growth.push_back({device});
            entry = std::prev(growth.end());
        }
        if (entry->retained > std::numeric_limits<std::size_t>::max() - bytes)
            throw std::overflow_error("DeepSeek-V4.1 state byte count overflow");
        entry->retained += bytes;
        if (entry->retained > std::numeric_limits<std::size_t>::max() - temporary)
            throw std::overflow_error("DeepSeek-V4.1 state byte count overflow");
        entry->peak = std::max(entry->peak, entry->retained + temporary);
    };
    if (input.confirmed > 0 || input.suffix) {
        if (!shared->engram_hash)
            throw std::invalid_argument("DeepSeek-V4.1 Engram state is unavailable");
        add(tensor::Device(tensor::kCPU), shared->engram_hash->checkpoint_growth(static_cast<int>(batch), tokens));
    }
    for (const auto& block : model_.blocks) {
        if (block->cuda_device < 0)
            throw std::invalid_argument("invalid DeepSeek-V4.1 state device");
        const tensor::Device device(tensor::kCUDA, block->cuda_device);
        const auto bytes = [&](std::int64_t rows, std::int64_t width, tensor::ScalarType dtype) {
            if (rows <= 0 || width <= 0)
                throw std::invalid_argument("invalid DeepSeek-V4.1 cache dimensions");
            const std::array<std::int64_t, 3> shape{batch, rows, width};
            return tensor::make_contiguous_view(nullptr, shape, dtype, device).nbytes();
        };
        if (cache_pos == 0) {
            add(device, block_allocation_bytes(*block, batch, device));
        }
        if (input.confirmed > 0 || input.suffix) {
            const auto& layer = shared->layers.at(static_cast<std::size_t>(block->layer));
            if (layer.speculative_pending || !layer.local_kv.defined() || layer.position != cache_pos ||
                tokens > block->config.sliding_window)
                throw std::invalid_argument("invalid DeepSeek-V4.1 speculative checkpoint geometry");
            const auto slots = bytes(tokens, 1, tensor::kInt64);
            if (slots > std::numeric_limits<std::size_t>::max() - slots)
                throw std::overflow_error("DeepSeek-V4.1 state byte count overflow");
            add(device, slots, slots + slots);
            const auto local = bytes(tokens, block->config.head_dim, tensor::kFloat16);
            add(device, local, local);
            if (layer.partial_kv.defined()) {
                add(device, layer.partial_kv.nbytes());
                add(device, layer.partial_score.nbytes());
            }
            if (block->kv_source() && block->ratio > 1) {
                const auto projected = bytes(tokens, block->config.head_dim, tensor::kFloat32);
                add(device, projected);
                add(device, projected);
            }
        }
        if (shared->engram_states.at(static_cast<std::size_t>(block->layer)))
            add(device, engram_allocation_bytes(*shared, *block, batch, tokens, device));
    }
    std::vector<std::pair<tensor::Device, std::size_t>> result;
    for (const auto& value : growth)
        result.emplace_back(value.device, value.peak);
    return result;
}

std::vector<tensor::Tensor> State::storage() const {
    std::vector<tensor::Tensor> result;
    for (const auto& value : images.storage())
        if (value.defined())
            result.push_back(value);
    for (const auto& block : model_.blocks) {
        const auto& state = shared->layers.at(static_cast<std::size_t>(block->layer));
        if (state.local_kv.defined())
            result.push_back(std::make_shared<tensor::DenseTensor>(state.local_kv));
        if (state.compressed_kv.defined())
            result.push_back(std::make_shared<tensor::DenseTensor>(state.compressed_kv));
        if (state.index_k.defined())
            result.push_back(std::make_shared<tensor::DenseTensor>(state.index_k));
        if (state.partial_kv.defined())
            result.push_back(std::make_shared<tensor::DenseTensor>(state.partial_kv));
        if (state.partial_score.defined())
            result.push_back(state.partial_score);
        if (state.speculative_local_slots.defined())
            result.push_back(state.speculative_local_slots);
        if (state.speculative_slot_ids.defined())
            result.push_back(state.speculative_slot_ids);
        if (state.speculative_partial_kv.defined())
            result.push_back(state.speculative_partial_kv);
        if (state.speculative_partial_score.defined())
            result.push_back(state.speculative_partial_score);
        if (state.speculative_projected_kv.defined())
            result.push_back(state.speculative_projected_kv);
        if (state.speculative_projected_score.defined())
            result.push_back(state.speculative_projected_score);
        if (state.current_ids.defined())
            result.push_back(state.current_ids);
    }
    if (shared->compressed_kv.defined())
        result.push_back(shared->compressed_kv);
    if (shared->index_k.defined())
        result.push_back(shared->index_k);
    if (shared->topk.defined())
        result.push_back(shared->topk);
    if (shared->candidate_blocks.defined())
        result.push_back(shared->candidate_blocks);
    if (shared->previous_pre.defined())
        result.push_back(shared->previous_pre);
    if (shared->image_mask.defined())
        result.push_back(shared->image_mask);
    if (shared->text_rows.defined())
        result.push_back(shared->text_rows);
    if (shared->routing_mask.defined())
        result.push_back(shared->routing_mask);
    for (const auto& hidden : shared->dspark_target_hiddens)
        if (hidden.defined())
            result.push_back(hidden);
    for (const auto& engram : shared->engram_states) {
        if (!engram)
            continue;
        auto buffers = engram->storage();
        result.insert(result.end(), buffers.begin(), buffers.end());
    }
    return result;
}

void State::begin_speculative_suffix(std::int64_t draft_tokens) {
    if (!(model_.supports_suffix_speculation() && draft_tokens > 0 &&
          cache_pos + draft_tokens <= model_.max_position_embeddings()))
        throw std::runtime_error("invalid speculative suffix");
    speculative_start = cache_pos;
    speculative_confirmed = 0;
    if (!shared->engram_hash)
        throw std::runtime_error("DeepSeek-V4.1 Engram state is unavailable");
    shared->engram_hash->begin_speculative();
    std::size_t begun = 0;
    try {
        for (auto& block : model_.blocks) {
            MfqCudaGuard guard(block->cuda_device);
            block->begin_speculative(*shared, draft_tokens);
            ++begun;
        }
    } catch (...) {
        for (std::size_t i = 0; i < begun; ++i) {
            try {
                MfqCudaGuard guard(model_.blocks[i]->cuda_device);
                model_.blocks[i]->commit_speculative(*shared);
            } catch (...) {
            }
        }
        try {
            shared->engram_hash->rollback_speculative(cache_pos);
        } catch (...) {
        }
        speculative_start = -1;
        throw;
    }
}

void State::commit_speculative() {
    if (!(speculative_start >= 0))
        throw std::runtime_error("no speculative transaction");
    for (auto& block : model_.blocks) {
        MfqCudaGuard guard(block->cuda_device);
        block->commit_speculative(*shared);
    }
    if (shared->engram_hash)
        shared->engram_hash->commit_speculative();
    speculative_start = -1;
    speculative_confirmed = 0;
}

void State::rollback_speculative(std::int64_t accepted) {
    if (!(speculative_start >= 0 && accepted >= 0))
        throw std::runtime_error("no speculative transaction");
    const auto keep = speculative_start + speculative_confirmed + accepted;
    for (auto& block : model_.blocks)
        block->rollback_speculative(*shared, keep);
    if (!shared->engram_hash)
        throw std::runtime_error("DeepSeek-V4.1 Engram state is unavailable");
    shared->engram_hash->rollback_speculative(keep);
    cache_pos = keep;
    speculative_start = -1;
    speculative_confirmed = 0;
}

bool State::supports_text_session_state() const {
    return text_session_state_kind() != TextSessionStateKind::Unsupported;
}

bool State::supports_paged_text_session_state() const {
    return text_session_state_kind() == TextSessionStateKind::DeepseekV41;
}

TextSessionStateKind State::text_session_state_kind() const {
    return shared && shared->engram_hash && !model_.blocks.empty() ? TextSessionStateKind::DeepseekV41
                                                                   : TextSessionStateKind::Unsupported;
}

TextSessionState State::capture_text_session_state(const std::vector<std::int64_t>& tokens) const {
    if (text_session_state_kind() != TextSessionStateKind::DeepseekV41 || cache_pos <= 0 ||
        std::size_t(cache_pos) != tokens.size())
        throw std::runtime_error("DeepSeek-V4.1 text session token count disagrees with cache");
    auto hash = shared->engram_hash->snapshot();
    if (hash.batch != 1 || hash.position != cache_pos)
        throw std::runtime_error("DeepSeek-V4.1 session Engram position disagrees with cache");
    TextSessionState state;
    state.tokens = tokens;
    state.cache_pos = cache_pos;
    auto& snapshot = state.payload.emplace<tyloi::models::deepseek_v41::Snapshot>();
    snapshot.engram = std::make_shared<const tyloi::models::deepseek_v41::EngramHashSnapshot>(std::move(hash));
    state.bytes = snapshot.engram->context.size() * sizeof(int64_t);
    auto& layers = snapshot.blocks;
    layers.reserve(model_.blocks.size());
    for (const auto& item : model_.blocks) {
        const Block& block = *item;
        MfqCudaGuard guard(block.cuda_device);
        const auto& source = shared->layers.at(static_cast<std::size_t>(block.layer));
        if (source.speculative_pending || source.position != cache_pos)
            throw std::runtime_error("DeepSeek-V4.1 session attention state is not committed");
        tyloi::models::deepseek_v41::BlockSnapshot saved;
        const auto copy = [&](const tensor::DenseTensor& value) -> tensor::Tensor {
            if (!value.defined())
                return {};
            auto result = std::make_shared<tensor::DenseTensor>(value.clone());
            state.bytes += session_tensor_bytes(*result);
            return result;
        };
        saved.local_kv = copy(source.local_kv);
        saved.compressed_length = source.compressed_length;
        saved.partial_length = source.partial_length;
        if (source.compressed_kv.defined())
            saved.compressed_kv = copy(source.compressed_kv.narrow(1, 0, source.compressed_length));
        if (source.index_k.defined())
            saved.index_k = copy(source.index_k.narrow(1, 0, source.compressed_length));
        saved.partial_kv = copy(source.partial_kv);
        saved.partial_score = copy(source.partial_score);
        validate_layer(block, saved, state.cache_pos);
        layers.push_back(std::move(saved));
    }
    return state;
}

namespace {
class SessionRestore final : public tyloi::models::Restore {
  public:
    SessionRestore(State& state, Model& model, const TextSessionState& snapshot)
        : state_(state), model_(model), snapshot_(snapshot) {
        const auto* saved = std::get_if<tyloi::models::deepseek_v41::Snapshot>(&snapshot_.payload);
        if (!state_.supports_text_session_state() || state_.speculative_start >= 0 || !saved ||
            saved->blocks.size() != model_.blocks.size() || snapshot_.cache_pos <= 0 ||
            snapshot_.cache_pos > model_.max_position_embeddings() ||
            std::size_t(snapshot_.cache_pos) != snapshot_.tokens.size() || snapshot_.decode_position_delta != 0 ||
            !saved->engram || saved->engram->batch != 1 || saved->engram->position != snapshot_.cache_pos)
            throw CudaSessionStateError("DeepSeek-V4.1 text session state is incompatible");
        state_.shared->engram_hash->validate_snapshot(*saved->engram);
        for (std::size_t i = 0; i < saved->blocks.size(); ++i) {
            const auto& block = *model_.blocks[i];
            if (block.layer < 0 || std::size_t(block.layer) >= state_.shared->layers.size())
                throw CudaSessionStateError("DeepSeek-V4.1 session layer index is invalid");
            validate_layer(block, saved->blocks[i], snapshot_.cache_pos);
        }
    }

    std::vector<std::pair<tensor::Device, std::size_t>> growth() const override {
        std::vector<std::pair<tensor::Device, std::size_t>> result;
        const auto add = [&](tensor::Device device, std::size_t bytes) {
            if (!bytes)
                return;
            auto it = std::find_if(result.begin(), result.end(), [device](const auto& x) { return x.first == device; });
            if (it == result.end())
                result.emplace_back(device, bytes);
            else {
                if (it->second > std::numeric_limits<std::size_t>::max() - bytes)
                    throw std::overflow_error("DeepSeek-V4.1 session growth overflow");
                it->second += bytes;
            }
        };
        for (const auto& block : model_.blocks) {
            const tensor::Device device(tensor::kCUDA, block->cuda_device);
            add(device, block_allocation_bytes(*block, 1, device));
        }
        const auto& hash = *std::get<tyloi::models::deepseek_v41::Snapshot>(snapshot_.payload).engram;
        if (hash.context.size() > std::numeric_limits<std::size_t>::max() / sizeof(std::int64_t) ||
            state_.shared->layers.size() >
                std::numeric_limits<std::size_t>::max() / sizeof(deepseek_v41_runtime::LayerState))
            throw std::overflow_error("DeepSeek-V4.1 session metadata overflow");
        add(tensor::Device(tensor::kCPU), hash.context.size() * sizeof(std::int64_t));
        add(tensor::Device(tensor::kCPU), state_.shared->layers.size() * sizeof(deepseek_v41_runtime::LayerState));
        return result;
    }

    void stage() override {
        const auto& saved = std::get<tyloi::models::deepseek_v41::Snapshot>(snapshot_.payload);
        layers_.resize(state_.shared->layers.size());
        hash_ = std::make_unique<deepseek_v41_runtime::EngramHashState>(model_.tables.engram_parameters);
        hash_->restore(*saved.engram);
        for (std::size_t i = 0; i < saved.blocks.size(); ++i) {
            const auto& block = *model_.blocks[i];
            const auto& source = saved.blocks[i];
            auto& target = layers_.at(static_cast<std::size_t>(block.layer));
            const tensor::Device device(tensor::kCUDA, block.cuda_device);
            MfqCudaGuard guard(block.cuda_device);
            const auto copy = [&](tensor::DenseTensor& destination, const tensor::Tensor& input,
                                  std::int64_t capacity = -1) {
                if (!input.defined())
                    return;
                auto shape = input.dense().sizes().vec();
                if (capacity >= 0)
                    shape.at(1) = capacity;
                destination =
                    tyloi::ops::empty(shape, tensor::TensorOptions().device(device).dtype(input.scalar_type())).dense();
                if (input.numel()) {
                    tensor::Tensor view = capacity >= 0 ? tyloi::ops::slice(destination, 1, 0, input.size(1))
                                                        : tensor::Tensor(destination);
                    tyloi::ops::copy_into(view, input);
                }
            };
            copy(target.local_kv, source.local_kv);
            if (block.kv_source()) {
                const auto capacity = std::max<std::int64_t>(1, block.max_context / block.ratio);
                copy(target.compressed_kv, source.compressed_kv, capacity);
                copy(target.index_k, source.index_k, capacity);
                if (block.ratio > 1) {
                    copy(target.partial_kv, source.partial_kv);
                    copy(target.partial_score, source.partial_score);
                }
            }
            target.position = snapshot_.cache_pos;
            target.compressed_length = source.compressed_length;
            target.partial_length = source.partial_length;
        }
    }

    std::vector<tensor::Tensor> storage() const override {
        std::vector<tensor::Tensor> result;
        for (const auto& layer : layers_)
            for (const auto* value :
                 {&layer.local_kv, &layer.compressed_kv, &layer.index_k, &layer.partial_kv, &layer.partial_score})
                if (value->defined())
                    result.emplace_back(*value);
        return result;
    }

    void publish() noexcept override {
        auto& shared = *state_.shared;
        shared.layers.swap(layers_);
        shared.engram_hash.swap(hash_);
        shared.compressed_kv = {};
        shared.index_k = {};
        shared.topk = {};
        shared.candidate_blocks = {};
        shared.previous_pre = {};
        shared.engram_hashes = {};
        shared.dspark_target_hiddens.clear();
        shared.capture_dspark_targets = false;
        shared.image_mask = {};
        shared.text_rows = {};
        shared.routing_mask = {};
        shared.text_row_ids.clear();
        shared.compressed_length = 0;
        shared.ratio = 0;
        shared.cache_position = -1;
        shared.batch = 0;
        shared.tokens = 0;
        shared.next_layer = 0;
        state_.cache_pos = snapshot_.cache_pos;
        state_.batch = 1;
        state_.decode_position_delta = 0;
        state_.speculative_start = -1;
        state_.speculative_confirmed = 0;
        state_.speculative_suffix_forward = false;
    }

  private:
    State& state_;
    Model& model_;
    TextSessionState snapshot_;
    std::vector<deepseek_v41_runtime::LayerState> layers_;
    std::unique_ptr<deepseek_v41_runtime::EngramHashState> hash_;
};
} // namespace

std::unique_ptr<tyloi::models::Restore> State::prepare_restore(const TextSessionState& snapshot,
                                                               const tyloi::models::Mtp*) {
    return std::make_unique<SessionRestore>(*this, model_, snapshot);
}

} // namespace tyloi::cuda::deepseek_v41
