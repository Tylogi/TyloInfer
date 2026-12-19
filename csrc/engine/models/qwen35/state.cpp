#include "engine/models/qwen35/state.h"
#include "engine/models/session/snapshot.h"

#include "engine/models/qwen35/model.h"
#include "engine/models/common/ffn.h"
#include "engine/models/input.h"
#include "engine/ops/ops.h"
#include "engine/ops/state_copy.h"
#include "engine/state/recurrent/layout.h"
#include "engine/state/kv/precision.h"
#if TYLOINFER_HAS_CUDA
#include "engine/backends/cuda/executor/recurrent_copy_batch.h"
#endif

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tyloi::models::qwen35 {

std::string State::session_cache_key() const {
    return state::kv_quantization_key(owner_->kv_quantization);
}

tyloi::engine::Metrics State::metrics() const {
    tyloi::engine::Metrics result;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (const auto* linear = std::get_if<LinearState>(&layers[i])) {
            const auto prefix = "linear." + std::to_string(i) + ".";
            result.emplace_back(prefix + "ffn_batches", double(linear->speculative_ffn_batches));
            result.emplace_back(prefix + "projection_batches", double(linear->speculative_projection_batches));
        }
    }
    return result;
}

namespace {

void require_state(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

bool projected(const ::tyloi::models::LinearInputs& value) {
    return value.qk.defined() || value.value.defined() || value.qkv.defined() ||
           value.gate.defined() || value.beta.defined() || value.batch != 0 ||
           value.tokens != 0 || value.split || value.updates.defined();
}

bool on_layer_device(const ::tyloi::Tensor& tensor, const Layout& layer) {
    return layer.device.is_cpu() ? tensor.is_cpu() : tensor.device() == layer.device;
}

bool full_layout(const State& state) {
    if (state.layers.empty() || state.layers.size() != state.layout().size()) return false;
    for (std::size_t index = 0; index < state.layers.size(); ++index) {
        if (!std::holds_alternative<FullLayout>(state.layout()[index].attention) ||
            !std::holds_alternative<tyloi::state::KvView>(state.layers[index]))
            return false;
    }
    return true;
}

bool hybrid_layout(const State& state) {
    if (state.layers.empty() || state.layers.size() != state.layout().size()) return false;
    for (std::size_t index = 0; index < state.layers.size(); ++index) {
        const bool full = std::holds_alternative<FullLayout>(state.layout()[index].attention) &&
                          std::holds_alternative<tyloi::state::KvView>(state.layers[index]);
        const bool linear = std::holds_alternative<LinearLayout>(state.layout()[index].attention) &&
                            std::holds_alternative<LinearState>(state.layers[index]);
        if (!full && !linear) return false;
    }
    return true;
}

void validate_linear_snapshot(const Layout& model_layer, const LinearLayout& layer,
                             const tyloi::state::Recurrent::State& mixer, bool transposed,
                             bool allow_host = false) {
    const auto on_device = [&](const Tensor& tensor) {
        return on_layer_device(tensor, model_layer) ||
            (allow_host && !model_layer.device.is_cpu() && tensor.device().is_cpu());
    };
    const auto width = 2 * layer.key_heads * layer.key_dim +
                       layer.value_heads * layer.value_dim;
    if (!(mixer.defined() && mixer.transposed == transposed &&
          !mixer.convolution.is_encoded() && !mixer.recurrent.is_encoded() &&
          mixer.convolution.scalar_type() == ::tyloi::kFloat32 &&
          mixer.recurrent.scalar_type() == ::tyloi::kFloat32 &&
          mixer.convolution.dim() == 3 && mixer.convolution.size(0) == 1 &&
          mixer.convolution.size(1) == layer.conv_kernel - 1 &&
          mixer.convolution.size(2) == width && mixer.recurrent.dim() == 4 &&
          mixer.recurrent.size(0) == 1 &&
          mixer.recurrent.size(1) == layer.value_heads &&
          mixer.recurrent.size(2) == layer.value_dim &&
          mixer.recurrent.size(3) == layer.value_dim &&
          mixer.convolution.device() == mixer.recurrent.device() &&
          on_device(mixer.convolution) && on_device(mixer.recurrent)))
        throw CudaSessionStateError("Qwen recurrent session topology changed");
}

void validate_full_snapshot(const Layout& model_layer, const FullLayout& layer,
                            const KvSnapshot& state) {
    validate_kv(state);
    const bool quantized = layer.quantization.enabled();
    const auto dtype = quantized ? (model_layer.device.is_metal() ? ::tyloi::ScalarType::uint32 : ::tyloi::kInt32) : layer.dtype;
    if (!(state.ring == layer.sliding && state.k.scalar_type() == dtype &&
          state.v.scalar_type() == dtype && state.target_device() == model_layer.device &&
          state.k.size(1) == layer.kv_heads &&
          state.v.size(1) == layer.kv_heads))
        throw CudaSessionStateError("Qwen full-attention session topology changed");
    const auto key_width = quantized
                               ? tyloi::state::kv_packed_width(static_cast<int>(layer.head_dim),
                                                               layer.quantization.key_bits())
                               : layer.head_dim;
    const auto value_width = quantized
                                 ? tyloi::state::kv_packed_width(static_cast<int>(layer.head_dim),
                                                                 layer.quantization.value_bits())
                                 : layer.head_dim;
    if (state.k.size(3) != key_width || state.v.size(3) != value_width)
        throw CudaSessionStateError("Qwen full-attention session quantization changed");
}

void validate_full_snapshot_length(const KvSnapshot& state, std::int64_t cache_pos) {
    if ((!state.ring && (cache_pos > state.capacity || state.k.size(2) != cache_pos)) ||
        (state.ring && state.k.size(2) != state.capacity))
        throw CudaSessionStateError("Qwen full-attention session length changed");
}

void validate_cache_configuration(const FullLayout& layer, const tyloi::state::KvView& cache) {
    if (!cache.defined()) return;
    if (cache.quantization.bits != layer.quantization.bits || cache.ring != layer.sliding)
        throw CudaSessionStateError("Qwen full-attention cache configuration changed");
}

void initialize_layers(std::vector<LayerState>& layers,
                       const std::vector<Layout>& layout) {
    layers = std::vector<LayerState>(layout.size());
    for (std::size_t index = 0; index < layout.size(); ++index)
        if (std::holds_alternative<LinearLayout>(layout[index].attention))
            layers[index].emplace<LinearState>();
}

} // namespace

State::Restore::~Restore() {
    if (pool) pool->release(pages);
}

State::Restore::Restore(Restore&& other) noexcept
    : layers(std::move(other.layers)), pages(std::move(other.pages)),
      pool(std::exchange(other.pool,nullptr)), cache_pos(other.cache_pos),
      decode_position_delta(other.decode_position_delta) {}

State::State(const Model& model, bool transposed)
    : owner_(&model), max_position_embeddings_(model.metadata.max_position_embeddings),
      transposed_(transposed) {
    layout_.reserve(model.layers.size());
    for (const auto& layer : model.layers) {
        if (const auto* full = std::get_if<Full>(&layer.weights)) {
            layout_.push_back({layer.device,
                               FullLayout{full->attention.kv_heads,
                                          full->attention.attention_head_dim,
                                          full->attention.sliding,
                                          full->attention.official_bf16
                                              ? ::tyloi::kBFloat16
                                              : ::tyloi::kFloat16,
                                          full->attention.kv_quantization,
                                          full->attention.sliding
                                              ? full->attention.attention_window
                                              : full->attention.max_position_embeddings}});
        } else {
            const auto* linear = std::get_if<Linear>(&layer.weights);
            require_state(linear != nullptr, "Qwen3.5 layer weight kind mismatch");
            layout_.push_back({layer.device,
                               LinearLayout{linear->attention.key_heads,
                                            linear->attention.key_dim,
                                            linear->attention.value_heads,
                                            linear->attention.value_dim,
                                            linear->attention.conv_kernel}});
        }
    }
    initialize_layers(layers, layout_);
}

State::~State() {
    release_graphs();
    if (paged_kv_) paged_kv_->release(pages_);
}

void State::release_graphs() noexcept {
    decode_graphs.reset();
    if (predictor) predictor->release_graphs();
}

void State::bind_pages(tyloi::state::PagedKv& pool) {
    if (paged_kv_ && paged_kv_ != &pool)
        throw std::invalid_argument("Qwen3.5 state is already bound to another paged KV pool");
    release_graphs();
    paged_kv_ = &pool;
    page_views_ = {};
    for (std::size_t index = 0; index < layers.size(); ++index) {
        if (const auto* full = std::get_if<FullLayout>(&layout_[index].attention))
            require_state(!full->sliding, "Qwen3.5 sliding attention cannot use paged KV");
        auto& state = layers[index];
        auto* cache = std::get_if<tyloi::state::KvView>(&state);
        if (cache) *cache = {};
    }
}

void State::prepare_pages(std::int64_t end) {
    if (!paged_kv_) return;
    require_state(batch == 1, "Qwen3.5 paged State supports one request row");
    require_state(end > 0 && end <= max_position_embeddings_,
                  "Qwen3.5 paged KV position is invalid");
    auto views = paged_kv_->prepare_views(pages_, end, page_views_);
    if (views.empty()) return;
    std::size_t paged_layer = 0;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        auto* cache = std::get_if<tyloi::state::KvView>(&layers[index]);
        if (!cache) continue;
        const auto& full = std::get<FullLayout>(layout_[index].attention);
        require_state(!full.sliding,
                      "Qwen3.5 sliding attention cannot use paged KV");
        *cache = std::move(views.at(paged_layer++));
    }
}

void State::preallocate() {
    if (paged_kv_) return;
    for (std::size_t index = 0; index < layout_.size(); ++index) {
        const auto& layer = layout_[index];
        const auto* full = std::get_if<FullLayout>(&layer.attention);
        if (layer.device.is_cpu() || full == nullptr) continue;
        auto& cache = std::get<tyloi::state::KvView>(layers[index]);
        if (cache.defined()) continue;
        tyloi::ops::DeviceScope guard(layer.device);
        cache = tyloi::state::allocate_kv(
            1, full->kv_heads, full->capacity, full->head_dim, full->sliding,
            layer.device, full->dtype,
            full->quantization);
    }
}

std::vector<std::pair<tyloi::Device, std::size_t>> State::preallocate_growth() const {
    std::vector<std::pair<tyloi::Device, std::size_t>> result;
    if (paged_kv_) return result;
    for (std::size_t i = 0; i < layout_.size(); ++i) {
        const auto& layer = layout_[i];
        const auto* full = std::get_if<FullLayout>(&layer.attention);
        if (layer.device.is_cpu() || !full || std::get<tyloi::state::KvView>(layers[i]).defined()) continue;
        const tyloi::Device device = layer.device;
        const auto bytes = tyloi::state::kv_bytes(1, full->kv_heads, full->capacity,
            full->head_dim, full->sliding, full->dtype, full->quantization);
        auto it = std::find_if(result.begin(), result.end(), [device](const auto& v) { return v.first == device; });
        if (it == result.end()) result.emplace_back(device, bytes);
        else {
            if (it->second > std::numeric_limits<std::size_t>::max() - bytes)
                throw std::overflow_error("Qwen3.5 state growth overflow");
            it->second += bytes;
        }
    }
    return result;
}

engine::PrefillWorkspaceBytes State::prefill_workspace_bytes(std::int64_t tokens) const {
    engine::PrefillWorkspaceBytes peak;
    for (const auto& layer : owner_->layers) {
        if (layer.device != owner_->device) continue;
        std::visit([&](const auto& block) {
            if (const auto* mlp = std::get_if<Mlp>(&block.ffn))
                peak.loanable = std::max(peak.loanable, dense_ffn_prefill_bytes(*mlp, tokens));
        }, layer.weights);
    }
    return peak;
}

std::vector<std::pair<tyloi::Device, std::size_t>> State::growth(
        const tyloi::models::Input& input, const tyloi::models::ForwardOptions& options) const {
    const auto [next_batch, tokens] = input.shape();
    return growth_for(next_batch, tokens, input, options);
}

std::vector<std::pair<tyloi::Device, std::size_t>> State::growth_for(
        std::int64_t next_batch, std::int64_t tokens,
        const tyloi::models::ForwardOptions& options) const {
    return growth_for(next_batch, tokens, tyloi::models::Input{}, options);
}

std::vector<std::pair<tyloi::Device, std::size_t>> State::growth_for(
        std::int64_t next_batch, std::int64_t tokens, const tyloi::models::Input& input,
        const tyloi::models::ForwardOptions& options, tyloi::state::PagedKv::Requirements* shared_pages) const {
    if (batch <= 0 || tokens <= 0 || next_batch != batch || cache_pos < 0 ||
        cache_pos > max_position_embeddings_ || tokens > max_position_embeddings_ - cache_pos ||
        input.suffix || input.confirmed < 0 || speculative_start >= 0 || options.primary < 0 ||
        (input.confirmed > 0 && (input.confirmed >= tokens || batch != 1 || cache_pos == 0 ||
         input.positions || input.cache_positions)) || layers.size() != layout_.size())
        throw std::invalid_argument("invalid Qwen3.5 state growth");
    const bool discard = input.discard_history;
    if (discard && (cache_pos != 0 || input.confirmed || input.bidirectional_prefix < 0 ||
            input.bidirectional_prefix > tokens))
        throw std::invalid_argument("discarding history requires a fresh complete attention window");
    const auto multiply = [](std::size_t a, std::size_t b) {
        if (b && a > std::numeric_limits<std::size_t>::max() / b)
            throw std::overflow_error("Qwen3.5 state growth overflow");
        return a * b;
    };
    const auto sum = [](std::size_t a, std::size_t b) {
        if (a > std::numeric_limits<std::size_t>::max() - b)
            throw std::overflow_error("Qwen3.5 state growth overflow");
        return a + b;
    };
    std::vector<std::pair<tyloi::Device, std::size_t>> result;
    std::vector<std::pair<tyloi::Device, std::size_t>> scratch;
    const auto add = [&](tyloi::Device device, std::size_t bytes) {
        auto it = std::find_if(result.begin(), result.end(), [device](const auto& v) { return v.first == device; });
        if (it == result.end()) result.emplace_back(device, bytes);
        else it->second = sum(it->second, bytes);
    };
    const auto need_scratch = [&](tyloi::Device device, std::size_t bytes) {
        auto found = std::find_if(scratch.begin(), scratch.end(),
            [device](const auto& value) { return value.first == device; });
        if (found == scratch.end()) scratch.emplace_back(device, bytes);
        else found->second = std::max(found->second, bytes);
    };
    if (paged_kv_ && !discard) {
        if (shared_pages) shared_pages->emplace_back(&pages_, cache_pos + tokens);
        else
            for (const auto& [device, bytes] : paged_kv_->ensure_growth({{&pages_, cache_pos + tokens}}))
                add(device, bytes);
    }
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& layout = layout_[i];
        const tyloi::Device device = layout.device;
        if (const auto* full = std::get_if<FullLayout>(&layout.attention)) {
            if (discard) {
                const auto capacity = kv_capacity_for(full->sliding, full->capacity, tokens, tokens);
                need_scratch(device, tyloi::state::kv_bytes(batch, full->kv_heads, capacity,
                    full->head_dim, full->sliding, full->dtype, full->quantization));
                continue;
            }
            if (paged_kv_) {
                // Multi-token paged attention gathers the visible prefix before computing attention.
                if (cache_pos>0 && tokens>1 && !full->quantization.enabled()) {
                    const auto bytes=tyloi::state::kv_bytes(batch,full->kv_heads,cache_pos+tokens,
                        full->head_dim,false,full->dtype,full->quantization);
                    need_scratch(device, bytes);
                }
                continue;
            }
            const auto& cache = std::get<tyloi::state::KvView>(layers[i]);
            if (input.confirmed > 0 && full->sliding)
                throw std::invalid_argument("Qwen3.5 speculation does not support sliding attention");
            if (cache.defined() && !cache.paged() && !full->sliding &&
                cache.physical_key.size(2) < cache_pos + tokens)
                throw std::invalid_argument("Qwen3.5 KV cache capacity is insufficient");
            if (!cache.defined()) {
                const auto capacity = kv_capacity_for(full->sliding, full->capacity,
                    cache_pos + tokens, options.kv_capacity);
                add(device, tyloi::state::kv_bytes(batch, full->kv_heads, capacity,
                    full->head_dim, full->sliding, full->dtype, full->quantization));
            }
        } else {
            const auto& linear = std::get<LinearLayout>(layout.attention);
            const auto& state = std::get<LinearState>(layers[i]);
            if (state.mixer.pending() || projected(state.projected) ||
                (input.confirmed > 0 && (layout.device.is_cpu() || !state.mixer.defined())))
                throw std::invalid_argument("invalid Qwen3.5 recurrent state");
            if (linear.key_heads <= 0 || linear.key_dim <= 0 || linear.value_heads <= 0 ||
                linear.value_dim <= 0 || linear.conv_kernel <= 0)
                throw std::invalid_argument("invalid Qwen3.5 recurrent layout");
            const auto key = multiply(linear.key_heads, linear.key_dim);
            const auto value = multiply(linear.value_heads, linear.value_dim);
            const auto width = sum(multiply(2, key), value);
            if (width > std::numeric_limits<std::int64_t>::max())
                throw std::overflow_error("Qwen3.5 state growth overflow");
            const auto state_bytes = tyloi::state::recurrent_layout(batch,
                static_cast<std::int64_t>(width), linear.conv_kernel,
                linear.value_heads, linear.value_dim, linear.value_dim, transposed_).bytes;
            auto required = discard || !state.mixer.defined() ? state_bytes : 0;
            const auto& attention = std::get<Linear>(owner_->layers.at(i).weights).attention;
            if (device.is_cuda() && tokens == 1 && attention.decode_window() &&
                    (discard || !state.mixer.decode_workspace())) {
                const auto columns = multiply(linear.value_heads, sum(linear.value_dim, 1));
                required = sum(required, multiply(multiply(batch, columns), sizeof(float)));
            }
            if (discard) need_scratch(device, required);
            else if (required) add(device, required);
            if (input.confirmed > 0) {
                add(device, state_bytes);
                const auto rows = multiply(batch, tokens);
                auto projection = sum(sum(width, value), multiply(4, linear.value_heads));
                if (device.is_cuda() && attention.verify_window(batch, tokens)) {
                    // QKV plus normalized key, rank-one delta and decay per row.
                    const auto records = multiply(sum(multiply(2, linear.value_dim), 1), linear.value_heads);
                    projection = std::max(projection, sum(width, records));
                    // The window writes final state and stages its prepared inputs and readout.
                    const auto planes = multiply(sum(multiply(5, linear.value_dim), 2), linear.value_heads);
                    need_scratch(device, sum(state_bytes, multiply(multiply(rows, planes), sizeof(float))));
                }
                add(device, multiply(multiply(rows, projection), sizeof(float)));
            }
        }
    }
    for (const auto& [device,bytes]:scratch) add(device,bytes);
    return result;
}

void State::reset(std::int64_t new_batch) {
    require_state(new_batch > 0, "Qwen3.5 batch must be positive");
    require_state(!paged_kv_ || new_batch == 1,
                  "Qwen3.5 paged State supports one request row");
    // A same-size reset clears the state in place. Replay still checks all
    // backing layouts after prefill and before using a captured window.
    if (batch != new_batch) release_graphs();
    cache_pos = 0;
    decode_position_delta = 0;
    speculative_start = -1;
    speculative_confirmed = 0;
    batch = new_batch;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        tyloi::ops::DeviceScope guard(layout_[index].device);
        auto& state = layers[index];
        if (auto* cache = std::get_if<tyloi::state::KvView>(&state)) {
            if (cache->defined() && cache->batch != new_batch) *cache = {};
            continue;
        }
        auto& linear = std::get<LinearState>(state);
        linear.mixer.reset(new_batch);
        linear.projected = {};
    }
}

void State::commit_speculative() {
    finish_speculative(true);
}

void State::finish_speculative(bool accept_all) {
    require_state(speculative_start >= 0, "no speculative transaction");
    if (accept_all) {
#if TYLOINFER_HAS_CUDA
        cuda::RecurrentCopyBatch copies;
#endif
        for (auto& layer : layers) {
            if (auto* linear = std::get_if<LinearState>(&layer); linear && linear->projected.next_recurrent)
                tyloi::ops::copy_state_into(linear->mixer.view().recurrent, linear->projected.next_recurrent);
        }
#if TYLOINFER_HAS_CUDA
        copies.flush();
#endif
    }
    for (auto& layer : layers) {
        if (auto* linear = std::get_if<LinearState>(&layer)) {
            linear->projected = {};
            linear->mixer.commit();
        }
    }
    speculative_start = -1;
    speculative_confirmed = 0;
}

void State::rollback_speculative(std::int64_t accepted) {
    (void)finish_steps(owner_->replay(*this, accepted, false));
}

#if TYLOINFER_HAS_CUDA
StepSequence<bool> State::rollback_steps(std::int64_t accepted) {
    return owner_->replay(*this, accepted, true);
}
#endif

std::int64_t State::rewind(std::int64_t accepted_suffix, bool initial) {
    require_state(speculative_start >= 0 && accepted_suffix >= 0,
                  "no speculative transaction");
    const auto keep = speculative_start + speculative_confirmed + accepted_suffix;
#if TYLOINFER_HAS_CUDA
    cuda::RecurrentCopyBatch copies;
#endif
    for (std::size_t index = 0; index < layers.size(); ++index) {
        auto* linear = std::get_if<LinearState>(&layers[index]);
        if (linear == nullptr) continue;
        tyloi::ops::DeviceScope guard(layout_[index].device);
        linear->mixer.rewind(keep, initial && bool(linear->projected.next_recurrent));
    }
#if TYLOINFER_HAS_CUDA
    copies.flush();
#endif
    return keep;
}

void State::abort_speculative() noexcept {
    const auto start = speculative_start;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        auto* linear = std::get_if<LinearState>(&layers[index]);
        if (linear == nullptr) continue;
        try {
            tyloi::ops::DeviceScope guard(layout_[index].device);
            linear->mixer.abort();
        } catch (...) {
        }
        linear->projected = {};
    }
    if (start >= 0) cache_pos = start;
    speculative_start = -1;
    speculative_confirmed = 0;
}

std::vector<::tyloi::Tensor*> State::graph_state() {
    std::vector<::tyloi::Tensor*> result;
    for (auto& state : layers) {
        auto* linear = std::get_if<LinearState>(&state);
        if (linear == nullptr) continue;
        require_state(linear->mixer.defined() && !linear->mixer.pending() &&
                          !projected(linear->projected),
                      "decode graph requires confirmed recurrent state");
        result.push_back(&linear->mixer.view().convolution);
        result.push_back(&linear->mixer.view().recurrent);
    }
    return result;
}

std::vector<::tyloi::Tensor> State::storage() const {
    std::vector<::tyloi::Tensor> result;
    const auto append = [&result](const ::tyloi::Tensor& tensor) {
        if (tensor && tensor.defined()) result.push_back(tensor);
    };
    for (const auto& value : images.storage()) append(value);
    for (const auto& state : layers) {
        if (const auto* cache = std::get_if<tyloi::state::KvView>(&state)) {
            if (cache->paged()) {
                append(cache->key_chunk_ptrs);
                append(cache->value_chunk_ptrs);
                append(cache->page_table);
            } else {
                append(cache->physical_key);
                append(cache->physical_value);
            }
        } else {
            const auto& linear = std::get<LinearState>(state);
            append(linear.mixer.view().convolution);
            append(linear.mixer.view().recurrent);
            append(linear.mixer.decode_workspace());
        }
    }
    return result;
}

TextSessionStateKind State::text_session_state_kind() const {
    if (full_layout(*this)) return TextSessionStateKind::FullAttention;
    if (hybrid_layout(*this)) return TextSessionStateKind::HybridAttention;
    return TextSessionStateKind::Unsupported;
}

bool State::supports_text_session_state() const {
    return text_session_state_kind() != TextSessionStateKind::Unsupported;
}

bool State::supports_paged_text_session_state() const {
    if (hybrid_layout(*this))
        return std::ranges::none_of(layout_, [](const Layout& layer) { return layer.device.is_cpu(); });
    if (!full_layout(*this)) return false;
    return std::all_of(layout_.begin(), layout_.end(), [](const Layout& layer) {
        return !std::get<FullLayout>(layer.attention).sliding;
    });
}

bool State::supports_host_text_session_state() const noexcept {
    return supports_text_session_state();
}

TextSessionState State::capture_text_session_state(
    const std::vector<std::int64_t>& tokens) const {
    return capture_session(tokens, false);
}

TextSessionState State::capture_host_text_session_state(const std::vector<std::int64_t>& tokens) const {
    return capture_session(tokens, true);
}

TextSessionState State::capture_session(const std::vector<std::int64_t>& tokens, bool host) const {
    const auto kind = text_session_state_kind();
    require_state(kind != TextSessionStateKind::Unsupported && batch == 1 && cache_pos > 0 &&
                      static_cast<std::size_t>(cache_pos) == tokens.size() &&
                      speculative_start < 0 && speculative_confirmed == 0,
                  "Qwen text session state is unavailable");

    TextSessionState state;
    state.tokens = tokens;
    state.cache_pos = cache_pos;
    state.decode_position_delta = decode_position_delta;
    std::size_t paged_layer = 0;
    const auto capture_full = [&](const tyloi::state::KvView& cache) {
        if (!cache.paged()) return capture_kv(cache, cache_pos, state.bytes, host);
        require_state(paged_kv_ != nullptr,
                      "Qwen paged KV cache has no owning pool");
        const auto [key, value] = paged_kv_->read(pages_, paged_layer++, cache_pos);
        KvSnapshot saved{key, value, cache_pos, false};
        if (host && !key.device().is_cpu()) {
            saved.destination = key.device();
            saved.k = tyloi::ops::copy(key, Device(kCPU));
            saved.v = tyloi::ops::copy(value, Device(kCPU));
        }
        state.bytes += session_tensor_bytes(saved.k);
        state.bytes += session_tensor_bytes(saved.v);
        return saved;
    };
    if (kind == TextSessionStateKind::FullAttention) {
        state.payload = std::vector<KvSnapshot>{};
        auto& saved_layers = std::get<std::vector<KvSnapshot>>(state.payload);
        saved_layers.reserve(layout_.size());
        for (std::size_t index = 0; index < layout_.size(); ++index) {
            const auto& layout = layout_[index];
            const auto& full = std::get<FullLayout>(layout.attention);
            const auto& cache = std::get<tyloi::state::KvView>(layers[index]);
            validate_cache_configuration(full, cache);
            tyloi::ops::DeviceScope guard(layout.device);
            auto saved = capture_full(cache);
            validate_full_snapshot(layout, full, saved);
            validate_full_snapshot_length(saved, cache_pos);
            saved_layers.push_back(std::move(saved));
        }
        return state;
    }

    state.payload = std::vector<HybridBlockSessionState>{};
    auto& saved_layers = std::get<std::vector<HybridBlockSessionState>>(state.payload);
    saved_layers.reserve(layout_.size());
    for (std::size_t index = 0; index < layout_.size(); ++index) {
        const auto& layout = layout_[index];
        tyloi::ops::DeviceScope guard(layout.device);
        HybridBlockSessionState saved;
        if (const auto* full = std::get_if<FullLayout>(&layout.attention)) {
            const auto& cache = std::get<tyloi::state::KvView>(layers[index]);
            validate_cache_configuration(*full, cache);
            saved.kind = HybridBlockSessionStateKind::FullAttention;
            saved.full_attention = capture_full(cache);
            validate_full_snapshot(layout, *full, saved.full_attention);
            validate_full_snapshot_length(saved.full_attention, cache_pos);
        } else {
            const auto& linear = std::get<LinearState>(layers[index]);
            require_state(!linear.mixer.pending() && !projected(linear.projected),
                          "Qwen recurrent session state has a pending speculative pass");
            const auto& snapshot = linear.mixer.view();
            validate_linear_snapshot(layout, std::get<LinearLayout>(layout.attention), snapshot,
                                     !layout.device.is_cpu() && transposed_);
            saved.kind = HybridBlockSessionStateKind::Recurrent;
            saved.convolution = capture_session_tensor(snapshot.convolution, host);
            saved.recurrent = capture_session_tensor(snapshot.recurrent, host);
            saved.transposed = snapshot.transposed;
            saved.recurrent_destination = layout.device;
            state.bytes += session_tensor_bytes(saved.convolution);
            state.bytes += session_tensor_bytes(saved.recurrent);
        }
        saved_layers.push_back(std::move(saved));
    }
    return state;
}

State::Restore State::prepare(const TextSessionState& state) const {
    const auto kind = text_session_state_kind();
    if (kind == TextSessionStateKind::Unsupported || state.kind() != kind ||
        state.cache_pos <= 0 || state.cache_pos > max_position_embeddings_ ||
        state.tokens.size() != static_cast<std::size_t>(state.cache_pos) ||
        speculative_start >= 0 || speculative_confirmed != 0)
        throw CudaSessionStateError("Qwen text session state is incompatible");

    const std::vector<KvSnapshot>* full_layers = nullptr;
    const std::vector<HybridBlockSessionState>* hybrid_layers = nullptr;
    if (kind == TextSessionStateKind::FullAttention) {
        full_layers = std::get_if<std::vector<KvSnapshot>>(&state.payload);
        if (full_layers == nullptr || full_layers->size() != layout_.size())
            throw CudaSessionStateError("full-attention text session state is incompatible");
        for (std::size_t index = 0; index < layout_.size(); ++index) {
            const auto& layout = layout_[index];
            const auto& full = std::get<FullLayout>(layout.attention);
            validate_cache_configuration(full, std::get<tyloi::state::KvView>(layers[index]));
            validate_full_snapshot(layout, full, full_layers->at(index));
            validate_full_snapshot_length(full_layers->at(index), state.cache_pos);
        }
    } else {
        hybrid_layers = std::get_if<std::vector<HybridBlockSessionState>>(&state.payload);
        if (hybrid_layers == nullptr || hybrid_layers->size() != layout_.size())
            throw CudaSessionStateError("Qwen hybrid session state is incompatible");
        for (std::size_t index = 0; index < layout_.size(); ++index) {
            const auto& layout = layout_[index];
            const auto& saved = hybrid_layers->at(index);
            if (const auto* full = std::get_if<FullLayout>(&layout.attention)) {
                if (saved.kind != HybridBlockSessionStateKind::FullAttention)
                    throw CudaSessionStateError("Qwen hybrid full-attention layer changed");
                validate_cache_configuration(*full, std::get<tyloi::state::KvView>(layers[index]));
                validate_full_snapshot(layout, *full, saved.full_attention);
                validate_full_snapshot_length(saved.full_attention, state.cache_pos);
            } else {
                if (saved.kind != HybridBlockSessionStateKind::Recurrent ||
                        (saved.recurrent_destination && *saved.recurrent_destination != layout.device))
                    throw CudaSessionStateError("Qwen hybrid recurrent layer changed");
                validate_linear_snapshot(layout, std::get<LinearLayout>(layout.attention),
                                         tyloi::state::Recurrent::State{
                                             saved.convolution, saved.recurrent, saved.transposed},
                                         !layout.device.is_cpu() && transposed_, true);
            }
        }
    }

    Restore result;
    initialize_layers(result.layers, layout_);
    result.pool = paged_kv_;
    result.cache_pos = state.cache_pos;
    result.decode_position_delta = state.decode_position_delta;
    return result;
}

namespace {
class SessionRestore final : public tyloi::models::Restore {
public:
    SessionRestore(State& state, const TextSessionState& snapshot,
                   const tyloi::models::Mtp* predictor_model)
        : state_(state), snapshot_(snapshot), target_(state.prepare(snapshot_)) {
        if (predictor_model) {
            if (!state_.predictor || !snapshot_.mtp ||
                !predictor_model->session_boundary(snapshot_.cache_pos, snapshot_.mtp->cache_pos))
                throw CudaSessionStateError("Qwen MTP session boundary is incompatible");
            if (!state_.predictor->belongs_to(*predictor_model))
                throw std::invalid_argument("predictor state belongs to another model");
            predictor_ = state_.predictor->prepare_restore(*snapshot_.mtp);
        }
    }

    std::vector<std::pair<tyloi::Device, std::size_t>> growth() const override {
        std::vector<std::pair<tyloi::Device, std::size_t>> result;
        const auto add = [&](tyloi::Device device, std::size_t bytes) {
            auto it = std::find_if(result.begin(), result.end(), [device](const auto& v) { return v.first == device; });
            if (it == result.end()) result.emplace_back(device, bytes);
            else {
                if (it->second > std::numeric_limits<std::size_t>::max() - bytes)
                    throw std::overflow_error("Qwen session allocation overflow");
                it->second += bytes;
            }
        };
        std::vector<std::pair<Device, std::size_t>> staging;
        const auto add_kv = [&](const KvSnapshot& kv) {
            if (!target_.pool) add_kv_restore_growth(result, kv);
            else if (!kv.target_device().is_cpu() && kv.k.device().is_cpu()) {
                const auto bytes = session_tensor_bytes(kv.k) + session_tensor_bytes(kv.v);
                const auto device = kv.target_device();
                auto item = std::find_if(staging.begin(), staging.end(), [device](const auto& value) {
                    return value.first == device;
                });
                if (item == staging.end()) staging.emplace_back(device, bytes);
                else item->second = std::max(item->second, bytes);
            }
        };
        if (target_.pool) {
            for (const auto& [device, bytes] : target_.pool->ensure_growth(
                     {{&target_.pages, snapshot_.cache_pos}}))
                add(device, bytes);
        }
        if (const auto* blocks = std::get_if<std::vector<KvSnapshot>>(&snapshot_.payload)) {
            for (const auto& block : *blocks) add_kv(block);
        } else {
            const auto& hybrid = std::get<std::vector<HybridBlockSessionState>>(snapshot_.payload);
            for (std::size_t index = 0; index < hybrid.size(); ++index) {
                const auto& block = hybrid[index];
                if (block.kind == HybridBlockSessionStateKind::FullAttention) add_kv(block.full_attention);
                else {
                    const auto device = state_.layout()[index].device;
                    add(device, session_tensor_bytes(block.convolution));
                    add(device, session_tensor_bytes(block.recurrent));
                }
            }
        }
        for (const auto& [device, bytes] : staging) add(device, bytes);
        if (predictor_) for (const auto& [device, bytes] : predictor_->growth()) add(device, bytes);
        return result;
    }

    void stage() override {
        state_.stage(target_, snapshot_);
        if (predictor_) predictor_->stage();
    }
    std::vector<::tyloi::Tensor> storage() const override {
        std::vector<::tyloi::Tensor> result;
        const auto add = [&](const ::tyloi::Tensor& value) { if (value) result.push_back(value); };
        for (const auto& layer : target_.layers) {
            if (const auto* kv = std::get_if<tyloi::state::KvView>(&layer)) {
                add(kv->physical_key);
                add(kv->physical_value);
                add(kv->key_chunk_ptrs);
                add(kv->value_chunk_ptrs);
                add(kv->page_table);
            } else {
                const auto& mixer = std::get<LinearState>(layer).mixer.view();
                add(mixer.convolution);
                add(mixer.recurrent);
            }
        }
        if (predictor_) {
            auto more = predictor_->storage();
            result.insert(result.end(), more.begin(), more.end());
        }
        return result;
    }
    void publish() noexcept override {
        state_.publish(std::move(target_));
        if (predictor_) predictor_->publish();
    }

private:
    State& state_;
    TextSessionState snapshot_;
    State::Restore target_;
    std::unique_ptr<tyloi::models::Restore> predictor_;
};
} // namespace

std::unique_ptr<tyloi::models::Restore> State::prepare_restore(
        const TextSessionState& state, const tyloi::models::Mtp* predictor_model) {
    return std::make_unique<SessionRestore>(*this, state, predictor_model);
}

void State::stage(Restore& restore, const TextSessionState& state) const {
    const auto kind = text_session_state_kind();
    const auto* full_layers = kind == TextSessionStateKind::FullAttention
                                  ? std::get_if<std::vector<KvSnapshot>>(&state.payload)
                                  : nullptr;
    const auto* hybrid_layers = kind == TextSessionStateKind::HybridAttention
                                    ? std::get_if<std::vector<HybridBlockSessionState>>(
                                          &state.payload)
                                    : nullptr;
    if (restore.pool) {
        require_state(paged_kv_ != nullptr,
                      "Qwen paged restore has no owning pool");
        paged_kv_->ensure_tokens(restore.pages, state.cache_pos);
        paged_kv_->update(restore.pages);
    }
    std::size_t paged_layer = 0;
    for (std::size_t index = 0; index < layout_.size(); ++index) {
        const auto& layout = layout_[index];
        tyloi::ops::DeviceScope guard(layout.device);
        if (const auto* full = std::get_if<FullLayout>(&layout.attention)) {
            const auto& saved = full_layers != nullptr
                                    ? full_layers->at(index)
                                    : hybrid_layers->at(index).full_attention;
            auto& cache = std::get<tyloi::state::KvView>(restore.layers[index]);
            if (restore.pool) {
                paged_kv_->write(restore.pages, paged_layer++, saved.k, saved.v,
                                 state.cache_pos);
                cache = paged_kv_->view(paged_layer - 1, restore.pages);
            } else {
                stage_kv(cache, saved, full->head_dim, full->dtype, full->quantization);
            }
        } else {
            const auto& saved = hybrid_layers->at(index);
            const auto& current = std::get<LinearState>(layers[index]);
            auto& linear = std::get<LinearState>(restore.layers[index]);
            linear.speculative_ffn_batches = current.speculative_ffn_batches;
            linear.speculative_projection_batches = current.speculative_projection_batches;
            const auto& convolution = saved.convolution;
            const auto& recurrent = saved.recurrent;
            // Candidate owns copy targets through the caller's asynchronous drain.
            linear.mixer.view().convolution = tyloi::ops::empty(
                {convolution.size(0), convolution.size(1), convolution.size(2)},
                convolution.options().device(layout.device));
            linear.mixer.view().recurrent = tyloi::ops::empty(
                {recurrent.size(0), recurrent.size(1), recurrent.size(2), recurrent.size(3)},
                recurrent.options().device(layout.device));
            tyloi::ops::copy_into(linear.mixer.view().convolution, convolution);
            tyloi::ops::copy_into(linear.mixer.view().recurrent, recurrent);
            linear.mixer.view().transposed = saved.transposed;
        }
    }
}

void State::publish(Restore&& restore) noexcept {
    release_graphs();
    if (restore.pool) {
        std::swap(pages_, restore.pages);
        page_views_ = {};
    }
    layers.swap(restore.layers);
    cache_pos = restore.cache_pos;
    decode_position_delta = restore.decode_position_delta;
    speculative_start = -1;
    speculative_confirmed = 0;
    batch = 1;
}

} // namespace tyloi::models::qwen35
