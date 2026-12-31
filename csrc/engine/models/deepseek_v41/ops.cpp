#include <stdexcept>
#include <sstream>
#include "engine/models/session/snapshot.h"
#include "engine/models/common/load.h"
#include "engine/weights/loader.h"
#include "engine/weights/moe/spec.h"
#include "ops.h"
#include "vision.h"
#include "engine/models/session/codec.h"

namespace tyloi::cuda::deepseek_v41_runtime {

tyloi::models::Moe load_moe_at(const tyloi::weights::Loader& weights, const CommonConfig& config,
                               const std::string& prefix, std::int64_t layer, std::int64_t top_k) {
    auto result = load_moe_weights(
        weights, prefix,
        {.layer = static_cast<int>(layer), .router_bias_required = true, .shared_gate_up_compatible_prefix = 0});
    result.top_k = top_k;
    result.routing.activation = tyloi::ops::RouterActivation::sqrt_softplus;
    result.routing.normalize = config.norm_topk_prob;
    result.routing.delayed_softmax = false;
    result.routing.scale = config.routed_scaling;
    result.swiglu_limit = config.swiglu_limit;
    result.shared.swiglu_limit = config.swiglu_limit;
    tyloi::weights::prepare_experts(result.gate_up, result.down, result.top_k, result.swiglu_limit);
    return result;
}

std::unique_ptr<Block> load_block(const tyloi::weights::Loader& weights, std::int64_t layer, const CommonConfig& config,
                                  ModelTables& tables, std::size_t engram_cache_rows) {
    const auto prefix = "model.block." + std::to_string(layer) + ".";
    auto result = std::make_unique<Block>();
    result->config = config;
    result->layer = layer;
    result->ratio = config.compress_ratios.at(static_cast<std::size_t>(layer));
    result->max_context = config.max_position_embeddings;
    if (config.has_engram(layer)) {
        result->engram = Engram::load(weights, config, static_cast<int>(layer), engram_cache_rows);
        tables.engram_prefetch.push_back(result->engram.get());
    }
    result->attention_norm = std::make_shared<tensor::DenseTensor>(
        weights.tensor(prefix + "attention.norm.weight").dense().to(tensor::kFloat32).contiguous());
    result->mlp_norm = std::make_shared<tensor::DenseTensor>(
        weights.tensor(prefix + "mlp.norm.weight").dense().to(tensor::kFloat32).contiguous());
    result->query_a_norm = weights.tensor(prefix + "attention.query_a_norm.weight");
    result->key_value_norm = weights.tensor(prefix + "attention.key_value_norm.weight");
    result->sinks = std::make_shared<tensor::DenseTensor>(
        weights.tensor(prefix + "attention.sink").dense().to(tensor::kFloat32).contiguous());
    result->attention_mhc_function = std::make_shared<tensor::DenseTensor>(
        weights.tensor(prefix + "attention.mhc.pre.function").dense().to(tensor::kFloat32).contiguous());
    result->attention_mhc_scale = std::make_shared<tensor::DenseTensor>(
        weights.tensor(prefix + "attention.mhc.pre.scale").dense().to(tensor::kFloat32).contiguous());
    result->attention_mhc_base = std::make_shared<tensor::DenseTensor>(
        weights.tensor(prefix + "attention.mhc.pre.base").dense().to(tensor::kFloat32).contiguous());
    result->mlp_mhc_function = std::make_shared<tensor::DenseTensor>(
        weights.tensor(prefix + "mlp.mhc.pre.function").dense().to(tensor::kFloat32).contiguous());
    result->mlp_mhc_scale = std::make_shared<tensor::DenseTensor>(
        weights.tensor(prefix + "mlp.mhc.pre.scale").dense().to(tensor::kFloat32).contiguous());
    result->mlp_mhc_base = std::make_shared<tensor::DenseTensor>(
        weights.tensor(prefix + "mlp.mhc.pre.base").dense().to(tensor::kFloat32).contiguous());
    result->query_a = weights.weight(prefix + "attention.query_a.weight");
    result->query_b = weights.weight(prefix + "attention.query_b.weight");
    result->key_value = weights.weight(prefix + "attention.key_value.weight");
    result->output_a = weights.weight(prefix + "attention.output_a.weight");
    result->output_b = weights.weight(prefix + "attention.output_b.weight");
    if (result->kv_source()) {
        result->compressor_key_value = weights.weight(prefix + "attention.compressor.key_value.weight");
        result->compressor_norm = weights.tensor(prefix + "attention.compressor.norm.weight");
        result->index_key = weights.weight(prefix + "attention.indexer.key.weight");
        result->index_key_norm = weights.tensor(prefix + "attention.indexer.key_norm.weight");
        if (result->ratio > 1) {
            result->compressor_gate = weights.weight(prefix + "attention.compressor.gate.weight");
        }
    }
    if (result->index_source()) {
        result->index_query = weights.weight(prefix + "attention.indexer.query.weight");
        result->index_score = weights.weight(prefix + "attention.indexer.score.weight");
    }
    result->mlp = load_moe_at(weights, config, prefix + "mlp.", layer, config.top_k);
    if (weights.has(prefix + "mlp.router.vision_bias")) {
        result->vision_router_bias = std::make_shared<tensor::DenseTensor>(
            weights.tensor(prefix + "mlp.router.vision_bias").dense().to(tensor::kFloat32).contiguous());
        if (!(result->vision_router_bias.dim() == 1 && result->vision_router_bias.size(0) == config.n_experts))
            throw std::runtime_error("DeepSeek-V4.1 vision router bias shape mismatch");
    }
    result->rope = ::tyloi::ops::tail_rope_table(
        config.max_position_embeddings, config.rope_theta, result->ratio,
        tensor::Device(tensor::kCUDA, weights.placement.target.index), config.compress_rope_theta,
        config.rope_scaling.original_max_position_embeddings, config.rope_scaling.factor, config.rope_scaling.beta_fast,
        config.rope_scaling.beta_slow);

    const auto function_width = config.hc_mult * config.hidden;
    const auto valid_mhc = [&](const Parameter& function, const Parameter& scale, const Parameter& base,
                               const Parameter& norm) {
        return function.dim() == 2 && function.size(0) == 24 && function.size(1) == function_width &&
               scale.numel() == 3 && base.numel() == 24 && norm.numel() == config.hidden;
    };
    const bool base_shapes =
        valid_mhc(result->attention_mhc_function, result->attention_mhc_scale, result->attention_mhc_base,
                  result->attention_norm) &&
        valid_mhc(result->mlp_mhc_function, result->mlp_mhc_scale, result->mlp_mhc_base, result->mlp_norm) &&
        result->query_a_norm.numel() == config.q_lora_rank && result->key_value_norm.numel() == config.head_dim &&
        result->sinks.numel() == config.n_heads && result->query_a.size(1) == config.hidden &&
        result->query_a.size(0) == config.q_lora_rank && result->query_b.size(1) == config.q_lora_rank &&
        result->query_b.size(0) == config.n_heads * config.head_dim && result->key_value.size(1) == config.hidden &&
        result->key_value.size(0) == config.head_dim &&
        result->output_a.size(1) == config.n_heads * config.head_dim / config.o_groups &&
        result->output_a.size(0) == config.o_groups * config.o_lora_rank &&
        result->output_b.size(1) == config.o_groups * config.o_lora_rank && result->output_b.size(0) == config.hidden;
    const bool source_shapes =
        !result->kv_source() ||
        (result->compressor_key_value.size(1) == config.hidden &&
         result->compressor_key_value.size(0) == config.head_dim &&
         result->compressor_norm.numel() == config.head_dim && result->index_key.size(1) == config.head_dim &&
         result->index_key.size(0) == config.index_head_dim &&
         result->index_key_norm.numel() == config.index_head_dim &&
         (result->ratio == 1 ||
          (result->compressor_gate.size(1) == config.hidden && result->compressor_gate.size(0) == config.head_dim)));
    const bool index_shapes =
        !result->index_source() ||
        (result->index_query.size(1) == config.q_lora_rank &&
         result->index_query.size(0) == config.index_n_heads * config.index_head_dim &&
         result->index_score.size(1) == config.hidden && result->index_score.size(0) == config.index_n_heads);
    if (!(config.hc_mult == 4 && config.n_heads == 64 && config.head_dim == 512 && config.rope_head_dim == 64 &&
          config.index_n_heads == 32 && config.index_head_dim == 128 && base_shapes && source_shapes && index_shapes)) {
        std::ostringstream failure;
        failure << "DeepSeek-V4.1 CUDA tensor geometry disagrees at layer " << layer;
        throw std::runtime_error(failure.str());
    }
    return result;
}

tensor::DenseTensor finalize_hidden(const SharedState& state, const tensor::DenseTensor& hidden) {
    return tyloi::ops::measure("model.deepseek_v41.final_collapse",
                               [&]() { return state.final_collapse(hidden, state.config.n_layers); });
}

} // namespace tyloi::cuda::deepseek_v41_runtime

namespace tyloi::cuda::deepseek_v41 {

using deepseek_v41_runtime::Block;

void Model::load_config(std::string_view payload) {
    auto& config = this->config;
    auto& metadata = this->metadata;
    config = CausalConfig::from_json(payload);
    metadata.vocab_size = config.vocab;
    metadata.hidden_size = config.hidden;
    metadata.num_hidden_layers = config.n_layers;
    metadata.num_attention_heads = config.n_heads;
    metadata.num_key_value_heads = config.n_kv_heads;
    metadata.head_dim = config.head_dim;
    metadata.max_position_embeddings = config.max_position_embeddings;
    metadata.rotary_dim = config.rope_head_dim;
    metadata.num_experts = config.n_experts;
    metadata.hc_mult = config.hc_mult;
    metadata.rope_base = config.rope_theta;
    metadata.rms_norm_eps = config.rms_eps;
    metadata.hc_eps = config.hc_eps;
    metadata.model_type = config.text_model_type;
    metadata.layer_types.assign(static_cast<std::size_t>(config.n_layers), "deepseek_v41");
}

tyloi::models::Info Model::info() const {
    return {metadata.vocab_size,
            config.max_position_embeddings,
            config.text_model_type,
            std::size_t(metadata.hidden_size) * sizeof(float) * 8,
            true,
            true};
}

models::ModelCapabilities Model::capabilities() const {
    return {graph.architecture,
            graph.has_component("text"),
            bool(vision),
            false,
            false,
            false,
            false,
            bool(predictor()),
            "model",
            false,
            "deepseek_v41"};
}

tyloi::engine::Metrics Model::metrics() const {
    const bool vision_declared = graph.has_component("vision");
    const bool mtp_declared = graph.has_component("predictor");
    return {{"kv_memory_supported", 0.0},
            {"kv_quantization_supported", 0.0},
            {"kv_quantization_bits", 0.0},
            {"vision_declared", double(vision_declared)},
            {"vision_supported", double(vision_declared)},
            {"vision_available", double(bool(vision))},
            {"mtp_declared", double(mtp_declared)},
            {"mtp_supported", double(mtp_declared)},
            {"mtp_available", double(bool(predictor()))}};
}

std::unique_ptr<tyloi::models::State> Model::make_state() const {
    auto state = std::make_unique<State>(const_cast<Model&>(*this));
    if (auto* draft = predictor())
        state->predictor = draft->make_state();
    return state;
}

tyloi::StepSequence<tyloi::models::Prepared> Model::prepare(const std::vector<std::int64_t>& tokens,
                                                            const engine::MultimodalInput& media,
                                                            tyloi::models::State& value) const {
    auto* state = dynamic_cast<State*>(&value);
    if (!state || !state->belongs_to(*this))
        throw std::invalid_argument("DeepSeek-V4.1 state belongs to a different model");
    if (!vision)
        throw std::invalid_argument("model has no multimodal component");
    return vision->prepare(*this, state->images, tokens, media);
}

tensor::Tensor Model::embedding(const tensor::Tensor& ids, int) const {
    return std::make_shared<tensor::DenseTensor>(embed_tokens(device_ids(ids.dense())));
}

tensor::Tensor Model::normalize(const tensor::Tensor& hidden, std::int64_t, std::int64_t) const {
    return std::make_shared<tensor::DenseTensor>(hidden.dense());
}

tensor::Tensor Model::softcap(const tensor::Tensor& logits) const {
    return std::make_shared<tensor::DenseTensor>(logits.dense());
}

tensor::Tensor Model::logits(const tensor::Tensor& hidden, bool, tyloi::models::LogitPrecision precision) const {
    auto projection_input = precision == tyloi::models::LogitPrecision::model
                                ? tyloi::ops::contiguous(tyloi::ops::cast(hidden, tensor::kFloat16))
                                : hidden;
    return tyloi::ops::measure("model.lm_head", [&] { return tyloi::ops::project(projection_input, lm_head); });
}

bool Model::supports_speculation() const { return !blocks.empty(); }

bool Model::prefetch_token_rows(State& state, const tensor::Tensor& input_ids) const {
    const auto& ids = input_ids.dense();
    auto& shared = *state.shared;
    const auto cache_pos = state.cache_pos;
    if (shared.batch != 1 || !shared.engram_hash || tables.engram_prefetch.empty())
        return false;
    if (!ids.is_cpu() || ids.dim() != 2 || ids.size(0) != 1 || ids.size(1) <= 0 ||
        ids.size(1) > std::numeric_limits<int>::max() || ids.scalar_type() != tensor::kInt64 || !ids.is_contiguous())
        throw std::invalid_argument("Engram prefetch needs contiguous host token IDs");
    const auto hashes = shared.engram_hash->preview(ids.data_ptr<int64_t>(), 1, int(ids.size(1)), cache_pos);
    for (const auto* memory : tables.engram_prefetch)
        memory->prefetch(*shared.engram_states.at(static_cast<std::size_t>(memory->layer_id())), hashes);
    return true;
}

tensor::DenseTensor Model::normalize_hidden(tensor::DenseTensor hidden, const tensor::Tensor& output_norm,
                                            std::int64_t batch, std::int64_t tokens) const {
    return tyloi::ops::measure("model.output_norm", [&]() {
        return qwen_rms_norm(hidden.reshape({batch * tokens, metadata.hidden_size}).to(tensor::kFloat32), output_norm,
                             metadata.rms_norm_eps, metadata.norm_weight_offset)
            .reshape({batch, tokens, metadata.hidden_size});
    });
}

tensor::DenseTensor Model::prepare_hidden(tensor::DenseTensor hidden, std::int64_t batch, std::int64_t tokens) const {
    const auto width = hidden.size(-1);
    return hidden.to(tensor::kFloat16).unsqueeze(2).expand({batch, tokens, metadata.hc_mult, width}).contiguous();
}

tensor::DenseTensor Model::finalize_hidden(State& state, tensor::DenseTensor hidden, std::int64_t batch,
                                           std::int64_t tokens) const {
    auto collapsed = deepseek_v41_runtime::finalize_hidden(*state.shared, hidden);
    return normalize_hidden(std::move(collapsed), output_norm, batch, tokens);
}

void Model::validate_forward(std::int64_t, std::int64_t tokens, std::int64_t cache_position, bool has_position_override,
                             bool has_cache_position_override) const {
    if (!(tokens > 0 && cache_position + tokens <= metadata.max_position_embeddings && !has_position_override &&
          !has_cache_position_override))
        throw std::runtime_error("DeepSeek-V4.1 currently requires contiguous causal cache positions");
}

// The decode forward, ported from the retired generic causal loop. The block
// records own the layer math; this owns geometry, speculation bookkeeping and
// device placement of the walked tensors.
tensor::Tensor Model::forward(tyloi::models::Input input, tyloi::models::State& state_value,
                              const tyloi::models::ForwardOptions&) const {
    auto& state = static_cast<State&>(state_value);
    if (input.suffix) {
        if (!(state.speculative_start >= 0 && state.speculative_confirmed == 0 && !state.speculative_suffix_forward))
            throw std::runtime_error("speculative suffix is not active");
    }
    struct SuffixScope {
        State& state;
        bool active;
        ~SuffixScope() {
            if (active)
                state.speculative_suffix_forward = false;
        }
    } suffix_scope{state, input.suffix};
    if (input.suffix)
        state.speculative_suffix_forward = true;
    const auto primary = tensor::Device(tensor::kCUDA, primary_device);
    if (!(input.ids && input.ids.defined()))
        throw std::runtime_error("token ids are required");
    auto ids = device_ids(input.ids.dense());
    auto embeddings = input.embeddings ? tyloi::ops::contiguous(tyloi::ops::copy(input.embeddings, primary)).dense()
                                       : embed_tokens(ids);
    const auto B = ids.size(0), T = ids.size(1);
    if (!(embeddings.dim() == 3 && embeddings.size(0) == B && embeddings.size(1) == T &&
          embeddings.size(2) == hidden_size()))
        throw std::runtime_error("inputs_embeds shape must match [batch,tokens,hidden_size]");
    validate_forward(B, T, state.cache_pos, bool(input.positions), bool(input.cache_positions));
    if (!(state.speculative_start < 0 || state.speculative_suffix_forward))
        throw std::runtime_error("commit or roll back the pending speculative pass before forwarding");
    const auto confirmed = input.confirmed;
    if (!(confirmed >= 0 &&
          (confirmed == 0 || (confirmed < T && B == 1 && state.cache_pos > 0 && supports_speculation()))))
        throw std::runtime_error("unsupported speculative backbone geometry");
    if (confirmed > 0) {
        if (!(state.cache_pos + T <= max_position_embeddings()))
            throw std::runtime_error("speculative pass exceeds context capacity");
        state.speculative_start = state.cache_pos;
        state.speculative_confirmed = confirmed;
    }
    if (state.cache_pos == 0) {
        state.reset(B);
        state.allocate();
    }
    struct ImageMaskScope {
        State& state;
        bool active;
        ~ImageMaskScope() {
            if (active)
                state.set_image_mask({});
        }
    } image_mask_scope{state, bool(input.image_mask)};
    if (input.image_mask) {
        if (input.image_mask.dim() != 2 || input.image_mask.size(0) != B || input.image_mask.size(1) != T)
            throw std::invalid_argument("DeepSeek-V4.1 image mask must match the current token chunk");
        state.set_image_mask(std::move(input.image_mask));
    }
    auto positions = ::tyloi::cuda::arange(state.cache_pos, state.cache_pos + T,
                                           tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kInt64));
    if (state.decode_position_delta != 0)
        positions = positions + state.decode_position_delta;
    tensor::DenseTensor host_ids, cpu_positions;
    if (needs_host_tokens) {
        host_ids = ids.to(tensor::kCPU, tensor::kInt64).contiguous();
        cpu_positions = positions.to(tensor::kCPU, tensor::kInt64).contiguous();
    }
    auto hidden = prepare_hidden(std::move(embeddings), B, T);
    struct ForwardScratch {
        deepseek_v41_runtime::SharedState& state;
        ~ForwardScratch() {
            state.previous_pre = {};
            state.topk = {};
            state.candidate_blocks = {};
            state.dspark_target_hiddens.clear();
            for (auto& layer : state.layers)
                layer.current_ids = {};
        }
    } scratch{*state.shared};
    state.begin_forward(input.raw_hidden != nullptr);
    if (input.trace)
        input.trace->push_back(std::make_shared<tensor::DenseTensor>(hidden.to(tensor::kFloat32).clone()));
    const auto trace_layer = [&] {
        if (!input.trace)
            return;
        input.trace->push_back(std::make_shared<tensor::DenseTensor>(
            tyloi::ops::copy(hidden, primary).dense().to(tensor::kFloat32).clone()));
    };
    for (auto& block : blocks) {
        MfqCudaGuard guard(block->cuda_device);
        auto local_ids = block->cpu_offloaded
                             ? host_ids
                             : tyloi::ops::copy(ids, tensor::Device(tensor::kCUDA, block->cuda_device)).dense();
        auto local_pos = block->cpu_offloaded
                             ? cpu_positions
                             : tyloi::ops::copy(positions, tensor::Device(tensor::kCUDA, block->cuda_device)).dense();
        block->set_token_ids(*state.shared, local_ids);
        if (block->cpu_offloaded)
            hidden = hidden.to(tensor::kCPU).contiguous();
        else
            hidden = tyloi::ops::copy(hidden, tensor::Device(tensor::kCUDA, block->cuda_device)).dense();
        hidden = block->forward(*state.shared, std::move(hidden), local_pos, state.cache_pos, mfq_nullopt, mfq_nullopt,
                                confirmed);
        trace_layer();
    }
    state.cache_pos += T;
    hidden = tyloi::ops::copy(hidden, primary).dense();
    auto finalized = finalize_hidden(state, std::move(hidden), B, T);
    if (input.raw_hidden)
        *input.raw_hidden = state.shared->dspark_target_hidden();
    return std::make_shared<tensor::DenseTensor>(std::move(finalized));
}

namespace {

using namespace tyloi::models;

tensor::Tensor decode_rows(const Model& model, std::span<State* const> states, const tensor::DenseTensor& device_ids,
                           const tensor::DenseTensor& host_ids) {
    const auto count = device_ids.size(0);
    const auto primary = device_ids.device();
    const auto position_options = tensor::TensorOptions{}.device(primary).dtype(tensor::kInt64);
    std::vector<tensor::DenseTensor> positions;
    positions.reserve(states.size());
    for (auto* state : states) {
        state->begin_forward(false);
        positions.push_back(
            ::tyloi::cuda::full({1}, state->cache_pos + state->decode_position_delta, position_options));
    }
    auto hidden = model.prepare_hidden(model.embed_tokens(device_ids), count, 1);
    for (auto& owned : model.blocks) {
        auto& block = *owned;
        std::vector<tensor::DenseTensor> previous_pre;
        std::vector<tensor::DenseTensor> lanes;
        previous_pre.reserve(states.size());
        lanes.reserve(states.size());
        for (std::size_t row = 0; row < states.size(); ++row) {
            auto& state = *states[row];
            auto& shared = *state.shared;
            auto& layer = shared.layers.at(static_cast<std::size_t>(block.layer));
            if (layer.position != state.cache_pos || shared.image_mask.defined())
                throw std::runtime_error("DeepSeek-V4.1 batch input/cache mismatch");
            block.set_token_ids(shared, device_ids.narrow(0, row, 1));
            shared.enter_layer(block.layer, model.num_hidden_layers(), 1, 1, state.cache_pos, primary,
                               host_ids.narrow(0, row, 1));
            auto lane = hidden.narrow(0, row, 1);
            if (block.engram)
                lane = tyloi::ops::measure("deepseek_v41.engram", [&] {
                    return block.engram->forward(*shared.engram_states.at(static_cast<std::size_t>(block.layer)), lane,
                                                 shared.engram_hashes, shared.text_rows, &shared.text_row_ids);
                });
            previous_pre.push_back(shared.previous_pre);
            lanes.push_back(std::move(lane));
        }
        if (block.engram)
            hidden = ::tyloi::cuda::cat(lanes, 0).contiguous();
        auto attention_mix =
            block.collapse(hidden, ::tyloi::cuda::cat(previous_pre, 0).contiguous(), block.attention_mhc_function,
                           block.attention_mhc_scale, block.attention_mhc_base, block.attention_norm,
                           "deepseek_v41.mhc.attention.collapse");
        lanes.clear();
        for (std::size_t row = 0; row < states.size(); ++row) {
            auto& state = *states[row];
            auto& layer = state.shared->layers.at(static_cast<std::size_t>(block.layer));
            const bool truncated_local = std::exchange(layer.replay_local_window, false);
            lanes.push_back(tyloi::ops::measure("deepseek_v41.attention", [&] {
                return block.attention_forward(*state.shared, attention_mix.branch.narrow(0, row, 1), positions[row],
                                               state.cache_pos, mfq_nullopt, truncated_local);
            }));
        }
        hidden = block.expand(::tyloi::cuda::cat(lanes, 0).contiguous(), hidden, attention_mix,
                              "deepseek_v41.mhc.attention.expand");
        auto ffn_mix = block.collapse(hidden, attention_mix.next_pre, block.mlp_mhc_function, block.mlp_mhc_scale,
                                      block.mlp_mhc_base, block.mlp_norm, "deepseek_v41.mhc.mlp.collapse");
        auto output = tyloi::ops::measure("deepseek_v41.mlp", [&] {
            return tyloi::models::moe(block.mlp, ffn_mix.branch.reshape({count, model.hidden_size()}), false,
                                      device_ids)
                .dense()
                .reshape({count, 1, model.hidden_size()});
        });
        hidden = block.expand(output, hidden, ffn_mix, "deepseek_v41.mhc.mlp.expand");
        for (std::size_t row = 0; row < states.size(); ++row)
            states[row]->shared->previous_pre = ffn_mix.next_pre.narrow(0, row, 1);
    }
    std::vector<tensor::DenseTensor> final;
    final.reserve(states.size());
    for (std::size_t row = 0; row < states.size(); ++row)
        final.push_back(deepseek_v41_runtime::finalize_hidden(*states[row]->shared, hidden.narrow(0, row, 1)));
    auto normalized = model.normalize_hidden(::tyloi::cuda::cat(final, 0).contiguous(), model.output_norm, count, 1);
    auto logits = tyloi::ops::reshape(model.logits(normalized), {count, -1});
    for (auto* state : states)
        state->advance(1);
    return logits;
}

class ContinuousBatch final : public Batch {
    struct Row final : BatchState {
        explicit Row(const ContinuousBatch& batch) : owner(batch), request(const_cast<Model&>(batch.model_)) {}

        State* target() noexcept override { return &request; }
        std::int64_t position() const override { return request.position(); }
        std::vector<tensor::Tensor> storage() const override { return request.storage(); }
        std::size_t resident_bytes() const override {
            std::vector<std::shared_ptr<tensor::TensorStorage>> handles;
            for (const auto& tensor : storage()) {
                const auto backing = tensor.backings();
                handles.insert(handles.end(), backing.begin(), backing.end());
            }
            return tensor::backing_bytes(handles);
        }
        BatchGrowth initial_growth_bytes() const override { return request.reset_growth(1); }
        void initialize() override { request.reset(1); }
        BatchGrowth prefill_growth_bytes(std::int64_t tokens) const override {
            return request.growth(Input{.ids = owner.shape_.expand({1, tokens})}, owner.config_.forward);
        }

        const ContinuousBatch& owner;
        State request;
    };

    State& request(BatchState* state) const {
        auto* row = dynamic_cast<Row*>(state);
        if (!row || &row->owner != this)
            throw std::invalid_argument("DeepSeek-V4.1 row belongs to another batch");
        return row->request;
    }

  public:
    ContinuousBatch(const Model& model, BatchConfig config)
        : model_(model), config_(std::move(config)),
          shape_(::tyloi::cuda::zeros({1, 1}, tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kInt64))) {}

    bool supports_sessions() const noexcept override { return true; }
    std::size_t prefill_row_bytes() const override { return model_.info().prefill_row_bytes; }
    std::unique_ptr<BatchState> make_state(std::int64_t tokens) override {
        if (tokens <= 0 || tokens > model_.max_position_embeddings())
            throw std::invalid_argument("invalid DeepSeek-V4.1 batch prompt length");
        return std::make_unique<Row>(*this);
    }

    StepSequence<std::vector<Decoded>> prefill(std::vector<BatchState*> rows,
                                               std::vector<tensor::Tensor> ids) override {
        if (rows.empty() || rows.size() != ids.size())
            throw std::invalid_argument("invalid DeepSeek-V4.1 batch prompts");
        std::vector<Decoded> results;
        results.reserve(rows.size());
        for (std::size_t row = 0; row < rows.size(); ++row) {
            auto& state = request(rows[row]);
            Input input{.ids = std::move(ids[row])};
            const auto tokens = input.shape().second;
            PrefillOptions policy{.tokens = tokens, .compute = tokens};
            tensor::Tensor hidden;
            if (model_.prefill_plan(state, policy).layered) {
                auto run = model_.prefill(std::move(input), state, config_.forward, policy);
                while (auto step = run.next()) {
                    if (step.graph)
                        co_yield std::move(*step.graph);
                    else if (step.layer)
                        co_yield *step.layer;
                    else if (step.workspace)
                        co_yield *step.workspace;
                    else if (step.value && step.value->hidden)
                        hidden = std::move(step.value->hidden);
                    else
                        co_yield step.state;
                }
                if (!hidden)
                    throw std::runtime_error("DeepSeek-V4.1 prefill produced no hidden state");
            } else
                hidden = model_.forward(std::move(input), state, config_.forward);
            results.push_back({.hidden = tyloi::ops::slice(hidden, 1, hidden.size(1) - 1, hidden.size(1))});
        }
        co_yield std::move(results);
    }

    tensor::Tensor decode(std::span<const BatchRow> rows, tensor::Tensor ids, const tensor::Tensor& host_ids) override {
        const auto [count, tokens] = Input{.ids = ids}.shape();
        std::vector<State*> states;
        for (const auto& row : rows)
            if (row.eligible) {
                auto& state = request(row.state);
                if (state.position() != row.position || state.position() <= 0 || state.batch != 1 ||
                    state.speculative_start >= 0)
                    throw std::invalid_argument("invalid DeepSeek-V4.1 active request state");
                model_.validate_forward(1, 1, state.position(), false, false);
                states.push_back(&state);
            }
        if (states.size() != static_cast<std::size_t>(count) || tokens != 1 || !host_ids ||
            host_ids.device().type != tensor::kCPU || host_ids.dense().sizes() != ids.dense().sizes())
            throw std::invalid_argument("invalid DeepSeek-V4.1 decode batch geometry");
        if (states.size() == 1) {
            auto hidden = model_.forward(Input{.ids = std::move(ids)}, *states.front(), config_.forward);
            return tyloi::ops::reshape(model_.logits(hidden), {1, -1});
        }
        return decode_rows(model_, states, model_.device_ids(ids.dense()), host_ids.dense());
    }

    StepSequence<std::unique_ptr<Plan>> plan(std::span<const BatchRow>, bool) override { co_return; }
    StepSequence<std::optional<tensor::Tensor>> capture(std::span<const BatchRow>, const tensor::Tensor&, bool,
                                                        const Plan&) override {
        co_return;
    }
    void clear() override {}
    tyloi::engine::Metrics metrics() const override { return {}; }

  private:
    const Model& model_;
    BatchConfig config_;
    tensor::DenseTensor shape_;
};

} // namespace

std::unique_ptr<tyloi::models::Batch> Model::make_batch(const tyloi::models::BatchConfig& config) const {
    if (!config.slots || config.cpu_offload || blocks.empty() ||
        !std::all_of(blocks.begin(), blocks.end(), [this](const auto& block) {
            return !block->cpu_offloaded && block->cuda_device == primary_device;
        }))
        return {};
    return std::make_unique<ContinuousBatch>(*this, config);
}

} // namespace tyloi::cuda::deepseek_v41
