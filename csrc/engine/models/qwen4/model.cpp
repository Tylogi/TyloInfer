#include "engine/models/qwen4/model.h"
#include "engine/models/qwen4/components.h"
#include "engine/models/qwen4/state.h"
#include "engine/ops/ops.h"
#include "engine/weights/layout/prefetch.h"

namespace tyloi::models::qwen4 {

// All QSA layers share the KV policy selected at load time.
static const ops::Qsa* first_qsa(const std::vector<std::unique_ptr<Layer>>& layers) noexcept {
    for (const auto& layer : layers)
        if (layer && layer->qsa)
            return layer->qsa.get();
    return nullptr;
}

Model::Model(Variant variant) { config.variant = variant; }
Model::~Model() = default;
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;

tyloi::models::Info Model::info() const {
    const bool decode_graph = device.is_cuda();
    auto result = tyloi::models::Info{metadata.vocab_size, config.maximum,
                                      metadata.model_type, std::size_t(metadata.hidden_size) * sizeof(float) * 8,
                                      decode_graph,        decode_graph};
    result.streamed_kv = device.is_cuda() && first_qsa(layers);
    result.decision_readout = device.is_cuda() || device.is_metal();
    result.graph = device.is_cuda() ? tyloi::models::GraphOwner::model : tyloi::models::GraphOwner::executor;
    result.graph_weights = tyloi::models::GraphWeights::native;
    result.raw_row_bytes = std::size_t(metadata.hidden_size) * metadata.hc_mult * sizeof(std::uint16_t);
    if (const auto* draft = predictor(); draft && !draft->target_layers().empty())
        result.raw_row_bytes = std::size_t(metadata.hidden_size) * draft->target_layers().size() * sizeof(float);
    return result;
}

ModelCapabilities Model::capabilities() const {
    const bool vision = parts && parts->vision.has_value();
    const bool video = vision && parts->vision->supports_video(device);
    return {graph.architecture,
            graph.has_component("text"),
            vision,
            video,
            false,
            false,
            false,
            predictor() != nullptr,
            "model",
            video,
            "qwen_grid"};
}

tyloi::engine::Metrics Model::metrics() const {
    const bool vision = parts && parts->vision.has_value();
    const bool vision_declared = graph.has_component("vision");
    const auto* draft = predictor();
    const bool mtp_declared = graph.has_component("predictor") || (draft && !draft->target_layers().empty());
    const auto* qsa = first_qsa(layers);
    return {{"kv_memory_supported", 0.0},
            {"kv_quantization_supported", double(qsa != nullptr)},
            {"kv_quantization_bits", qsa ? qsa->kv_quantization().bits : 0.0},
            {"vision_declared", double(vision_declared)},
            {"vision_supported", double(vision_declared)},
            {"vision_available", double(vision)},
            {"mtp_declared", double(mtp_declared)},
            {"mtp_supported", double(mtp_declared)},
            {"mtp_available", double(draft != nullptr)}};
}

tyloi::models::Mtp* Model::predictor() const noexcept { return parts ? parts->mtp.get() : nullptr; }

std::unique_ptr<tyloi::models::State> Model::make_state() const {
    auto state = std::make_unique<State>(*this);
    if (auto* mtp = predictor(); mtp && mtp->weights_ready())
        state->predictor = mtp->make_state();
    return state;
}

tyloi::StepSequence<tyloi::models::Prepared> Model::prepare(const std::vector<std::int64_t>& tokens,
                                                            const engine::MultimodalInput& media,
                                                            tyloi::models::State& state_value) const {
    auto& state = checked_state<State>(state_value, *this);
    if (!parts || !parts->vision)
        throw std::invalid_argument("model has no multimodal component");
    return parts->vision->prepare(*this, state.images, device, tokens, media);
}

tensor::Tensor Model::device_ids(const tensor::Tensor& ids) const {
    return ops::contiguous(ops::copy(ops::cast(ids, tensor::kInt64), device));
}
tensor::Tensor Model::embed_tokens(const tensor::Tensor& ids) const {
    ops::ProfileRange range("model.embed", ids.device());
    auto result = ops::embedding(ids, embed, device.is_metal() ? std::optional{activation_type} : std::nullopt);
    range.finish();
    return result;
}
tensor::Tensor Model::repeat_hidden(const tensor::Tensor& hidden, std::int64_t streams) const {
    return ops::repeat(ops::cast(hidden, activation_type), {1, 1, streams});
}

std::size_t Model::prefetch_token_rows(State& state, const tensor::Tensor& host_ids, bool early_prefix) const {
    if (!state.belongs_to(*this))
        throw std::invalid_argument("Qwen4 prefetch state belongs to a different model");
    weights::RowPrefetchGroup group;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& block = layers[i];
        if (block->ple && block->ple->graph_supported()) {
            block->ple->prefetch_tokens(state.layers[i]->ple, host_ids, early_prefix, &group);
        }
    }
    return group.submit();
}

tensor::Tensor Model::embedding(const tensor::Tensor& ids, int) const { return embed_tokens(device_ids(ids)); }

tensor::Tensor Model::normalize(const tensor::Tensor& hidden, std::int64_t, std::int64_t) const { return hidden; }
tensor::Tensor Model::softcap(const tensor::Tensor& logits) const { return logits; }

tensor::Tensor Model::logits(const tensor::Tensor& hidden, bool, tyloi::models::LogitPrecision) const {
    ops::ProfileRange range("model.lm_head", hidden.device());
    auto output = ops::project(hidden, lm_head);
    range.finish();
    return output;
}

void Model::load_config(std::string_view payload) {
    auto& config = this->config;
    auto& metadata = this->metadata;
    config = CausalConfig::from_json(payload, config.variant);
    metadata.vocab_size = config.vocab;
    metadata.hidden_size = config.hidden;
    metadata.num_hidden_layers = config.layers;
    metadata.num_attention_heads = config.heads;
    metadata.num_key_value_heads = config.kv_heads;
    metadata.head_dim = config.width;
    metadata.max_position_embeddings = config.maximum;
    metadata.rotary_dim = config.rotary;
    metadata.num_experts = config.experts;
    metadata.hc_mult = config.streams;
    metadata.rope_base = config.rope_base;
    metadata.rms_norm_eps = config.eps;
    metadata.tie_word_embeddings = config.tied_embeddings;
    metadata.multi_axis_positions = true;
    metadata.separate_projections = false;
    metadata.model_type = config.variant == Variant::preview ? "qwen4_exp" : config.experts ? "qwen4_moe" : "qwen4";
    metadata.layer_types = config.layer_types;
}

} // namespace tyloi::models::qwen4
