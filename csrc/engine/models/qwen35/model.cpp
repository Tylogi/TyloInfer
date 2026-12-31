#include "engine/models/qwen35/model.h"
#include "engine/models/qwen35/state.h"
#include "engine/ops/ops.h"

#include <stdexcept>
#include <utility>

namespace tyloi::models::qwen35 {

tyloi::models::Info Model::info() const {
    auto result = tyloi::models::model_info(metadata);
    result.decision_readout = device.is_cuda() || device.is_metal();
    if (layer_stream) {
        result.streamed_weights = true;
        result.decode_graph = false;
    }
    if (mtp && !mtp->target_layers().empty())
        result.raw_row_bytes = std::size_t(metadata.hidden_size) * mtp->target_layers().size() * sizeof(float);
    for (const auto& layer : layers)
        if (layer.device.is_cpu())
            result.decode_graph = false;
    return result;
}

tensor::Tensor Model::decision_logits(const tensor::Tensor& hidden, const tensor::Tensor& labels) const {
    if (decision_head)
        return ops::project(ops::cast(hidden, tensor::kFloat32), decision_head);
    if (labels && (ram_head_bytes || (ram_embedding_bytes && lm_head.same_view(embed)))) {
        auto rows = ops::cast(ops::embedding(labels, lm_head), tensor::kFloat32);
        auto projected = ops::project(ops::cast(hidden, tensor::kFloat32), rows);
        return decision ? projected : softcap(projected);
    }
    auto projected = logits(hidden, !decision);
    return labels ? ops::index_select(projected, -1, labels) : projected;
}

ModelCapabilities Model::capabilities() const {
    const bool video = vision && vision->supports_video(device);
    const auto processor = video ? "qwen_grid" : "qwen_image";
    return {graph.architecture,
            graph.has_component("text"),
            vision.has_value(),
            video,
            false,
            false,
            false,
            bool(mtp),
            "model-graph",
            video,
            decision && vision ? "d3" : processor};
}

tyloi::engine::Metrics Model::metrics() const {
    double bits = 0;
    bool full_attention = false;
    for (const auto& layer : layers) {
        if (const auto* full = std::get_if<Full>(&layer.weights)) {
            full_attention = true;
            bits = full->attention.kv_quantization.bits;
            break;
        }
    }
    const bool mtp_declared = graph.has_component("predictor") || (mtp && !mtp->target_layers().empty());
    tyloi::engine::Metrics result{{"kv_memory_supported", 0.0},
                                  {"kv_quantization_supported", double(full_attention)},
                                  {"kv_quantization_bits", bits},
                                  {"vision_declared", double(graph.has_component("vision"))},
                                  {"vision_supported", double(graph.has_component("vision"))},
                                  {"vision_available", double(vision.has_value())},
                                  {"mtp_declared", double(mtp_declared)},
                                  {"mtp_supported", double(mtp_declared)},
                                  {"mtp_available", double(bool(mtp))}};
#if TYLOINFER_HAS_CUDA
    result.emplace_back("ram_embedding_bytes", double(ram_embedding_bytes));
    if (decision || layer_stream) {
        result.emplace_back("ram_weight_bytes",
                            double(ram_head_bytes) + (layer_stream ? double(layer_stream->host_bytes()) : 0.0));
        result.emplace_back("file_layer_weight_bytes", layer_stream ? double(layer_stream->file_bytes()) : 0.0);
        result.emplace_back("layer_weight_buffer_bytes", layer_stream ? double(layer_stream->device_bytes()) : 0.0);
        result.emplace_back("jev_weights_streamed", double(bool(layer_stream)));
    }
#endif
    return result;
}

std::unique_ptr<tyloi::models::State> Model::make_state() const {
    auto result = std::make_unique<State>(*this, recurrent_transposed);
    if (mtp)
        result->predictor = mtp->make_state();
    return result;
}

tyloi::StepSequence<tyloi::models::Prepared> Model::prepare(const std::vector<std::int64_t>& tokens,
                                                            const engine::MultimodalInput& media,
                                                            tyloi::models::State& value) const {
    if (!vision)
        throw std::invalid_argument("model has no multimodal component");
    auto* state = dynamic_cast<State*>(&value);
    if (!state || !state->belongs_to(*this))
        throw std::invalid_argument("Qwen3.5 state belongs to another model");
    return vision->prepare(*this, state->images, device, tokens, media);
}

tensor::Tensor Model::embedding(const tensor::Tensor& ids, int primary) const {
    if (ids.dim() != 1 && ids.dim() != 2)
        throw std::runtime_error("token IDs must have shape [tokens] or [batch,tokens]");
    auto shaped = ids.dim() == 1 ? tensor::Tensor(tyloi::ops::unsqueeze(ids, 0)) : tensor::Tensor{};
    const auto& input = shaped ? shaped : ids;
    if (input.size(0) <= 0 || input.size(1) <= 0)
        throw std::runtime_error("token IDs must not be empty");
    auto normalized = tyloi::ops::contiguous(
        tyloi::ops::copy(tyloi::ops::cast(input, tensor::ScalarType::int64), tensor::Device{device.type, primary}));
    auto result = tyloi::ops::measure("model.embed", normalized.device(),
                                      [&] { return tyloi::ops::embedding(normalized, embed); });
    return tyloi::ops::contiguous(tyloi::ops::cast(result, tensor::ScalarType::float16));
}

tensor::Tensor Model::normalize(const tensor::Tensor& hidden, std::int64_t batch, std::int64_t tokens) const {
    auto shaped = tyloi::ops::reshape(hidden, {batch, tokens, metadata.hidden_size});
    return tyloi::ops::measure("model.output_norm", shaped.device(), [&] {
        return tyloi::ops::rms_norm(shaped, output_norm, metadata.rms_norm_eps, metadata.norm_weight_offset,
                                    device.is_metal() ? shaped.scalar_type() : tensor::kFloat32);
    });
}

tensor::Tensor Model::softcap(const tensor::Tensor& logits) const {
    return tyloi::ops::softcap(logits, metadata.final_logit_softcapping);
}

tensor::Tensor Model::logits(const tensor::Tensor& hidden, bool capped, tyloi::models::LogitPrecision precision) const {
    auto projection_input = precision == tyloi::models::LogitPrecision::model
                                ? tyloi::ops::contiguous(tyloi::ops::cast(hidden, tensor::kFloat16))
                                : hidden;
    auto result = tyloi::ops::measure("model.lm_head", hidden.device(),
                                      [&] { return tyloi::ops::project(projection_input, lm_head); });
    return capped ? softcap(result) : result;
}

} // namespace tyloi::models::qwen35
