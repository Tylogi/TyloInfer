#pragma once

#include "engine/requests/media/profile.h"
#include "decision.h"

namespace tyloi::protocol {

// Publish runtime flags after metrics, which can contain numeric fields with the same names.
inline void write_media_capabilities(json& result, const MfqModelCapabilities& capabilities) {
    result["vision_available"] = capabilities.image_input;
    result["video_available"] = capabilities.video_input;
}

inline MfqMultimodalInput parse_media(const json& value, bool enabled, const MfqModelCapabilities& capabilities) {
    if (!enabled)
        throw ApiError(400, "invalid_request_error", "vision is disabled for this request", "enable_vision");
    if (!capabilities.image_input && !capabilities.video_input && !capabilities.audio_input)
        throw ApiError(501, "unsupported_parameter", "the loaded model has no native media runtime", "mfq_multimodal");
    auto input = parse_mfq_vision(value);
    const bool has_video = !input.video_grid.empty();
    const bool has_image = !input.image_grid.empty() ||
        (!input.pixel_values.empty() && !has_video);
    if (has_video && !capabilities.video_input)
        throw ApiError(422, "video_unavailable", "the loaded model does not support video input", "mfq_multimodal");
    if (has_image && !capabilities.image_input)
        throw ApiError(422, "image_unavailable", "the loaded model does not support image input", "mfq_multimodal");
    if (has_video && (has_image || input.video_grid.size() > 3) && !capabilities.interleaved_vision)
        throw ApiError(422, "mixed_vision_unavailable",
            "the loaded model does not support multiple visual inputs with video", "mfq_multimodal");
    if (!input.audio_features.empty() && !capabilities.audio_input)
        throw ApiError(422, "audio_unavailable", "the loaded model does not support audio input", "mfq_multimodal");
    return input;
}

inline MfqModelCapabilities decision_capabilities(const engine::EngineInfo& info) {
    return media::available_inputs(info.decision_capabilities, info.decisions);
}

// Keep tensor descriptors out of the model's prompt, including D1's ordered JSON.
template<class Json>
DecisionRequest parse_runtime_decision(engine::EngineRequest& work, Json body, bool internal,
                                       const MfqModelCapabilities& capabilities,
                                       DecisionRequest (*parse)(const Json&, bool)) {
    if (!internal || !body.contains("mfq_multimodal")) return parse(body, internal);
    if (!body.contains("media_prompt") || !body["media_prompt"].is_string() ||
        body["media_prompt"].template get_ref<const std::string&>().empty())
        throw ApiError(400, "invalid_request_error", "expected prepared media placeholders", "media_prompt");
    auto prompt = std::move(body["media_prompt"].template get_ref<std::string&>());
    auto tensors = std::move(body["mfq_multimodal"]);
    body.erase("media_prompt");
    body.erase("mfq_multimodal");
    auto decision = parse(body, internal);
    if (!tensors.is_object() || !tensors.contains("processor") || tensors["processor"] != "grid_vision" ||
        tensors.contains("cached_video_hashes"))
        throw ApiError(400, "invalid_request_error", "expected complete vision grids", "mfq_multimodal");
    work.input.media = parse_media(tensors, true, capabilities);
    work.input.prompt = std::move(prompt);
    return decision;
}

} // namespace tyloi::protocol
