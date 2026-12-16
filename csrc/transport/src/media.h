#pragma once

#include "engine/requests/media/profile.h"
#include "protocol.h"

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

} // namespace tyloi::protocol
