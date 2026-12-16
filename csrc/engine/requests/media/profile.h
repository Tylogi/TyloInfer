#pragma once

#include "engine/models/metadata.h"

namespace tyloi::media {

// The loaded model owns its processor and features. The backend can only restrict them.
inline MfqModelCapabilities available_inputs(MfqModelCapabilities loaded, bool multimodal) {
    loaded.image_input &= multimodal && !loaded.media_processor.empty();
    loaded.video_input &= multimodal && !loaded.media_processor.empty();
    loaded.interleaved_vision &= loaded.image_input && loaded.video_input;
    if (!loaded.image_input && !loaded.video_input && !loaded.audio_input)
        loaded.media_processor.clear();
    return loaded;
}

} // namespace tyloi::media
