#include "capabilities.h"
#include "media/prepare.h"
#include "media/profile.h"
#include "engine/state/session/prefix_blocks.h"

namespace tyloi::media {

void Output::record_video(const Input& input, std::span<const float> pixels) {
    if (video_references)
        video_hashes.push_back(input.cached_hash
                                   ? *input.cached_hash
                                   : cache::block_hash_hex(cache::sha256(pixels.data(), pixels.size_bytes())));
}

MfqModelCapabilities available_inputs(MfqModelCapabilities loaded, bool multimodal) {
    loaded.image_input &= multimodal && !loaded.media_processor.empty();
    loaded.video_input &= multimodal && !loaded.media_processor.empty();
    loaded.interleaved_vision &= loaded.image_input && loaded.video_input;
    if (!loaded.image_input && !loaded.video_input && !loaded.audio_input)
        loaded.media_processor.clear();
    return loaded;
}

} // namespace tyloi::media
