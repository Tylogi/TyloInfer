#include "engine/requests/media/profile.h"

#include <stdexcept>

int main() {
    const auto check = [](std::string family, bool loaded, bool backend, bool image, bool video,
                          bool interleaved = false) {
        MfqModelCapabilities model{family, true, loaded, loaded};
        const auto result = tyloi::media::available_inputs(model, backend);
        if (result.image_input != image || result.video_input != video ||
            result.interleaved_vision != interleaved)
            throw std::runtime_error("incorrect media capabilities for " + family);
    };
    check("qwen4", true, true, true, true, true);
    check("Qwen4-MoE", true, true, true, true, true);
    check("qwen4_exp", false, true, false, false);
    check("qwen4", true, false, false, false);
    check("qwen3_5", true, true, true, false);
    check("qwen3_8", true, true, true, false);
    check("deepseek_v41", true, true, true, false);
    check("nemotron_h", true, true, true, false);
    check("minicpmo45", true, true, true, true);
    check("unknown", true, true, false, false);
    MfqModelCapabilities image_only{"qwen4", true, true, false};
    if (tyloi::media::available_inputs(image_only, true).video_input)
        throw std::runtime_error("frame sampling alone cannot enable video");
}
