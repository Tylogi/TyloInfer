#include "engine/requests/capabilities.h"
#include "engine/requests/media/profile.h"

#include <stdexcept>

int main() {
    const auto check = [](MfqModelCapabilities loaded, bool backend, bool image, bool video, bool mixed) {
        const auto result = tyloi::media::available_inputs(loaded, backend);
        if (result.image_input != image || result.video_input != video || result.interleaved_vision != mixed ||
            result.media_processor.empty() != !(image || video))
            throw std::runtime_error("incorrect loaded media capabilities");
    };
    MfqModelCapabilities model{"unregistered", true, true, true};
    model.media_processor = "qwen_grid";
    model.interleaved_vision = true;
    check(model, true, true, true, true);
    check(model, false, false, false, false);
    model.video_input = false;
    check(model, true, true, false, false);
    model.family = "qwen4";
    model.media_processor.clear();
    check(model, true, false, false, false);
    model.media_processor = "minicpm";
    model.video_input = true;
    model.interleaved_vision = false;
    check(model, true, true, true, false);
}
