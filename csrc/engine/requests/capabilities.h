#pragma once

#include <string>
#include <vector>

struct MfqModelCapabilities {
    std::string family = "unknown";
    bool text = true;
    bool image_input = false;
    bool video_input = false;
    bool audio_input = false;
    bool audio_output = false;
    bool full_duplex = false;
    bool mtp = false;
    std::string source;
    bool interleaved_vision = false;
    std::string media_processor;
};

namespace tyloi::media {
MfqModelCapabilities available_inputs(MfqModelCapabilities loaded, bool multimodal);
} // namespace tyloi::media

namespace tyloi::engine {

struct ChatTemplateCapabilities {
    bool thinking = false;
    std::vector<std::string> reasoning_effort_values;
};

} // namespace tyloi::engine
