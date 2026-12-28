#pragma once

#include "engine/requests/media.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

struct MfqModelCapabilities;

namespace tyloi::engine {
struct EngineInfo;
}

namespace tyloi::protocol {

MfqMultimodalInput parse_mfq_vision(std::string_view body);
MfqMultimodalInput parse_media(std::string_view body, bool enabled, const MfqModelCapabilities& capabilities);
MfqModelCapabilities decision_capabilities(const engine::EngineInfo& info);
std::vector<float> decode_audio_features(const std::string& encoded, std::int32_t frames);

} // namespace tyloi::protocol
