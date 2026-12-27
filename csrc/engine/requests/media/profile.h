#pragma once

struct MfqModelCapabilities;

namespace tyloi::media {

// The loaded model owns its processor and features. The backend can only restrict them.
MfqModelCapabilities available_inputs(MfqModelCapabilities loaded, bool multimodal);

} // namespace tyloi::media
