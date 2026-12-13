#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace tyloi::models {

inline constexpr std::string_view kMiniCPMResamplerPositionAsset =
    "__mfq_asset__/minicpmo45-resampler-pos-embed-v1.bf16";
inline constexpr std::string_view kDeepSeekV41EngramAsset = "__mfq_asset__/deepseek-v41-engram-v1.bin";

// The official MiniCPM-o 4.5 non-persistent 2D resampler position cache
// ("MFQRSPB1" + BF16 [height, width, embed_dim] in C order).
std::vector<std::byte> minicpmo45_resampler_position_asset(std::int64_t height, std::int64_t width,
                                                           std::int64_t embed_dim);

// The tokenizer-dependent DeepSeek-V4.1 Engram hash contract ("MFQENGR1").
// ``text_config`` is the JSON text section of the model configuration and
// ``tokenizer_json`` the checkpoint's tokenizer.json. The compressed
// vocabulary count must agree with ``engram_compressed_vocab_size`` or the
// asset is rejected.
std::vector<std::byte> deepseek_v41_engram_asset(std::string_view text_config,
                                                 std::string_view tokenizer_json);

} // namespace tyloi::models
