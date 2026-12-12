#pragma once

#include "engine/models/source/model.h"
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace tyloi::optimizations::qwen4 {

enum class Format { unsupported, gguf, tq };

// Called while loading the model, before CUDA graph capture. Format switches
// belong to this package; changing one never changes the other format's path.
inline Format select_format(const ModelSource* source, std::string_view backbone) {
    if (!source || (backbone != "qwen4" && backbone != "qwen4_moe")) return Format::unsupported;
    bool tq = false;
    for (const auto& tensor : source->tensors())
        tq |= tensor.dtype == "TQ";
    const bool gguf = source->metadata().contains("gguf_metadata");
    // An unknown or mixed source has no package contract.
    if (tq == gguf) return Format::unsupported;
    const auto* name = gguf ? "TYLOINFER_QWEN4_GGUF" : "TYLOINFER_QWEN4_TQ";
    if (const auto* value = std::getenv(name)) {
        if (std::string_view(value) == "0") return Format::unsupported;
        if (std::string_view(value) != "1")
            throw std::invalid_argument(std::string(name) + " must be 0 or 1");
    }
    return gguf ? Format::gguf : Format::tq;
}

} // namespace tyloi::optimizations::qwen4
