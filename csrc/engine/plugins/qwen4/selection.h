#pragma once

#include "engine/models/source/model.h"
namespace tyloi::optimizations::qwen4 {

enum class Format { unsupported, gguf, tq };

inline Format select_format(const ModelSource* source) {
    if (!source)
        return Format::unsupported;
    bool tq = false;
    for (const auto& tensor : source->tensors())
        tq |= tensor.dtype == "TQ";
    const bool gguf = source->metadata().contains("gguf_metadata");
    // An unknown or mixed source has no package contract.
    if (tq == gguf)
        return Format::unsupported;
    return gguf ? Format::gguf : Format::tq;
}

} // namespace tyloi::optimizations::qwen4
