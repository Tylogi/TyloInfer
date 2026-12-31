#include "model.h"

#include "engine/requests/pipeline/processor.h"
#include "tokenizer_inspect.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace tyloi::engine {

std::unique_ptr<TextProcessor> TextProcessor::load(const ModelSource& source, const std::string& tokenizer_path,
                                                   std::int32_t vocabulary) {
    if (source.has_asset(kTokenizerGgufAsset)) {
        const auto bytes = source.read_asset(kTokenizerGgufAsset);
        std::vector<std::uint8_t> tokenizer(bytes.size());
        if (!bytes.empty())
            std::memcpy(tokenizer.data(), bytes.data(), bytes.size());
        return std::make_unique<TextProcessor>(tokenizer, vocabulary);
    }
    if (!tokenizer_path.empty())
        return std::make_unique<TextProcessor>(tokenizer_path, vocabulary);
    return std::make_unique<TextProcessor>(models::embedded_hf_tokenizer_gguf(source), vocabulary);
}

} // namespace tyloi::engine
