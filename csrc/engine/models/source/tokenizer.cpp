#include "model.h"

#include "engine/requests/processor.h"
#include "tokenizer_inspect.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace tyloi::engine {

std::unique_ptr<TextProcessor> TextProcessor::load(const ModelSource& source, const std::string& tokenizer_path,
                                                   std::int32_t vocabulary, const std::string& model_type,
                                                   const models::DecisionSpec* decision) {
    std::unique_ptr<TextProcessor> result;
    if (source.has_asset(kTokenizerGgufAsset)) {
        const auto bytes = source.read_asset(kTokenizerGgufAsset);
        std::vector<std::uint8_t> tokenizer(bytes.size());
        if (!bytes.empty())
            std::memcpy(tokenizer.data(), bytes.data(), bytes.size());
        result = std::make_unique<TextProcessor>(tokenizer, vocabulary, model_type);
    } else if (!tokenizer_path.empty()) {
        result = std::make_unique<TextProcessor>(tokenizer_path, vocabulary, model_type);
    } else {
        result = std::make_unique<TextProcessor>(models::embedded_hf_tokenizer_gguf(source), vocabulary, model_type);
    }
    if (decision)
        result->configure_decision(*decision);
    return result;
}

} // namespace tyloi::engine
