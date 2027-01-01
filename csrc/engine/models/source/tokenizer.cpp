#include "model.h"

#include "engine/text/processor.h"
#include "model_graph.h"
#include "tokenizer_inspect.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace tyloi::text {

std::unique_ptr<TextProcessor> TextProcessor::load(const ModelSource& source, const std::string& tokenizer_path,
                                                   std::int32_t vocabulary) {
    const auto architecture = models::graph(source).backbone;
    if (source.has_asset(weights::kTokenizerGgufAsset)) {
        const auto bytes = source.read_asset(weights::kTokenizerGgufAsset);
        std::vector<std::uint8_t> tokenizer(bytes.size());
        if (!bytes.empty())
            std::memcpy(tokenizer.data(), bytes.data(), bytes.size());
        return std::make_unique<TextProcessor>(tokenizer, vocabulary, architecture);
    }
    if (!tokenizer_path.empty())
        return std::make_unique<TextProcessor>(tokenizer_path, vocabulary, architecture);
    return std::make_unique<TextProcessor>(models::embedded_hf_tokenizer_gguf(source), vocabulary, architecture);
}

} // namespace tyloi::text
