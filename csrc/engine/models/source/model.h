#pragma once

#include "engine/weights/source/source.h"
#include "legacy_names.h"
#include "model_graph.h"

namespace tyloi {

// Directory checkpoints can change interpretation without changing a weight shard.
struct CheckpointMetadata {
    std::filesystem::path root;
    std::string source_prefix;
    std::string effective_config;
    std::vector<std::pair<std::string, std::filesystem::path>> sidecars;
};

// Canonical model names, layout and graph interpretation over retained input bytes.
class ModelSource : public weights::Source {
  public:
    virtual std::string_view architecture() const noexcept = 0;
    virtual const CheckpointMetadata* checkpoint_metadata() const noexcept { return nullptr; }
    virtual TensorLayout tensor_layout() const noexcept { return {}; }
    virtual std::optional<ModelGraph> model_graph() const = 0;
};

namespace models {
void validate_model_source(const ModelSource& source);
bool has_embedded_hf_tokenizer(const ModelSource& source) noexcept;
} // namespace models

std::shared_ptr<const ModelSource> open_model_source(const std::filesystem::path& path,
                                                     std::vector<std::filesystem::path> gguf_companions = {});

} // namespace tyloi
