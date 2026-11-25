#pragma once

#include "engine/weights/source/source.h"
#include "legacy_names.h"
#include "model_graph.h"

namespace tyloi {

// Canonical model names, layout and graph interpretation over retained input bytes.
class ModelSource : public source::Source {
public:
    virtual std::string_view architecture() const noexcept = 0;
    virtual TensorLayout tensor_layout() const noexcept { return {}; }
    virtual std::optional<ModelGraph> model_graph() const = 0;
};

namespace models { void validate_model_source(const ModelSource& source); }

std::shared_ptr<const ModelSource> open_model_source(
    const std::filesystem::path& path,
    std::vector<std::filesystem::path> gguf_companions = {});

} // namespace tyloi
