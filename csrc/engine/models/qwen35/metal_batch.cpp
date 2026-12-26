#include "engine/models/qwen35/model.h"
#include "engine/models/qwen35/batch.h"

namespace tyloi::models::qwen35 {

std::unique_ptr<models::Batch> Model::make_batch(const BatchConfig& config) const {
    if (layer_stream)
        return {};
    return std::make_unique<qwen35::Batch>(*this, config);
}

} // namespace tyloi::models::qwen35
