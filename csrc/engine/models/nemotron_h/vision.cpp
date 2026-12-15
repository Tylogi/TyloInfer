#include "vision.h"
#include "engine/models/common/vision/prepare.h"

namespace tyloi::cuda::nemotron_h {
namespace vision = tyloi::models::vision;

StepSequence<Tensor> Vision::encode(const MfqMultimodalInput& media,
        const std::vector<RadioImageGrid>& grids, Device device) const {
    auto pixels = tyloi::ops::reshape(tyloi::ops::tensor(media.pixel_values, device), media.pixel_shape);
    co_yield StepState::advanced;
    std::vector<Tensor> features;
    int64_t offset = 0;
    for (const auto& grid : grids) {
        const auto end = offset + grid.rows * grid.columns;
        auto patches = tyloi::ops::slice(pixels, 0, offset, end);
        auto projected = tower_.embed(patches, grid.rows, grid.columns);
        if (projected.dim() != 2 || projected.size(0) != tower_.tokens(grid.rows, grid.columns))
            throw std::runtime_error("Nemotron-H projected image size disagrees with the patch grid");
        features.push_back(std::move(projected));
        offset = end;
        co_yield StepState::advanced;
    }
    if (features.size() == 1) co_yield std::move(features.front());
    else co_yield tyloi::ops::cat(features, 0);
}

StepSequence<models::Prepared> Vision::prepare(const Model& language, cache::Media& images,
        const std::vector<int64_t>& tokens, const MfqMultimodalInput& media) const {
    const auto grids = validated_grids(media);
    const auto indices = placeholder_indices(tokens, grids);
    const Device device{kCUDA, language.primary};
    auto key = media_cache_key(media, grids);
    Tensor features;
    auto encoding = vision::encode_cached(encode(media, grids, device), images, key,
        int64_t(indices.size()), config_.text_hidden_size, features);
    while (auto step = encoding.next()) co_yield std::move(step);

    auto prompt = vision::embed(language, tokens, device);
    vision::inject(prompt, features, indices);
    auto positions = tyloi::ops::arange(0, int64_t(tokens.size()), device);
    prompt.positions = tyloi::ops::reshape(positions, {1, -1});
    prompt.cache_key = std::move(key);
    co_yield std::move(prompt);
}

} // namespace tyloi::cuda::nemotron_h
