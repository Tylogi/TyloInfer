#include "vision.h"
#include "model.h"
#include "engine/io/sha256.h"
#include "engine/models/common/vision/prepare.h"

namespace tyloi::cuda::nemotron_h {
namespace vision = tyloi::models::vision;

Vision Vision::load(const weights::Loader& weights, const ModelGraphComponent& component,
                    const RadioVisionConfig& config) {
    if (component.input_contract != kRadioCpeInputContract)
        throw std::invalid_argument("unsupported RADIO vision input contract: " + component.input_contract);
    if (!component.position_policy.empty())
        throw std::invalid_argument("RADIO vision declares no position policy, got: " + component.position_policy);
    if (config.image_token_id < 0)
        throw std::invalid_argument("Nemotron-H RADIO needs the `<image>` placeholder id");
    return Vision(weights, config);
}

std::vector<RadioImageGrid> Vision::validated_grids(const engine::MultimodalInput& media) const {
    const auto stride = config_.downsample_factor;
    if (media.processor != engine::MultimodalProcessor::grid_vision || media.processor_name != kRadioCpeInputContract ||
        !media.video_grid.empty() || media.vision_grid_shape.size() != 2 || media.vision_grid_shape[1] != 3 ||
        media.pixel_shape.size() != 2 || media.pixel_shape[0] <= 0 || media.pixel_shape[1] != config_.patch_width() ||
        media.image_grid != media.vision_grid || media.image_grid_shape != media.vision_grid_shape) {
        throw std::invalid_argument("Nemotron-H RADIO media geometry is invalid");
    }
    const auto images = media.vision_grid_shape[0];
    if (images <= 0 || media.vision_types.size() != static_cast<std::size_t>(images) ||
        media.vision_grid.size() != media.vision_types.size() * 3) {
        throw std::invalid_argument("Nemotron-H RADIO media needs one grid per image");
    }
    std::vector<RadioImageGrid> grids;
    grids.reserve(static_cast<std::size_t>(images));
    std::int64_t patches = 0;
    for (std::int64_t image = 0; image < images; ++image) {
        if (media.vision_types[static_cast<std::size_t>(image)] != 1) {
            throw std::invalid_argument("Nemotron-H RADIO accepts images only; video is not supported");
        }
        const auto offset = static_cast<std::size_t>(3 * image);
        const auto temporal = media.vision_grid[offset];
        RadioImageGrid grid{media.vision_grid[offset + 1], media.vision_grid[offset + 2]};
        if (temporal != 1 || grid.rows <= 0 || grid.columns <= 0 || grid.rows % stride || grid.columns % stride) {
            throw std::invalid_argument("Nemotron-H RADIO patch grid must be a positive multiple of the pixel "
                                        "shuffle factor");
        }
        grid.tokens = (grid.rows / stride) * (grid.columns / stride);
        patches += grid.rows * grid.columns;
        grids.push_back(grid);
    }
    if (patches != media.pixel_shape[0]) {
        throw std::invalid_argument("Nemotron-H RADIO patch count disagrees with pixel_values");
    }
    return grids;
}

// The processor emits a contiguous run of placeholders for each image.
std::vector<std::int64_t> Vision::placeholder_indices(const std::vector<std::int64_t>& token_ids,
                                                      const std::vector<RadioImageGrid>& grids) const {
    std::vector<std::int64_t> positions;
    for (std::size_t index = 0; index < token_ids.size(); ++index) {
        if (token_ids[index] == config_.image_token_id) {
            positions.push_back(static_cast<std::int64_t>(index));
        }
    }
    std::size_t offset = 0;
    for (const auto& grid : grids) {
        const auto count = static_cast<std::size_t>(grid.tokens);
        if (offset + count > positions.size()) {
            throw std::invalid_argument("Nemotron-H prompt holds fewer `<image>` placeholders than the images "
                                        "require");
        }
        for (std::size_t index = 1; index < count; ++index) {
            if (positions[offset + index] != positions[offset] + static_cast<std::int64_t>(index)) {
                throw std::invalid_argument("Nemotron-H `<image>` placeholders of one image must be contiguous");
            }
        }
        offset += count;
    }
    if (offset != positions.size()) {
        throw std::invalid_argument("Nemotron-H prompt holds more `<image>` placeholders than the images require");
    }
    return positions;
}

static std::string media_cache_key(const engine::MultimodalInput& media, const std::vector<RadioImageGrid>& grids) {
    std::string key = media.processor_name + '|';
    key +=
        tyloi::io::sha256_hex(tyloi::io::sha256(media.pixel_values.data(), media.pixel_values.size() * sizeof(float)));
    for (const auto& grid : grids) {
        key.push_back('|');
        key += std::to_string(grid.rows);
        key.push_back('x');
        key += std::to_string(grid.columns);
    }
    return key;
}

StepSequence<tensor::Tensor> Vision::encode(const engine::MultimodalInput& media,
                                            const std::vector<RadioImageGrid>& grids, tensor::Device device) const {
    auto pixels = tyloi::ops::reshape(tyloi::ops::tensor(media.pixel_values, device), media.pixel_shape);
    co_yield StepState::advanced;
    std::vector<tensor::Tensor> features;
    int64_t offset = 0;
    for (const auto& grid : grids) {
        const auto end = offset + grid.rows * grid.columns;
        auto patches = tyloi::ops::slice(pixels, 0, offset, end);
        auto hidden = encoder_.encode(patches, grid.rows, grid.columns, config_);
        auto projected = projector_.project(hidden, grid.rows, grid.columns, config_);
        if (projected.dim() != 2 || projected.size(0) != grid.tokens)
            throw std::runtime_error("Nemotron-H projected image size disagrees with the patch grid");
        features.push_back(std::move(projected));
        offset = end;
        co_yield StepState::advanced;
    }
    if (features.size() == 1)
        co_yield std::move(features.front());
    else
        co_yield tyloi::ops::cat(features, 0);
}

StepSequence<models::Prepared> Vision::prepare(const Model& language, cache::Media& images,
                                               const std::vector<int64_t>& tokens,
                                               const engine::MultimodalInput& media) const {
    const auto grids = validated_grids(media);
    const auto indices = placeholder_indices(tokens, grids);
    const tensor::Device device{tensor::kCUDA, language.primary};
    auto key = media_cache_key(media, grids);
    tensor::Tensor features;
    auto encoding = vision::encode_cached(encode(media, grids, device), images, key, int64_t(indices.size()),
                                          config_.text_hidden_size, features);
    while (auto step = encoding.next())
        co_yield std::move(step);

    auto prompt = vision::embed(language, tokens, device);
    vision::inject(prompt, features, indices);
    auto positions = tyloi::ops::arange(0, int64_t(tokens.size()), device);
    prompt.positions = tyloi::ops::reshape(positions, {1, -1});
    prompt.cache_key = std::move(key);
    co_yield std::move(prompt);
}

} // namespace tyloi::cuda::nemotron_h
