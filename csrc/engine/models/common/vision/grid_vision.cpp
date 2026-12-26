#include "grid_vision.h"
#include "engine/models/source/model_graph.h"
#include "engine/requests/media.h"
#include "engine/state/session/prefix_blocks.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tyloi {
std::int32_t GridShape::patch_count(std::int32_t merge, bool image) const {
    if (merge <= 0 || temporal <= 0 || height <= 0 || width <= 0 || height % merge || width % merge ||
        (image && temporal != 1))
        throw std::invalid_argument("invalid grid-ViT dimensions or merge size");
    if (temporal > std::numeric_limits<std::int32_t>::max() / height / width)
        throw std::invalid_argument("grid-ViT patch count exceeds native limits");
    return temporal * height * width;
}

GridMedia split_grid_media(const MfqMultimodalInput& media, int merge, std::int64_t width) {
    const auto valid_grid = [](const auto& grid, const auto& shape) {
        return grid.size() % 3 == 0 && shape.size() == 2 && shape[1] == 3 && shape[0] >= 0 &&
               std::size_t(shape[0]) == grid.size() / 3;
    };
    const auto count = media.vision_types.size();
    if (media.processor != MfqMultimodalProcessor::grid_vision || media.processor_name != kGridVisionInputContract ||
        !count || !valid_grid(media.vision_grid, media.vision_grid_shape) ||
        !valid_grid(media.image_grid, media.image_grid_shape) ||
        !valid_grid(media.video_grid, media.video_grid_shape) || media.vision_grid.size() / 3 != count)
        throw std::invalid_argument("grid-Vision media geometry is invalid");

    const auto& refs = media.cached_video_hashes;
    if (!refs.empty() && refs.size() != media.video_grid.size() / 3)
        throw std::invalid_argument("grid-Vision video references disagree with video grids");
    auto remaining = std::span<const float>(media.pixel_values);
    if (width <= 0 || remaining.size() % width ||
        media.pixel_shape != std::vector<int64_t>{int64_t(remaining.size() / width), width})
        throw std::invalid_argument("grid-Vision pixel geometry is invalid");

    GridMedia result;
    result.types = media.vision_types;
    for (std::size_t i = 0; i < count; ++i) {
        const bool image = media.vision_types[i] == 1;
        if (!image && media.vision_types[i] != 2)
            throw std::invalid_argument("invalid grid-Vision media type");
        auto& grids = image ? result.images : result.videos;
        const auto& split = image ? media.image_grid : media.video_grid;
        const auto* thw = media.vision_grid.data() + i * 3;
        if (grids.size() >= split.size() / 3 || !std::equal(thw, thw + 3, split.data() + grids.size() * 3))
            throw std::invalid_argument("grid-Vision split grids disagree with media order");
        const GridShape grid{thw[0], thw[1], thw[2]};
        const auto patches = std::size_t(grid.patch_count(merge, image));
        const std::string_view ref = image || refs.empty() ? std::string_view{} : std::string_view(refs[grids.size()]);
        const auto rows = ref.empty() ? patches : 0;
        if (rows > remaining.size() / width)
            throw std::invalid_argument("grid-Vision pixels do not cover the media grids");
        result.pixels.push_back(remaining.first(rows * width));
        remaining = remaining.subspan(rows * width);
        result.references.push_back(ref);
        result.grids.push_back(grid);
        grids.push_back(grid);
    }
    if (!remaining.empty() || result.images.size() != media.image_grid.size() / 3 ||
        result.videos.size() != media.video_grid.size() / 3)
        throw std::invalid_argument("grid-Vision contains unused pixels or grids");
    return result;
}

std::string GridMedia::hash(std::size_t index) const {
    if (!references.at(index).empty())
        return std::string(references[index]);
    const auto data = pixels[index];
    return cache::block_hash_hex(cache::sha256(data.data(), data.size_bytes()));
}

GridMropePositions GridMedia::positions(const std::vector<std::int64_t>& tokens, std::int64_t image_token,
                                        std::int64_t video_token, int merge) const {
    auto result = build_grid_mrope_positions(tokens, image_token, video_token, merge, images, videos);
    std::size_t frame = 0;
    for (std::size_t i = 0; i < grids.size(); ++i) {
        const auto marker = types[i] == 1 ? image_token : video_token;
        for (int t = 0; t < grids[i].temporal; ++t)
            if (tokens[result.frames.at(frame++).begin] != marker)
                throw std::invalid_argument("grid-Vision placeholder order does not match media inputs");
    }
    return result;
}

void index_grid_pixels(MfqMultimodalInput& media) {
    if (media.processor != MfqMultimodalProcessor::grid_vision)
        return;
    if (media.pixel_shape.size() != 2 || !media.cached_video_hashes.empty())
        throw std::invalid_argument("decision reads need complete grid-Vision patches");
    const auto items = split_grid_media(media, 1, media.pixel_shape[1]);
    media.grid_pixel_hashes.clear();
    for (std::size_t i = 0; i < items.grids.size(); ++i)
        media.grid_pixel_hashes.push_back(items.hash(i));
}

namespace {

int checked_int(std::int64_t value, const char* name) {
    if (value <= 0 || value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(std::string("invalid grid-ViT ") + name);
    }
    return static_cast<int>(value);
}

std::vector<std::pair<std::int32_t, std::int32_t>> spatial_positions(const GridShape& grid, std::int32_t merge) {
    std::vector<std::pair<std::int32_t, std::int32_t>> result;
    result.reserve(static_cast<std::size_t>(grid.height * grid.width));
    for (std::int32_t block_row = 0; block_row < grid.height / merge; ++block_row) {
        for (std::int32_t block_column = 0; block_column < grid.width / merge; ++block_column) {
            for (std::int32_t inner_row = 0; inner_row < merge; ++inner_row) {
                for (std::int32_t inner_column = 0; inner_column < merge; ++inner_column) {
                    result.emplace_back(block_row * merge + inner_row, block_column * merge + inner_column);
                }
            }
        }
    }
    return result;
}

} // namespace

void GridVisionConfig::validate() const {
    const int hidden = checked_int(hidden_size, "hidden size");
    const int heads = checked_int(num_heads, "head count");
    checked_int(intermediate_size, "intermediate size");
    checked_int(depth, "depth");
    checked_int(in_channels, "channel count");
    checked_int(patch_size, "patch size");
    checked_int(temporal_patch_size, "temporal patch size");
    checked_int(spatial_merge_size, "spatial merge size");
    checked_int(out_hidden_size, "output hidden size");
    const int positions = checked_int(num_position_embeddings, "position table size");
    const int side = static_cast<int>(std::sqrt(positions));
    if (hidden % heads != 0 || (hidden / heads) % 4 != 0 || side * side != positions || !std::isfinite(rope_theta) ||
        rope_theta <= 0.0 || !std::isfinite(layer_norm_eps) || layer_norm_eps <= 0.0) {
        throw std::invalid_argument("invalid grid-ViT geometry or numeric config");
    }
    checked_int(patch_width(), "flattened patch width");
}

std::int64_t GridVisionConfig::head_dim() const noexcept { return num_heads > 0 ? hidden_size / num_heads : 0; }

std::int64_t GridVisionConfig::patch_width() const noexcept {
    return in_channels * temporal_patch_size * patch_size * patch_size;
}

std::string grid_vision_canonical_name(GridVisionTensorRole role, std::size_t block_index) {
    const auto block = [&](const char* suffix) { return "vision.block." + std::to_string(block_index) + suffix; };
    switch (role) {
    case GridVisionTensorRole::patch_weight:
        return "vision.patch_embedding.weight";
    case GridVisionTensorRole::patch_bias:
        return "vision.patch_embedding.bias";
    case GridVisionTensorRole::position_weight:
        return "vision.position_embedding.weight";
    case GridVisionTensorRole::block_norm1_weight:
        return block(".norm1.weight");
    case GridVisionTensorRole::block_norm1_bias:
        return block(".norm1.bias");
    case GridVisionTensorRole::block_attention_qkv_weight:
        return block(".attention.qkv.weight");
    case GridVisionTensorRole::block_attention_qkv_bias:
        return block(".attention.qkv.bias");
    case GridVisionTensorRole::block_attention_output_weight:
        return block(".attention.output.weight");
    case GridVisionTensorRole::block_attention_output_bias:
        return block(".attention.output.bias");
    case GridVisionTensorRole::block_norm2_weight:
        return block(".norm2.weight");
    case GridVisionTensorRole::block_norm2_bias:
        return block(".norm2.bias");
    case GridVisionTensorRole::block_mlp_up_weight:
        return block(".mlp.up.weight");
    case GridVisionTensorRole::block_mlp_up_bias:
        return block(".mlp.up.bias");
    case GridVisionTensorRole::block_mlp_down_weight:
        return block(".mlp.down.weight");
    case GridVisionTensorRole::block_mlp_down_bias:
        return block(".mlp.down.bias");
    case GridVisionTensorRole::merger_norm_weight:
        return "vision.merger.norm.weight";
    case GridVisionTensorRole::merger_norm_bias:
        return "vision.merger.norm.bias";
    case GridVisionTensorRole::merger_mlp_up_weight:
        return "vision.merger.mlp.up.weight";
    case GridVisionTensorRole::merger_mlp_up_bias:
        return "vision.merger.mlp.up.bias";
    case GridVisionTensorRole::merger_mlp_down_weight:
        return "vision.merger.mlp.down.weight";
    case GridVisionTensorRole::merger_mlp_down_bias:
        return "vision.merger.mlp.down.bias";
    }
    throw std::invalid_argument("unknown canonical grid-Vision tensor role");
}

GridVisionLayout make_grid_vision_layout(const std::vector<GridShape>& grids, std::int32_t spatial_merge_size) {
    if (grids.empty()) {
        throw std::invalid_argument("grid-ViT requires at least one THW item");
    }
    GridVisionLayout result;
    for (const auto& grid : grids) {
        grid.patch_count(spatial_merge_size);
        const auto spatial = spatial_positions(grid, spatial_merge_size);
        for (std::int32_t frame = 0; frame < grid.temporal; ++frame) {
            result.segment_lengths.push_back(grid.height * grid.width);
            for (const auto [row, column] : spatial) {
                result.positions.push_back(row);
                result.positions.push_back(column);
                ++result.patch_count;
            }
        }
    }
    return result;
}

LearnedPositionInterpolation make_learned_position_interpolation(const std::vector<GridShape>& grids,
                                                                 std::int32_t spatial_merge_size,
                                                                 std::int32_t position_side) {
    if (grids.empty() || position_side <= 0) {
        throw std::invalid_argument("grid-ViT learned-position interpolation geometry is invalid");
    }
    LearnedPositionInterpolation result;
    for (const auto& grid : grids) {
        grid.patch_count(spatial_merge_size);
        const auto spatial = spatial_positions(grid, spatial_merge_size);
        for (std::int32_t frame = 0; frame < grid.temporal; ++frame) {
            for (const auto [row, column] : spatial) {
                const float row_source = static_cast<float>(row) * static_cast<float>(position_side - 1) /
                                         static_cast<float>(std::max(grid.height - 1, 1));
                const float column_source = static_cast<float>(column) * static_cast<float>(position_side - 1) /
                                            static_cast<float>(std::max(grid.width - 1, 1));
                const auto row_floor = static_cast<std::int32_t>(std::floor(row_source));
                const auto column_floor = static_cast<std::int32_t>(std::floor(column_source));
                const std::int32_t row_taps[2] = {
                    std::clamp(row_floor, 0, position_side - 1),
                    std::clamp(row_floor + 1, 0, position_side - 1),
                };
                const std::int32_t column_taps[2] = {
                    std::clamp(column_floor, 0, position_side - 1),
                    std::clamp(column_floor + 1, 0, position_side - 1),
                };
                const float row_weights[2] = {
                    static_cast<float>(row_floor + 1) - row_source,
                    row_source - static_cast<float>(row_floor),
                };
                const float column_weights[2] = {
                    static_cast<float>(column_floor + 1) - column_source,
                    column_source - static_cast<float>(column_floor),
                };
                for (int row_tap = 0; row_tap < 2; ++row_tap) {
                    for (int column_tap = 0; column_tap < 2; ++column_tap) {
                        result.indices.push_back(row_taps[row_tap] * position_side + column_taps[column_tap]);
                        result.weights.push_back(row_weights[row_tap] * column_weights[column_tap]);
                    }
                }
                ++result.patch_count;
            }
        }
    }
    return result;
}

GridMropePositions build_grid_mrope_positions(const std::vector<std::int64_t>& token_ids, std::int64_t image_token_id,
                                              std::int64_t video_token_id, std::int32_t spatial_merge_size,
                                              const std::vector<GridShape>& image_grids,
                                              const std::vector<GridShape>& video_grids) {
    if (token_ids.empty() || spatial_merge_size <= 0 || image_token_id < 0 || video_token_id < 0 ||
        image_token_id == video_token_id) {
        throw std::invalid_argument("invalid multimodal position-policy configuration");
    }
    for (const auto& grid : image_grids)
        grid.patch_count(spatial_merge_size, true);
    std::vector<GridShape> video_frames;
    for (const auto& grid : video_grids) {
        grid.patch_count(spatial_merge_size);
        if (std::size_t(grid.temporal) > token_ids.size() - video_frames.size())
            throw std::invalid_argument("video has more frame groups than prompt tokens");
        video_frames.insert(video_frames.end(), static_cast<std::size_t>(grid.temporal),
                            GridShape{1, grid.height, grid.width});
    }
    if (token_ids.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("multimodal prompt is too long");
    }

    GridMropePositions result;
    result.token_count = static_cast<std::int64_t>(token_ids.size());
    result.values.resize(3 * token_ids.size());
    std::size_t image = 0;
    std::size_t video = 0;
    std::size_t begin = 0;
    int current = 0;
    while (begin < token_ids.size()) {
        const int modality = token_ids[begin] == image_token_id ? 1 : (token_ids[begin] == video_token_id ? 2 : 0);
        std::size_t end = begin + 1;
        while (end < token_ids.size()) {
            const int next = token_ids[end] == image_token_id ? 1 : (token_ids[end] == video_token_id ? 2 : 0);
            if (next != modality)
                break;
            ++end;
        }
        const auto count = end - begin;
        if (modality == 0) {
            for (std::size_t index = 0; index < count; ++index) {
                const auto value = static_cast<std::int32_t>(current + index);
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    result.values[axis * token_ids.size() + begin + index] = value;
                }
            }
            current += static_cast<int>(count);
        } else {
            const auto& grids = modality == 1 ? image_grids : video_frames;
            auto& selected = modality == 1 ? image : video;
            if (selected >= grids.size()) {
                throw std::invalid_argument("prompt contains more multimodal spans than grids");
            }
            const auto& grid = grids[selected++];
            const int rows = grid.height / spatial_merge_size;
            const int columns = grid.width / spatial_merge_size;
            const auto expected = static_cast<std::size_t>(grid.temporal * rows * columns);
            if (count != expected) {
                throw std::invalid_argument("multimodal placeholder span disagrees with its grid");
            }
            result.frames.push_back({begin, end});
            std::size_t index = 0;
            for (int temporal = 0; temporal < grid.temporal; ++temporal) {
                for (int row = 0; row < rows; ++row) {
                    for (int column = 0; column < columns; ++column, ++index) {
                        result.values[begin + index] = current + temporal;
                        result.values[token_ids.size() + begin + index] = current + row;
                        result.values[2 * token_ids.size() + begin + index] = current + column;
                    }
                }
            }
            current += std::max(rows, columns);
        }
        begin = end;
    }
    if (image != image_grids.size() || video != video_frames.size()) {
        throw std::invalid_argument("multimodal grids contain unused image/video entries");
    }
    const auto maximum = *std::max_element(result.values.begin(), result.values.end());
    result.decode_delta = static_cast<int>(maximum) + 1 - static_cast<int>(token_ids.size());
    return result;
}

} // namespace tyloi
