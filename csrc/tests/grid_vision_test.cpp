#include "engine/models/common/vision/grid_vision.h"
#include "engine/requests/media.h"

#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
} // namespace

int main() {
    try {
        require(tyloi::grid_vision_canonical_name(tyloi::GridVisionTensorRole::block_mlp_up_weight, 12) ==
                    "vision.block.12.mlp.up.weight",
                "canonical vision name mismatch");
        const std::vector<tyloi::GridShape> grids{{1, 4, 4}};
        const auto layout = tyloi::make_grid_vision_layout(grids, 2);
        require(layout.patch_count == 16 && layout.segment_lengths == std::vector<int32_t>{16} &&
                    layout.positions == std::vector<int32_t>{0, 0, 0, 1, 1, 0, 1, 1, 0, 2, 0, 3, 1, 2, 1, 3,
                                                             2, 0, 2, 1, 3, 0, 3, 1, 2, 2, 2, 3, 3, 2, 3, 3},
                "grid-ViT block-major layout mismatch");
        const auto interpolation = tyloi::make_learned_position_interpolation(grids, 2, 2);
        require(interpolation.patch_count == 16 && interpolation.indices.size() == 64 &&
                    interpolation.weights.size() == 64,
                "learned-position interpolation mismatch");
        const auto positions =
            tyloi::build_grid_mrope_positions({7, 100, 100, 100, 100, 8}, 100, 101, 2, {{1, 4, 4}}, {});
        require(positions.token_count == 6 && positions.decode_delta == -2 &&
                    positions.values == std::vector<int32_t>{0, 1, 1, 1, 1, 3, 0, 1, 1, 2, 2, 3, 0, 1, 2, 1, 2, 3},
                "grid-MRoPE positions mismatch");
        bool rejected = false;
        try {
            (void)tyloi::build_grid_mrope_positions({100}, 100, 101, 2, {{2, 4, 4}}, {});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "multi-frame image grid was accepted");
        tyloi::engine::MultimodalInput media;
        media.processor = tyloi::engine::MultimodalProcessor::grid_vision;
        media.processor_name = "grid_vision";
        media.vision_grid_shape = {2, 3};
        media.vision_grid = {2, 2, 4, 1, 2, 2};
        media.vision_types = {2, 1};
        media.video_grid = {2, 2, 4};
        media.video_grid_shape = {1, 3};
        media.image_grid = {1, 2, 2};
        media.image_grid_shape = {1, 3};
        constexpr int patch_width = 24;
        media.pixel_shape = {20, patch_width};
        media.pixel_values.resize(20 * patch_width);
        const auto items = tyloi::split_grid_media(media, 2, patch_width);
        const auto mixed = items.positions({7, 101, 101, 8, 101, 101, 9, 100, 10}, 100, 101, 2);
        const auto& frames = mixed.frames;
        require(mixed.token_count == 9 && frames.size() == 3 && frames[0].begin == 1 && frames[0].end == 3 &&
                    frames[1].begin == 4 && frames[1].end == 6 && frames[2].begin == 7 && frames[2].end == 8 &&
                    tyloi::make_grid_vision_layout(items.grids, 2).segment_lengths == std::vector<int32_t>{8, 8, 4},
                "mixed media lost temporal boundaries");
        for (const auto& invalid : std::vector<std::vector<int64_t>>{
                 {100, 8, 101, 101, 9, 101, 101}, {101, 101, 101, 101, 9, 100}, {101, 101, 8, 101, 9, 100}}) {
            rejected = false;
            try {
                (void)items.positions(invalid, 100, 101, 2);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            require(rejected, "mismatched video placeholders were accepted");
        }
        const auto video = tyloi::make_grid_vision_layout({{2, 4, 4}}, 2);
        require(video.patch_count == 32 && video.segment_lengths == std::vector<int32_t>{16, 16},
                "video temporal groups must be independent attention segments");
        const auto timeline = tyloi::build_grid_mrope_positions({7, 101, 101, 101, 101, 8, 9, 101, 101, 101, 101, 10},
                                                                100, 101, 2, {}, {{2, 4, 4}});
        require(timeline.frames.size() == 2 && timeline.frames[0].begin == 1 && timeline.frames[0].end == 5 &&
                    timeline.frames[1].begin == 7 && timeline.frames[1].end == 11,
                "video spans must exclude timestamps");
        require(timeline.token_count == 12 && timeline.decode_delta == -4 &&
                    timeline.values == std::vector<int32_t>{0, 1, 1, 1, 1, 3, 4, 5, 5, 5, 5, 7, 0, 1, 1, 2, 2, 3,
                                                            4, 5, 5, 6, 6, 7, 0, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 7},
                "video M-RoPE timestamp or decode position mismatch");
        rejected = false;
        try {
            (void)tyloi::build_grid_mrope_positions({101, 101, 101, 101, 101, 101, 101, 101}, 100, 101, 2, {},
                                                    {{2, 4, 4}});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "video groups without separate placeholder spans were accepted");
        rejected = false;
        try {
            tyloi::GridShape{INT32_MAX, INT32_MAX, INT32_MAX}.patch_count(1);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "oversized grid overflow was accepted");
        std::cout << "grid-Vision core tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "grid-Vision core test failed: " << error.what() << '\n';
        return 1;
    }
}
