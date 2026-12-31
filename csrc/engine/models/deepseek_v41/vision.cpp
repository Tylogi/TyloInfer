#include "vision.h"
#include "engine/models/common/vision/prepare.h"
#include "engine/ops/ops.h"
#include "engine/io/sha256.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace tyloi::cuda::deepseek_v41_runtime {
namespace vision = tyloi::models::vision;
namespace {

tensor::Tensor vector_weight(const tyloi::weights::Loader& weights, const std::string& name, int64_t width) {
    auto value = weights.tensor(name);
    if (!(value.dim() == 1 && value.size(0) == width))
        throw std::runtime_error("DeepSeek-V4.1 vision vector shape mismatch: " + name);
    return value;
}

struct Span {
    int64_t begin, end, height, width, rows, columns;
};
std::vector<Span> validate_media(const CommonConfig& config, const std::vector<int64_t>& tokens,
                                 const engine::MultimodalInput& media) {
    const auto count = media.image_bounds.size() / 4;
    const auto patch_width = 3 * config.vision.patch_size * config.vision.patch_size;
    if (media.processor != engine::MultimodalProcessor::deepseek_v41 || media.processor_name != "deepseek_v41" ||
        !count || media.image_bounds.size() % 4 || media.vision_grid.size() != count * 4 ||
        media.pixel_shape.size() != 3 || media.pixel_shape[0] != int64_t(count) || media.pixel_shape[1] <= 0 ||
        media.pixel_shape[2] != patch_width || media.vision_grid_shape != std::vector<int64_t>{int64_t(count), 4} ||
        !media.video_grid.empty() || tokens.empty())
        throw std::invalid_argument("DeepSeek-V4.1 vision payload geometry is invalid");
    const auto maximum = uint64_t(media.pixel_shape[1]);
    if (maximum > SIZE_MAX / uint64_t(patch_width) / count ||
        media.pixel_values.size() != count * maximum * uint64_t(patch_width))
        throw std::invalid_argument("DeepSeek-V4.1 vision patch storage is invalid");
    for (const auto token : tokens)
        if (token < 0 || token >= config.vocab)
            throw std::invalid_argument("DeepSeek-V4.1 vision prompt token is outside the vocabulary");
    std::vector<Span> spans;
    spans.reserve(count);
    int64_t previous = 0;
    const auto ratio = config.vision.downsample_ratio;
    for (std::size_t i = 0; i < count; ++i) {
        const auto* bound = media.image_bounds.data() + 4 * i;
        const auto* grid = media.vision_grid.data() + 4 * i;
        const int64_t h = grid[0], w = grid[1], rows = grid[2], columns = grid[3];
        if (h <= 0 || w <= 0 || h > std::numeric_limits<int>::max() / w || h > int64_t(maximum) / w)
            throw std::invalid_argument("DeepSeek-V4.1 vision grid is invalid");
        const auto aligned = tyloi::models::axial_patch_vision::aligned_grid(int(h), int(w), int(ratio));
        if (bound[0] != 0 || bound[1] != int64_t(i) || rows != aligned.height || columns != aligned.width ||
            bound[2] < previous || bound[3] <= bound[2] || bound[3] > int64_t(tokens.size()) ||
            bound[3] - bound[2] != rows * (columns + 1) + 2 || rows * columns > config.vision.max_image_tokens)
            throw std::invalid_argument("DeepSeek-V4.1 image span is invalid");
        for (auto position = bound[2]; position < bound[3]; ++position)
            if (tokens[position] != config.image_token_id)
                throw std::invalid_argument("DeepSeek-V4.1 image span contains a text token");
        spans.push_back({bound[2], bound[3], h, w, rows, columns});
        previous = bound[3];
    }
    return spans;
}

axial_patch_vision::Config axial_config(const CommonConfig& config) {
    const auto& vision = config.vision;
    return {vision.hidden,       vision.n_layers,   vision.n_heads,
            vision.intermediate, vision.patch_size, vision.downsample_ratio,
            config.hidden,       vision.rope_theta, 1e-6};
}
} // namespace

Vision::Vision(std::shared_ptr<const tyloi::ModelSource> source, tyloi::weights::Loader weights, CommonConfig config)
    : source_(std::move(source)), weights_(std::move(weights)), config_(std::move(config)),
      encoder_(axial_patch_vision::Encoder::load(weights_, axial_config(config_))) {}

Vision Vision::load(std::shared_ptr<const tyloi::ModelSource> source, tyloi::weights::Loader weights,
                    const CommonConfig& config) {
    if (!(source && config.has_vision() && config.image_token_id >= 0 && config.image_token_id < config.vocab &&
          config.vision.n_heads > 0 && config.vision.hidden % config.vision.n_heads == 0 &&
          (config.vision.hidden / config.vision.n_heads) % 4 == 0))
        throw std::runtime_error("invalid DeepSeek-V4.1 CUDA vision config");
    for (const auto* name :
         {"vision.special_token.start", "vision.special_token.newline", "vision.special_token.end"}) {
        if (!weights::has_tensor(*source, name))
            throw std::runtime_error(std::string("DeepSeek-V4.1 vision tensor missing: ") + name);
    }
    return Vision(std::move(source), std::move(weights), config);
}

tyloi::StepSequence<tensor::Tensor> Vision::encode(std::span<const float> pixels, int height, int width,
                                                   tensor::Device device) const {
    auto patches = tyloi::ops::reshape(tyloi::ops::tensor(pixels, device), {int64_t(height) * width, -1});
    auto steps = encoder_.encode(std::move(patches), height, width);
    while (auto step = steps.next())
        co_yield std::move(step);
}

tyloi::StepSequence<tyloi::models::Prepared> Vision::prepare(const deepseek_v41::Model& language,
                                                             tyloi::cache::Media& images,
                                                             const std::vector<int64_t>& tokens,
                                                             const engine::MultimodalInput& media) const {
    auto spans = validate_media(config_, tokens, media);
    const tensor::Device device{tensor::DeviceType::cuda, language.primary_device};
    auto prepared = vision::embed(language, tokens, device);
    std::vector<uint8_t> mask(tokens.size(), 0);
    std::string request_key = "deepseek_v41|";
    for (std::size_t i = 0; i < spans.size(); ++i) {
        const auto& span = spans[i];
        const auto patch_width = media.pixel_shape[2];
        const auto* first = media.pixel_values.data() + int64_t(i) * media.pixel_shape[1] * patch_width;
        const std::span<const float> pixels(first, span.height * span.width * patch_width);
        auto key = tyloi::io::sha256_hex(tyloi::io::sha256(pixels.data(), pixels.size_bytes()));
        key += "|" + std::to_string(span.height) + "|" + std::to_string(span.width);
        tensor::Tensor visual;
        auto encoding = vision::encode_cached(encode(pixels, int(span.height), int(span.width), device), images, key,
                                              span.rows * span.columns, config_.hidden, visual);
        while (auto step = encoding.next())
            co_yield std::move(step);
        const auto host = weights_.for_layer(tensor::Device(tensor::kCPU));
        const auto marker = [&](const char* name) {
            auto weight = vector_weight(host, name, config_.hidden);
            return tyloi::ops::reshape(tyloi::ops::cast(weight, visual.scalar_type(), device), {1, -1});
        };
        auto newline = marker("vision.special_token.newline");
        std::vector<tensor::Tensor> rows{marker("vision.special_token.start")};
        for (int64_t row = 0; row < span.rows; ++row) {
            rows.push_back(tyloi::ops::slice(visual, 0, row * span.columns, (row + 1) * span.columns));
            rows.push_back(newline);
        }
        rows.push_back(marker("vision.special_token.end"));
        vision::inject(prepared, tyloi::ops::cat(rows, 0), span.begin, span.end);
        std::fill(mask.begin() + span.begin, mask.begin() + span.end, 1);
        request_key += key + "|" + std::to_string(span.begin) + "|" + std::to_string(span.end) + ";";
        co_yield tyloi::StepState::advanced;
    }
    prepared.cache_key = std::move(request_key);
    auto mask_tensor = tyloi::ops::tensor(mask, tensor::Device{tensor::DeviceType::cpu, 0});
    prepared.image_mask = tyloi::ops::reshape(mask_tensor, {1, -1});
    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (!reported.test_and_set())
        std::fprintf(stderr,
                     "deepseek_v41_vision_dispatch enabled=1 images=%zu weights=streamed engram=text_only "
                     "router=modality_bias\n",
                     spans.size());
    co_yield std::move(prepared);
}
} // namespace tyloi::cuda::deepseek_v41_runtime
