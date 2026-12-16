#include "engine/models/common/vision/grid_encoder.h"

#include "engine/models/causal_model.h"
#include "engine/models/common/vision/prepare.h"
#include "engine/models/source/model_config.h"
#include "engine/models/source/model_graph.h"
#include "engine/state/session/prefix_blocks.h"
#include "engine/weights/cache/workspace.h"
#include <nlohmann/json.hpp>
#include "engine/weights/loader.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyloi::models::grid {
namespace {

::tyloi::Tensor required_vector(const ::tyloi::weights::Loader& weights,
                       GridVisionTensorRole role, int64_t width, size_t block = 0) {
    const auto name = grid_vision_canonical_name(role, block);
    auto value = weights.tensor(name);
    if (value.dim() != 1 || value.size(0) != width) {
        throw std::runtime_error("grid-ViT vector shape mismatch: " + name);
    }
    return value;
}

Norm load_norm(const ::tyloi::weights::Loader& weights,
                          GridVisionTensorRole weight, GridVisionTensorRole bias, int64_t width,
                          double epsilon, size_t block = 0) {
    return {
        required_vector(weights, weight, width, block),
        required_vector(weights, bias, width, block),
        epsilon,
    };
}

} // namespace

Encoder Encoder::load(const weights::Loader& weights, const GridVisionConfig& config) {
    config.validate();
    const auto hidden = config.hidden_size;
    auto patch_weight = weights.tensor(grid_vision_canonical_name(GridVisionTensorRole::patch_weight));
    const std::vector<int64_t> expected_patch{hidden, config.in_channels,
                                              config.temporal_patch_size, config.patch_size,
                                              config.patch_size};
    if (patch_weight.dim() != 5 || patch_weight.size(0) != expected_patch[0] ||
        patch_weight.size(1) != expected_patch[1] || patch_weight.size(2) != expected_patch[2] ||
        patch_weight.size(3) != expected_patch[3] || patch_weight.size(4) != expected_patch[4]) {
        throw std::runtime_error("grid-ViT patch weight shape mismatch");
    }
    auto patch_bias =
        required_vector(weights, GridVisionTensorRole::patch_bias, hidden);
    auto position_weight = weights.tensor(grid_vision_canonical_name(GridVisionTensorRole::position_weight));
    if (position_weight.dim() != 2 ||
        position_weight.size(0) != config.num_position_embeddings ||
        position_weight.size(1) != hidden) {
        throw std::runtime_error("grid-ViT learned position table shape mismatch");
    }
    std::vector<Layer> blocks;
    blocks.reserve(static_cast<size_t>(config.depth));
    for (size_t index = 0; index < static_cast<size_t>(config.depth); ++index) {
        Layer block{
            load_norm(weights, GridVisionTensorRole::block_norm1_weight,
                                    GridVisionTensorRole::block_norm1_bias, hidden,
                                    config.layer_norm_eps, index),
            {
                weights.affine(
                    grid_vision_canonical_name(GridVisionTensorRole::block_attention_qkv_weight, index),
                    grid_vision_canonical_name(GridVisionTensorRole::block_attention_qkv_bias, index)),
                weights.affine(
                    grid_vision_canonical_name(GridVisionTensorRole::block_attention_output_weight, index),
                    grid_vision_canonical_name(GridVisionTensorRole::block_attention_output_bias, index)),
                hidden,
                config.num_heads,
                config.head_dim(),
                config.rope_theta,
            },
            load_norm(weights, GridVisionTensorRole::block_norm2_weight,
                                    GridVisionTensorRole::block_norm2_bias, hidden,
                                    config.layer_norm_eps, index),
            weights.affine(
                grid_vision_canonical_name(GridVisionTensorRole::block_mlp_up_weight, index),
                grid_vision_canonical_name(GridVisionTensorRole::block_mlp_up_bias, index)),
            weights.affine(
                grid_vision_canonical_name(GridVisionTensorRole::block_mlp_down_weight, index),
                grid_vision_canonical_name(GridVisionTensorRole::block_mlp_down_bias, index)),
        };
        if (block.attention.qkv.weight.size(1) != hidden ||
            block.attention.qkv.weight.size(0) != 3 * hidden ||
            block.attention.output.weight.size(1) != hidden ||
            block.attention.output.weight.size(0) != hidden ||
            block.mlp_up.weight.size(1) != hidden ||
            block.mlp_up.weight.size(0) != config.intermediate_size ||
            block.mlp_down.weight.size(1) != config.intermediate_size ||
            block.mlp_down.weight.size(0) != hidden) {
            throw std::runtime_error("grid-ViT transformer block geometry mismatch");
        }
        blocks.push_back(std::move(block));
    }
    return Encoder(weights.cache(), config, std::move(patch_weight), std::move(patch_bias),
                                 std::move(position_weight), std::move(blocks));
}

tyloi::StepSequence<::tyloi::Tensor> Encoder::encode(
    ::tyloi::Tensor pixels,
    std::vector<GridShape> grids) const {
    // Everything this encoder stages follows the pixels' device.
    const auto device = pixels.device();
    const auto layout = make_grid_vision_layout(grids, static_cast<int32_t>(config_.spatial_merge_size));
    const auto side = static_cast<int32_t>(std::sqrt(static_cast<double>(config_.num_position_embeddings)));
    const auto interpolation = make_learned_position_interpolation(
        grids, static_cast<int32_t>(config_.spatial_merge_size), side);
    const auto count = layout.patch_count;
    auto patch = [&](auto input) {
        if (input.dim() == 5)
            input = tyloi::ops::reshape(input, {input.size(0), -1});
        if (input.dim() != 2 || input.size(0) != count ||
            input.size(1) != config_.patch_width())
            throw std::runtime_error(
                "grid-ViT pixel values must be flattened CxTxHxW patches");
        auto run = [&] {
            auto weight = tyloi::ops::cast(patch_weight_, patch_weight_.scalar_type(), device);
            weight = tyloi::ops::reshape(weight, {config_.hidden_size, config_.patch_width()});
            auto output = tyloi::ops::matmul(tyloi::ops::cast(input, weight.scalar_type()),
                                           tyloi::ops::transpose(weight, 0, 1));
            auto bias = tyloi::ops::cast(patch_bias_, patch_bias_.scalar_type(), device);
            bias = tyloi::ops::cast(bias, output.scalar_type());
            return tyloi::ops::add(output, bias);
        };
        if (!host_weights()) return run();
        tyloi::weights::Loan loan(weights_,
                   patch_weight_.nbytes() + patch_bias_.nbytes() +
                   std::size_t(count * config_.hidden_size) * 16);
        auto output = run();
        loan.finish(output);
        return output;
    };
    auto hidden = patch(std::move(pixels));
    auto position = [&] {
        auto run = [&] {
            auto position_weight = tyloi::ops::cast(position_weight_, position_weight_.scalar_type(), device);
            auto index = tyloi::ops::tensor(interpolation.indices, tyloi::Device{tyloi::DeviceType::cpu, 0});
            index = tyloi::ops::cast(index, ::tyloi::kInt32, position_weight.device());
            index = tyloi::ops::cast(index, ::tyloi::kInt64);
            auto weights = tyloi::ops::tensor(interpolation.weights, tyloi::Device{tyloi::DeviceType::cpu, 0});
            weights = tyloi::ops::reshape(weights, {interpolation.patch_count, 4, 1});
            weights = tyloi::ops::cast(weights, ::tyloi::kFloat32, position_weight.device());
            auto selected = tyloi::ops::index_select(position_weight, 0, tyloi::ops::reshape(index, {-1}));
            selected = tyloi::ops::reshape(selected, {interpolation.patch_count, 4, config_.hidden_size});
            return tyloi::ops::sum(tyloi::ops::multiply(selected, weights), 1);
        };
        if (!host_weights()) return run();
        tyloi::weights::Loan loan(weights_,
                   position_weight_.nbytes() +
                   std::size_t(interpolation.patch_count * config_.hidden_size) * 48);
        auto output = run();
        loan.finish(output);
        return output;
    };
    {
        auto learned = position();
        auto dtype = hidden.scalar_type();
        hidden = tyloi::ops::add(hidden, tyloi::ops::cast(learned, dtype));
    }
    co_yield tyloi::StepState::advanced;
    for (const auto &block : blocks_) {
        {
            auto value = std::move(hidden);
            // FP32 RoPE intermediates, Q/K/V copies and residual overlap;
            // FFN input/output plus a decoded FP16 projection. GELU is fused.
            const auto projection_scratch =
                std::size_t(2) * config_.hidden_size *
                std::max<int64_t>(3 * config_.hidden_size, config_.intermediate_size);
            if (host_weights()) {
                tyloi::weights::Loan loan(weights_, ::tyloi::weights::fields::bytes(block) + value.nbytes() * 16 + projection_scratch +
                           std::size_t(value.size(0) * config_.intermediate_size) * 12 +
                           (std::size_t(16) << 20));
                ::tyloi::Tensor output;
                {
                    // Block weights stage on the same device as the hidden state.
                    auto resident = block;
                    ::tyloi::weights::fields::to_device(resident, value.device());
                    output = resident(
                        value, layout.positions, layout.segment_lengths);
                }
                loan.finish(output);
                hidden = std::move(output);
            } else {
                hidden = block(
                    std::move(value), layout.positions, layout.segment_lengths);
            }
        }
        co_yield tyloi::StepState::advanced;
    }
    co_yield std::move(hidden);
}

Encoder::Encoder(
    ::tyloi::weights::Cache& weights, GridVisionConfig config,
    ::tyloi::Tensor patch_weight, ::tyloi::Tensor patch_bias,
    ::tyloi::Tensor position_weight,
    std::vector<Layer> blocks)
    : weights_(weights),
      config_(std::move(config)),
      patch_weight_(std::move(patch_weight)),
      patch_bias_(std::move(patch_bias)),
      position_weight_(std::move(position_weight)),
      blocks_(std::move(blocks)) {}

Vision Vision::load_qwen4(const weights::Loader& weights, const ModelSource& source,
        const ModelGraphComponent& component, int64_t hidden, int64_t vocab, bool resident) {
    const auto document = nlohmann::json::parse(
        tyloi::models::config_json(source));
    const auto& vision = document.at("vision_config");
    if (vision.value("hidden_act", std::string("gelu_pytorch_tanh")) != "gelu_pytorch_tanh" ||
            !vision.value("deepstack_visual_indexes", std::vector<int>{}).empty())
        throw std::runtime_error("unsupported Qwen4 grid-ViT activation or deepstack");
    tyloi::GridVisionConfig config;
    config.hidden_size = vision.at("hidden_size").get<int64_t>();
    config.intermediate_size = vision.at("intermediate_size").get<int64_t>();
    config.depth = vision.at("depth").get<int64_t>();
    config.num_heads = vision.at("num_heads").get<int64_t>();
    config.in_channels = vision.value("in_channels", int64_t{3});
    config.patch_size = vision.at("patch_size").get<int64_t>();
    config.temporal_patch_size = vision.at("temporal_patch_size").get<int64_t>();
    config.spatial_merge_size = vision.value("spatial_merge_size", int64_t{2});
    config.out_hidden_size = vision.at("out_hidden_size").get<int64_t>();
    config.num_position_embeddings = vision.at("num_position_embeddings").get<int64_t>();
    config.rope_theta = vision.value("rope_theta", 10000.0);
    if (vision.contains("rope_parameters"))
        config.rope_theta = vision.at("rope_parameters").value("rope_theta", config.rope_theta);
    config.layer_norm_eps = vision.value("layer_norm_eps", 1e-6);
    const auto image = document.at("image_token_id").get<int64_t>();
    const auto video = document.at("video_token_id").get<int64_t>();
    if (config.out_hidden_size != hidden ||
            image < 0 || video < 0 || image >= vocab || video >= vocab || image == video)
        throw std::runtime_error("invalid Qwen4 grid-ViT text geometry or placeholder IDs");
    return load(weights, component, config, image, video, resident);
}

Vision Vision::load(const weights::Loader& weights, const ModelGraphComponent& component,
        const GridVisionConfig& vision, int64_t image_token_id, int64_t video_token_id, bool resident) {
    if (component.input_contract != kGridVisionInputContract)
        throw std::invalid_argument("unsupported grid-Vision input contract: " + component.input_contract);
    if (component.position_policy != kGridMropePositionPolicy)
        throw std::invalid_argument("unsupported grid-Vision position policy: " + component.position_policy);
    if (image_token_id < 0 || video_token_id < 0 || image_token_id == video_token_id) {
        throw std::invalid_argument("invalid grid-Vision placeholder token IDs");
    }
    vision.validate();
    const bool host = !resident && !weights.placement.tensor.enabled();
    const auto placed = weights.for_layer(host ? ::tyloi::Device(::tyloi::kCPU) : weights.placement.target);
    const int64_t unit = vision.spatial_merge_size * vision.spatial_merge_size;
    auto merger_norm = load_norm(
        placed, GridVisionTensorRole::merger_norm_weight,
        GridVisionTensorRole::merger_norm_bias, vision.hidden_size, vision.layer_norm_eps);
    auto merger_up = placed.affine(
        grid_vision_canonical_name(GridVisionTensorRole::merger_mlp_up_weight),
        grid_vision_canonical_name(GridVisionTensorRole::merger_mlp_up_bias));
    auto merger_down = placed.affine(
        grid_vision_canonical_name(GridVisionTensorRole::merger_mlp_down_weight),
        grid_vision_canonical_name(GridVisionTensorRole::merger_mlp_down_bias));
    if (merger_up.weight.size(1) != unit * vision.hidden_size ||
        merger_down.weight.size(1) != merger_up.weight.size(0) ||
        merger_down.weight.size(0) != vision.out_hidden_size) {
        throw std::runtime_error("grid-Vision merger geometry mismatch");
    }
    return Vision(
        weights.cache(), Encoder::load(placed, vision), std::move(merger_norm),
        std::move(merger_up), std::move(merger_down), image_token_id, video_token_id);
}

Vision::Vision(
    ::tyloi::weights::Cache& weights, Encoder encoder, Norm merger_norm, tyloi::weights::BiasWeight merger_up,
    tyloi::weights::BiasWeight merger_down, int64_t image_token_id, int64_t video_token_id)
    : weights_(weights),
      encoder_(std::move(encoder)),
      merger_norm_(std::move(merger_norm)),
      merger_up_(std::move(merger_up)),
      merger_down_(std::move(merger_down)),
      image_token_id_(image_token_id),
      video_token_id_(video_token_id) {}

Tensor Vision::project(const Tensor& patches, Device target) const {
    const auto unit = encoder_.config().spatial_merge_size * encoder_.config().spatial_merge_size;
    if (!(unit > 0 && patches.size(0) > 0 && patches.size(0) % unit == 0))
        throw std::runtime_error("grid-Vision patch count is not divisible by merge unit");
    const auto merge = [&](const auto &norm, const auto &up, const auto &down) {
        auto grouped = tyloi::ops::reshape(norm(patches),
            {patches.size(0) / unit, unit * encoder_.config().hidden_size});
        return tyloi::ops::affine(tyloi::ops::gelu(
            tyloi::ops::affine(grouped, up.weight, up.bias)), down.weight, down.bias);
    };
    if (encoder_.host_weights()) {
        const auto bytes = ::tyloi::weights::fields::bytes(merger_norm_) +
                           ::tyloi::weights::fields::bytes(merger_up_) +
                           ::tyloi::weights::fields::bytes(merger_down_);
        tyloi::weights::Loan loan(weights_, bytes + patches.nbytes() * 12 + (std::size_t(16) << 20));
        ::tyloi::Tensor output;
        {
            // Stage copies of the merger weights on the target device.
            auto norm = merger_norm_;
            auto up = merger_up_;
            auto down = merger_down_;
            ::tyloi::weights::fields::to_device(norm, target);
            ::tyloi::weights::fields::to_device(up, target);
            ::tyloi::weights::fields::to_device(down, target);
            output = merge(norm, up, down);
        }
        loan.finish(output);
        return output;
    }
    return merge(merger_norm_, merger_up_, merger_down_);
}

StepSequence<Tensor> Vision::encode(std::span<const float> pixels, GridShape grid, Device target) const {
    co_yield StepState::advanced;
    auto input = ops::reshape(ops::tensor(pixels, target), {-1, encoder_.config().patch_width()});
    auto encoding = encoder_.encode(std::move(input), {grid});
    while (auto step = encoding.next()) {
        if (step.value) co_yield project(*step.value, target);
        else co_yield std::move(step);
    }
}

StepSequence<Prepared> Vision::prepare(const CausalModel& language, cache::Media& images, Device target,
        const std::vector<int64_t>& token_ids, const MfqMultimodalInput& media) const {
    const auto valid_grid = [](const auto& grid, const auto& shape) {
        return grid.size() % 3 == 0 && shape.size() == 2 && shape[1] == 3 &&
            shape[0] >= 0 && std::size_t(shape[0]) == grid.size() / 3;
    };
    const auto count = media.vision_types.size();
    if (media.processor != MfqMultimodalProcessor::grid_vision ||
        media.processor_name != kGridVisionInputContract || !count ||
        !valid_grid(media.vision_grid, media.vision_grid_shape) ||
        !valid_grid(media.image_grid, media.image_grid_shape) ||
        !valid_grid(media.video_grid, media.video_grid_shape) ||
        media.vision_grid.size() / 3 != count)
        throw std::invalid_argument("grid-Vision media geometry is invalid");

    const auto capabilities = language.capabilities();
    const bool interleaved = capabilities.interleaved_vision;
    const auto& refs = media.cached_video_hashes;
    if (!refs.empty() && (!capabilities.video_input || refs.size() != media.video_grid.size() / 3))
        throw std::invalid_argument("grid-Vision video references do not match the model or video grids");
    if (!interleaved && count != 1)
        throw std::invalid_argument("grid-Vision model does not support multiple media inputs");
    const auto merge = encoder_.config().spatial_merge_size;
    const auto width = encoder_.config().patch_width();
    auto remaining = std::span<const float>(media.pixel_values);
    if (width <= 0 || remaining.size() % width ||
        media.pixel_shape != std::vector<int64_t>{int64_t(remaining.size() / width), width})
        throw std::invalid_argument("grid-Vision pixel geometry is invalid");

    struct Item {
        GridShape grid;
        std::span<const float> pixels;
        std::vector<int64_t> indices;
    };
    std::vector<Item> items;
    std::vector<GridShape> image_grids, video_grids;
    std::vector<std::string> keys;
    for (std::size_t i = 0; i < count; ++i) {
        const auto type = media.vision_types[i];
        const bool image = type == 1;
        if ((image && !capabilities.image_input) || (!image && (type != 2 || !capabilities.video_input)))
            throw std::invalid_argument("grid-Vision media type is not supported by the model");
        auto& grids = image ? image_grids : video_grids;
        const auto& split = image ? media.image_grid : media.video_grid;
        const auto* thw = media.vision_grid.data() + i * 3;
        if (grids.size() >= split.size() / 3 || !std::equal(thw, thw + 3, split.data() + grids.size() * 3))
            throw std::invalid_argument("grid-Vision split grids disagree with media order");
        const GridShape grid{thw[0], thw[1], thw[2]};
        const auto patches = std::size_t(grid.patch_count(merge, image));
        auto hash = image || refs.empty() ? std::string{} : refs[grids.size()];
        const auto rows = hash.empty() ? patches : 0;
        if (rows > remaining.size() / width)
            throw std::invalid_argument("grid-Vision pixels do not cover the media grids");
        const auto pixels = remaining.first(rows * width);
        remaining = remaining.subspan(pixels.size());
        if (hash.empty()) hash = cache::block_hash_hex(cache::sha256(pixels.data(), pixels.size_bytes()));
        grids.push_back(grid);
        items.push_back({grid, pixels, {}});
        keys.push_back(media.processor_name + (image ? "|image|" : "|video|") +
            std::to_string(grid.temporal) + '|' + std::to_string(grid.height) + '|' +
            std::to_string(grid.width) + '|' + std::to_string(width) + '|' + hash);
    }
    if (!remaining.empty() || image_grids.size() != media.image_grid.size() / 3 ||
        video_grids.size() != media.video_grid.size() / 3)
        throw std::invalid_argument("grid-Vision contains unused pixels or grids");

    const auto semantic = build_grid_mrope_positions(token_ids, image_token_id_, video_token_id_,
        merge, image_grids, video_grids);
    std::vector<MediaSpan> spans;
    std::size_t required_prefix = 0;
    for (std::size_t i = 0; i < count; ++i) {
        auto& item = items[i];
        const auto marker = media.vision_types[i] == 1 ? image_token_id_ : video_token_id_;
        for (int frame = 0; frame < item.grid.temporal; ++frame) {
            const auto [begin, end] = semantic.frames.at(spans.size());
            if (token_ids[begin] != marker)
                throw std::invalid_argument("grid-Vision placeholder order does not match media inputs");
            spans.push_back({begin, end, keys[i], std::size_t(item.grid.width / merge)});
            if (item.pixels.empty()) {
                required_prefix = end;
                continue;
            }
            for (auto index = begin; index < end; ++index) item.indices.push_back(index);
        }
    }

    images.retain(keys);
    auto prompt = vision::embed(language, token_ids, target, required_prefix);
    prompt.media_spans = std::move(spans);
    for (std::size_t i = 0; i < count; ++i) {
        auto& item = items[i];
        if (item.indices.empty() || item.indices.back() < std::int64_t(required_prefix)) continue;
        if (required_prefix)
            for (auto& index : item.indices) index -= std::int64_t(required_prefix);
        Tensor features;
        auto encoding = vision::encode_cached(encode(item.pixels, item.grid, target), images,
            keys[i], item.indices.size(), encoder_.config().out_hidden_size, features, interleaved);
        while (auto step = encoding.next()) co_yield std::move(step);
        vision::inject(prompt, features, item.indices);
    }
    auto positions = ops::reshape(ops::tensor(semantic.values, target), {3, semantic.token_count});
    prompt.positions = ops::cast(positions, kInt64);
    prompt.decode_position_delta = semantic.decode_delta;
    co_yield std::move(prompt);
}

} // namespace tyloi::models::grid
