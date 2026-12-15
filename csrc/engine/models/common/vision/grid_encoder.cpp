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
#include <stdexcept>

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

Encoder Encoder::load(const ::tyloi::weights::Loader& weights, ::tyloi::weights::Cache& cache,
                                                  const GridVisionConfig &config) {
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
    return Encoder(cache, config, std::move(patch_weight), std::move(patch_bias),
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
    config.validate();
    const auto image = document.at("image_token_id").get<int64_t>();
    const auto video = document.at("video_token_id").get<int64_t>();
    if (config.out_hidden_size != hidden ||
            image < 0 || video < 0 || image >= vocab || video >= vocab || image == video)
        throw std::runtime_error("invalid Qwen4 grid-ViT text geometry or placeholder IDs");
    return load(weights, weights.cache(), config, image, video,
        component.input_contract, component.position_policy, resident);
}

Vision Vision::load(
    const ::tyloi::weights::Loader& weights, ::tyloi::weights::Cache& cache, const GridVisionConfig &vision,
    int64_t image_token_id, int64_t video_token_id, std::string input_contract,
    std::string position_policy, bool resident) {
    if (input_contract != kGridVisionInputContract) {
        throw std::invalid_argument("unsupported grid-Vision input contract: " + input_contract);
    }
    if (position_policy != kGridMropePositionPolicy) {
        throw std::invalid_argument("unsupported grid-Vision position policy: " + position_policy);
    }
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
        cache, Encoder::load(placed, cache, vision), std::move(merger_norm),
        std::move(merger_up), std::move(merger_down), image_token_id, video_token_id,
        std::move(input_contract), std::move(position_policy));
}

Vision::Vision(
    ::tyloi::weights::Cache& weights, Encoder encoder, Norm merger_norm, tyloi::weights::BiasWeight merger_up,
    tyloi::weights::BiasWeight merger_down, int64_t image_token_id, int64_t video_token_id,
    std::string input_contract, std::string position_policy)
    : weights_(weights),
      encoder_(std::move(encoder)),
      merger_norm_(std::move(merger_norm)),
      merger_up_(std::move(merger_up)),
      merger_down_(std::move(merger_down)),
      image_token_id_(image_token_id),
      video_token_id_(video_token_id),
      input_contract_(std::move(input_contract)),
      position_policy_(std::move(position_policy)) {}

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

StepSequence<Tensor> Vision::encode(const MfqMultimodalInput& media, GridShape grid, Device target) const {
    auto pixels = ops::reshape(ops::tensor(media.pixel_values, target), media.pixel_shape);
    co_yield StepState::advanced;
    auto encoding = encoder_.encode(std::move(pixels), {grid});
    while (auto step = encoding.next()) {
        if (step.value) co_yield project(*step.value, target);
        else co_yield std::move(step);
    }
}

StepSequence<Prepared> Vision::prepare(const CausalModel& language, cache::Media& images, Device target,
        const std::vector<int64_t>& token_ids, const MfqMultimodalInput& media) const {
    const bool video = media.vision_types == std::vector<int32_t>{2};
    const auto& split = video ? media.video_grid : media.image_grid;
    const auto& shape = video ? media.video_grid_shape : media.image_grid_shape;
    if (media.processor != MfqMultimodalProcessor::grid_vision ||
        media.processor_name != input_contract_ ||
        media.vision_grid_shape != std::vector<int64_t>{1, 3} ||
        media.vision_grid.size() != 3 || split != media.vision_grid || shape != media.vision_grid_shape ||
        (video ? !language.capabilities().video_input || !media.image_grid.empty()
               : media.vision_types != std::vector<int32_t>{1} || !media.video_grid.empty())) {
        throw std::invalid_argument("grid-Vision requires one supported image or video");
    }
    const GridShape grid{split[0], split[1], split[2]};
    const auto width = encoder_.config().patch_width();
    const auto rows = static_cast<int64_t>(media.pixel_values.size()) / width;
    if (grid.temporal <= 0 || grid.height <= 0 || grid.width <= 0 || (!video && grid.temporal != 1) ||
        rows % grid.temporal || rows / grid.temporal != int64_t(grid.height) * grid.width ||
        media.pixel_shape != std::vector<int64_t>{rows, width} ||
        media.pixel_values.size() != static_cast<size_t>(rows * width))
        throw std::invalid_argument("grid-Vision pixel geometry is invalid");

    // Validate every span before allocating or running the vision encoder.
    auto semantic = build_grid_mrope_positions(token_ids, image_token_id_, video_token_id_,
        static_cast<int32_t>(encoder_.config().spatial_merge_size),
        video ? std::vector<GridShape>{} : std::vector<GridShape>{grid},
        video ? std::vector<GridShape>{grid} : std::vector<GridShape>{});
    std::string cache_key =
        input_contract_ + '|' + position_policy_ + (video ? "|video|" : "|image|") +
        tyloi::cache::block_hash_hex(tyloi::cache::sha256(
            media.pixel_values.data(), media.pixel_values.size() * sizeof(float)));
    for (const auto value : media.pixel_shape) {
        cache_key.push_back('|');
        cache_key += std::to_string(value);
    }
    for (const auto value : media.vision_grid) {
        cache_key.push_back('|');
        cache_key += std::to_string(value);
    }

    std::vector<int64_t> placeholders;
    const auto placeholder = video ? video_token_id_ : image_token_id_;
    for (size_t i = 0; i < token_ids.size(); ++i)
        if (token_ids[i] == placeholder)
            placeholders.push_back(static_cast<int64_t>(i));
    Tensor features;
    auto encoding = vision::encode_cached(encode(media, grid, target), images, cache_key,
        int64_t(placeholders.size()), encoder_.config().out_hidden_size, features);
    while (auto step = encoding.next()) co_yield std::move(step);

    auto prompt = vision::embed(language, token_ids, target);
    vision::inject(prompt, features, placeholders);
    auto positions = ops::reshape(ops::tensor(semantic.values, target), {3, semantic.token_count});
    prompt.positions = ops::cast(positions, kInt64);
    prompt.decode_position_delta = semantic.decode_delta;
    prompt.cache_key = std::move(cache_key);
    co_yield std::move(prompt);
}

} // namespace tyloi::models::grid
