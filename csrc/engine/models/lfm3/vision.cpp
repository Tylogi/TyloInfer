#include "vision.h"

#include "engine/ops/ops.h"
#include "engine/models/common/vision/grid_vision.h"

#include <stdexcept>

namespace tyloi::models::lfm3::d1 {
namespace {

// Grid patches are grouped by merge block. Only the spatial convolution needs raster order.
tensor::Tensor convolve(const tensor::Tensor& input, const tensor::Tensor& weight, const std::vector<GridShape>& grids,
                        int merge) {
    const auto channels = input.size(1);
    std::vector<tensor::Tensor> outputs;
    int64_t offset = 0;
    for (const auto& [t, h, w] : grids) {
        auto frames = input.dense()
                          .narrow(0, offset, t * h * w)
                          .reshape({t, h / merge, w / merge, merge, merge, channels})
                          .permute({0, 5, 1, 3, 2, 4})
                          .contiguous()
                          .reshape({t, channels, h, w});
        auto result = ops::depthwise_conv2d(frames, weight);
        outputs.emplace_back(result.dense()
                                 .reshape({t, channels, h / merge, merge, w / merge, merge})
                                 .permute({0, 2, 4, 3, 5, 1})
                                 .contiguous()
                                 .reshape({t * h * w, channels}));
        offset += t * h * w;
    }
    return outputs.size() == 1 ? outputs.front() : ops::cat(outputs, 0);
}

} // namespace

Vision::Vision(Input& input, tensor::Device device) : config_(input.config), device_(device) {
    const auto& c = config_;
    const auto load = [&](const std::string& key, std::vector<int64_t> shape) {
        auto host = input.load("model." + key, shape);
        auto value = ops::from_blob(host.values.data(), shape,
                                    tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kBFloat16));
        auto weight = ops::copy(value, device_);
        if (key.starts_with("vision_tower.") && shape.size() == 1)
            weight = ops::cast(weight, tensor::kFloat32); // CUDA RMSNorm accumulates with FP32 scales.
        bytes_ += weight.nbytes();
        weights_.emplace(key, std::move(weight));
    };
    load("vision_tower.patchifier.weight",
         {c.vision.hidden, c.vision.patch * c.vision.patch * 3 * c.vision.temporal_patch});
    load("vision_tower.embedding_norm.weight", {c.vision.hidden});
    for (std::size_t i = 0; i < c.vision.layers.size(); ++i) {
        const auto p = "vision_tower.layers." + std::to_string(i) + ".";
        if (c.vision.layers[i] == "conv") {
            load(p + "conv.in_proj.weight", {3 * c.vision.hidden, c.vision.hidden});
            load(p + "conv.spatial_conv.weight", {c.vision.hidden, 1, c.vision.kernel, c.vision.kernel});
            load(p + "conv.out_proj.weight", {c.vision.hidden, c.vision.hidden});
        } else {
            const auto a = p + "self_attn.";
            load(a + "q_proj.weight", {c.vision.heads * c.vision.head_dim, c.vision.hidden});
            load(a + "k_proj.weight", {c.vision.kv_heads * c.vision.head_dim, c.vision.hidden});
            load(a + "v_proj.weight", {c.vision.kv_heads * c.vision.head_dim, c.vision.hidden});
            load(a + "out_proj.weight", {c.vision.hidden, c.vision.heads * c.vision.head_dim});
            load(a + "q_layernorm.weight", {c.vision.head_dim});
            load(a + "k_layernorm.weight", {c.vision.head_dim});
        }
        load(p + "feed_forward.w1.weight", {c.vision.intermediate, c.vision.hidden});
        load(p + "feed_forward.w2.weight", {c.vision.hidden, c.vision.intermediate});
        load(p + "feed_forward.w3.weight", {c.vision.intermediate, c.vision.hidden});
        load(p + "operator_norm.weight", {c.vision.hidden});
        load(p + "ffn_norm.weight", {c.vision.hidden});
    }
    load("multi_modal_projector.layer_norm.weight", {c.vision.hidden});
    load("multi_modal_projector.layer_norm.bias", {c.vision.hidden});
    load("multi_modal_projector.linear_1.weight",
         {c.projector_hidden, c.vision.hidden * c.projector_merge * c.projector_merge});
    load("multi_modal_projector.linear_1.bias", {c.projector_hidden});
    load("multi_modal_projector.linear_2.weight", {c.hidden, c.projector_hidden});
    load("multi_modal_projector.linear_2.bias", {c.hidden});
}

VisualInput Vision::prepare(const engine::MultimodalInput& input, std::span<const int> prefix) const {
    const auto& v = config_.vision;
    const auto width = 3 * v.temporal_patch * v.patch * v.patch;
    const auto merge = v.merge;
    const auto media = split_grid_media(input, merge, width);
    const auto& grids = media.grids;
    const auto rows = input.pixel_shape[0];
    const std::vector<int64_t> tokens(prefix.begin(), prefix.end());
    const auto frames = media.positions(tokens, config_.image_token, config_.video_token, merge).frames;
    VisualInput result;
    for (const auto [begin, end] : frames)
        for (auto index = begin; index < end; ++index)
            result.indices.push_back(index);
    const auto layout = make_grid_vision_layout(grids, merge);

    const auto weight = [&](const std::string& name) -> const tensor::Tensor& { return weights_.at(name + ".weight"); };
    const auto norm = [&](const tensor::Tensor& x, const std::string& name) {
        return ops::rms_norm(x, weight(name), v.epsilon, 0, tensor::kBFloat16);
    };
    const auto linear = [&](const tensor::Tensor& x, const std::string& name) { return ops::linear(x, weight(name)); };
    auto patches = ops::cast(ops::reshape(ops::tensor(input.pixel_values, device_), {rows, width}), tensor::kBFloat16);
    auto hidden = norm(linear(patches, "vision_tower.patchifier"), "vision_tower.embedding_norm");
    for (size_t i = 0; i < v.layers.size(); ++i) {
        const auto layer = "vision_tower.layers." + std::to_string(i) + ".";
        auto x = norm(hidden, layer + "operator_norm");
        tensor::Tensor mixed;
        if (v.layers[i] == "conv") {
            auto projected = linear(x, layer + "conv.in_proj");
            const auto part = [&](int n) {
                return ops::contiguous(ops::slice(projected, 1, n * v.hidden, (n + 1) * v.hidden));
            };
            auto gated = ops::multiply(part(0), part(2));
            auto spatial = convolve(gated, weight(layer + "conv.spatial_conv"), grids, merge);
            mixed = linear(ops::multiply(spatial, part(1)), layer + "conv.out_proj");
        } else {
            const auto attn = layer + "self_attn.";
            const auto heads = [&](const std::string& name, int count) {
                return ops::reshape(linear(x, attn + name + "_proj"), {rows, count, v.head_dim});
            };
            const auto expand = [&](const tensor::Tensor& z) {
                return ops::repeat_interleave(z, v.heads / v.kv_heads, 1);
            };
            auto q = norm(heads("q", v.heads), attn + "q_layernorm");
            auto k = norm(heads("k", v.kv_heads), attn + "k_layernorm");
            auto attended = ops::segmented_attention(ops::axial_rope(q, layout.positions, v.theta),
                                                     expand(ops::axial_rope(k, layout.positions, v.theta)),
                                                     expand(heads("v", v.kv_heads)), layout.segment_lengths);
            mixed = linear(ops::cast(ops::reshape(attended, {rows, v.hidden}), tensor::kBFloat16), attn + "out_proj");
        }
        hidden = ops::add(hidden, mixed);
        x = norm(hidden, layer + "ffn_norm");
        const auto ffn = layer + "feed_forward.";
        auto activated = ops::multiply(ops::silu(linear(x, ffn + "w1")), linear(x, ffn + "w3"));
        hidden = ops::add(hidden, linear(activated, ffn + "w2"));
    }
    const std::string projector = "multi_modal_projector.";
    const auto affine = [&](const tensor::Tensor& x, const std::string& name) {
        return ops::linear(x, weight(projector + name), weights_.at(projector + name + ".bias"));
    };
    auto normalized = ops::layer_norm(hidden, weight(projector + "layer_norm"),
                                      weights_.at(projector + "layer_norm.bias"), config_.projector_epsilon);
    auto merged = ops::reshape(normalized, {rows / (merge * merge), v.hidden * merge * merge});
    result.features = ops::cast(affine(ops::gelu(affine(merged, "linear_1")), "linear_2"), tensor::kBFloat16);
    return result;
}

} // namespace tyloi::models::lfm3::d1
