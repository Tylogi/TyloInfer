#include "engine/tensor/indexing.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "support.h"
#include "engine/models/qwen4/batch.h"
#include "engine/models/qwen4/predictor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/ops/profile.h"
#include "engine/ops/residual.h"
#include "engine/ops/gdn.h"
#include "engine/generation/sequence.h"
#include <algorithm>

namespace tyloi::models::qwen4 {
using namespace ::tyloi::cuda;

bool expert_graph_requirements(const Ffn& weights, tensor::Device device, std::int64_t rows,
                               RoutedGraphRequirements* result, bool tiled) {
    const auto* moe = std::get_if<Moe>(&weights);
    if (!moe)
        return true;
    if (rows <= 0)
        return false;
    const auto tile = tiled ? std::min(rows, routed_graph_tile_rows(moe->down)) : rows;
    const auto tiles = 1 + (rows - 1) / tile;
    return routed_graph_requirements(moe->gate_up, moe->down, moe->activation, device, tile, moe->top_k, tiles, result);
}

GraphCheckpoint retain_graph_checkpoint(GraphCheckpoint& shared, const Layer& layer, LayerState& state,
                                        std::size_t count, std::int64_t record_width) {
    const auto retain = [count](std::vector<tensor::Tensor>& backing, const tensor::Tensor& shape) {
        while (backing.size() < count)
            backing.push_back(::tyloi::cuda::empty_like(shape.dense()));
        return std::vector<tensor::Tensor>(backing.begin(), backing.begin() + count);
    };
    GraphCheckpoint checkpoint;
    if (layer.gdn) {
        checkpoint.records_gdn = layer.gdn->records_verification(state.gdn, record_width);
        if (!checkpoint.records_gdn) {
            const auto tensors = layer.gdn->graph_state(state.gdn);
            checkpoint.gdn_conv = retain(shared.gdn_conv, *tensors[0]);
            checkpoint.gdn_state = retain(shared.gdn_state, *tensors[1]);
        }
    }
    if (layer.ple)
        checkpoint.ple_conv = retain(shared.ple_conv, layer.ple->conv_state(state.ple));
    return checkpoint;
}

void checkpoint_growth(std::vector<std::pair<tensor::Device, std::size_t>>& growth, const GraphCheckpoint& shared,
                       const Layer& layer, LayerState& state, std::size_t count, std::int64_t record_width,
                       std::vector<std::pair<tensor::Device, std::size_t>>* pinned_growth) {
    const auto add = [&](const tensor::Tensor& shape, std::size_t ready) {
        if (count <= ready)
            return;
        cuda::add_graph_growth(growth, shape.device(), shape.nbytes(), count - ready);
        if (shape.device().is_cpu() && shape.dense().is_pinned())
            tyloi::cuda::add_graph_pinned_growth(pinned_growth, layer.device, shape.nbytes(), count - ready);
    };
    if (layer.gdn && !layer.gdn->records_verification(state.gdn, record_width)) {
        const auto tensors = layer.gdn->graph_state(state.gdn);
        add(*tensors[0], shared.gdn_conv.size());
        add(*tensors[1], shared.gdn_state.size());
    }
    if (layer.ple)
        add(layer.ple->conv_state(state.ple), shared.ple_conv.size());
}

tensor::DenseTensor append_decode_positions(const tensor::DenseTensor& previous, const tensor::DenseTensor& current,
                                            tensor::DenseTensor& storage, int64_t maximum) {
    auto result = ::tyloi::cuda::reserve_position_history(previous, current, storage, maximum);
    result.narrow(-1, result.size(-1) - current.size(-1), current.size(-1)).copy_(current);
    return result;
}

tensor::DenseTensor qwen4_last_hidden(tensor::DenseTensor hidden) {
    return hidden.index({tensor::Slice(), -1, tensor::Slice()});
}
tensor::DenseTensor qwen4_logits_from_hidden(const qwen4::Model& model, tensor::DenseTensor hidden) {
    const auto cap = model.metadata.final_logit_softcapping;
    auto logits = model.logits(hidden).dense();
    return cap > 0.0 ? ::tyloi::cuda::tanh(logits / cap) * cap : logits;
}
tensor::DenseTensor qwen4_finalize_hidden(const qwen4::Model& model, tensor::DenseTensor hidden, std::int64_t,
                                          std::int64_t) {
    return model.final_mixer->pre(hidden, tyloi::ops::ResidualRole::final).mixed.dense();
}

tensor::DenseTensor qwen4_next_token(const qwen4::Model& model, tensor::DenseTensor hidden) {
    auto* window = DecodeWindow::recording();
    if (window)
        window->mark(-1, "lm_head_begin");
    auto projected = model.logits(hidden).dense();
    if (window)
        window->mark(-1, "lm_head_projection_end");
    auto output = ::tyloi::cuda::argmax(projected, -1).to(tensor::kInt64);
    if (window)
        window->mark(-1, "lm_head_sample_end");
    return output;
}

} // namespace tyloi::models::qwen4
