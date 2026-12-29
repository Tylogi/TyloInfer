#pragma once

#include "engine/models/qwen4/model.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/native/context.h"

namespace tyloi::models::qwen4 {
struct GraphCheckpoint {
    std::vector<tensor::Tensor> gdn_conv, gdn_state;
    std::vector<tensor::Tensor> ple_conv;
    tyloi::ops::Gdn::VerificationRecord record;
    bool records_gdn = false;
};

bool expert_graph_requirements(const Ffn& weights, tensor::Device device, std::int64_t rows,
                               cuda::RoutedGraphRequirements* result = nullptr, bool tiled = false);
GraphCheckpoint retain_graph_checkpoint(GraphCheckpoint& shared, const Layer& layer, LayerState& state,
                                        std::size_t count, std::int64_t record_width = 0);
void checkpoint_growth(std::vector<std::pair<tensor::Device, std::size_t>>& growth, const GraphCheckpoint& shared,
                       const Layer& layer, LayerState& state, std::size_t count, std::int64_t record_width = 0,
                       std::vector<std::pair<tensor::Device, std::size_t>>* pinned_growth = nullptr);
tensor::DenseTensor append_decode_positions(const tensor::DenseTensor& previous, const tensor::DenseTensor& current,
                                            tensor::DenseTensor& storage, int64_t maximum);
tensor::DenseTensor qwen4_last_hidden(tensor::DenseTensor hidden);
tensor::DenseTensor qwen4_logits_from_hidden(const qwen4::Model& model, tensor::DenseTensor hidden);
tensor::DenseTensor qwen4_finalize_hidden(const qwen4::Model& model, tensor::DenseTensor hidden, std::int64_t,
                                          std::int64_t);
tensor::DenseTensor qwen4_next_token(const qwen4::Model& model, tensor::DenseTensor hidden);

} // namespace tyloi::models::qwen4
