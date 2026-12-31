#pragma once

#include "engine/generation/sequence.h"
#include "engine/models/input.h"
#include "engine/state/recurrent/state.h"

#include <vector>
#include <span>

namespace tyloi::models::qwen35 {

class State;
struct Model;

struct ForwardRow {
    State* state = nullptr;
    ::tyloi::models::Input input;
};

// Requires prefilled, single-device CUDA state and stable GPU position and length tensors.
// Leaves cache_pos unchanged; the caller owns capture teardown and state restoration.
::tyloi::models::Decoded capture_forward(const Model& model, State& state, ::tyloi::models::Input input,
                                         const ::tyloi::models::ForwardOptions& options);

void replay_layers(const Model& model, State& state, std::int64_t retained);
std::vector<tensor::Tensor> prepare_linear_decode_rows(const Model& model, std::span<State* const> states);
#if TYLOINFER_HAS_CUDA
StepSequence<bool> replay_graph(const Model& model, State& state, std::int64_t retained, bool capture);
#endif

::tyloi::StepSequence<std::vector<::tyloi::models::Decoded>>
forward_batch(const Model& model, std::vector<ForwardRow> rows, const ::tyloi::models::ForwardOptions& options,
              bool advance = true, bool capture = false, std::span<const tensor::Tensor> linear_addresses = {},
              tensor::Tensor* normalized_batch = nullptr, std::span<const state::Recurrent::State> checkpoints = {});

} // namespace tyloi::models::qwen35
