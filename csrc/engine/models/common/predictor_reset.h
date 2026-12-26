#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace tyloi::models {

template <class Request, class Layers>
void reset_layer_predictor(Request& request, const Layers& layers, std::int64_t batch, bool reuse) {
    if (batch <= 0 || request.layer_states.size() != layers.size())
        throw std::invalid_argument("invalid predictor reset geometry");
    const bool retain = reuse && request.batch == batch;
    if (!retain)
        request.release_graphs();
    for (std::size_t i = 0; i < layers.size(); ++i) {
        request.layer_states[i]->retain_graph_storage = retain;
        request.layer_states[i]->reset(*layers[i]);
    }
    for (auto& position : request.positions)
        position = {};
    std::fill(request.lengths.begin(), request.lengths.end(), 0);
    request.batch = batch;
}

} // namespace tyloi::models
