#pragma once

#include "execution_fixture.h"
#include "engine/ops/gdn.h"
#include "engine/ops/qsa.h"
#include "engine/backends/cuda/executor/kv/memory.h"

namespace tyloi::cuda::test {

inline tyloi::ops::GdnWeights gdn_weights(tensor::Tensor qkv, tensor::Tensor gate, tensor::Tensor alpha,
                                          tensor::Tensor beta, tensor::Tensor output, tensor::Tensor conv,
                                          tensor::Tensor dt_bias, tensor::Tensor a_log, tensor::Tensor norm) {
    return {{std::move(qkv), std::move(gate), std::move(alpha), std::move(beta)},
            std::move(output),
            std::move(conv),
            std::move(dt_bias),
            std::move(a_log),
            std::move(norm)};
}

inline tyloi::ops::QsaWeights qsa_weights(tensor::Tensor query, tensor::Tensor key, tensor::Tensor value,
                                          tensor::Tensor output, tensor::Tensor index, tensor::Tensor query_norm,
                                          tensor::Tensor key_norm, tensor::Tensor index_query_norm,
                                          tensor::Tensor index_key_norm) {
    return {{std::move(query), std::move(key), std::move(value), std::move(index)},
            std::move(output),
            std::move(query_norm),
            std::move(key_norm),
            std::move(index_query_norm),
            std::move(index_key_norm)};
}

inline std::vector<tensor::Tensor> handles(const std::vector<tensor::DenseTensor>& values) {
    return {values.begin(), values.end()};
}
inline std::vector<tensor::DenseTensor> views(const std::vector<tensor::Tensor>& values) {
    std::vector<tensor::DenseTensor> result;
    for (const auto& value : values)
        result.push_back(value ? value.dense() : tensor::DenseTensor{});
    return result;
}

// A numerical variant owns its public executor policy and request state.
struct GdnFixture {
    Executor executor;
    std::unique_ptr<tyloi::ops::Gdn> operation;
    tyloi::ops::Gdn::State state;
    GdnFixture(tyloi::ops::GdnWeights weights, int64_t nk, int64_t nv, int64_t width, int64_t kernel, double eps,
               bool silu, bool fused = true, bool transposed = true, bool output = true, bool grouped = true,
               bool preparation = true, bool core = true)
        : executor(
              [&] {
                  Executor::Options value;
                  value.gdn_fused_output = fused && output;
                  value.gdn_fused_preparation = fused && preparation;
                  value.gdn_fused_core = fused && core;
                  return value;
              }(),
              mfq_current_cuda_device()) {
        executor.mode().transposed = fused && transposed;
        executor.mode().compute.attention_grouped = grouped;
        const auto caller = current_stream();
        auto scope = executor.enter();
        StreamGuard stream(caller);
        operation = std::make_unique<tyloi::ops::Gdn>(std::move(weights), nk, nv, width, kernel, eps, silu,
                                                      tensor::Device(tensor::kCUDA, mfq_current_cuda_device()));
    }
    tensor::DenseTensor forward_chunk(const tensor::DenseTensor& input, bool cache) {
        const auto caller = current_stream();
        auto scope = executor.enter();
        StreamGuard stream(caller);
        return operation->forward_chunk(state, input, cache).dense();
    }
    tensor::DenseTensor forward_graph(const tensor::DenseTensor& input, int64_t confirmed,
                                      std::vector<tensor::DenseTensor>& conv,
                                      std::vector<tensor::DenseTensor>& recurrent) {
        const auto caller = current_stream();
        auto scope = executor.enter();
        StreamGuard stream(caller);
        auto a = handles(conv), b = handles(recurrent);
        auto result = operation->forward_graph(state, input, confirmed, a, b);
        conv = views(a);
        recurrent = views(b);
        return result.dense();
    }
    tensor::DenseTensor conv_state() const { return state.conv.dense(); }
    tensor::DenseTensor recurrent_state() const { return operation->recurrent_state(state).dense(); }
    std::vector<tensor::DenseTensor*> graph_state() {
        std::vector<tensor::DenseTensor*> result;
        for (auto* value : operation->graph_state(state))
            result.push_back(&value->dense());
        return result;
    }
    void restore_session(const tensor::DenseTensor& conv, const tensor::DenseTensor& recurrent, bool retain = false) {
        const auto caller = current_stream();
        auto scope = executor.enter();
        StreamGuard stream(caller);
        operation->restore_session(state, conv, recurrent, retain);
    }
    void bind_graph_checkpoint(const std::vector<tensor::DenseTensor>& conv,
                               const std::vector<tensor::DenseTensor>& recurrent, int64_t position) {
        operation->bind_graph_checkpoint(state, handles(conv), handles(recurrent), position);
    }
    void rollback(int64_t count = -1) {
        const auto caller = current_stream();
        auto scope = executor.enter();
        StreamGuard stream(caller);
        operation->rollback(state, count);
    }
};

// The fixture only binds an explicit request state to the public attention API.
struct QsaFixture {
    Executor& executor;
    std::unique_ptr<tyloi::ops::Qsa> operation;
    std::unique_ptr<tyloi::ops::Qsa::State> state;
    QsaFixture(Executor& owner, tyloi::ops::QsaWeights weights, tyloi::ops::QsaConfig config) : executor(owner) {
        const auto caller = current_stream();
        auto scope = executor.enter();
        StreamGuard stream(caller);
        operation = std::make_unique<tyloi::ops::Qsa>(std::move(weights), std::move(config));
        state = std::make_unique<tyloi::ops::Qsa::State>(*operation);
    }
    tensor::DenseTensor forward(const tensor::DenseTensor& hidden, const tensor::DenseTensor& positions,
                                const tensor::DenseTensor& full, bool cache,
                                std::vector<tensor::Tensor>* trace = nullptr,
                                std::vector<tensor::Tensor> projected = {}, bool output = true,
                                bool history_only = false) {
        const auto caller = current_stream();
        auto scope = executor.enter();
        StreamGuard stream(caller);
        auto result = operation->forward(*state, hidden, positions, full, cache, trace, std::move(projected), output,
                                         history_only);
        return result ? result.dense() : tensor::DenseTensor{};
    }
    tensor::DenseTensor forward_graph(const tensor::DenseTensor& hidden, const tensor::DenseTensor& positions,
                                      const tensor::DenseTensor& cache_positions,
                                      std::vector<tensor::Tensor> projected = {}, bool output = true,
                                      bool history_only = false, bool query_tail = false) {
        const auto caller = current_stream();
        auto scope = executor.enter();
        StreamGuard stream(caller);
        auto result = operation->forward_graph(*state, hidden, positions, cache_positions, std::move(projected), output,
                                               history_only, query_tail);
        return result ? result.dense() : tensor::DenseTensor{};
    }
    std::vector<tensor::Tensor> project_inputs(const tensor::DenseTensor& input) {
        const auto caller = current_stream();
        auto scope = executor.enter();
        StreamGuard stream(caller);
        return operation->project_inputs(input);
    }
    int64_t position() const { return operation->position(*state); }
    std::size_t growth_bytes(int64_t tokens) const { return operation->growth_bytes(*state, tokens); }
    std::vector<tensor::DenseTensor> resident_cache_tensors() const {
        return views(operation->resident_cache_tensors(*state));
    }
    bool supports_session() const { return operation->supports_session(*state); }
    void capture_session(tyloi::ops::Qsa::Snapshot& snapshot, int64_t count, std::size_t& bytes) const {
        const auto caller = current_stream();
        auto scope = executor.enter();
        StreamGuard stream(caller);
        operation->capture_session(*state, snapshot, count, bytes);
    }
    void prepare_graph(const tensor::DenseTensor& positions, int64_t capacity) {
        const auto caller = current_stream();
        auto scope = executor.enter();
        StreamGuard stream(caller);
        operation->prepare_graph(*state, positions, capacity);
    }
    void advance_graph(int64_t tokens, int64_t attention_rows = -1) {
        const auto caller = current_stream();
        auto scope = executor.enter();
        StreamGuard stream(caller);
        operation->advance_graph(*state, tokens, attention_rows);
    }
    void leave_graph() {
        const auto caller = current_stream();
        auto scope = executor.enter();
        StreamGuard stream(caller);
        operation->leave_graph(*state);
    }
    void truncate(int64_t count) {
        const auto caller = current_stream();
        auto scope = executor.enter();
        StreamGuard stream(caller);
        operation->truncate(*state, count);
    }
    void reset() {
        const auto caller = current_stream();
        auto scope = executor.enter();
        StreamGuard stream(caller);
        operation->reset(*state);
    }
};

} // namespace tyloi::cuda::test
