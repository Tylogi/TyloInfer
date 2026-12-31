#pragma once

#include "engine/models/session/snapshot.h"
#include "engine/models/state.h"
#include <cstdint>
#include <map>
#include <vector>

namespace tyloi::cuda::glm_dsa {
using DenseTensor = tensor::DenseTensor;
struct Model;

struct LayerState {
    tensor::DenseTensor kv_cache, index_cache;
};
struct Selection {
    tensor::DenseTensor topk_indices;
    int64_t dense_prefix_rows = 0;
};

class State : public tyloi::models::State {
  public:
    explicit State(const Model&);
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) noexcept = default;
    State& operator=(State&&) noexcept = default;
    void reset(int64_t batch);
    int64_t position() const noexcept { return cache_pos; }
    void advance(int64_t tokens) noexcept { cache_pos += tokens; }
    void set_position_delta(int64_t delta) noexcept { decode_position_delta = delta; }
    void preallocate() {}
    // This family allocates its request cache during reset or forward.
    std::vector<std::pair<tensor::Device, std::size_t>> preallocate_growth() const override { return {}; }
    // Plans ordinary forward allocations; other execution paths plan separately.
    std::vector<std::pair<tensor::Device, std::size_t>>
    growth(const tyloi::models::Input& input, const tyloi::models::ForwardOptions& options) const override;
    std::vector<tensor::Tensor> storage() const;
    std::vector<tensor::Tensor*> graph_state() { return {}; }
    TextSessionStateKind text_session_state_kind() const;
    bool supports_text_session_state() const;
    bool supports_paged_text_session_state() const { return false; }
    TextSessionState capture_text_session_state(const std::vector<int64_t>&) const;
    void restore_text_session_state(const TextSessionState&);
    std::unique_ptr<tyloi::models::Restore>
    prepare_restore(const TextSessionState&, const tyloi::models::Mtp* predictor_model = nullptr) override;

    std::vector<LayerState> layers;
    std::map<int, Selection> selections;
    int64_t cache_pos = 0, decode_position_delta = 0, batch = 0;

  private:
    class SessionRestore;
    const Model* model_;
    struct Layout {
        int device;
        bool full_indexer;
        int64_t capacity, index_head_dim, index_topk;
    };
    std::vector<Layout> layout_;
};
} // namespace tyloi::cuda::glm_dsa
