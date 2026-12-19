#pragma once

#include "engine/models/session/snapshot.h"
#include "engine/state/kv/view.h"
#include "engine/models/state.h"
#include "engine/state/media.h"

#include <vector>

namespace tyloi::cuda::minicpmo45::text {
struct Model;

class State
    : public tyloi::models::State
{
public:
    explicit State(const Model&);
    bool belongs_to(const Model& model) const noexcept { return model_ == &model; }
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) noexcept = default;
    State& operator=(State&&) noexcept = default;

    void preallocate();
    void reset(int64_t batch);
    int64_t position() const noexcept { return cache_pos; }
    void advance(int64_t tokens) noexcept { cache_pos += tokens; }
    void set_position_delta(int64_t delta) noexcept { decode_position_delta = delta; }
    std::vector<std::pair<tyloi::Device, std::size_t>> preallocate_growth() const override;
    std::vector<std::pair<tyloi::Device, std::size_t>> growth(
        const tyloi::models::Input& input, const tyloi::models::ForwardOptions& options) const override;
    std::unique_ptr<tyloi::models::Restore> prepare_restore(
        const TextSessionState&, const tyloi::models::Mtp* predictor_model = nullptr) override;
    std::vector<::tyloi::Tensor> storage() const;
    std::vector<::tyloi::Tensor*> graph_state() { return {}; }
    TextSessionStateKind text_session_state_kind() const;
    bool supports_text_session_state() const;
    bool supports_paged_text_session_state() const;
    TextSessionState capture_text_session_state(const std::vector<int64_t>&) const;

    std::vector<tyloi::state::KvView> layers;
    ::tyloi::Tensor attention_mask;
    tyloi::cache::Media images;
    int64_t cache_pos = 0, decode_position_delta = 0, batch = 0;

private:
    struct Layout {
        int device;
        bool cpu, sliding;
        int64_t heads, head_dim, capacity;
        tyloi::state::KvQuantization quantization;
    };
    const Model* model_;
    std::vector<Layout> layout_;
};
} // namespace tyloi::cuda::minicpmo45::text
