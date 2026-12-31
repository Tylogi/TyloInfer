#pragma once

#include "engine/models/state.h"
#include "engine/state/media.h"
#include "engine/models/session/snapshot.h"
#include "engine/models/session/size.h"

#include <memory>
#include <vector>

namespace tyloi::models {
struct Mtp;
}
namespace tyloi::cuda::deepseek_v41_runtime {
struct SharedState;
}

namespace tyloi::cuda::deepseek_v41 {

struct Model;

// One request: the cross-layer shared scratch (with per-layer states), the
// logical cache position and the speculative journal. The model record owns
// weights only; everything mutable lives here.
class State : public tyloi::models::State {
  public:
    explicit State(Model& model);
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) = delete;
    State& operator=(State&&) = delete;
    ~State() override;
    bool belongs_to(const Model& model) const noexcept { return &model_ == &model; }

    void preallocate() override {}
    // This family allocates its request cache during reset or forward.
    std::vector<std::pair<tensor::Device, std::size_t>> preallocate_growth() const override { return {}; }
    void reset(std::int64_t batch) override;
    std::vector<std::pair<tensor::Device, std::size_t>> reset_growth(std::int64_t batch) const override;
    void allocate();
    std::vector<std::pair<tensor::Device, std::size_t>> allocation_growth() const;
    std::vector<std::pair<tensor::Device, std::size_t>>
    ced_growth(std::int64_t position, std::int64_t tokens, std::int64_t first_layer, std::int64_t last_layer) const;
    std::vector<std::pair<tensor::Device, std::size_t>> growth(const tyloi::models::Input& input,
                                                               const tyloi::models::ForwardOptions&) const override;
    std::int64_t position() const noexcept override { return cache_pos; }
    void advance(std::int64_t tokens) noexcept override { cache_pos += tokens; }
    void set_position_delta(std::int64_t delta) noexcept override { decode_position_delta = delta; }
    tyloi::cache::Media images;
    void set_image_mask(tensor::Tensor mask);
    void begin_forward(bool capture_raw_hidden);
    std::vector<tensor::Tensor> storage() const override;
    std::vector<tensor::Tensor*> graph_state() override { return {}; }

    bool supports_text_session_state() const override;
    bool supports_paged_text_session_state() const override;
    TextSessionStateKind text_session_state_kind() const;
    TextSessionState capture_text_session_state(const std::vector<std::int64_t>& tokens) const;
    std::unique_ptr<tyloi::models::Restore> prepare_restore(const TextSessionState&,
                                                            const tyloi::models::Mtp* = nullptr) override;

    // Speculative suffix journal; the block records hold the checkpoints.
    void begin_speculative_suffix(std::int64_t draft_tokens) override;
    void commit_speculative() override;
    void rollback_speculative(std::int64_t accepted) override;

    std::unique_ptr<deepseek_v41_runtime::SharedState> shared;
    std::int64_t cache_pos = 0;
    std::int64_t decode_position_delta = 0;
    std::int64_t batch = 0;
    std::int64_t speculative_start = -1;
    std::int64_t speculative_confirmed = 0;
    bool speculative_suffix_forward = false;

  private:
    friend tyloi::models::SnapshotSize snapshot_size(const State&, const tyloi::models::Mtp*);
    Model& model_;
};

tyloi::models::SnapshotSize snapshot_size(const State&, const tyloi::models::Mtp*);

} // namespace tyloi::cuda::deepseek_v41
