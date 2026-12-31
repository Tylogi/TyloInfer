#pragma once

#include "engine/models/session/snapshot.h"
#include "engine/models/state.h"
#include "engine/state/kv/view.h"
#include "engine/state/recurrent/state.h"
#include "engine/state/media.h"
#include "engine/state/kv/paged.h"
#include "engine/models/common/linear.h"

#include <cstdint>
#include <algorithm>
#include <memory>
#include <variant>
#include <vector>

namespace tyloi::models::qwen35 {

inline std::int64_t kv_capacity_for(bool sliding, std::int64_t capacity, std::int64_t end,
                                    std::int64_t requested) noexcept {
    return sliding || requested <= 0 ? capacity : std::max(end, requested);
}

struct Model;
struct DecodeGraphs;
class Batch;

// Linear attention keeps the projected rows until a speculative pass has
// either been committed or replayed from its confirmed prefix.
struct LinearState {
    tyloi::state::Recurrent mixer;
    ::tyloi::models::LinearInputs projected;
    std::int64_t speculative_ffn_batches = 0;
    std::int64_t speculative_projection_batches = 0;
};

using LayerState = std::variant<tyloi::state::KvView, LinearState>;

struct FullLayout {
    std::int64_t kv_heads = 0;
    std::int64_t head_dim = 0;
    bool sliding = false;
    tensor::ScalarType dtype = tensor::kFloat16;
    tyloi::state::KvQuantization quantization;
    std::int64_t capacity = 0;
};

struct LinearLayout {
    std::int64_t key_heads = 0;
    std::int64_t key_dim = 0;
    std::int64_t value_heads = 0;
    std::int64_t value_dim = 0;
    std::int64_t conv_kernel = 0;
};

struct Layout {
    tensor::Device device;
    std::variant<FullLayout, LinearLayout> attention;
};

class State : public tyloi::models::State {
  public:
    struct Restore {
        ~Restore();
        Restore() = default;
        Restore(const Restore&) = delete;
        Restore& operator=(const Restore&) = delete;
        Restore(Restore&&) noexcept;
        Restore& operator=(Restore&&) = delete;
        std::vector<LayerState> layers;
        tyloi::state::PagedKv::Sequence pages;
        tyloi::state::PagedKv* pool = nullptr;
        std::int64_t cache_pos = 0;
        std::int64_t decode_position_delta = 0;
    };

    State(const Model& model, bool transposed);
    ~State() override;
    State(const State&) = delete;
    State& operator=(const State&) = delete;

    void preallocate() override;
    std::vector<std::pair<tensor::Device, std::size_t>> preallocate_growth() const override;
    std::vector<std::pair<tensor::Device, std::size_t>> growth(const tyloi::models::Input&,
                                                               const tyloi::models::ForwardOptions&) const override;
    engine::PrefillWorkspaceBytes prefill_workspace_bytes(std::int64_t tokens) const override;
    std::vector<std::pair<tensor::Device, std::size_t>> growth_for(std::int64_t batch, std::int64_t tokens,
                                                                   const tyloi::models::ForwardOptions&) const;
    void reset(std::int64_t new_batch) override;
    void release_graphs() noexcept override;
    tyloi::engine::Metrics metrics() const override;
    std::string session_cache_key() const override;
    std::int64_t position() const noexcept override { return cache_pos; }
    void advance(std::int64_t tokens) noexcept override { cache_pos += tokens; }
    void set_position_delta(std::int64_t delta) noexcept override { decode_position_delta = delta; }
    void commit_speculative() override;
    void rollback_speculative(std::int64_t accepted) override;
#if TYLOINFER_HAS_CUDA
    StepSequence<bool> rollback_steps(std::int64_t accepted) override;
#endif
    bool speculating() const noexcept override { return speculative_start >= 0; }
    std::int64_t confirmed_prefix() const noexcept override { return speculative_confirmed; }
    void finish_speculative(bool accept_all);
    std::int64_t rewind(std::int64_t accepted_suffix, bool initial = false);
    void abort_speculative() noexcept;
    bool retains_partial_prefix(std::int64_t accepted) const noexcept override {
        return speculative_start >= 0 && accepted >= 0 &&
               speculative_start + speculative_confirmed + accepted <= cache_pos;
    }

    // A batch borrows one shared physical pool; this State owns its Sequence.
    void bind_pages(tyloi::state::PagedKv& pool);
    void prepare_pages(std::int64_t end);

    std::vector<tensor::Tensor*> graph_state() override;
    std::vector<tensor::Tensor> storage() const override;

    TextSessionStateKind text_session_state_kind() const;
    bool supports_text_session_state() const override;
    bool supports_paged_text_session_state() const override;
    bool supports_host_text_session_state() const noexcept override;
    TextSessionState capture_host_text_session_state(const std::vector<std::int64_t>& tokens) const override;
    TextSessionState capture_text_session_state(const std::vector<std::int64_t>& tokens) const override;
    std::unique_ptr<tyloi::models::Restore>
    prepare_restore(const TextSessionState& state, const tyloi::models::Mtp* predictor_model = nullptr) override;
    Restore prepare(const TextSessionState& state) const;
    void stage(Restore& restore, const TextSessionState& state) const;
    void publish(Restore&& restore) noexcept;

    const std::vector<Layout>& layout() const noexcept { return layout_; }
    bool transposed() const noexcept { return transposed_; }
    bool belongs_to(const Model& model) const noexcept { return owner_ == &model; }

    tyloi::cache::Media images;
    std::shared_ptr<DecodeGraphs> decode_graphs;
    std::vector<LayerState> layers;
    std::int64_t cache_pos = 0;
    std::int64_t decode_position_delta = 0;
    std::int64_t speculative_start = -1;
    std::int64_t speculative_confirmed = 0;
    std::int64_t batch = 0;

  private:
    friend class Batch;
    TextSessionState capture_session(const std::vector<std::int64_t>& tokens, bool host) const;
    std::vector<std::pair<tensor::Device, std::size_t>>
    growth_for(std::int64_t batch, std::int64_t tokens, const tyloi::models::Input&,
               const tyloi::models::ForwardOptions&, tyloi::state::PagedKv::Requirements* shared_pages = nullptr) const;
    const Model* owner_;
    std::vector<Layout> layout_;
    std::int64_t max_position_embeddings_;
    bool transposed_;
    tyloi::state::PagedKv* paged_kv_ = nullptr;
    tyloi::state::PagedKv::Sequence pages_;
    tyloi::state::PagedKv::ViewBinding page_views_;
};

} // namespace tyloi::models::qwen35
