#pragma once

#include "engine/tensor/tensor.h"
#include "engine/metrics.h"
#include "engine/generation/sequence.h"
#include "engine/generation/prefill/budget.h"
#include "engine/state/session/live.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct TextSessionState;
struct MtpSessionState;

namespace tyloi::models {

class CausalModel;
struct ForwardOptions;
struct Input;
struct Mtp;

class Restore {
  public:
    virtual ~Restore() = default;
    // Backing allocated by stage, grouped by device.
    virtual std::vector<std::pair<tensor::Device, std::size_t>> growth() const { return {}; }
    virtual void stage() = 0;
    // Roots of the staged candidate; submit before draining and publishing.
    virtual std::vector<tensor::Tensor> storage() const = 0;
    virtual tensor::Tensor target_hidden() const { return {}; }
    // Publish only after staged copies have completed.
    virtual void publish() noexcept = 0;
};

class MtpState {
  public:
    explicit MtpState(const Mtp& model) : model_(&model) {}
    virtual ~MtpState() = default;
    MtpState(const MtpState&) = delete;
    MtpState& operator=(const MtpState&) = delete;
    bool belongs_to(const Mtp& model) const noexcept { return model_ == &model; }
    virtual std::int64_t position() const noexcept = 0;
    // Retained lazy state roots to submit before releasing the execution scope.
    virtual std::vector<tensor::Tensor> storage() const { return {}; }
    virtual void release_graphs() noexcept {}
    virtual std::unique_ptr<Restore> prepare_restore(const ::MtpSessionState& snapshot);

  private:
    const Mtp* model_;
};

class State {
  protected:
    State() = default;
    explicit State(const CausalModel& owner) : owner_(&owner) {}

  public:
    bool belongs_to(const CausalModel& model) const noexcept { return owner_ == &model; }
    State(State&&) noexcept = default;
    State& operator=(State&&) noexcept = default;
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    virtual ~State() = default;
    virtual tyloi::engine::Metrics metrics() const { return {}; }
    std::unique_ptr<MtpState> predictor;
    // Models whose predictor reads target-owned state bind those views here.
    virtual std::unique_ptr<MtpState> make_predictor(const Mtp&);
    std::optional<state::LiveSession> live_session;
    virtual void preallocate() = 0;
    virtual std::vector<std::pair<tensor::Device, std::size_t>> preallocate_growth() const {
        throw std::logic_error("state preallocation planning is not implemented");
    }
    // Additional allocations performed by reset itself, before forward growth.
    virtual std::vector<std::pair<tensor::Device, std::size_t>> reset_growth(std::int64_t) const { return {}; }
    virtual void reset(std::int64_t batch) = 0;
    // Retire graphs owned by this request; externally owned graphs are retired by their owner.
    virtual void release_graphs() {}
    virtual std::vector<std::pair<tensor::Device, std::size_t>> graph_exit_growth() const { return {}; }
    virtual std::optional<std::size_t> verification_workspace_bytes(tensor::Device, std::int64_t) const {
        return std::nullopt;
    }
    virtual std::int64_t position() const noexcept = 0;
    virtual void advance(std::int64_t tokens) noexcept = 0;
    virtual void set_position_delta(std::int64_t delta) noexcept = 0;
    // Additional backing for this input after reset(batch), including replacements and verification checkpoints.
    // Suffix setup, Graph preparation and session copies plan at their own allocation boundaries.
    virtual std::vector<std::pair<tensor::Device, std::size_t>> growth(const Input&, const ForwardOptions&) const {
        throw std::logic_error("state allocation planning is not implemented");
    }
    virtual engine::PrefillWorkspaceBytes prefill_workspace_bytes(std::int64_t) const { return {}; }
    virtual void begin_speculative_suffix(std::int64_t) {
        throw std::logic_error("speculative suffix is not supported");
    }
    virtual bool speculating() const noexcept { return false; }
    virtual bool tree_pending() const noexcept { return false; }
    virtual void resolve_tree(int) { throw std::logic_error("tree verification is unsupported"); }
    virtual std::int64_t confirmed_prefix() const noexcept { return 0; }
    virtual void commit_speculative() { throw std::logic_error("speculative transactions are not supported"); }
    virtual void rollback_speculative(std::int64_t) {
        throw std::logic_error("speculative transactions are not supported");
    }
    // Finish the rollback and report whether a graph was initialized.
    virtual StepSequence<bool> rollback_steps(std::int64_t accepted) {
        rollback_speculative(accepted);
        co_yield false;
    }
    virtual bool retains_partial_prefix(std::int64_t) const noexcept { return false; }
    // Owners keep storage alive; deduplicate using backing identity, not object identity.
    virtual std::vector<tensor::Tensor> storage() const = 0;
    // Borrow writable objects from this state; their lifetime remains tied to it.
    virtual std::vector<tensor::Tensor*> graph_state() = 0;
    virtual bool supports_text_session_state() const = 0;
    virtual bool supports_paged_text_session_state() const = 0;
    virtual std::string session_cache_key() const { return {}; }
    // The complete checkpoint can be retained on the host and restored in place.
    virtual bool supports_host_text_session_state() const noexcept { return false; }
    virtual ::TextSessionState capture_host_text_session_state(const std::vector<std::int64_t>& tokens) const;
    virtual ::TextSessionState capture_text_session_state(const std::vector<std::int64_t>& tokens) const;
    // Preparation validates without submitting copies; the candidate owns staged backing.
    // This State outlives the transaction.
    virtual std::unique_ptr<Restore> prepare_restore(const ::TextSessionState& snapshot,
                                                     const Mtp* predictor_model = nullptr);

  private:
    const CausalModel* owner_ = nullptr;
};

template <class T, class Base, class Owner> T* state_if(Base* value, const Owner& owner) noexcept {
    auto* state = dynamic_cast<T*>(value);
    return state && state->belongs_to(owner) ? state : nullptr;
}

template <class T, class Base, class Owner> T& checked_state(Base* value, const Owner& owner) {
    if (auto* state = state_if<T>(value, owner))
        return *state;
    throw std::invalid_argument("state type or model instance does not match");
}

template <class T, class Base, class Owner> T& checked_state(Base& value, const Owner& owner) {
    return checked_state<T>(&value, owner);
}

template <class T, class Base, class Owner> const T& checked_state(const Base& value, const Owner& owner) {
    return checked_state<const T>(&value, owner);
}

} // namespace tyloi::models
