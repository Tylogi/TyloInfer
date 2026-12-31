#pragma once

#include "engine/tensor/tensor.h"

#include <cstdint>

namespace tyloi::state {

struct RecurrentView {
    tensor::Tensor& convolution;
    tensor::Tensor& recurrent;
    bool transposed;
    tensor::Tensor& decode_workspace;
};

class Recurrent {
  public:
    struct State {
        tensor::Tensor convolution, recurrent;
        bool transposed = true;

        bool defined() const noexcept { return convolution.defined() && recurrent.defined(); }
    };

    struct Checkpoint {
        const State& state;
        std::int64_t start, confirmed, tokens;
    };

    Recurrent() = default;
    Recurrent(Recurrent&&) noexcept = default;
    Recurrent& operator=(Recurrent&&) noexcept = default;
    Recurrent(const Recurrent&) = delete;
    Recurrent& operator=(const Recurrent&) = delete;

    State& view() noexcept { return state_; }
    const State& view() const noexcept { return state_; }
    tensor::Tensor& decode_workspace() noexcept { return decode_workspace_; }
    const tensor::Tensor& decode_workspace() const noexcept { return decode_workspace_; }
    RecurrentView decode_view() noexcept {
        return {state_.convolution, state_.recurrent, state_.transposed, decode_workspace_};
    }
    bool defined() const noexcept { return state_.defined(); }
    bool pending() const noexcept { return start_ >= 0; }

    void reset(int64_t batch);
    static State clone(const State& source);
    State snapshot() const;
    void restore(const State& snapshot);
    void begin(int64_t start, int64_t confirmed, int64_t tokens);
    // Prepared values must remain unchanged while the live state advances.
    void begin(int64_t start, int64_t confirmed, int64_t tokens, State checkpoint);
    // The state reference remains valid until commit, restore, reset or a new begin.
    Checkpoint checkpoint() const;
    // Keep the checkpoint until replay succeeds, so abort can undo a failed replay.
    int64_t rewind(int64_t position, bool recurrence_unchanged = false);
    void abort();
    void commit() noexcept;

  private:
    void copy(const State& source);

    State state_, saved_;
    tensor::Tensor decode_workspace_;
    int64_t start_ = -1;
    int64_t confirmed_ = 0;
    int64_t tokens_ = 0;
};

} // namespace tyloi::state
