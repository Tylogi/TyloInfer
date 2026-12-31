#pragma once

#include "engine/tensor/tensor.h"
#include <coroutine>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi {

namespace tensor {
class Tensor;
}

enum class StepState { waiting, advanced, complete };

/** Report graph allocation, input readiness and synthetic startup boundaries. */
enum class GraphPhase {
    admit,
    snapshot,
    prepare,
    ready,
    before_discovery,
    before_validation,
    before_recording,
    installed,
    warmup,
    target,
    settle
};

struct GraphRequest {
    // A constructor preserves the vector's ownership when GCC lowers co_yield.
    explicit GraphRequest(GraphPhase phase, bool* prepared = nullptr,
                          std::vector<std::pair<tensor::Device, std::size_t>> growth = {}, bool measured = false,
                          std::vector<std::pair<tensor::Device, std::size_t>> pinned_growth = {})
        : phase(phase), prepared(prepared), growth(std::move(growth)), measured(measured),
          pinned_growth(std::move(pinned_growth)) {}

    GraphPhase phase;
    bool* prepared;
    // On installation this describes only temporary work outside replay.
    std::vector<std::pair<tensor::Device, std::size_t>> growth;
    bool measured;
    // Subset of CPU growth charged to each accelerator's host-pinning quota.
    std::vector<std::pair<tensor::Device, std::size_t>> pinned_growth;
};

/** Describe the lifetime of one numerical prefill layer's working set. */
struct LayerEvent {
    enum class Phase { begin, clear, end };
    enum class Mode { tiled, packed, single };
    Phase phase;
    Mode mode = Mode::tiled;
    std::int64_t index = -1;
};

/** Request a workspace loan or detach its final output before the next visible quantum. */
struct Workspace {
    /** Describe a numerical tile whose admitted row count is written before resuming. */
    struct Tile {
        /** Total rows available in this numerical span. */
        std::int64_t tokens = 0;
        /** Temporary workspace required per admitted row. */
        std::size_t row_bytes = 0;
        /** Coroutine-owned output slot, valid until the next resume. */
        std::int64_t* compute = nullptr;
    };
    /** Positive bytes begin a loan; zero bytes finish the current loan. */
    std::size_t bytes = 0;
    /** Owning output slot to detach on finish; valid until the sequence resumes. */
    tensor::Tensor* output = nullptr;
    /** Optional tiled allocation geometry; bytes then describes fixed live storage. */
    std::optional<Tile> tile = std::nullopt;
    /** Additional output that shares the loan and must detach before its return. */
    tensor::Tensor* extra = nullptr;
};

template <class T> struct StepResult {
    StepState state = StepState::complete;
    std::optional<T> value;
    std::optional<Workspace> workspace;
    std::optional<GraphRequest> graph = std::nullopt;
    std::optional<LayerEvent> layer = std::nullopt;
    explicit operator bool() const { return state != StepState::complete; }
};

// A resume performs one bounded quantum. Values and progress are independent:
// waiting publishes nothing, while preparation can advance without a value.
template <class T> class StepSequence {
  public:
    struct promise_type {
        StepResult<T> step;
        std::exception_ptr error;
        StepSequence get_return_object() {
            return StepSequence{std::coroutine_handle<promise_type>::from_promise(*this)};
        }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        std::suspend_always yield_value(T value) {
            step = {StepState::advanced, std::move(value)};
            return {};
        }
        std::suspend_always yield_value(StepState state) {
            step = {state, {}};
            return {};
        }
        std::suspend_always yield_value(Workspace workspace) {
            step = {StepState::advanced, {}, workspace};
            return {};
        }
        std::suspend_always yield_value(GraphPhase phase) {
            step = {StepState::advanced, {}, {}, GraphRequest{phase}};
            return {};
        }
        std::suspend_always yield_value(GraphRequest request) {
            step = {StepState::advanced, {}, {}, std::move(request)};
            return {};
        }
        std::suspend_always yield_value(LayerEvent event) {
            step = {StepState::advanced, {}, {}, {}, event};
            return {};
        }
        std::suspend_always yield_value(StepResult<T> value) {
            step = std::move(value);
            return {};
        }
        void return_void() noexcept {}
        void unhandled_exception() noexcept { error = std::current_exception(); }
    };
    StepSequence() = default;
    explicit StepSequence(std::coroutine_handle<promise_type> handle) : handle_(handle) {}
    StepSequence(StepSequence&& other) noexcept : handle_(std::exchange(other.handle_, {})) {}
    StepSequence& operator=(StepSequence&& other) noexcept {
        if (this != &other) {
            if (handle_)
                handle_.destroy();
            handle_ = std::exchange(other.handle_, {});
        }
        return *this;
    }
    ~StepSequence() {
        if (handle_)
            handle_.destroy();
    }
    StepResult<T> next() {
        if (!handle_ || handle_.done())
            return {};
        auto& promise = handle_.promise();
        promise.step = {};
        handle_.resume();
        if (promise.error)
            std::rethrow_exception(promise.error);
        return std::move(promise.step);
    }

  private:
    std::coroutine_handle<promise_type> handle_;
};

// Offline callers consume the same model steps synchronously.
template <class T> T finish_steps(StepSequence<T> sequence) {
    std::optional<T> result;
    while (auto step = sequence.next())
        if (step.workspace || step.graph || step.layer)
            throw std::logic_error("resource requests require an execution owner");
        else if (step.value)
            result = std::move(step.value);
    return std::move(result.value());
}

} // namespace tyloi
