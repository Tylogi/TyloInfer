#pragma once

#include "engine/executor.h"
#include "engine/ops/ops.h"
#include "engine/requests/sampling.h"
#include "engine/models/input.h"
#include "engine/generation/sequence.h"
#include "engine/residency.h"
#include <memory>
#include <optional>

namespace tyloi::models {
class CausalModel;
class State;
struct Info;
} // namespace tyloi::models

namespace tyloi::engine {
class Budget;

models::DecodeOptions model_graph_policy(const models::Info& info, bool enabled);

/** Coordinate graph phases and synthetic warmup resources in the runtime. */
class Capture {
  public:
    /** Borrow resource owners that outlive this coordinator and its numerical jobs. */
    Capture(Executor& executor, Residency& weights, Budget& budget, tensor::Device device,
            std::optional<std::size_t> dense_replay_growth = std::nullopt);
    /** Restore any remaining warmup policy after the caller retires its job. */
    ~Capture();
    /** Apply one model-reported graph boundary. */
    void step(GraphRequest request, bool needs_routed_restore = false,
              std::optional<std::size_t>* deferred_workspace = nullptr);
    /** Release warmup allocations and restore the prior cache policy. */
    void finish();
    /** Drain both resource owners, propagating the first failure. */
    void drain();

  private:
    Executor& executor_;
    Residency& weights_;
    Budget& budget_;
    tensor::Device device_;
    std::optional<std::size_t> dense_replay_growth_;
    std::unique_ptr<Residency::Warmup> warmup_;
    bool target_ = false;
};

/** Drive model-owned decode phases and return no value when ordinary forward is needed. */
std::optional<models::Decoded> decode(const models::CausalModel& model, models::State& state, Executor& executor,
                                      Residency& weights, Budget& budget, const models::ForwardOptions& options,
                                      models::Input input, models::DecodeOptions decode_options,
                                      std::optional<std::size_t> dense_replay_growth = std::nullopt,
                                      std::optional<std::size_t>* deferred_routed_restore = nullptr);
/** Drive optional model warmup phases within the execution owner. */
void warmup(const models::CausalModel& model, models::State& state, Executor& executor, Residency& weights,
            Budget& budget, tensor::Device device, models::DecodeOptions options);

std::int64_t decode_bucket(std::int64_t planned_len, std::int64_t context_capacity);

class Decode {
  public:
    Decode(std::int64_t capacity, tensor::Device device, std::unique_ptr<Executor::Graph> graph);
    void ensure_storage(std::int64_t vocabulary);
    void initialize_inputs(const tensor::Tensor& pending, std::int64_t position, tensor::Tensor& random_host);
    void upload_random(const tensor::Tensor& random_host);
    void capture_next(tensor::Tensor next);
    bool matches(std::int64_t planned, const SamplingParams& sampling, bool greedy,
                 std::span<const tensor::Tensor> owners) const;
    void set_key(std::int64_t planned, const SamplingParams& sampling, bool greedy);
    void invalidate();

    tensor::Device device;
    tensor::Tensor static_input, static_pos, static_len, static_step;
    tensor::Tensor generated, random, counts, static_next;
    std::unique_ptr<Executor::Graph> graph;
    std::int64_t generated_capacity;
    std::uint64_t captures = 0, reuses = 0;

  private:
    std::int64_t planned_len = 0;
    double temperature_ = 0, top_p_ = 1, presence_ = 0, frequency_ = 0, repetition_ = 1;
    std::int32_t top_k_ = 0;
    bool greedy_ = false, valid_ = false;
};
} // namespace tyloi::engine
