#pragma once

#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/models/qwen4_exp/ops.h"
#include "engine/models/qwen4_exp/state.h"
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace tyloi::models::qwen4_exp {
struct Qwen4DecodeGraph;
class Qwen4BatchDecodeGraph;
class Qwen4BatchDecodeGraph {
  public:
    struct Plan {
        std::vector<int> signature;
        std::vector<int64_t> capacities;
        std::vector<std::pair<tensor::Device, std::size_t>> growth;
        std::vector<std::pair<tensor::Device, std::size_t>> pinned_growth;
        ::tyloi::cuda::RoutedGraphRequirements experts;
        std::unique_ptr<tyloi::ops::Qsa::Graph> attention;
        ::tyloi::cuda::BatchTokenLayout tokens;
        bool rebuild = false, verification = false, retain_raw = false, target_taps = false;
        std::uint64_t replay_generation = 0;
    };
    using Output = ::tyloi::cuda::BatchGraphOutput;
    explicit Qwen4BatchDecodeGraph(Model&);
    ~Qwen4BatchDecodeGraph();
    tyloi::StepSequence<Plan> plan(std::vector<State*>, bool greedy, std::vector<std::int64_t> widths = {},
                                   bool retain_raw = false,
                                   std::span<const std::int64_t> maximum_verification_widths = {});
    tyloi::StepSequence<Output> run(const std::vector<State*>&, const tensor::Tensor& host_ids, bool greedy,
                                    const Plan&, bool prepared);
    bool refresh(Plan&, const std::vector<State*>&, bool greedy, bool retain_raw);
    void completed(Plan&);
    BatchGrowth exit_growth() const;
    bool pause(State&);
    bool pause_all();
    bool evict_cached();
    void release(State&);
    bool release_verification_workspace();
    void clear();
    int64_t captures() const;
    double capture_ms() const;
    int64_t replays() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> graph_;
};

} // namespace tyloi::models::qwen4_exp
