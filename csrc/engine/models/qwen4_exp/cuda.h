#pragma once

#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/models/qwen4_exp/ops.h"
#include "engine/models/qwen4_exp/state.h"
#include <memory>
#include <optional>
#include <vector>

namespace tyloi::models::qwen4_exp {
struct Qwen4DecodeGraph;
class Qwen4BatchDecodeGraph;
class Qwen4BatchDecodeGraph {
  public:
    struct Plan {
        std::vector<int> signature;
        std::vector<int64_t> capacities;
        std::vector<std::pair<Device, std::size_t>> growth;
        ::tyloi::cuda::RoutedGraphRequirements experts;
        std::unique_ptr<tyloi::ops::Qsa::Graph> attention;
        std::int64_t width = 1;
        bool rebuild = false, verification = false;
    };
    struct Output { Tensor logits, raw; };
    explicit Qwen4BatchDecodeGraph(Model&);
    ~Qwen4BatchDecodeGraph();
    tyloi::StepSequence<Plan> plan(std::vector<State*>, bool greedy,
        std::int64_t width = 1, bool verification = false);
    tyloi::StepSequence<Output> run(
        const std::vector<State*>&,
        const ::tyloi::Tensor& host_ids, bool greedy, const Plan&, bool prepared);
    BatchGrowth exit_growth() const;
    bool pause(State&);
    void release(State&);
    void clear();
    int64_t captures() const;
    int64_t replays() const;
  private:
    struct Impl;
    std::unique_ptr<Impl> graph_;
};

} // namespace tyloi::models::qwen4_exp
