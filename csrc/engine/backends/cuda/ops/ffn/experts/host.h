#pragma once

#include "engine/backends/cuda/ops/projection/host_experts.h"
#include "engine/backends/cuda/executor/graph/routed.h"
#include "engine/backends/cuda/executor/residency/bank.h"

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <span>

namespace tyloi::ops {
enum class MlpActivation;
}

namespace tyloi::cuda {
enum class SwiGluExpression;
struct RoutedHostBuffers;
struct RoutedGraphStage;
struct RoutedGraphRequirements;

enum class HostExpertRounding { staged_f16, fused_f16 };

struct HostExpertActivation {
    ::tyloi::ops::MlpActivation kind;
    double limit;
    SwiGluExpression expression;
    HostExpertRounding rounding = HostExpertRounding::staged_f16;
    HostExpertProjectionMath projection = HostExpertProjectionMath::native;
};

// One host lane for every representation. Placement, admission and transfer
// remain with RoutedExpertCache and RoutedGraphStage; this owner only holds
// selected leases, arithmetic scratch and joined ExpertPool work.
class HostExpertMath : public RoutedHostWork {
  public:
    struct Plan {
        std::array<Tensor, 3> weights;
        std::array<HostExpertProjection, 3> projections;
        HostExpertActivation activation;
        std::size_t count = 0;
        int width = 0;
        bool shared_input = false;
        bool half_activation = false;
        std::size_t workspace_bytes(std::size_t rows, std::size_t routes) const;
    };

    static std::optional<Plan> plan(std::span<const Tensor> projections, ScalarType input,
                                    HostExpertActivation activation);
    static void graph_requirements(std::span<const Tensor> projections, Device device, std::int64_t rows,
                                   std::int64_t routes, std::size_t tiles, bool overlap,
                                   HostExpertActivation activation, RoutedGraphRequirements& result);
    static void attach(RoutedGraphStage&, DecodeWindow&, const DenseTensor&, HostExpertActivation);
    static void publish_routes(RoutedGraphStage&, const DenseTensor& ids, const DenseTensor* input,
                               const std::function<void()>& publish_indexed = {});
    static const RoutedHostBuffers* join(const RoutedGraphStage&, cudaStream_t);
    static void merge(const RoutedGraphStage&, DenseTensor& pairs);

    HostExpertMath(RoutedHostBuffers&, weights::RoutedBanks, Plan);
    ~HostExpertMath() override;
    HostExpertMath(const HostExpertMath&) = delete;
    HostExpertMath& operator=(const HostExpertMath&) = delete;

    std::size_t select(std::span<const std::int64_t> ids, std::vector<std::int64_t>& missing, std::size_t quota,
                       std::vector<std::vector<std::int64_t>>* slots = nullptr) override;
    void prepare_workspace() override;
    void run() override;
    DenseTensor prepare_input_export(const DenseTensor&) const override;
    void merge_pairs(DenseTensor&) const override;

  private:
    struct Impl;
    std::unique_ptr<Impl> data_;
};

} // namespace tyloi::cuda
