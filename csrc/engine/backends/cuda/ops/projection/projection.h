#pragma once
#include <functional>
#include <optional>

#include "quant_linear.h"
#include "engine/backends/cuda/ops/ffn/experts/moe.h"

namespace tyloi::cuda::ops {
tyloi::DenseTensor embedding(tyloi::DenseTensor ids, const ::tyloi::Tensor& weight);
tyloi::DenseTensor project(tyloi::DenseTensor input, const ::tyloi::Tensor& weight);
tyloi::DenseTensor project(tyloi::DenseTensor input, const ::tyloi::Tensor& weight, tyloi::DenseTensor ids);
tyloi::DenseTensor low_rank(tyloi::DenseTensor input, const ::tyloi::Tensor& output_a, const ::tyloi::Tensor& output_b,
                            int64_t groups, bool groupwise, bool profile);
tyloi::DenseTensor linear(tyloi::DenseTensor input, const ::tyloi::Tensor& weight, const tyloi::DenseTensor* bias);
tyloi::DenseTensor affine(tyloi::DenseTensor input, const ::tyloi::Tensor& weight, const tyloi::DenseTensor* bias);
std::vector<tyloi::DenseTensor> project_group(tyloi::DenseTensor input, std::span<const ::tyloi::Tensor> group);
bool grouped(std::span<const ::tyloi::Tensor> weights);
std::vector<tyloi::DenseTensor> project_group(tyloi::DenseTensor input, std::span<const ::tyloi::Tensor> weights,
                                              std::size_t prefix);
tyloi::DenseTensor sigmoid_project(tyloi::DenseTensor input, tyloi::DenseTensor gate, const ::tyloi::Tensor& weight);
tyloi::DenseTensor head_project(tyloi::DenseTensor input, const ::tyloi::Tensor& weight);
} // namespace tyloi::cuda::ops

struct TqMoeBanks;
namespace tyloi::weights {
struct ExpertRows;
}

namespace tyloi::cuda {

class Branches;
class RouteReadback;

// Indexed operators consume public image addresses and never manage residency.
bool supports_indexed_experts(const Tensor& weight, std::int64_t rows, std::int64_t routes);
bool supports_resident_expert_routes(std::span<const Tensor> gate_up, const Tensor& down, const DenseTensor& ids);
// A zero expert address produces zero in every corresponding router slot.
bool supports_indexed_expert_mask(const Tensor& weight, std::int64_t rows, std::int64_t routes);
DenseTensor project_indexed_experts(const Tensor& weight, const DenseTensor& addresses, const weights::ExpertRows& rows,
                                    const DenseTensor& input);

struct ExpertPrefillOperator {
    std::size_t decoded_bytes = 0;
    std::function<DenseTensor(std::int64_t, const DenseTensor&, const DenseTensor&)> project;
    std::function<bool(std::span<const DenseTensor>, std::span<const std::int64_t>, const weights::ExpertRows&,
                       std::size_t, const DenseTensor&, DenseTensor&, bool)>
        routed;
    std::function<std::size_t(std::size_t, ScalarType, std::int64_t)> scratch;
    std::function<std::optional<std::size_t>(std::size_t, ScalarType)> grouped_scratch;
    std::function<ScalarType(ScalarType)> output_type;
    ScalarType result_type(ScalarType input) const { return output_type ? output_type(input) : input; }
    std::size_t scratch_bytes(std::size_t rows, ScalarType type, std::int64_t request_rows = 0) const {
        return scratch ? scratch(rows, type, request_rows) : decoded_bytes;
    }
};
ExpertPrefillOperator expert_prefill_operator(const Tensor& weight, Device device);

// Bound resources and options must outlive this object; drain before resetting them.
class Projector {
  public:
    struct Options {
        bool peer_first = true;
        bool reduce_to_primary = true;
        bool fp16_reduce = true;
        bool grouped = true;
        bool parallel = true;
        bool nvq_fusion = true;
        MoeOptions moe;
    };

    Projector(CudaProfiler& profiler, KlMmqState& mmq, TqExec& tq, Branches& branches, Collectives& collectives,
              MfeScratch& mfe_scratch, MoeScratchCache& moe_scratch, const Options& options, int primary,
              const bool& serial, const bool& projection_major, bool independent)
        : profiler_(profiler), mmq_(mmq), tq_(tq), branches_(branches), collectives_(collectives),
          mfe_scratch_(mfe_scratch), moe_scratch_(moe_scratch), options_(options), primary_(primary), serial_(serial),
          projection_major_(projection_major), independent_(independent) {}

    int primary_device() const { return primary_; }
    QuantLinearGroup group(std::span<const ::tyloi::Tensor> weights) const;
    bool grouped(std::span<const ::tyloi::Tensor> weights) const;
    MoeScratchCache& moe_scratch() const { return moe_scratch_; }

    ::tyloi::DenseTensor run(const ::tyloi::Tensor& weight, ::tyloi::DenseTensor input) const;
    ::tyloi::DenseTensor run(const ::tyloi::Tensor& weight, ::tyloi::DenseTensor input, ::tyloi::DenseTensor ids) const;
    ::tyloi::DenseTensor run(const ::tyloi::Tensor& weight, ::tyloi::DenseTensor input,
                             const MoeRoutePlan& route) const;
    ::tyloi::DenseTensor run(const ::tyloi::Tensor& weight, ::tyloi::DenseTensor input,
                             const weights::ExpertRows& rows) const;
    // A model may replace only TQ group arithmetic, inside the original mixed
    // projection branch. Ownership, dense branches and join ordering stay here.
    using TqGroupNumeric = std::vector<DenseTensor> (*)(const DenseTensor&, std::span<const Tensor>, std::size_t);
    std::vector<::tyloi::DenseTensor> run(std::span<const ::tyloi::Tensor> weights, ::tyloi::DenseTensor input,
                                          size_t prefix = 1, TqGroupNumeric tq_numeric = nullptr) const;
    std::vector<::tyloi::DenseTensor> run(const QuantLinearGroup& group, ::tyloi::DenseTensor input) const;
    ::tyloi::DenseTensor gated(const ::tyloi::Tensor& weight, ::tyloi::DenseTensor input, ::tyloi::DenseTensor gate,
                               InputGateMode mode) const;
    ::tyloi::DenseTensor groupwise(const ::tyloi::Tensor& weight, ::tyloi::DenseTensor input, int64_t groups) const;
    ::tyloi::DenseTensor low_rank(::tyloi::DenseTensor attention, const ::tyloi::Tensor& output_a,
                                  const ::tyloi::Tensor& output_b, int64_t groups, bool groupwise, bool profile) const;
    ::tyloi::DenseTensor swiglu(const QuantLinearGroup& group, ::tyloi::DenseTensor input) const;
    ::tyloi::DenseTensor geglu(const QuantLinearGroup& group, ::tyloi::DenseTensor input) const;
    std::vector<::tyloi::DenseTensor> grouped(const std::vector<::tyloi::Tensor>& projections,
                                              ::tyloi::DenseTensor input) const;

    ::tyloi::DenseTensor run(const ::tyloi::MfeTensor& weight, ::tyloi::DenseTensor input, const MoeRoutePlan& route,
                             bool prequantized = false, int epilogue = 0) const;
    ::tyloi::DenseTensor glu(const ::tyloi::MfeTensor& weight, ::tyloi::DenseTensor input, const MoeRoutePlan& route,
                             bool gelu) const;
    ::tyloi::DenseTensor gated(const ::tyloi::MfeTensor& weight, ::tyloi::DenseTensor input, const MoeRoutePlan& route,
                               bool gelu) const;
    ::tyloi::DenseTensor clamped(const ::tyloi::MfeTensor& weight, ::tyloi::DenseTensor input,
                                 const MoeRoutePlan& route, double limit) const;
    ::tyloi::DenseTensor run(const TqMoeBanks& banks, ::tyloi::DenseTensor input, ::tyloi::DenseTensor ids,
                             ::tyloi::DenseTensor weights, float swiglu_limit = 0, std::int64_t row_offset = 0,
                             std::int64_t row_total = 0, bool independent = false, bool prefill = false,
                             RouteReadback* route_readback = nullptr,
                             ::tyloi::ops::ExpertIndexedDown indexed_down = nullptr,
                             ::tyloi::ops::ExpertIndexedShort indexed_short = nullptr,
                             bool stage_indexed_jobs = false) const;

  private:
    CudaProfiler& profiler_;
    KlMmqState& mmq_;
    TqExec& tq_;
    Branches& branches_;
    Collectives& collectives_;
    MfeScratch& mfe_scratch_;
    MoeScratchCache& moe_scratch_;
    Options options_;
    int primary_;
    const bool& serial_;
    const bool& projection_major_;
    bool independent_;

    ::tyloi::DenseTensor sharded(const ::tyloi::ShardedTensor& weight, ::tyloi::DenseTensor input,
                                 MfqOptional<::tyloi::DenseTensor> gate, InputGateMode mode) const;
};

::tyloi::DenseTensor embed(const ::tyloi::Tensor& weight, ::tyloi::DenseTensor ids, Collectives& copies,
                           CudaProfiler& profiler, int device);
::tyloi::DenseTensor logits(const ::tyloi::Tensor& weight, ::tyloi::DenseTensor hidden, const Projector& project,
                            CudaProfiler& profiler, double softcap);

} // namespace tyloi::cuda
