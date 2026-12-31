#pragma once
#include <functional>
#include <optional>

#include "quant_linear.h"
#include "engine/backends/cuda/ops/ffn/experts/moe.h"

namespace tyloi::cuda::ops {
tensor::DenseTensor embedding(tensor::DenseTensor ids, const tensor::Tensor& weight);
tensor::DenseTensor project(tensor::DenseTensor input, const tensor::Tensor& weight);
tensor::DenseTensor project(tensor::DenseTensor input, const tensor::Tensor& weight, tensor::DenseTensor ids);
tensor::DenseTensor low_rank(tensor::DenseTensor input, const tensor::Tensor& output_a, const tensor::Tensor& output_b,
                             int64_t groups, bool groupwise, bool profile);
tensor::DenseTensor linear(tensor::DenseTensor input, const tensor::Tensor& weight, const tensor::DenseTensor* bias);
tensor::DenseTensor affine(tensor::DenseTensor input, const tensor::Tensor& weight, const tensor::DenseTensor* bias);
std::vector<tensor::DenseTensor> project_group(tensor::DenseTensor input, std::span<const tensor::Tensor> group);
bool grouped(std::span<const tensor::Tensor> weights);
std::vector<tensor::DenseTensor> project_group(tensor::DenseTensor input, std::span<const tensor::Tensor> weights,
                                               std::size_t prefix);
tensor::DenseTensor sigmoid_project(tensor::DenseTensor input, tensor::DenseTensor gate, const tensor::Tensor& weight);
tensor::DenseTensor head_project(tensor::DenseTensor input, const tensor::Tensor& weight);
} // namespace tyloi::cuda::ops

struct TqMoeBanks;
namespace tyloi::weights {
struct ExpertRows;
}

namespace tyloi::cuda {

class Branches;
class RouteReadback;

// Indexed operators consume public image addresses and never manage residency.
bool supports_indexed_experts(const tensor::Tensor& weight, std::int64_t rows, std::int64_t routes);
bool supports_resident_expert_routes(std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down,
                                     const tensor::DenseTensor& ids);
// A zero expert address produces zero in every corresponding router slot.
bool supports_indexed_expert_mask(const tensor::Tensor& weight, std::int64_t rows, std::int64_t routes);
tensor::DenseTensor project_indexed_experts(const tensor::Tensor& weight, const tensor::DenseTensor& addresses,
                                            const weights::ExpertRows& rows, const tensor::DenseTensor& input);

struct ExpertPrefillOperator {
    std::size_t decoded_bytes = 0;
    std::function<tensor::DenseTensor(std::int64_t, const tensor::DenseTensor&, const tensor::DenseTensor&)> project;
    std::function<bool(std::span<const tensor::DenseTensor>, std::span<const std::int64_t>, const weights::ExpertRows&,
                       std::size_t, const tensor::DenseTensor&, tensor::DenseTensor&, bool)>
        routed;
    std::function<std::size_t(std::size_t, tensor::ScalarType, std::int64_t)> scratch;
    std::function<std::optional<std::size_t>(std::size_t, tensor::ScalarType)> grouped_scratch;
    std::function<tensor::ScalarType(tensor::ScalarType)> output_type;
    tensor::ScalarType result_type(tensor::ScalarType input) const { return output_type ? output_type(input) : input; }
    std::size_t scratch_bytes(std::size_t rows, tensor::ScalarType type, std::int64_t request_rows = 0) const {
        return scratch ? scratch(rows, type, request_rows) : decoded_bytes;
    }
};
ExpertPrefillOperator expert_prefill_operator(const tensor::Tensor& weight, tensor::Device device);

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
    QuantLinearGroup group(std::span<const tensor::Tensor> weights) const;
    bool grouped(std::span<const tensor::Tensor> weights) const;
    MoeScratchCache& moe_scratch() const { return moe_scratch_; }

    tensor::DenseTensor run(const tensor::Tensor& weight, tensor::DenseTensor input) const;
    tensor::DenseTensor run(const tensor::Tensor& weight, tensor::DenseTensor input, tensor::DenseTensor ids) const;
    tensor::DenseTensor run(const tensor::Tensor& weight, tensor::DenseTensor input, const MoeRoutePlan& route) const;
    tensor::DenseTensor run(const tensor::Tensor& weight, tensor::DenseTensor input,
                            const weights::ExpertRows& rows) const;
    // A model may replace only TQ group arithmetic, inside the original mixed
    // projection branch. Ownership, dense branches and join ordering stay here.
    using TqGroupNumeric = std::vector<tensor::DenseTensor> (*)(const tensor::DenseTensor&,
                                                                std::span<const tensor::Tensor>, std::size_t);
    std::vector<tensor::DenseTensor> run(std::span<const tensor::Tensor> weights, tensor::DenseTensor input,
                                         size_t prefix = 1, TqGroupNumeric tq_numeric = nullptr) const;
    std::vector<tensor::DenseTensor> run(const QuantLinearGroup& group, tensor::DenseTensor input) const;
    tensor::DenseTensor gated(const tensor::Tensor& weight, tensor::DenseTensor input, tensor::DenseTensor gate,
                              InputGateMode mode) const;
    tensor::DenseTensor groupwise(const tensor::Tensor& weight, tensor::DenseTensor input, int64_t groups) const;
    tensor::DenseTensor low_rank(tensor::DenseTensor attention, const tensor::Tensor& output_a,
                                 const tensor::Tensor& output_b, int64_t groups, bool groupwise, bool profile) const;
    tensor::DenseTensor swiglu(const QuantLinearGroup& group, tensor::DenseTensor input) const;
    tensor::DenseTensor geglu(const QuantLinearGroup& group, tensor::DenseTensor input) const;
    std::vector<tensor::DenseTensor> grouped(const std::vector<tensor::Tensor>& projections,
                                             tensor::DenseTensor input) const;

    tensor::DenseTensor run(const ::tyloi::MfeTensor& weight, tensor::DenseTensor input, const MoeRoutePlan& route,
                            bool prequantized = false, int epilogue = 0) const;
    tensor::DenseTensor glu(const ::tyloi::MfeTensor& weight, tensor::DenseTensor input, const MoeRoutePlan& route,
                            bool gelu) const;
    tensor::DenseTensor gated(const ::tyloi::MfeTensor& weight, tensor::DenseTensor input, const MoeRoutePlan& route,
                              bool gelu) const;
    tensor::DenseTensor clamped(const ::tyloi::MfeTensor& weight, tensor::DenseTensor input, const MoeRoutePlan& route,
                                double limit) const;
    tensor::DenseTensor run(const TqMoeBanks& banks, tensor::DenseTensor input, tensor::DenseTensor ids,
                            tensor::DenseTensor weights, float swiglu_limit = 0, std::int64_t row_offset = 0,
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

    tensor::DenseTensor sharded(const ::tyloi::weights::ShardedTensor& weight, tensor::DenseTensor input,
                                MfqOptional<tensor::DenseTensor> gate, InputGateMode mode) const;
};

tensor::DenseTensor embed(const tensor::Tensor& weight, tensor::DenseTensor ids, Collectives& copies,
                          CudaProfiler& profiler, int device);
tensor::DenseTensor logits(const tensor::Tensor& weight, tensor::DenseTensor hidden, const Projector& project,
                           CudaProfiler& profiler, double softcap);

} // namespace tyloi::cuda
