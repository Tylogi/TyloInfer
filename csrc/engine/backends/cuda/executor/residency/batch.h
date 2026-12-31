#pragma once

#include "engine/weights/moe/spec.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/experts/routes.h"
#include "engine/backends/cuda/executor/residency/mfe.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"

namespace tyloi::cuda {
class RouteReadback;
}

namespace tyloi::weights {

struct ExpertBatch::Impl {
    ~Impl();
    std::vector<tensor::Tensor> gate_up_weights;
    tensor::Tensor down_weight, ids;
    TqMoeBanks tq;
    std::shared_ptr<const MfeTensor> gate, up, gate_up, down;
    std::shared_ptr<const MfeTensor> cpu_gate, cpu_up, cpu_gate_up, cpu_down;
    std::shared_ptr<const tensor::DenseTensor> dense_gate, dense_up, dense_gate_up, dense_down;
    MoeRoutePlan route;
    std::optional<ExpertRows> indexed_rows;
    std::shared_ptr<cuda::RouteReadback> route_readback;
    bool split = false, sharded = false, ggml = false, indexed_images = false;
    bool prepared = false, readied = false;
    ops::MlpActivation activation = ops::MlpActivation::silu_gated;
    bool ungated = false;

    void start_route_readback();
    void prepare();
    void ready();
    void retire();
    std::shared_ptr<const MfeTensor> stage(const std::shared_ptr<const MfeTensor>& source, const char* label);

  private:
    bool resident_routes() const;
};

} // namespace tyloi::weights
