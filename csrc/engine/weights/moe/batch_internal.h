#pragma once

#include "engine/weights/moe/batch.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/experts/routes.h"
#include "engine/weights/encoding/mfe.h"
#include "engine/weights/moe/prepare/projection.h"

namespace tyloi::weights {

struct GgmlRouteReadback;

struct ExpertBatch::Impl {
    ~Impl();
    std::vector<Tensor> gate_up_weights;
    Tensor down_weight, ids;
    TqMoeBanks tq;
    std::shared_ptr<const MfeTensor> gate, up, gate_up, down;
    std::shared_ptr<const MfeTensor> cpu_gate, cpu_up, cpu_gate_up, cpu_down;
    std::shared_ptr<const DenseTensor> dense_gate, dense_up, dense_gate_up, dense_down;
    MoeRoutePlan route;
    std::optional<ExpertRows> ggml_rows;
    std::shared_ptr<GgmlRouteReadback> ggml_readback;
    bool split = false, sharded = false, ggml = false, bundle_prefetched = false;
    bool prepared = false, readied = false;
    ops::MlpActivation activation = ops::MlpActivation::silu_gated;
    bool ungated = false;

    void start_route_readback();
    void prepare();
    void ready();
    void retire();
    std::shared_ptr<const MfeTensor> stage(const std::shared_ptr<const MfeTensor>& source,
                                           const char* label);
private:
    bool resident_ggml_routes() const;
    bool prefetch_bundle();
};

} // namespace tyloi::weights
