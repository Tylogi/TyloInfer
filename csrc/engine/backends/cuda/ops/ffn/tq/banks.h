#pragma once

#include "engine/backends/cuda/executor/residency/tq/routed.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "backend.h"
#include "engine/ops/ops.h"
#include "engine/weights/layout/placement.h"

#include <cstdint>
#include <functional>
#include <memory>

struct CudaProfiler;
class TqExec;
namespace tyloi::cuda {
class DecodeWindow;
struct RoutedGraphRequirements;
class RouteReadback;
} // namespace tyloi::cuda

bool tq_graph_supports_tokens(std::int64_t tokens) noexcept;

// Three ordinary [experts, rows, columns] TQ tensors. Expert ID selects a row
// range; each row retains its own bit width, scale and encoded data.
struct TqMoeBanks {
    using PreparedGraph = std::function<tyloi::tensor::DenseTensor()>;
    static constexpr std::int64_t resident_view_rows = 8;
    std::shared_ptr<const tyloi::TqBank> gate, up, down;
    std::vector<tyloi::weights::TensorParallelSlice> slices;

    void graph_requirements(tyloi::tensor::Device device, std::int64_t rows, std::int64_t routes, std::size_t tiles,
                            ::tyloi::cuda::RoutedGraphRequirements& result) const;

    PreparedGraph prepare_graph(TqExec&, const tyloi::tensor::DenseTensor& input, const tyloi::tensor::DenseTensor& ids,
                                const tyloi::tensor::DenseTensor& weights, float limit, ::tyloi::cuda::DecodeWindow&,
                                std::int64_t row_offset, std::int64_t row_total, bool prefill,
                                ::tyloi::ops::ExpertFixed fixed = nullptr) const;

    tyloi::tensor::DenseTensor forward(TqExec&, tyloi::tensor::DenseTensor input, tyloi::tensor::DenseTensor ids,
                                       tyloi::tensor::DenseTensor weights, float swiglu_limit = 0,
                                       CudaProfiler* profiler = nullptr, std::int64_t expert_begin = 0,
                                       std::int64_t expert_end = -1, std::int64_t row_offset = 0,
                                       std::int64_t row_total = 0, bool independent = false, bool prefill = false,
                                       ::tyloi::cuda::RouteReadback* route_readback = nullptr,
                                       ::tyloi::ops::ExpertIndexedDown indexed_down = nullptr,
                                       ::tyloi::ops::ExpertIndexedShort indexed_short = nullptr,
                                       bool stage_indexed_jobs = false) const;
};

TqMoeBanks tq_banks(tyloi::tensor::Tensor gate, tyloi::tensor::Tensor up, tyloi::tensor::Tensor down);
