#include "engine/backends/cuda/executor/residency/batch.h"
#include "engine/error.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/profile.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/tensor/encoding/formats.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/image_provider.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/weights/moe/spec.h"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <utility>

namespace tyloi::weights {
namespace {

std::shared_ptr<const MfeTensor> mfe(const tensor::Tensor& weight) {
    return std::dynamic_pointer_cast<const MfeTensor>(weight.implementation());
}

std::shared_ptr<const MfeTensor> cpu_expert(const std::shared_ptr<const MfeTensor>& weight) {
    return weight && !weight->cached_source && weight->device().is_cpu() ? weight : nullptr;
}

} // namespace

ExpertBatch::ExpertBatch(std::span<const tensor::Tensor> banks, const tensor::Tensor& down, const tensor::Tensor& ids,
                         std::int64_t row_offset, std::int64_t row_total, ops::MlpActivation activation, bool prefill)
    : impl_(std::make_unique<Impl>()) {
    if ((banks.size() != 1 && banks.size() != 2) || !down || !ids || ids.dim() != 2 ||
        !ids.representation<tensor::DenseTensor>() || !ids.is_cuda() ||
        (ids.scalar_type() != tensor::kInt32 && ids.scalar_type() != tensor::kInt64) || !ids.is_contiguous() ||
        ids.size(0) <= 0 || ids.size(1) <= 0 || ids.size(0) > INT_MAX / ids.size(1))
        throw std::invalid_argument("invalid selected expert banks or route IDs");
    if (row_offset < 0 || row_total <= 0 || row_offset > row_total || ids.size(0) > row_total - row_offset)
        throw std::invalid_argument("invalid packed MoE route row coordinates");
    const bool ungated = activation == ops::MlpActivation::relu_squared && banks.size() == 1;
    validate_expert_geometry(banks, down, ungated);

    auto& b = *impl_;
    b.gate_up_weights.assign(banks.begin(), banks.end());
    b.down_weight = down;
    b.ids = ids;
    b.activation = activation;
    b.ungated = ungated;
    b.split = banks.size() == 2;
    if (b.split) {
        b.gate = mfe(banks[0]);
        b.up = mfe(banks[1]);
        b.dense_gate = std::dynamic_pointer_cast<const tensor::DenseTensor>(banks[0].implementation());
        b.dense_up = std::dynamic_pointer_cast<const tensor::DenseTensor>(banks[1].implementation());
        b.tq = tq_banks(banks[0], banks[1], down);
    } else {
        if (ungated) {
            b.up = mfe(banks[0]);
            b.dense_up = std::dynamic_pointer_cast<const tensor::DenseTensor>(banks[0].implementation());
            b.tq = tq_banks({}, banks[0], down);
        } else {
            b.gate_up = mfe(banks[0]);
            b.dense_gate_up = std::dynamic_pointer_cast<const tensor::DenseTensor>(banks[0].implementation());
            b.tq = tq_banks({}, {}, down);
        }
    }
    b.down = mfe(down);
    b.dense_down = std::dynamic_pointer_cast<const tensor::DenseTensor>(down.implementation());
    b.cpu_gate = cpu_expert(b.gate);
    b.cpu_up = cpu_expert(b.up);
    b.cpu_gate_up = cpu_expert(b.gate_up);
    b.cpu_down = cpu_expert(b.down);
    b.sharded = !b.split && expert_parallel(banks[0], down);
    b.ggml = down.representation<GgmlExpertBank>() &&
             std::all_of(banks.begin(), banks.end(),
                         [](const tensor::Tensor& bank) { return bank.representation<GgmlExpertBank>() != nullptr; });
    const bool fused_tq = b.split && b.tq.gate && b.tq.up && b.tq.down && activation == ops::MlpActivation::silu_gated;
    const auto image_projection = [&](const tensor::Tensor& bank) {
        return expert_images(bank, ids.device()) &&
               (fused_tq || cuda::supports_indexed_experts(bank, ids.size(0), ids.size(1)) ||
                bool(cuda::expert_prefill_operator(bank, ids.device()).project));
    };
    const bool image_projections = image_projection(down) && std::all_of(banks.begin(), banks.end(), image_projection);
    // The fused operator consumes route IDs directly. Other image-backed
    // projections also build a shared grouped row plan from the same IDs.
    const bool ungated_tq = ungated && b.tq.up && b.tq.down && !b.tq.gate;
    b.indexed_images = image_projections && !fused_tq;
    if (b.indexed_images && !ungated_tq)
        b.tq = {};
    if (b.ggml && row_total > INT_MAX)
        throw std::invalid_argument("GGML route sample row count exceeds the route history limit");
    for (const auto& bank : banks)
        if (!b.indexed_images)
            if ((bank.representation<GgmlExpertBank>() != nullptr) != b.ggml ||
                (b.ggml && (bank.device() != ids.device() || down.device() != ids.device())))
                throw std::invalid_argument("GGUF routed banks must share an encoding family and route device");
    const bool tq_routed = bool(b.tq.gate || b.tq.up || b.tq.down);
    if (!b.indexed_images && !b.ggml &&
        ((tq_routed && (b.ungated ? (b.split || b.tq.gate || !b.tq.up || !b.tq.down)
                                  : (!b.split || !b.tq.gate || !b.tq.up || !b.tq.down))) ||
         (!tq_routed && b.split && !((b.gate && b.up && b.down) || (b.dense_gate && b.dense_up && b.dense_down))) ||
         (!tq_routed && !b.split &&
          (b.ungated ? !((b.up && b.down) || (b.dense_up && b.dense_down))
                     : !((b.gate_up && b.down) || (b.dense_gate_up && b.dense_down))))))
        throw std::invalid_argument("unsupported selected expert bank representations");

    for (const auto& weight : {b.dense_gate, b.dense_up, b.dense_gate_up, b.dense_down}) {
        if (weight && (!weight->is_contiguous() || weight->device() != ids.device() ||
                       (weight->scalar_type() != tensor::kFloat16 && weight->scalar_type() != tensor::kBFloat16 &&
                        weight->scalar_type() != tensor::kFloat32)))
            throw std::invalid_argument("dense expert banks must be contiguous CUDA F16/BF16/F32 on the route device");
    }
    // Indexed projections accept native narrow or wide IDs. Legacy route
    // plans retain their required narrow representation at this boundary.
    MfqCudaGuard guard(ids.device().index);
    if (!b.indexed_images && b.ids.scalar_type() != tensor::kInt32)
        b.ids = tensor::Tensor{b.ids.dense().to(tensor::kInt32)};
    auto& executor = cuda::Executor::current();
    if (!tq_routed && !b.indexed_images) {
        b.route = executor.profiler().measure("moe.route_map", [&] {
            return build_moe_route_plan(b.ids.dense(), static_cast<int>(banks[0].size(0)),
                                        prefill && bool(b.down && b.down->cached_source));
        });
    }
    b.route.row_offset = row_offset;
    b.route.row_total = row_total;
    b.route.prefill = prefill;
    if (!cuda::Executor::current_ffn().batch_serial) {
        if (b.indexed_images || (image_projections && b.tq.slices.empty()))
            b.start_route_readback();
        if (!b.indexed_images)
            b.prepare();
    }
}

ExpertBatch::~ExpertBatch() = default;
ExpertBatch::ExpertBatch(ExpertBatch&&) noexcept = default;
ExpertBatch& ExpertBatch::operator=(ExpertBatch&&) noexcept = default;

ExpertBatch::Impl::~Impl() {
    if (route_readback)
        route_readback->drain();
}

bool ExpertBatch::Impl::resident_routes() const {
    return cuda::supports_resident_expert_routes(gate_up_weights, down_weight, ids.dense());
}

void ExpertBatch::Impl::start_route_readback() {
    if (route.prefill || !cuda::Executor::current().options().ffn.delayed_readback || resident_routes() ||
        cuda::DecodeWindow::recording())
        return;
    const auto& source = ids.dense();
    const cuda::DeviceGuard guard(source.device().index);
    const auto stream = cuda::current_stream(source.device().index);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone)
        return;

    try {
        route_readback = cuda::Executor::current().route_readbacks().acquire(stream);
        route_readback->submit(source, true);
    } catch (const engine::ResourceExhausted&) {
        if (route_readback)
            route_readback->drain();
        route_readback.reset();
    }
}

void ExpertBatch::Impl::prepare() {
    if (prepared)
        return;
    if (indexed_images) {
        if (route_readback) {
            route_readback->wait();
            const ExpertRouteStage stage{route_readback->host_ids(), route_readback->host_indices(ids.numel())};
            route_readback->begin_use();
            indexed_rows = group_expert_rows(ids.dense(), down_weight.size(0), false, &stage);
            route_readback->record_use();
        } else {
            indexed_rows = group_expert_rows(ids.dense(), down_weight.size(0), resident_routes());
        }
    }
    prepared = true;
}

void ExpertBatch::Impl::ready() {
    if (readied)
        return;
    prepare();
    readied = true;
}

void ExpertBatch::Impl::retire() {
    if (indexed_rows && indexed_rows->host_ids.defined()) {
        observe_expert_routes(gate_up_weights, down_weight, ids.device(), indexed_rows->host_ids,
                              static_cast<int>(route.row_offset), static_cast<int>(route.row_total), route.prefill, 0,
                              1);
    }
}

std::shared_ptr<const MfeTensor> ExpertBatch::Impl::stage(const std::shared_ptr<const MfeTensor>& source,
                                                          const char* label) {
    (void)source;
    (void)label;
    throw std::runtime_error("MFE CPU staging requires a compatibility build");
}

} // namespace tyloi::weights
