#include "engine/plugins/qwen4/bridge.h"
#include "plugins/cuda/qwen4/indexed.h"
#include "engine/plugins/qwen4/model.h"
#include "engine/plugins/cuda.h"
#include "engine/plugins/qwen4/prefill_adapter.h"
#include "plugins/cuda/qwen4/repeat.h"
#include "plugins/cuda/qwen4/router.h"
#include "plugins/cuda/qwen4/residual.h"
#include "plugins/cuda/qwen4/gate_up.h"
#include "plugins/cuda/qwen4/down.h"
#include "plugins/cuda/qwen4/fixed.h"
#include "plugins/cuda/qwen4/topk.h"
#include "plugins/cuda/qwen4/tail.h"
#include "plugins/cuda/qwen4/gdn.h"
#include "plugins/cuda/qwen4/mmq_prepare.h"
#include "engine/backends/cuda/ops/gguf/prefill_fusion.h"
#include "engine/backends/cuda/kernels/recurrent/gdn/raw.h"
#include "engine/backends/cuda/kernels/projection/tq/ops.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/backends/cuda/ops/gguf/residual.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/kernels/projection/gguf/residual/residual.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/kernels/projection/dense.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/tensor/backend.h"

#include <limits>
#include <stdexcept>

namespace tyloi::optimizations::qwen4 {
namespace {
bool router_input_supported(const Tensor& input, const Tensor& weight, std::int64_t projection_rows) {
    return input && weight && input.device().is_cuda() && input.device() == weight.device() && input.dim() == 2 &&
           weight.dim() == 2 && input.size(0) >= 1 && input.size(0) <= 8 &&
           (projection_rows <= 0 || input.size(0) <= projection_rows) && input.size(1) == weight.size(1) &&
           input.size(1) >= 1 && weight.size(0) >= 1 && weight.size(0) <= std::numeric_limits<int>::max() &&
           weight.size(1) <= std::numeric_limits<int>::max() &&
           (input.scalar_type() == kFloat16 || input.scalar_type() == kFloat32) && weight.scalar_type() == kFloat32 &&
           input.representation<DenseTensor>() && weight.representation<DenseTensor>() &&
           input.dense().is_contiguous() && weight.dense().is_contiguous();
}

template <class RoutingInput> RoutingInput project_router(const Tensor& input, const Tensor& weight) {
    const MfqCudaGuard guard(input.device());
    const bool half_input = input.scalar_type() == kFloat16;
    auto source = half_input ? input : ops::empty({input.size(0), input.size(1)}, input.options().dtype(kFloat16));
    auto output = ops::empty({input.size(0), weight.size(0)}, input.options().dtype(kFloat32));
    const auto stream = mfq_get_current_cuda_stream(input.dense().get_device());
    for (const auto& value : {input, source, weight, output})
        mfq_cuda_record_stream(value.dense(), stream);
    router_projection_cuda(input.dense().data_ptr(), half_input, half_input ? nullptr : source.dense().data_ptr(),
                           weight.dense().data_ptr<float>(), output.dense().data_ptr<float>(), int(input.size(0)),
                           weight.size(0), input.size(1), stream.stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    if (auto* window = cuda::DecodeWindow::recording())
        window->mark_current("router_projection_end");
    return {std::move(source), std::move(output)};
}

bool activation_mix(const GgmlQuantizedTensor& up, const DenseTensor& down, const DenseTensor& injection,
                    const DenseTensor& normalized, std::int64_t streams, DenseTensor& mixed, DenseTensor& gate) {
    const auto rank = up.neuron_len, tokens = down.numel() / rank, hidden = up.out / streams;
    if (up.type != GGML_TYPE_Q8_0 || rank < 32 || rank % 32 || rank > std::numeric_limits<int>::max() || tokens < 1 ||
        tokens > 32 || (tokens > 8 && (tokens % 4 || rank / 32 * 4 >= 64)) ||
        rank > std::numeric_limits<int>::max() / tokens || (tokens > 4 && rank / 32 >= 64) ||
        (streams != 1 && streams != 2 && streams != 4))
        return false;
    const auto image = cuda::gguf::canonical_packed(up);
    const auto stream = mfq_get_current_cuda_stream(down.get_device());
    auto shape = normalized.sizes().vec();
    shape.back() = hidden;
    mixed = cuda::empty(shape, normalized.options());
    gate = cuda::empty_like(injection);
    for (const auto& value : {image, down, injection, normalized, mixed, gate})
        mfq_cuda_record_stream(value, stream);
    // Short windows share the activation tile with the projection.
    if (tokens <= 3 &&
        residual_activate_mix_q8_cuda(image.data_ptr(), up.row_bytes, int(hidden), int(rank), int(streams), int(tokens),
                                      down.data_ptr<float>(), injection.data_ptr<float>(), normalized.data_ptr<float>(),
                                      mixed.data_ptr<float>(), gate.data_ptr<float>(), stream.stream())) {
        TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
        return true;
    }
    auto activation = cuda::empty({std::int64_t(tokens * cuda::gguf::q8_row_bytes(rank))}, up.packed.options());
    mfq_cuda_record_stream(activation, stream);
    cuda::gguf::prepare_residual_activation(down.data_ptr<float>(), injection.data_ptr<float>(), tokens, rank, streams,
                                            activation.data_ptr(), gate.data_ptr<float>(), stream.stream());
    if (!residual_mix_q8_cuda(image.data_ptr(), up.row_bytes, int(hidden), int(rank), int(streams), int(tokens),
                              activation.data_ptr(), normalized.data_ptr<float>(), mixed.data_ptr<float>(),
                              stream.stream()))
        return false;
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

ops::ResidualResult prepare_residual(const ops::ResidualWeights& weights, std::int64_t streams, double eps,
                                     const Tensor& input, const Tensor& branch, const Tensor& prior_gate) {
    // Wide prefill uses Core from the first guard, before constructing views.
    if (input.dim() < 1 || input.size(-1) < 1 || input.numel() / input.size(-1) > 32)
        return {};
    const auto* down = weights.down.representation<GgmlQuantizedTensor>();
    const auto* up = weights.up.representation<GgmlQuantizedTensor>();
    const auto* injection = weights.injection.representation<GgmlQuantizedTensor>();
    if (!down || !up || !injection || up->type != GGML_TYPE_Q8_0 || !input.representation<DenseTensor>() ||
        !weights.norm.representation<DenseTensor>())
        return {};
    if (input.scalar_type() == kFloat16 && input.is_contiguous() && input.device().is_cuda() &&
        residual_half_available()) {
        const auto width = input.size(-1), tokens = input.numel() / width;
        if (tokens < 1 || tokens > 32 || (streams != 1 && streams != 2 && streams != 4) || width % streams ||
            down->neuron_len != width || up->out != width || up->neuron_len != down->out ||
            injection->neuron_len != width || injection->out != streams || down->out < 32 || down->out % 32 ||
            width > std::numeric_limits<int>::max() || down->out > std::numeric_limits<int>::max() / tokens)
            return {};
        for (const auto* w : {down, up, injection})
            if (w->packed.device() != input.device() || cuda::gguf::original_input(*w))
                return {};
        if (bool(branch) != bool(prior_gate))
            return {};
        if (branch && (branch.scalar_type() != kFloat16 || prior_gate.scalar_type() != kFloat16))
            return {};
        const MfqCudaGuard guard(input.device());
        DenseTensor updated = input.dense(), normalized;
        if (branch) {
            auto prepared = mfq_qwen4_exp::gated_residual_post_norm(branch.dense(), input.dense(), prior_gate.dense(),
                                                                    weights.norm.dense(), streams, eps);
            updated = std::move(prepared[0]);
            normalized = std::move(prepared[1]);
        } else
            normalized = mfq_qwen4_exp::grouped_rms_norm(input.dense(), weights.norm.dense(), width / streams, eps);
        auto projected = cuda::gguf::project_group({*down, *injection}, normalized);
        if (tokens > 8 || (tokens > 1 && down->out / 32 >= 64)) {
            auto low = mfq_qwen4_exp::gated_residual_bottleneck(projected[0], streams);
            auto inject = mfq_qwen4_exp::gated_residual_injection(projected[1], streams);
            auto mixing = cuda::gguf::project_group({*up}, low).front();
            auto mixed = mfq_qwen4_exp::gated_residual_mix(mixing, normalized, streams);
            return {Tensor{std::move(mixed)}, Tensor{std::move(updated)}, Tensor{std::move(inject)}};
        }
        auto shape = normalized.sizes().vec();
        shape.back() /= streams;
        auto mixed = cuda::empty(shape, normalized.options()), gate = cuda::empty_like(projected[1]);
        const auto image = cuda::gguf::canonical_packed(*up);
        const auto stream = mfq_get_current_cuda_stream(input.dense().get_device());
        for (const auto& value : {projected[0], projected[1], normalized, image, mixed, gate})
            mfq_cuda_record_stream(value, stream);
        if (!residual_activate_mix_q8_half_cuda(image.data_ptr(), up->row_bytes, int(width / streams), int(down->out),
                                                int(streams), int(tokens), projected[0].data_ptr(),
                                                projected[1].data_ptr(), normalized.data_ptr(), mixed.data_ptr(),
                                                gate.data_ptr(), stream.stream()))
            return {};
        TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
        return {Tensor{std::move(mixed)}, Tensor{std::move(updated)}, Tensor{std::move(gate)}};
    }
    auto result = cuda::gguf::gated_residual_pre(input.dense(), weights.norm.dense(), *down, *up, *injection, streams,
                                                 eps, branch.defined() ? branch.dense() : DenseTensor{},
                                                 prior_gate.defined() ? prior_gate.dense() : DenseTensor{},
                                                 activation_mix, 32, residual_prepare_input_cuda);
    if (result.size() != 3)
        return {};
    return {Tensor{std::move(result[0])}, Tensor{std::move(result[1])}, Tensor{std::move(result[2])}};
}

ops::ResidualResult prepare_final_residual(const ops::ResidualWeights& weights, std::int64_t streams, double eps,
                                           const Tensor& input, const Tensor& branch, const Tensor& prior_gate) {
    if (branch || prior_gate || weights.injection || !residual_finalize_available() ||
        !input.representation<DenseTensor>() || !input.is_contiguous() || !input.device().is_cuda() ||
        input.scalar_type() != kFloat32 || input.dim() < 1 || input.size(-1) < 1 ||
        (streams != 1 && streams != 2 && streams != 4))
        return {};
    const auto width = input.size(-1), tokens = input.numel() / width, hidden = width / streams;
    const auto* down = weights.down.representation<GgmlQuantizedTensor>();
    const auto* up = weights.up.representation<GgmlQuantizedTensor>();
    if (tokens < 1 || tokens > 2 || width % streams || hidden % 32 || width > std::numeric_limits<int>::max() ||
        !down || !up || down->neuron_len != width || up->out != width || up->neuron_len != down->out ||
        down->out < 32 || down->out % 32 || down->out > std::numeric_limits<int>::max() / tokens ||
        up->type != GGML_TYPE_Q8_0 || !weights.norm.representation<DenseTensor>() ||
        weights.norm.scalar_type() != kFloat32 || weights.norm.numel() != width ||
        weights.norm.device() != input.device() || !weights.norm.is_contiguous())
        return {};
    for (const auto* weight : {down, up})
        if (weight->packed.device() != input.device() || cuda::gguf::original_input(*weight))
            return {};
    const std::vector<GgmlQuantizedTensor> projections{*down};
    if (cuda::gguf::m1_aligned(projections, tokens) || cuda::gguf::position_major_q8(*down, tokens))
        return {};
    const MfqCudaGuard guard(input.device());
    const auto stream = mfq_get_current_cuda_stream(input.dense().get_device());
    auto normalized = cuda::empty_like(input.dense());
    auto packet = cuda::empty({std::int64_t(tokens * cuda::gguf::q8_row_bytes(width))}, input.options().dtype(kUInt8));
    for (const auto& value : {input.dense(), weights.norm.dense(), normalized, packet})
        mfq_cuda_record_stream(value, stream);
    if (!residual_prepare_input_cuda(input.dense().data_ptr<float>(), nullptr, false, nullptr, false,
                                     weights.norm.dense().data_ptr<float>(), tokens, hidden, streams, float(eps),
                                     nullptr, normalized.data_ptr<float>(), packet.data_ptr(), stream.stream()))
        return {};
    cuda::gguf::ProjectionInput prepared;
    prepared.native = packet;
    prepared.shape = normalized.sizes().vec();
    prepared.tokens = tokens;
    prepared.dtype = kFloat32;
    auto projected = cuda::gguf::project_input(prepared, projections).front();
    auto shape = input.dense().sizes().vec();
    shape.back() = hidden;
    auto mixed = cuda::empty(shape, input.options());
    const auto image = cuda::gguf::canonical_packed(*up);
    for (const auto& value : {projected, normalized, mixed, image})
        mfq_cuda_record_stream(value, stream);
    if (!residual_finalize_q8_cuda(image.data_ptr(), up->row_bytes, int(hidden), int(down->out), int(streams),
                                   int(tokens), projected.data_ptr<float>(), normalized.data_ptr<float>(),
                                   mixed.data_ptr<float>(), stream.stream()))
        return {};
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return {Tensor{std::move(mixed)}, input, Tensor{DenseTensor{}}};
}

ops::ResidualResult prepare_tq_residual(const ops::ResidualWeights& weights, std::int64_t streams, double eps,
                                        const Tensor& input, const Tensor& branch, const Tensor& prior) {
    const auto* option = cuda::env_lookup("TYLOINFER_QWEN4_TQ_GR");
    const auto direct = cuda::options::gr_dense_bf16_direct();
    if ((option && option[0] == '0') || (direct && !*direct) ||
        !cuda::Executor::current().residual_options().fused_activation || streams != 4 ||
        !input.representation<DenseTensor>() || !input.device().is_cuda() || input.dim() < 1 ||
        input.size(-1) != 8192 || input.numel() != 8192 || input.scalar_type() != kFloat32 || !input.is_contiguous() ||
        bool(branch) != bool(prior))
        return {};
    for (const auto* value : {&weights.norm, &weights.down, &weights.up, &weights.injection})
        if (!value->representation<DenseTensor>() || value->device() != input.device() || !value->is_contiguous())
            return {};
    const auto matrix = [](const Tensor& tensor, int rows, int columns) {
        return tensor.dim() == 2 && tensor.size(0) == rows && tensor.size(1) == columns &&
               tensor.scalar_type() == kBFloat16;
    };
    if (weights.norm.dim() != 1 || weights.norm.numel() != 8192 || weights.norm.scalar_type() != kFloat32 ||
        !matrix(weights.down, 256, 8192) || !matrix(weights.up, 8192, 256) || !matrix(weights.injection, 4, 8192))
        return {};
    if (branch) {
        for (const auto* value : {&branch, &prior})
            if (!value->representation<DenseTensor>() || value->device() != input.device() || !value->is_contiguous() ||
                value->dim() != input.dim())
                return {};
        auto expected = input.dense().sizes().vec();
        expected.back() = 2048;
        if (branch.dense().sizes().vec() != expected ||
            (branch.scalar_type() != kFloat16 && branch.scalar_type() != kFloat32))
            return {};
        expected.back() = 4;
        if (prior.dense().sizes().vec() != expected || prior.scalar_type() != kFloat32)
            return {};
    }
    const MfqCudaGuard guard(input.device());
    const auto stream = mfq_get_current_cuda_stream(input.dense().get_device());
    auto updated = branch ? cuda::empty_like(input.dense()) : input.dense();
    auto normalized = cuda::empty_like(input.dense());
    for (const auto& value : {input, branch, prior, weights.norm, weights.down, weights.up, weights.injection})
        if (value)
            mfq_cuda_record_stream(value.dense(), stream);
    for (const auto& value : {updated, normalized})
        mfq_cuda_record_stream(value, stream);
    if (!tq_residual_input_cuda(input.dense().data_ptr<float>(), branch ? branch.dense().data_ptr() : nullptr,
                                branch && branch.scalar_type() == kFloat16,
                                prior ? prior.dense().data_ptr<float>() : nullptr,
                                weights.norm.dense().data_ptr<float>(), 1, 2048, 4, float(eps),
                                updated.data_ptr<float>(), normalized.data_ptr<float>(), stream.stream()))
        return {};
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    std::vector<DenseTensor> projected;
    const auto* down_option = cuda::env_lookup("TYLOINFER_QWEN4_TQ_GR_DOWN");
    if ((!down_option || down_option[0] != '0') && tq_gr_down_available()) {
        auto shape = normalized.sizes().vec();
        shape.back() = 256;
        auto down = cuda::empty(shape, normalized.options());
        shape.back() = 4;
        auto injection = cuda::empty(shape, normalized.options());
        for (const auto& value : {normalized, weights.down.dense(), weights.injection.dense(), down, injection})
            mfq_cuda_record_stream(value, stream);
        if (tq_gr_down_cuda(normalized.data_ptr<float>(), weights.down.dense().data_ptr(),
                            weights.injection.dense().data_ptr(), down.data_ptr<float>(), injection.data_ptr<float>(),
                            stream.stream()))
            projected = {std::move(down), std::move(injection)};
        TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (projected.empty())
        projected =
            try_gr_bf16_down_injection_cuda(normalized, weights.down.dense(), weights.injection.dense(), streams);
    if (projected.size() != 2)
        return {};
    DenseTensor mixed;
    const auto* up_option = cuda::env_lookup("TYLOINFER_QWEN4_TQ_GR_UP");
    if ((!up_option || up_option[0] != '0') && tq_gr_up_available()) {
        auto shape = normalized.sizes().vec();
        shape.back() = 2048;
        mixed = cuda::empty(shape, normalized.options());
        for (const auto& value : {projected[0], normalized, weights.up.dense(), mixed})
            mfq_cuda_record_stream(value, stream);
        if (!tq_gr_up_cuda(projected[0].data_ptr<float>(), normalized.data_ptr<float>(), weights.up.dense().data_ptr(),
                           mixed.data_ptr<float>(), stream.stream()))
            mixed = {};
        TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (!mixed.defined())
        mixed = try_gr_bf16_up_mix_cuda(projected[0], normalized, weights.up.dense(), streams);
    if (!mixed.defined())
        return {};
    return {Tensor{std::move(mixed)}, Tensor{std::move(updated)}, Tensor{std::move(projected[1])}};
}

DenseTensor project_expert_gate_up(const Tensor& gate, const Tensor& up, const Tensor& down,
                                   const DenseTensor& gate_addresses, const DenseTensor& up_addresses,
                                   const weights::ExpertRows& rows, const DenseTensor& gate_input,
                                   const DenseTensor& up_input) {
    const auto* g = gate.representation<GgmlExpertBank>();
    const auto* u = up.representation<GgmlExpertBank>();
    const auto* d = down.representation<GgmlExpertBank>();
    if (!g || !u || !d || rows.tokens < 1 || rows.tokens > 32 || rows.experts < 1 ||
        rows.experts > std::numeric_limits<int>::max() || rows.routes < 1 || rows.routes > 65535 / rows.tokens ||
        (rows.tokens > 1 && !rows.device_groups.defined()))
        return {};
    const auto& gw = g->image;
    const auto& uw = u->image;
    const auto& dw = d->image;
    if ((gw.type != GGML_TYPE_Q4_K && gw.type != GGML_TYPE_Q5_K && gw.type != GGML_TYPE_IQ4_XS) || uw.type != gw.type ||
        gw.correction || uw.correction || gw.quad_storage_rows || uw.quad_storage_rows ||
        !cuda::gguf::supports_indexed_routed(dw) || cuda::gguf::original_input(dw) || dw.rotation || gw.out < 32 ||
        gw.out % 32 || gw.out > std::numeric_limits<int>::max() || gw.out != uw.out || gw.out != dw.neuron_len ||
        gw.neuron_len != uw.neuron_len || gw.neuron_len < 256 || gw.neuron_len % 256 ||
        gw.neuron_len > std::numeric_limits<int>::max() || !gate_input.is_cuda() ||
        gate_input.scalar_type() != kUInt8 || !gate_input.is_contiguous() ||
        gate_input.data_ptr() != up_input.data_ptr() ||
        gate_input.nbytes() != rows.tokens * cuda::gguf::q8_row_bytes(gw.neuron_len) || !rows.device_ids.defined() ||
        rows.device_ids.numel() != rows.tokens * rows.routes || gate_addresses.numel() != rows.experts ||
        up_addresses.numel() != rows.experts)
        return {};
    const auto stream = cuda::current_stream(gate_input.get_device());
    const auto pairs = rows.tokens * rows.routes;
    auto hidden = cuda::empty({std::int64_t(pairs * cuda::gguf::q8_row_bytes(gw.out))}, gate_input.options());
    DenseTensor output;
    // Pack the hidden block directly, including slots masked out of the
    // streamed pass. Two IQ4 rows favor the smaller paired projection tile.
    const bool fused = rows.tokens != 2 || gw.type != GGML_TYPE_IQ4_XS;
    if (!fused)
        output = cuda::empty({2, pairs, gw.out}, gate_input.options().dtype(kFloat32));
    for (const auto& value :
         {gate_input, up_input, gate_addresses, up_addresses, rows.device_ids, rows.device_groups, hidden, output})
        if (value.defined())
            value.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    for (const auto* weight : {&gw, &uw})
        weight->record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    auto* first = fused ? nullptr : output.data_ptr<float>();
    auto* second = fused ? nullptr : first + output.numel() / 2;
    if (!gate_up_cuda(gw.type, gate_addresses.data_ptr<std::uint64_t>(), up_addresses.data_ptr<std::uint64_t>(),
                      gw.row_bytes, uw.row_bytes, int(rows.experts), int(gw.out), int(gw.neuron_len),
                      rows.device_ids.data_ptr<std::int64_t>(),
                      rows.device_groups.defined() ? rows.device_groups.data_ptr<cuda::RouteGroup>() : nullptr,
                      int(rows.tokens), int(rows.routes), gate_input.data_ptr(), first, second,
                      fused ? hidden.data_ptr() : nullptr, stream.stream()))
        return {};
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    if (!fused)
        cuda::gguf::quantize_moe_hidden(first, second, pairs, gw.out, true, 0, hidden.data_ptr(), stream.stream());
    return hidden;
}

bool project_expert_down(const Tensor& weight, const DenseTensor& addresses, const weights::ExpertRows& rows,
                         const DenseTensor& input, DenseTensor& output, bool preserve) {
    const auto* bank = weight.representation<GgmlExpertBank>();
    if (!bank || rows.tokens < 1 || rows.tokens > 32 || rows.experts < 1 ||
        rows.experts > std::numeric_limits<int>::max() || rows.routes < 1 || rows.routes > 65535 / rows.tokens ||
        (rows.tokens > 1 && !rows.device_groups.defined()))
        return false;
    const auto& image = bank->image;
    // The shared Q8 tile is faster for five through eight input rows.
    if ((image.type == GGML_TYPE_Q8_0 && rows.tokens > 4 && rows.tokens <= 8) || image.correction || image.rotation ||
        image.quad_storage_rows || !cuda::gguf::supports_indexed_routed(image) || cuda::gguf::original_input(image) ||
        image.out < 1 || image.out > std::numeric_limits<int>::max() || image.neuron_len < 256 ||
        image.neuron_len % 256 || image.neuron_len > std::numeric_limits<int>::max() || !input.is_cuda() ||
        input.scalar_type() != kUInt8 || !input.is_contiguous() ||
        input.nbytes() != rows.tokens * rows.routes * cuda::gguf::q8_row_bytes(image.neuron_len) ||
        output.scalar_type() != kFloat32 || !output.is_contiguous() || output.device() != input.device() ||
        output.numel() != rows.tokens * rows.routes * image.out || !rows.device_ids.defined() ||
        rows.device_ids.numel() != rows.tokens * rows.routes || addresses.numel() != rows.experts)
        return false;
    const auto stream = cuda::current_stream(input.get_device());
    for (const auto& value : {input, output, addresses, rows.device_ids, rows.device_groups})
        if (value.defined())
            value.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    image.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    if (!down_cuda(image.type, addresses.data_ptr<std::uint64_t>(), image.row_bytes, int(rows.experts), int(image.out),
                   int(image.neuron_len), rows.device_ids.data_ptr<std::int64_t>(),
                   rows.device_groups.defined() ? rows.device_groups.data_ptr<cuda::RouteGroup>() : nullptr,
                   int(rows.tokens), int(rows.routes), input.data_ptr(), output.data_ptr<float>(), preserve,
                   stream.stream()))
        return false;
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

bool project_fixed_experts(const DenseTensor& gate, const DenseTensor& up, const DenseTensor& down,
                           const DenseTensor& ids, const void* input, const float* weights, DenseTensor& hidden,
                           DenseTensor& output, int input_width, int hidden_width, int output_width, int experts,
                           float limit, std::uintptr_t native_stream) {
    const auto* setting = cuda::env_lookup("TYLOINFER_QWEN4_TQ_FIXED");
    if ((setting && setting[0] == '0') || input_width < 1 || hidden_width < 1 || output_width < 1 || experts < 1 ||
        ids.numel() < 1 || ids.numel() > INT_MAX || !ids.is_cuda() || !ids.is_contiguous() ||
        (ids.scalar_type() != kInt32 && ids.scalar_type() != kInt64) || !input || !weights ||
        hidden.numel() != ids.numel() * hidden_width || output.numel() != output_width ||
        hidden.scalar_type() != kFloat16 || output.scalar_type() != kFloat16 || !hidden.is_contiguous() ||
        !output.is_contiguous() || hidden.device() != ids.device() || output.device() != ids.device() ||
        !tq_fixed_available() || !supports_fixed_experts(input_width, hidden_width, output_width, int(ids.numel())))
        return false;
    for (const auto& table : {gate, up, down})
        if (!table.is_contiguous() || table.device() != ids.device() ||
            table.nbytes() != std::size_t(experts) * sizeof(TrellisProjectionView))
            return false;

    return tq_fixed_cuda(gate.data_ptr(), up.data_ptr(), down.data_ptr(), ids.data_ptr(), int(ids.element_size()),
                         input, weights, hidden.data_ptr(), output.data_ptr(), experts, limit,
                         reinterpret_cast<cudaStream_t>(native_stream));
}

DenseTensor project_shared_scale(const DenseTensor& input, const DenseTensor& weight, const DenseTensor& expert) {
    const auto* option = cuda::env_lookup("TYLOINFER_QWEN4_TQ_SHARED_GATE");
    if ((option && option[0] == '0') || input.dim() != 2 || input.size(0) != 1 || input.size(1) < 1 ||
        input.size(1) > INT_MAX || expert.sizes() != input.sizes() || weight.sizes() != input.sizes() ||
        input.scalar_type() != kFloat16 || expert.scalar_type() != kFloat16 || weight.scalar_type() != kBFloat16 ||
        !input.is_cuda() || input.device() != weight.device() || input.device() != expert.device() ||
        !input.is_contiguous() || !weight.is_contiguous() || !expert.is_contiguous() || !tq_shared_gate_available() ||
        !supports_shared_gate(int(input.size(1))))
        return {};
    const MfqCudaGuard guard(input.device());
    auto output = cuda::empty_like(expert);
    const auto stream = mfq_get_current_cuda_stream(input.get_device());
    for (const auto& value : {input, weight, expert, output})
        mfq_cuda_record_stream(value, stream);
    if (!tq_shared_gate_cuda(input.data_ptr(), weight.data_ptr(), expert.data_ptr(), output.data_ptr(),
                             stream.stream()))
        return {};
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

bool project_gdn_decode(const void* raw, std::uintptr_t native_stream, const char* setting) {
    const auto* option = cuda::env_lookup(setting);
    const auto* fixed = cuda::env_lookup("TYLOINFER_GDN_FIXED_GEOMETRY");
    const auto* normalization = cuda::env_lookup("TYLOINFER_GDN_BROADCAST_NORMALIZATION");
    if (!raw || (option && option[0] == '0') || (fixed && fixed[0] == '0') ||
        (normalization && std::atoi(normalization) != 2) || !tq_gdn_decode_available())
        return false;
    const auto& a = *static_cast<const cuda::gdn_raw::Decode*>(raw);
    if (a.batch != 1 || a.key_heads != 16 || a.value_heads != 32 || a.width != 128 || a.taps != 4 || a.tiles != 4 ||
        a.layout != 0 || a.silu || a.output_half || a.gate_half || !a.transposed || !a.inplace_conv ||
        !a.warp_reductions || a.probe || !a.qkv_float || a.position_major || a.checkpoint_conv || a.checkpoint_state ||
        a.state_addresses || a.alpha_stride2 != 1 || a.beta_stride2 != 1 || a.conv_out != a.conv_state ||
        a.state_out != a.state)
        return false;
    TyloInferQwen4GdnDecodeV1 args{};
    args.struct_size = sizeof(args);
    args.tiled_heads = a.tiled;
    args.qkv = static_cast<const float*>(a.qkv);
    args.gate = static_cast<const float*>(a.gate);
    args.alpha = static_cast<const float*>(a.alpha);
    args.beta = static_cast<const float*>(a.beta);
    args.conv_state = a.conv_state;
    args.state = a.state;
    args.weight = a.weight;
    args.dt_bias = a.dt_bias;
    args.a_log = a.a_log;
    args.norm = a.norm;
    args.output = a.quantize_output ? nullptr : static_cast<float*>(a.output);
    args.quantized_output = a.quantize_output ? a.output : nullptr;
    args.conv_out = a.conv_out;
    args.state_out = a.state_out;
    args.workspace = a.workspace;
    args.conv_eps = a.conv_eps;
    args.norm_eps = a.norm_eps;
    return tq_gdn_decode_cuda(args, reinterpret_cast<cudaStream_t>(native_stream));
}

bool project_tq_gdn_decode(const void* raw, std::uintptr_t stream) {
    return project_gdn_decode(raw, stream, "TYLOINFER_QWEN4_TQ_GDN");
}
bool project_gguf_gdn_decode(const void* raw, std::uintptr_t stream) {
    return project_gdn_decode(raw, stream, "TYLOINFER_QWEN4_GGUF_GDN");
}

bool gguf_prefill_preparation_enabled() {
    const auto* option = cuda::env_lookup("TYLOINFER_QWEN4_GGUF_PREPARE");
    return (!option || option[0] != '0') && mmq_scaled_available();
}
bool gguf_wide_input(const Tensor& input) {
    const auto* value = input.representation<DenseTensor>();
    if (!value || !value->is_cuda() || value->scalar_type() != kFloat32 || !value->is_contiguous() || value->dim() < 2)
        return false;
    const auto columns = value->size(-1);
    return (columns == 256 || columns == 2048 || columns == 4096 || columns == 8192) && value->numel() / columns >= 9 &&
           value->numel() / columns <= 512;
}
bool gguf_dense_direct_enabled() {
    const auto* option = cuda::env_lookup("TYLOINFER_QWEN4_GGUF_DENSE_DIRECT");
    return !option || option[0] != '0';
}
Tensor project_gguf_wide(const Tensor& input, const Tensor& weight) {
    const auto* packed = weight.representation<GgmlQuantizedTensor>();
    if (!packed || !gguf_wide_input(input) || weight.device() != input.device())
        return {};
    const cuda::gguf::GgufMmqPreparationScope preparation(mmq_scaled_cuda, gguf_dense_direct_enabled());
    return Tensor{cuda::gguf::project(*packed, input.dense())};
}
std::vector<Tensor> project_gguf_group(const Tensor& input, std::span<const Tensor> weights, std::size_t prefix) {
    if (!gguf_wide_input(input))
        return {};
    const cuda::gguf::GgufMmqPreparationScope preparation(mmq_scaled_cuda, gguf_dense_direct_enabled());
    return ops::project_group(input, weights, prefix);
}

bool project_tq_indexed_short(const void* host_jobs, const void* device_jobs, std::size_t job_size,
                              const DenseTensor& input, DenseTensor& output, std::size_t count, std::int64_t rows,
                              int tile, bool pair, float limit, std::uintptr_t stream) {
    const auto* option = cuda::env_lookup("TYLOINFER_QWEN4_TQ_INDEXED_SHORT");
    if ((option && option[0] == '0') || !tq_indexed_short_available() || !input.is_cuda() ||
        output.device() != input.device() || input.scalar_type() != kFloat16 || output.scalar_type() != kFloat16 ||
        !input.is_contiguous() || !output.is_contiguous() || count > INT_MAX || rows < 1 || rows > INT_MAX ||
        job_size != sizeof(TrellisIndexedProjectionJob))
        return false;
    const MfqCudaGuard guard(input.device());
    const auto current = mfq_get_current_cuda_stream(input.get_device());
    if (reinterpret_cast<std::uintptr_t>(current.stream()) != stream)
        return false;
    const bool used =
        tq_indexed_short_cuda(host_jobs, device_jobs, std::uint32_t(job_size), input.data_ptr(), output.data_ptr(),
                              int(count), int(rows), tile, pair, limit, current.stream());
    if (used)
        TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return used;
}

bool project_tq_indexed_down(const void* host_jobs, const void* device_jobs, std::size_t job_size,
                             const DenseTensor& input, DenseTensor& output, std::size_t count, std::int64_t rows,
                             std::uintptr_t stream) {
    const auto* option = cuda::env_lookup("TYLOINFER_QWEN4_TQ_INDEXED_DOWN");
    if ((option && option[0] == '0') || !tq_indexed_down_available() || !input.is_cuda() ||
        output.device() != input.device() || input.scalar_type() != kFloat16 || output.scalar_type() != kFloat16 ||
        !input.is_contiguous() || !output.is_contiguous() || count > INT_MAX || rows < 1 || rows > INT_MAX ||
        job_size != sizeof(TrellisIndexedWideProjectionJob))
        return false;
    const MfqCudaGuard guard(input.device());
    const auto current = mfq_get_current_cuda_stream(input.get_device());
    if (reinterpret_cast<std::uintptr_t>(current.stream()) != stream)
        return false;
    const bool used = tq_indexed_down_cuda(host_jobs, device_jobs, std::uint32_t(job_size), input.data_ptr(),
                                           output.data_ptr(), int(count), int(rows), current.stream());
    if (used)
        TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return used;
}

// Reusing the normalized packet through a mixed dense/quantized residual
// sequence worsens streamed prefill even when its lifetime ends before Up.
// Admit the all-quantized sequence; mixed formats use the existing preparation
// path independently for each consumer. This is a representation guard, with
// no file names, prompt shape, or CPU/GPU routing policy involved.
bool reuse_gguf_residual_input(const ops::ResidualWeights& weights) {
    return weights.down.representation<GgmlQuantizedTensor>() && weights.up.representation<GgmlQuantizedTensor>() &&
           weights.injection.representation<GgmlQuantizedTensor>();
}

// Both families use the same routed FFN contract. Attention and residual
// preparation have separate requirements and stay with their own adapter.
template <class Base> class RoutedLayer : public Base {
  protected:
    Format format_;
    using Base::device;
    using RoutingInput = typename Base::RoutingInput;

  public:
    explicit RoutedLayer(Format format) : format_(format) {}
    void configure_experts(ops::ExpertSpec& spec) const override {
        if (format_ == Format::tq && device.is_cuda() && spec.activation == ops::MlpActivation::silu_gated) {
            spec.fixed = project_fixed_experts;
            spec.shared_scale = project_shared_scale;
            spec.indexed_down = project_tq_indexed_down;
            spec.indexed_short = project_tq_indexed_short;
            const auto* stage = cuda::env_lookup("TYLOINFER_QWEN4_TQ_INDEXED_STAGE");
            spec.stage_indexed_jobs = tq_indexed_short_available() && !(stage && stage[0] == '0');
        }
        if (format_ == Format::gguf && device.is_cuda())
            spec.down = project_expert_down;
        if (format_ == Format::gguf && device.is_cuda() && spec.activation == ops::MlpActivation::silu_gated &&
            spec.swiglu_limit == 0)
            spec.gate_up = project_expert_gate_up;
    }
    RoutingInput prepare_routing(const Tensor& input, const models::Moe& weights,
                                 std::int64_t projection_rows) const override {
        if (input && input.dim() >= 2 && input.size(-1) > 0 && input.numel() / input.size(-1) <= 8 &&
            input.scalar_type() == kFloat32 && input.representation<DenseTensor>() && input.dense().is_contiguous() &&
            !weights.gate_up.empty()) {
            auto flat = ops::reshape(input, {-1, input.size(-1)});
            if (router_input_supported(flat, weights.router, projection_rows) &&
                ops::Ffn::input_type(weights.gate_up.front(), input.scalar_type()) == kFloat16)
                return project_router<RoutingInput>(flat, weights.router);
        }
        return Base::prepare_routing(input, weights, projection_rows);
    }

    ops::SelectedExperts select_experts(const Tensor& logits, const models::Moe& weights) const override {
        const auto fallback = [&] { return Base::select_experts(logits, weights); };
        const auto* option = cuda::env_lookup("TYLOINFER_QWEN4_TOPK");
        if ((option && option[0] == '0') || !logits.representation<DenseTensor>() || !logits.device().is_cuda() ||
            (logits.scalar_type() != kFloat32 && logits.scalar_type() != kFloat16) || !logits.is_contiguous() ||
            logits.dim() != 2 || logits.size(0) < 1 || logits.size(0) > std::numeric_limits<int>::max() ||
            logits.size(1) != 256 || weights.top_k != 8 ||
            weights.routing.activation != ops::RouterActivation::softmax || !weights.routing.normalize ||
            weights.routing.delayed_softmax || !topk256_available())
            return fallback();
        const int rows = static_cast<int>(logits.size(0));
        if (rows > 1 && !topk256_rows_available())
            return fallback();
        const MfqCudaGuard guard(logits.device());
        const bool wide = rows == 1 && topk256_wide_available();
        auto ids = ops::empty({rows, 8}, logits.options().dtype(wide ? kInt64 : kInt32));
        auto selected = ops::empty({rows, 8}, logits.options().dtype(kFloat32));
        const auto stream = mfq_get_current_cuda_stream(logits.dense().get_device());
        for (const auto& value : {logits, ids, selected})
            mfq_cuda_record_stream(value.dense(), stream);
        const auto* data = logits.dense().data_ptr();
        const bool half = logits.scalar_type() == kFloat16;
        const float scale = float(weights.routing.scale);
        auto* output = selected.dense().data_ptr<float>();
        const bool launched =
            rows > 1
                ? topk256_rows_cuda(data, half, ids.dense().data_ptr<int32_t>(), output, rows, scale, stream.stream())
            : wide ? topk256_wide_cuda(data, half, ids.dense().data_ptr<int64_t>(), output, scale, stream.stream())
                   : topk256_cuda(data, half, ids.dense().data_ptr<int32_t>(), output, scale, stream.stream());
        if (!launched)
            return fallback();
        TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
        if (auto* window = cuda::DecodeWindow::recording())
            window->mark_current("router_selection_end");
        return {std::move(ids), std::move(selected)};
    }
    Tensor router_logits(const Tensor& input, const Tensor& weight, std::int64_t projection_rows) const override {
        if (!router_input_supported(input, weight, projection_rows) || input.scalar_type() != kFloat16)
            return Base::router_logits(input, weight, projection_rows);
        return project_router<RoutingInput>(input, weight).logits;
    }
};

class Layer final : public RoutedLayer<models::qwen4::Layer> {
  public:
    using RoutedLayer::RoutedLayer;
    void configure_gdn(ops::GdnWeights& weights) const override {
        if (format_ == Format::gguf && device.is_cuda() && gguf_prefill_preparation_enabled())
            weights.projection = {project_gguf_wide, project_gguf_group};
        if (format_ == Format::gguf && device.is_cuda())
            weights.decode = project_gguf_gdn_decode;
        if (format_ == Format::tq && device.is_cuda()) {
            weights.projection.function = project_tq;
            weights.projection.group_function = project_tq_group;
            weights.decode = project_tq_gdn_decode;
        }
    }
    void configure_qsa(ops::QsaWeights& weights) const override {
        weights.prepared_q8_output = format_ == Format::gguf && device.is_cuda();
        if (format_ == Format::gguf && device.is_cuda() && gguf_prefill_preparation_enabled())
            weights.projection = {project_gguf_wide, project_gguf_group};
        if (format_ == Format::tq && device.is_cuda()) {
            weights.projection.function = project_tq;
            weights.projection.group_function = project_tq_group;
        }
    }
    void configure_residual(ops::ResidualConfig& config) const override {
        if (format_ == Format::gguf && config.target.is_cuda() && config.final) {
            config.prepare = prepare_final_residual;
            config.prepare_max_tokens = 2;
        }
        if (format_ == Format::gguf && config.target.is_cuda() && !config.final) {
            config.prepare = prepare_residual;
            config.prepare_max_tokens = 32;
            if (gguf_prefill_preparation_enabled()) {
                config.projection = project_gguf_wide;
                const auto* reuse = cuda::env_lookup("TYLOINFER_QWEN4_GGUF_RESIDUAL_REUSE");
                config.reuse_projection_input =
                    (!reuse || reuse[0] != '0') && config.hidden == 2048 && config.streams == 4;
                config.reuse_projection_input_if = reuse_gguf_residual_input;
            }
        }
        if (format_ == Format::tq && config.target.is_cuda() && !config.final) {
            config.prepare = prepare_tq_residual;
            config.prepare_max_tokens = 1;
        }
    }
};

template <class Base, class Adapter> auto factory_for(Format format) -> std::unique_ptr<Base> (*)() {
    if (format == Format::gguf)
        return []() -> std::unique_ptr<Base> { return std::make_unique<Adapter>(Format::gguf); };
    if (format == Format::tq)
        return []() -> std::unique_ptr<Base> { return std::make_unique<Adapter>(Format::tq); };
    return nullptr;
}
} // namespace

bool optimizations_enabled() {
    const auto selection = plugins::cuda_selection();
    if (selection == "off")
        return false;
    if (selection != "auto")
        throw std::invalid_argument("TYLOINFER_MODEL_OPTIMIZATIONS must be auto or off");
    return true;
}

bool select_package(Device target) {
    if (!target.is_cuda() || !optimizations_enabled())
        return false;
    const MfqCudaGuard guard(target);
    return available();
}

models::qwen4::LayerFactory Model::layer_factory() const {
    format_ = accepts_backbone(graph.backbone) ? select_format(source.get()) : Format::unsupported;
    return factory_for<models::qwen4::Layer, Layer>(format_);
}

models::qwen4_exp::LayerFactory RoutedModel::layer_factory() const {
    // Do not load a package for dense checkpoints or unrecognized sources.
    const auto format = accepts_backbone(graph.backbone) ? select_format(source.get()) : Format::unsupported;
    active_ = format != Format::unsupported && select_package(target_);
    using Base = models::qwen4_exp::Layer;
    return active_ ? factory_for<Base, RoutedLayer<Base>>(format) : nullptr;
}

Tensor Model::repeat_hidden(const Tensor& hidden, std::int64_t streams) const {
    const auto* value = hidden.representation<DenseTensor>();
    if (format_ == Format::gguf && hidden.dim() >= 2 && hidden.size(-1) > 0 && hidden.numel() / hidden.size(-1) > 8)
        return models::qwen4::Model::repeat_hidden(hidden, streams);
    if (format_ == Format::unsupported || activation_type != kFloat16 || !value || !hidden.device().is_cuda() ||
        hidden.dim() != 3 || !value->is_contiguous() ||
        (hidden.scalar_type() != kFloat16 && hidden.scalar_type() != kFloat32))
        return models::qwen4::Model::repeat_hidden(hidden, streams);
    if (streams <= 0 || hidden.size(-1) <= 0 || hidden.numel() > std::numeric_limits<std::int64_t>::max() / streams ||
        hidden.size(-1) > std::numeric_limits<std::int64_t>::max() / streams)
        throw std::invalid_argument("invalid residual stream expansion geometry");
    const MfqCudaGuard guard(hidden.device());
    auto shape = value->sizes().vec();
    shape.back() *= streams;
    auto output = ops::empty(shape, hidden.options().dtype(kFloat16));
    const auto stream = mfq_get_current_cuda_stream(value->get_device());
    mfq_cuda_record_stream(*value, stream);
    mfq_cuda_record_stream(output.dense(), stream);
    repeat_hidden_cuda(value->data_ptr(), output.dense().data_ptr(), hidden.numel(), hidden.size(-1), streams,
                       hidden.scalar_type() == kFloat16, stream.stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

} // namespace tyloi::optimizations::qwen4
