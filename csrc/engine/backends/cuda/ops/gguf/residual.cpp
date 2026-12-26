#include "residual.h"
#include "projection.h"
#include "prefill_fusion.h"
#include "engine/backends/cuda/ops/projection/prefill.h"
#include "components/error.h"
#include "../../kernels/projection/gguf/linear.h"
#include "../../kernels/projection/gguf/residual/residual.h"
#include "../../kernels/projection/gguf/residual/residual_prepare.h"
#include <algorithm>
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include <atomic>
#include <cstdio>
#include <climits>
#include <cstdlib>

namespace tyloi::cuda::gguf {

::tyloi::DenseTensor residual_mix(const GgmlQuantizedTensor& weight, const ::tyloi::DenseTensor& input,
                                  const ::tyloi::DenseTensor& normalized, std::int64_t streams) {

    if (const auto* setting = tyloi::cuda::env_lookup("TYLOINFER_GGUF_GR_MIX"); setting && setting[0] == '0')
        return {};
    if (original_input(weight) || !tyloi::cuda::gguf::residual_mix_supported(weight.type) || !weight.packed.is_cuda() ||
        !input.is_cuda() || !normalized.is_cuda() || input.device() != weight.packed.device() ||
        normalized.device() != input.device() || input.scalar_type() != ::tyloi::kFloat32 ||
        normalized.scalar_type() != ::tyloi::kFloat32 || !input.dim() || !normalized.dim() ||
        input.size(-1) != weight.neuron_len || weight.neuron_len < 1 || weight.neuron_len > INT_MAX ||
        weight.out > INT_MAX || streams < 1 || streams > INT_MAX || weight.out < streams || weight.out % streams ||
        normalized.size(-1) != weight.out)
        return {};
    const auto tokens = input.numel() / weight.neuron_len;
    if (normalized.numel() != tokens * weight.out)
        return {};
    const MfqCudaGuard guard(input.get_device());
    if (tokens >= 512 && tokens <= 8192 && streams == 4 && weight.type == GGML_TYPE_Q8_0 && weight.out == 8192 &&
        weight.neuron_len == 256 && input.is_contiguous() && normalized.is_contiguous() &&
        (reinterpret_cast<std::uintptr_t>(normalized.data_ptr()) % 16) == 0) {
        const auto* setting = prefill_tensorcore_setting();
        if (!setting || setting[0] == '1' || setting[0] == 'a') {
            try {
                auto product = gguf_prefill_product(weight, input);
                if (product.defined()) {
                    // Prove the ordinary FP32-output path can use the same
                    // full-row GEMM, after its cached exponents exist. Keeping
                    // the product live makes this admission conservative.
                    bool full = false;
                    {
                        auto ordinary_output = cuda::empty({tokens, weight.out}, input.options().dtype(kFloat32));
                        full = prefill_weight_rows(weight.out, uint64_t(weight.neuron_len) * 2 + uint64_t(tokens) * 2,
                                                   32, input.get_device(), true) == weight.out;
                    }
                    if (full) {
                        auto shape = normalized.sizes().vec();
                        shape.back() /= streams;
                        auto output = cuda::empty(shape, input.options());
                        const auto stream = mfq_get_current_cuda_stream(input.get_device());
                        for (const auto& tensor :
                             {product.values, product.row_exponents, product.column_exponents, normalized, output})
                            mfq_cuda_record_stream(tensor, stream);
                        mix_scaled_hc_f16(product.values.data_ptr(), product.row_exponents.data_ptr<int32_t>(),
                                          product.column_exponents.data_ptr<int32_t>(), normalized.data_ptr<float>(),
                                          output.data_ptr<float>(), tokens, stream.stream());
                        return output;
                    }
                }
            } catch (const ResourceExhausted&) {
                // All temporary owners have unwound before ordinary projection.
            }
        }
    }
    if (tokens < 1 || tokens > 4)
        return {};
    const auto source = input.reshape({tokens, weight.neuron_len}).contiguous();
    const auto values = normalized.contiguous();
    auto shape = normalized.sizes().vec();
    shape.back() /= streams;
    auto output = ::tyloi::cuda::empty(shape, input.options());
    auto activation = ::tyloi::cuda::empty({std::int64_t(tokens * tyloi::cuda::gguf::q8_row_bytes(weight.neuron_len))},
                                           weight.packed.options());
    const auto stream = mfq_get_current_cuda_stream(input.get_device());
    for (const auto& tensor : {source, values, output, activation, weight.packed})
        mfq_cuda_record_stream(tensor, stream);
    tyloi::cuda::gguf::quantize_input(source.data_ptr<float>(), tokens, weight.neuron_len, activation.data_ptr(),
                                      stream.stream());
    const auto image = canonical_packed(weight);
    mfq_cuda_record_stream(image, stream);
    tyloi::cuda::gguf::residual_mix(weight.type, image.data_ptr(), weight.row_bytes, weight.out, weight.neuron_len,
                                    activation.data_ptr(), tokens, values.data_ptr<float>(), streams,
                                    output.data_ptr<float>(), stream.stream());
    return output;
}

std::vector<::tyloi::DenseTensor>
gated_residual_pre(const ::tyloi::DenseTensor& input, const ::tyloi::DenseTensor& norm, const GgmlQuantizedTensor& down,
                   const GgmlQuantizedTensor& up, const GgmlQuantizedTensor& injection, std::int64_t streams,
                   double eps, const ::tyloi::DenseTensor& branch, const ::tyloi::DenseTensor& prior_injection,
                   ResidualActivationMix activation_mix, std::int64_t maximum_tokens,
                   ResidualInputPreparation input_preparation) {

    if (!input.defined() || !input.is_cuda() || !input.is_contiguous() || input.dim() < 1 ||
        input.scalar_type() != ::tyloi::kFloat32 || streams < 1 || streams > INT_MAX || input.size(-1) < 1 ||
        input.size(-1) > INT_MAX || input.size(-1) % streams)
        return {};
    const auto width = input.size(-1), tokens = input.numel() / width, hidden = width / streams;
    if (tokens < 1 || tokens > maximum_tokens || tokens > 32 || down.out < 1 || down.neuron_len != width ||
        up.neuron_len != down.out || up.out != width || injection.neuron_len != width || injection.out != streams ||
        !tyloi::cuda::gguf::residual_mix_supported(up.type))
        return {};
    for (const auto* weight : {&down, &up, &injection})
        if (original_input(*weight) || !weight->packed.is_cuda() || weight->packed.device() != input.device())
            return {};
    if (!norm.is_cuda() || norm.device() != input.device() || norm.dim() != 1 || norm.numel() != width)
        return {};
    if (branch.defined()) {
        auto shape = input.sizes().vec();
        shape.back() = hidden;
        auto gates = input.sizes().vec();
        gates.back() = streams;
        const auto floating = [](const auto& x) {
            return x.scalar_type() == ::tyloi::kFloat16 || x.scalar_type() == ::tyloi::kFloat32;
        };
        if (!prior_injection.defined() || !branch.is_cuda() || !prior_injection.is_cuda() ||
            branch.device() != input.device() || prior_injection.device() != input.device() || !floating(branch) ||
            !floating(prior_injection) || branch.sizes().vec() != shape || prior_injection.sizes().vec() != gates)
            return {};
    } else if (prior_injection.defined())
        return {};
    const MfqCudaGuard guard(input.device());
    ::tyloi::DenseTensor updated = input, normalized, prepared_activation;
    const std::vector<GgmlQuantizedTensor> pre_weights{down, injection};
    // This preparation emits the native Q8 packet. Existing aligned and
    // position-major groups retain their corresponding preparation layouts.
    const bool fused_input = hidden % 32 == 0 && !m1_aligned(pre_weights, tokens) &&
                             (tiled_native_q8_group(pre_weights, tokens) ||
                              std::none_of(pre_weights.begin(), pre_weights.end(),
                                           [&](const auto& weight) { return position_major_q8(weight, tokens); }));
    if (fused_input) {
        normalized = ::tyloi::cuda::empty_like(input);
        if (branch.defined())
            updated = ::tyloi::cuda::empty_like(input);
        prepared_activation = ::tyloi::cuda::empty({std::int64_t(tokens * tyloi::cuda::gguf::q8_row_bytes(width))},
                                                   input.options().dtype(::tyloi::kUInt8));
        auto weight = norm.to(::tyloi::kFloat32).contiguous();
        const auto stream = mfq_get_current_cuda_stream(input.get_device());
        for (const auto& tensor : {input, branch, prior_injection, weight, updated, normalized, prepared_activation})
            if (tensor.defined())
                mfq_cuda_record_stream(tensor, stream);
        const auto prepare = [&](auto kernel) {
            return kernel(input.data_ptr<float>(), branch.defined() ? branch.data_ptr() : nullptr,
                          branch.defined() && branch.scalar_type() == ::tyloi::kFloat16,
                          prior_injection.defined() ? prior_injection.data_ptr() : nullptr,
                          prior_injection.defined() && prior_injection.scalar_type() == ::tyloi::kFloat16,
                          weight.data_ptr<float>(), tokens, hidden, streams, float(eps),
                          branch.defined() ? updated.data_ptr<float>() : nullptr, normalized.data_ptr<float>(),
                          prepared_activation.data_ptr(), stream.stream());
        };
        if (!input_preparation || !prepare(input_preparation))
            prepare(tyloi::cuda::gguf::prepare_residual_input);
    } else if (branch.defined()) {
        auto prepared = mfq_qwen4_exp::gated_residual_post_norm(branch, input, prior_injection, norm, streams, eps);
        updated = prepared[0];
        normalized = prepared[1];
    } else
        normalized = mfq_qwen4_exp::grouped_rms_norm(input, norm, hidden, eps);
    // Independent dense projections consume the shared packet directly.
    // Weights retain their standard formats outside routed expert caches.
    std::vector<::tyloi::DenseTensor> projected;
    if (prepared_activation.defined()) {
        ProjectionInput prepared;
        prepared.native = prepared_activation;
        prepared.shape = normalized.sizes().vec();
        prepared.tokens = tokens;
        prepared.dtype = ::tyloi::kFloat32;
        projected = project_input(prepared, pre_weights);
    } else
        projected = project_group(pre_weights, normalized);
    ::tyloi::DenseTensor inject, mixed;
    const auto* mix_setting = tyloi::cuda::env_lookup("TYLOINFER_GGUF_GR_MIX");
    const bool fused_activation = down.out <= INT_MAX && down.out % 32 == 0 && (!mix_setting || mix_setting[0] != '0');
    const bool customized = fused_activation && activation_mix &&
                            activation_mix(up, projected[0], projected[1], normalized, streams, mixed, inject);
    if (!customized && fused_activation && tokens <= 4) {
        auto activation = ::tyloi::cuda::empty({std::int64_t(tokens * tyloi::cuda::gguf::q8_row_bytes(down.out))},
                                               up.packed.options());
        inject = ::tyloi::cuda::empty_like(projected[1]);
        auto shape = input.sizes().vec();
        shape.back() = hidden;
        mixed = ::tyloi::cuda::empty(shape, input.options());
        const auto stream = mfq_get_current_cuda_stream(input.get_device());
        for (const auto& tensor : {projected[0], projected[1], activation, inject, normalized, mixed, up.packed})
            mfq_cuda_record_stream(tensor, stream);
        tyloi::cuda::gguf::prepare_residual_activation(projected[0].data_ptr<float>(), projected[1].data_ptr<float>(),
                                                       tokens, down.out, streams, activation.data_ptr(),
                                                       inject.data_ptr<float>(), stream.stream());
        const auto image = canonical_packed(up);
        mfq_cuda_record_stream(image, stream);
        tyloi::cuda::gguf::residual_mix(up.type, image.data_ptr(), up.row_bytes, up.out, up.neuron_len,
                                        activation.data_ptr(), tokens, normalized.data_ptr<float>(), streams,
                                        mixed.data_ptr<float>(), stream.stream());
    } else if (!customized) {
        auto low = mfq_qwen4_exp::gated_residual_bottleneck(projected[0], streams);
        inject = mfq_qwen4_exp::gated_residual_injection(projected[1], streams);
        mixed = residual_mix(up, low, normalized, streams);
        if (!mixed.defined())
            mixed = mfq_qwen4_exp::gated_residual_mix(project(up, low), normalized, streams);
    }
    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1') {
        cudaStreamCaptureStatus capture{};
        const auto stream = mfq_current_cuda_stream();
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        static std::atomic<std::uint32_t> seen[2]{};
        const auto bit = std::uint32_t(1) << unsigned(tokens - 1);
        if (!(seen[capture == cudaStreamCaptureStatusActive].fetch_or(bit, std::memory_order_relaxed) & bit))
            std::fprintf(stderr,
                         "native_gguf_gr_prepare actual_match=1 M=%lld captured=%d shared_quant=1 matrices=2 "
                         "original_weights=1 fused_activation=%d fused_input=%d\n",
                         static_cast<long long>(tokens), int(capture == cudaStreamCaptureStatusActive),
                         int(fused_activation), int(fused_input));
    }
    return {mixed, updated, inject};
}

} // namespace tyloi::cuda::gguf
