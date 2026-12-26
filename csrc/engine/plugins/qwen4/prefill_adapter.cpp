#include "bridge.h"
#include <climits>
#include "prefill_adapter.h"
#include "plugins/cuda/qwen4/prefill.h"
#include "plugins/cuda/qwen4/decode.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "components/error.h"
#include <cublas_v2.h>
#include <algorithm>

namespace tyloi::optimizations::qwen4 {
namespace {
std::vector<DenseTensor> project_tq_wide_numeric(const DenseTensor& source, std::span<const Tensor> weights,
                                                 std::size_t prefix) {
    if (weights.size() < 2 || weights.size() > INT_MAX || prefix < 1 || prefix > weights.size())
        return {};
    std::vector<TrellisProjectionView> views;
    std::int64_t rows = 0, scratch_words = 0;
    for (const auto& weight : weights) {
        const auto* tq = weight.representation<encoding::TqTensor>();
        if (!tq || tq->device() != source.device())
            return {};
        auto m = cuda::tq::view(*tq);
        if (!m.columns || m.column_offset || m.stored_columns != m.input_columns || m.input_columns != source.size(-1))
            return {};
        const auto words = decode_scratch_words(m.rows, m.input_columns, int(weights.size()));
        if (words <= 0 || rows > INT_MAX - m.rows)
            return {};
        scratch_words += words;
        views.push_back(m);
        rows += m.rows;
    }
    DenseTensor scratch, output;
    try {
        scratch = cuda::empty({scratch_words}, source.options().dtype(kInt32));
        auto shape = source.sizes().vec();
        shape.back() = rows;
        output = cuda::empty(shape, source.options());
    } catch (const ResourceExhausted&) {
        (void)cudaGetLastError();
        return {};
    }
    const auto stream = mfq_get_current_cuda_stream(source.get_device());
    for (const auto& weight : weights)
        weight.representation<encoding::TqTensor>()->record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()),
                                                                   stream.lifetime());
    for (const auto& value : {source, scratch, output})
        mfq_cuda_record_stream(value, stream);
    if (!tq_wide_cuda(views.data(), int(views.size()), source.data_ptr<float>(),
                      reinterpret_cast<uint32_t*>(scratch.data_ptr()), output.data_ptr<float>(), stream.stream()))
        throw std::runtime_error("Qwen4 TQ wide plugin rejected admitted views");
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    std::vector<DenseTensor> result;
    std::int64_t offset = 0, joined = 0;
    for (std::size_t i = 0; i < prefix; ++i)
        joined += views[i].rows;
    result.push_back(output.narrow(-1, 0, joined));
    offset = joined;
    for (std::size_t i = prefix; i < views.size(); ++i) {
        result.push_back(output.narrow(-1, offset, views[i].rows));
        offset += views[i].rows;
    }
    return result;
}
} // namespace
std::vector<Tensor> project_tq_group(const Tensor& input, std::span<const Tensor> weights, std::size_t prefix) {
    const auto* setting = cuda::env_lookup("TYLOINFER_QWEN4_TQ_WIDE");
    const auto* source = input.representation<DenseTensor>();
    if ((setting && setting[0] == '0') || !source || !source->is_cuda() || source->scalar_type() != kFloat32 ||
        !source->is_contiguous() || source->dim() < 2 || source->size(-1) < 1 || source->numel() != source->size(-1) ||
        !tq_wide_available())
        return {};
    const MfqCudaGuard guard(input.device());
    auto outputs = cuda::Executor::current()
                       .projector(cuda::Executor::current_ffn())
                       .run(weights, *source, prefix, project_tq_wide_numeric);
    std::vector<Tensor> result;
    for (auto& output : outputs)
        result.emplace_back(std::move(output));
    return result;
}
Tensor project_tq(const Tensor& input, const Tensor& tensor) {
    if (auto decoded = project_tq_decode(input, tensor))
        return decoded;
    return project_tq_prefill(input, tensor);
}
Tensor project_tq_decode(const Tensor& input, const Tensor& tensor) {
    const auto* setting = cuda::env_lookup("TYLOINFER_QWEN4_TQ_DECODE");
    if (setting && setting[0] == '0')
        return {};
    const auto* weight = tensor.representation<encoding::TqTensor>();
    const auto* source = input.representation<DenseTensor>();
    if (!weight || !source || !source->is_cuda() || weight->device() != input.device() || !source->is_contiguous() ||
        source->scalar_type() != kFloat32 || source->dim() < 2 || source->size(-1) != weight->size(1) ||
        source->numel() != weight->size(1) || weight->size(0) > INT_MAX || weight->size(1) > INT_MAX)
        return {};
    const auto view = cuda::tq::view(*weight);
    if (!view.columns || view.column_offset || view.input_columns != view.stored_columns || !tq_decode_f32_available())
        return {};
    const MfqCudaGuard guard(input.device());

    const auto words = decode_scratch_words(view.rows, view.input_columns, 1);
    if (words <= 0)
        return {};
    DenseTensor scratch, output;
    try {
        scratch = cuda::empty({words}, source->options().dtype(kInt32));
        auto shape = source->sizes().vec();
        shape.back() = view.rows;
        output = cuda::empty(shape, source->options());
    } catch (const ResourceExhausted&) {
        (void)cudaGetLastError();
        return {};
    }
    const auto stream = mfq_get_current_cuda_stream(source->get_device());
    weight->record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    for (const auto& value : {*source, scratch, output})
        mfq_cuda_record_stream(value, stream);
    if (!tq_decode_f32_cuda(view.words, view.descriptors, view.scales, view.bias, view.rows, view.input_columns,
                            source->data_ptr<float>(), reinterpret_cast<std::uint32_t*>(scratch.data_ptr()),
                            output.data_ptr<float>(), stream.stream()))
        throw std::runtime_error("Qwen4 TQ decode plugin rejected admitted geometry");
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return Tensor{std::move(output)};
}
Tensor project_tq_prefill(const Tensor& input, const Tensor& tensor) {
    const auto* setting = cuda::env_lookup("TYLOINFER_QWEN4_TQ_PREFILL");
    if (setting && setting[0] == '0')
        return {};
    const auto* tensorcore = cuda::env_lookup("TYLOINFER_PREFILL_TENSORCORE");
    if (tensorcore && tensorcore[0] == '1')
        return {};
    const auto* weight = tensor.representation<encoding::TqTensor>();
    const auto* source = input.representation<DenseTensor>();
    if (!weight || !source || !source->is_cuda() || weight->device() != input.device() || !source->is_contiguous() ||
        source->scalar_type() != kFloat32 || source->dim() < 2 || source->size(-1) != weight->size(1) ||
        source->numel() != 128 * weight->size(1))
        return {};
    const auto n = weight->size(0), k = weight->size(1);
    if (k < 1 || k > (8ll << 20) / 4 || k % 128 || n < 1 || n > INT_MAX)
        return {};
    const std::int64_t original_tile = (8ll << 20) / (k * 4);
    if (n % original_tile || !tq_prefill_f32_available())
        return {};
    const MfqCudaGuard guard(input.device());

    int blas_major = 0, blas_minor = 0, blas_patch = 0;
    if (cublasGetProperty(MAJOR_VERSION, &blas_major) != CUBLAS_STATUS_SUCCESS ||
        cublasGetProperty(MINOR_VERSION, &blas_minor) != CUBLAS_STATUS_SUCCESS ||
        cublasGetProperty(PATCH_LEVEL, &blas_patch) != CUBLAS_STATUS_SUCCESS ||
        !supports_prefill(int(n), int(k), blas_major, blas_minor, blas_patch))
        return {};
    // At most four original tiles: 16 MiB of decoded half weights plus
    // 32 MiB of partials, within the original 64 MiB optional workspace.
    const auto wave = std::min(n, 4 * original_tile);
    DenseTensor decoded, partial, output;
    try {
        decoded = cuda::empty({wave, k}, source->options().dtype(kFloat16));
        partial = cuda::empty({k / 128, 128, wave}, source->options());
        auto shape = source->sizes().vec();
        shape.back() = n;
        output = cuda::empty(shape, source->options());
    } catch (const ResourceExhausted&) {
        (void)cudaGetLastError();
        return {}; // No work has been submitted; ordinary admission can retry.
    }
    const auto stream = mfq_get_current_cuda_stream(source->get_device());
    weight->record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    for (const auto& value : {*source, decoded, partial, output})
        mfq_cuda_record_stream(value, stream);
    const auto view = cuda::tq::view(*weight);
    for (std::int64_t first = 0; first < n; first += wave) {
        const auto rows = std::min(wave, n - first);
        const auto error = mfq_tq_decode_rows(view, int(first), int(rows), decoded.data_ptr(), stream.stream());
        if (error)
            throw std::runtime_error("Qwen4 TQ prefill weight decode failed");
        if (!tq_prefill_f32_cuda(decoded.data_ptr(), source->data_ptr<float>(), partial.data_ptr<float>(),
                                 output.data_ptr<float>() + first, int(rows), int(k), 128, int(n), stream.stream()))
            throw std::runtime_error("Qwen4 TQ prefill plugin rejected admitted geometry");
        TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return Tensor{std::move(output)};
}
} // namespace tyloi::optimizations::qwen4
