#include "tensor.h"
#include "layout.h"
#include "engine/backends/cuda/executor/residency/tq/routed.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/backends/cuda/native/blas.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/activation.h"
#include "engine/backends/cuda/ops/gguf/prefill_fusion.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/ops/projection/prefill.h"
#include "engine/generation/prefill/budget.h"
#include "engine/error.h"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <cmath>
#include <climits>
#include <stdexcept>
#include <string>
#include <utility>

TrellisProjectionView tyloi::cuda::tq::view(const ::tyloi::encoding::TqTensor& weight) {
    const auto& layout = weight.layout();
    const auto image = weight.image();
    const auto* data = image.data_ptr<std::uint8_t>();
    return {reinterpret_cast<const std::uint32_t*>(data + layout.words),
            reinterpret_cast<const std::uint64_t*>(data + 64),
            data + layout.scales,
            data + layout.relative,
            nullptr,
            static_cast<int>(weight.size(0)),
            static_cast<int>(layout.stored_columns),
            static_cast<int>(weight.size(1)),
            layout.gslog,
            int(layout.columns)};
}

namespace {
using tyloi::engine::prefill_budget_add;
using tyloi::engine::prefill_budget_mul;

constexpr std::size_t minimum_gemm_workspace = 8ull << 20;
constexpr std::size_t maximum_gemm_workspace = 64ull << 20;

bool short_q8(tyloi::tensor::ScalarType type, int64_t tokens) {
    return tokens >= 1 && tokens <= 4 && (type == tyloi::tensor::kFloat32 || type == tyloi::tensor::kFloat16);
}

std::size_t q8_workspace_bytes(std::size_t columns, std::size_t tokens, std::size_t slots) {
    const auto padded = prefill_budget_add(columns, 511) / 512 * 512;
    return prefill_budget_mul(prefill_budget_mul(slots, tokens), prefill_budget_add(padded, padded / 2));
}

struct ProjectionScratch {
    std::size_t minimum = 0, preferred = 0;
};

ProjectionScratch projection_scratch(std::int64_t outputs, std::int64_t columns, std::int64_t tokens,
                                     tyloi::tensor::ScalarType type, std::int64_t groups) {
    if (outputs <= 0 || columns <= 0 || tokens < 0 || groups <= 0)
        throw std::invalid_argument("invalid TQ projection workspace geometry");
    if (!tokens)
        return {};
    // Keep small-output decode projections in the same arithmetic family for
    // singleton and speculative rows. Packing only M2..4 to Q8 quantizes their
    // activations while M1 reads the original values (notably GR injection).
    if (outputs <= TRELLIS_GROUP_ROWS && (tokens == 1 || (groups == 1 && tokens <= 4)))
        return {};
    if (short_q8(type, tokens) && groups <= 65535) {
        const auto bytes = q8_workspace_bytes(columns, tokens, groups);
        return {bytes, bytes};
    }
    if (tokens < tq_detail::gemm_min_tokens(type))
        return {};
    const bool half = type == tyloi::tensor::kFloat16;
    const auto row_bytes = prefill_budget_mul(columns, half ? 2 : 8);
    const auto minimum = std::max(minimum_gemm_workspace, prefill_budget_add(row_bytes, half ? 15 : 36));
    // A larger FP32 decoded wave serves independent original-size GEMMs.
    // Operand precision and each mathematical subtile remain unchanged.
    const bool parallel_float = type == tyloi::tensor::kFloat32 && groups == 1 && tokens >= 128;
    const auto preferred =
        (half && tokens >= 256) || parallel_float
            ? std::max(
                  minimum,
                  std::min(maximum_gemm_workspace,
                           prefill_budget_add(
                               prefill_budget_mul(std::min<std::int64_t>(outputs / groups, 65535), row_bytes), 15)))
            : minimum;
    return {minimum, preferred};
}

bool scaled_prefill_enabled(std::int64_t tokens) {
    if (tokens <= 32 || tokens > INT_MAX)
        return false;
    return tokens >= 512;
}

struct ScaledPrefillScratch {
    std::size_t columns, tokens;

    // Each tile column has decoded FP16 weights, an exponent, and a FP16 product column.
    std::size_t tile_row_bytes() const {
        return prefill_budget_add(prefill_budget_mul(prefill_budget_add(columns, tokens), sizeof(std::uint16_t)),
                                  sizeof(std::int32_t));
    }

    std::int64_t max_tile_rows() const {
        return std::clamp<std::size_t>(maximum_gemm_workspace / tile_row_bytes(), 1, 65535);
    }

    std::size_t bytes(std::int64_t tile, bool prepared_input) const {
        const auto tile_bytes = prefill_budget_mul(tile, tile_row_bytes());
        if (prepared_input)
            return tile_bytes;
        const auto input_row_bytes =
            prefill_budget_add(prefill_budget_mul(columns, sizeof(std::uint16_t)), sizeof(std::int32_t));
        return prefill_budget_add(tile_bytes, prefill_budget_mul(tokens, input_row_bytes));
    }
};

std::int64_t workspace_length(std::size_t bytes) {
    if (bytes > std::size_t(INT64_MAX))
        throw std::overflow_error("TQ projection workspace exceeds tensor size range");
    return static_cast<std::int64_t>(bytes);
}

int residual_rows(const tyloi::encoding::TqTensor& weight, const tyloi::tensor::DenseTensor& input,
                  std::int64_t streams) {
    using namespace tyloi;
    if (!input.defined() || !input.is_cuda() || !weight.is_cuda() || input.device() != weight.device() ||
        input.dim() < 1 || input.size(-1) <= 0 || input.size(-1) != weight.size(1) || streams < 1 ||
        streams > INT_MAX ||
        (input.scalar_type() != tyloi::tensor::kFloat32 && input.scalar_type() != tyloi::tensor::kBFloat16))
        return 0;
    const auto rows = input.numel() / weight.size(1);
    return rows >= 1 && rows <= 4 ? int(rows) : 0;
}

void project_tokens(const TrellisProjectionView& view, tyloi::cuda::BlasResources* gemm, const void* input,
                    void* output, int tokens, int type, void* workspace = nullptr, std::uint64_t workspace_bytes = 0) {
    if (workspace && (type == 0 || type == 2) && tokens <= 4) {
        tq_detail::status(mfq_tq_q8_tokens(view, input, output, tokens, 1, type, workspace, workspace_bytes,
                                           mfq_current_cuda_stream()));
    } else if (workspace && tokens >= (type == 0 ? 32 : 128)) {
        if (!gemm)
            throw std::logic_error("TQ GEMM resource lease is missing");
        if (type == 0)
            tq_detail::status(mfq_tq_gemm(view, input, output, tokens, workspace, workspace_bytes, gemm->get(),
                                          mfq_current_cuda_stream()));
        else
            tq_detail::status(mfq_tq_float_gemm(view, input, output, tokens, 1, type, workspace, workspace_bytes,
                                                gemm->get(), mfq_current_cuda_stream()));
    } else
        tq_detail::status(mfq_tq_gemv_tokens(view, input, output, tokens, type, mfq_current_cuda_stream()));
}

tyloi::tensor::DenseTensor projection_workspace(const ::tyloi::encoding::TqTensor& weight, int tokens,
                                                tyloi::tensor::ScalarType type, int groups = 1,
                                                bool parallel_resources = false) {
    const auto required = projection_scratch(weight.size(0), weight.size(1), tokens, type, groups);
    if (!required.minimum)
        return {};
    auto bytes = required.minimum;
    if (required.preferred > bytes && (type != tyloi::tensor::kFloat32 || parallel_resources)) {
        std::size_t available = 0, total = 0;
        TYLOINFER_CUDA_CHECK(cudaMemGetInfo(&available, &total));
        bytes = std::max(bytes, std::min(required.preferred, available / 16));
    }
    try {
        return ::tyloi::cuda::empty({workspace_length(bytes)}, weight.options().dtype(tyloi::tensor::kUInt8));
    } catch (const tyloi::engine::ResourceExhausted&) {
        if (bytes == required.minimum)
            throw;
        // Physical free memory does not imply room in the managed budget.
        // A larger tile is optional; preserve the original minimum fallback.
        (void)cudaGetLastError();
        return ::tyloi::cuda::empty({workspace_length(required.minimum)},
                                    weight.options().dtype(tyloi::tensor::kUInt8));
    }
}

bool scaled_prefill(const tyloi::encoding::TqTensor& weight, const tyloi::tensor::DenseTensor& source,
                    const tyloi::tensor::DenseTensor& output, tyloi::cuda::gguf::GgufPrefillProduct* deferred = nullptr,
                    const tyloi::tensor::DenseTensor& input_exponents = {}) {
    using namespace tyloi;
    using namespace tyloi::cuda;
    const auto columns = weight.size(1), rows = weight.size(0);
    const bool packed_input = input_exponents.defined();
    if (columns <= 0 || rows <= 0 || !source.is_cuda() || source.device() != weight.device() ||
        !source.is_contiguous() ||
        source.scalar_type() != (packed_input ? tyloi::tensor::kFloat16 : tyloi::tensor::kFloat32) ||
        source.dim() < 1 || source.size(-1) != columns)
        return false;
    const auto tokens = source.numel() / columns;
    if (packed_input &&
        (input_exponents.device() != source.device() || input_exponents.scalar_type() != tyloi::tensor::kInt32 ||
         !input_exponents.is_contiguous() || input_exponents.numel() != tokens))
        return false;
    if (!scaled_prefill_enabled(tokens))
        return false;
    const auto device = source.get_device();
    const DeviceGuard guard(device);
    const auto stream = current_stream(device);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone || GraphAllocationPlan::warming() ||
        !gguf::grouped_f16_available(device))
        return false;

    const auto half = source.options().dtype(tyloi::tensor::kFloat16);
    const auto integers = source.options().dtype(tyloi::tensor::kInt32);
    const ScaledPrefillScratch scratch{std::size_t(columns), std::size_t(tokens)};
    const auto tile =
        std::min(scratch.max_tile_rows(), prefill_weight_rows(rows, scratch.tile_row_bytes(), 32, device));
    // shortcut: defer restoration only if one tile fits, extend once multi-tile products are validated.
    if (deferred && tile != rows)
        return false;
    tyloi::tensor::DenseTensor input, row_exponents, image, column_exponents, product;
    if (packed_input) {
        input = source;
        row_exponents = input_exponents;
    }
    const bool prepared = packed_input || gguf::GgufPrefillInputScope::lookup(source, input, row_exponents);
    if (scratch.bytes(tile, prepared) > std::size_t(INT64_MAX))
        return false;
    try {
        if (!prepared) {
            input = empty({tokens, columns}, half);
            row_exponents = empty({tokens}, integers);
        }
        image = empty({tile, columns}, half);
        column_exponents = empty({tile}, integers);
        product = empty({tokens, tile}, half);
    } catch (const tyloi::engine::ResourceExhausted&) {
        return false;
    }
    if (!prepared)
        gguf::pack_scaled_f16_unit(source.data_ptr<float>(), input.data_ptr(), row_exponents.data_ptr<std::int32_t>(),
                                   tokens, columns, stream.stream());
    mfq_cuda_record_stream(weight.image(), stream);
    auto& blas = default_context(device)->blas(stream.stream());
    const auto packed = tq::view(weight);
    for (std::int64_t first = 0; first < rows; first += tile) {
        const auto count = std::min(tile, rows - first);
        // shortcut: compute scales per tile, cache them if profiling shows repeated row scans dominate.
        tq_detail::status(tq_decode_scaled_rows(packed, static_cast<int>(first), static_cast<int>(count),
                                                column_exponents.data_ptr<std::int32_t>(), image.data_ptr(),
                                                stream.stream()));
        if (deferred) {
            assert(first == 0 && count == rows);
            gguf::prefill_gemm_f16_accum(input.data_ptr(), image.data_ptr(), nullptr, product.data_ptr(), true, nullptr,
                                         nullptr, tokens, rows, columns, rows, blas.get(), stream.stream());
            *deferred = {std::move(product), std::move(row_exponents), std::move(column_exponents)};
            return true;
        }
        gguf::prefill_gemm_f16_accum(input.data_ptr(), image.data_ptr(), product.data_ptr(),
                                     output.data_ptr<float>() + first, false, row_exponents.data_ptr<std::int32_t>(),
                                     column_exponents.data_ptr<std::int32_t>(), tokens, count, columns, rows,
                                     blas.get(), stream.stream());
    }
    return true;
}
} // namespace

std::size_t tyloi::cuda::tq::projection_scratch_bytes(std::int64_t outputs, std::int64_t columns, std::int64_t tokens,
                                                      tyloi::tensor::ScalarType type, std::int64_t groups) {
    auto bytes = projection_scratch(outputs, columns, tokens, type, groups).preferred;
    if (groups == 1 && type == tyloi::tensor::kFloat32 && scaled_prefill_enabled(tokens)) {
        const ScaledPrefillScratch scratch{std::size_t(columns), std::size_t(tokens)};
        bytes = std::max(bytes, scratch.bytes(std::min(outputs, scratch.max_tile_rows()), false));
    }
    return bytes;
}

tyloi::cuda::gguf::GgufPrefillProduct
tyloi::cuda::tq::prefill_product(const encoding::TqTensor& weight, const tyloi::tensor::DenseTensor& input,
                                 const tyloi::tensor::DenseTensor& input_exponents) {
    gguf::GgufPrefillProduct product;
    scaled_prefill(weight, input, {}, &product, input_exponents);
    return product;
}

tyloi::tensor::DenseTensor tyloi::cuda::tq::residual_epilogue(const encoding::TqTensor& weight,
                                                              tyloi::tensor::DenseTensor input,
                                                              const tyloi::tensor::DenseTensor& normalized,
                                                              std::int64_t streams, bool injection) {
    const int rows = residual_rows(weight, input, streams);
    if (!rows)
        return {};
    auto shape = input.sizes().vec();
    shape.back() = weight.size(0);
    if (normalized.defined()) {
        if (shape.back() % streams || normalized.device() != input.device() || !normalized.is_contiguous() ||
            normalized.scalar_type() != tyloi::tensor::kFloat32 || normalized.sizes().vec() != shape)
            return {};
        shape.back() /= streams;
    }
    const MfqCudaGuard guard(input.device());
    const auto scratch = projection_workspace(weight, rows, tyloi::tensor::kFloat32);
    if (!scratch.defined())
        return {};
    const auto source = input.to(tyloi::tensor::kFloat32).contiguous();
    auto output = ::tyloi::cuda::empty(shape, source.options());
    tq_detail::status(mfq_tq_q8_residual_tokens(view(weight), source.data_ptr<float>(),
                                                normalized.defined() ? normalized.data_ptr<float>() : nullptr,
                                                output.data_ptr<float>(), rows, int(streams), injection,
                                                scratch.data_ptr(), scratch.nbytes(), mfq_current_cuda_stream()));
    return output;
}

std::vector<tyloi::tensor::DenseTensor> tyloi::cuda::tq::residual_down(const encoding::TqTensor& weight,
                                                                       tyloi::tensor::DenseTensor input,
                                                                       const tyloi::tensor::DenseTensor& injection,
                                                                       std::int64_t streams) {
    const int rows = residual_rows(weight, input, streams);
    if (!rows || !injection.defined() || injection.device() != input.device() ||
        injection.scalar_type() != tyloi::tensor::kBFloat16 || !injection.is_contiguous() || injection.dim() != 2 ||
        injection.size(0) != streams || injection.size(1) != weight.size(1))
        return {};
    const MfqCudaGuard guard(input.device());
    const auto scratch = projection_workspace(weight, rows, tyloi::tensor::kFloat32);
    if (!scratch.defined())
        return {};
    const auto source = input.to(tyloi::tensor::kFloat32).contiguous();
    auto shape = input.sizes().vec();
    shape.back() = weight.size(0);
    auto output = ::tyloi::cuda::empty(shape, source.options());
    shape.back() = streams;
    auto gates = ::tyloi::cuda::empty(shape, source.options());
    tq_detail::status(mfq_tq_q8_residual_down(view(weight), source.data_ptr<float>(),
                                              static_cast<const uint16_t*>(injection.data_ptr()),
                                              output.data_ptr<float>(), gates.data_ptr<float>(), rows, int(streams),
                                              scratch.data_ptr(), scratch.nbytes(), mfq_current_cuda_stream()));
    return {std::move(output), std::move(gates)};
}

tyloi::tensor::DenseTensor tyloi::cuda::tq::project(const ::tyloi::encoding::TqTensor& weight, BlasResources* blas,
                                                    tyloi::tensor::DenseTensor input, TqGemmResources* execution) {
    input.require_dense();
    if (!weight.is_cuda() && input.is_cuda()) {
        const auto promoted = promote_tq(weight, input.device());
        return project(promoted, blas, std::move(input), execution);
    }
    const auto out = weight.size(0), neuron_len = weight.size(1);
    if (input.size(-1) != neuron_len || !input.is_cuda() || input.get_device() != weight.get_device())
        throw std::invalid_argument("TQ projection input shape or device differs");
    const MfqCudaGuard guard(weight.get_device());
    const auto source = input.contiguous();
    auto shape = input.sizes().vec();
    shape.back() = out;
    auto result = ::tyloi::cuda::empty(shape, input.options());
    const auto tokens = source.numel() / neuron_len;
    if (blas && scaled_prefill(weight, source, result))
        return result;
    const auto kernel_view = view(weight);
    const auto element = source.element_size();
    const auto workspace_tokens = static_cast<int>(std::min<std::int64_t>(tokens, 65535));
    auto* gemm = tokens >= tq_detail::gemm_min_tokens(source.scalar_type()) ? blas : nullptr;
    const bool parallel_requested = source.scalar_type() == tyloi::tensor::kFloat32 && tokens >= 128;
    const auto original_bytes =
        std::max(minimum_gemm_workspace, prefill_budget_add(prefill_budget_mul(std::size_t(neuron_len), 8), 36));
    const auto decoded_row_bytes = prefill_budget_mul(std::size_t(neuron_len), sizeof(float));
    const auto original_tile = std::min({std::size_t(out), std::size_t{65535}, original_bytes / decoded_row_bytes});
    const auto tile_bytes = prefill_budget_mul(original_tile, decoded_row_bytes);
    std::shared_ptr<TqParallelPrefill> parallel;
    // Every old GEMM reads A at an allocation base. Preserve that 256-byte
    // alignment for each worker as well as the mathematical tile dimensions.
    if (parallel_requested && execution && gemm && std::size_t(out) > original_tile &&
        original_bytes < maximum_gemm_workspace && original_tile <= 65535 / 2 && tile_bytes % 256 == 0 &&
        !GraphAllocationPlan::warming()) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(mfq_current_cuda_stream(), &capture));
        if (capture == cudaStreamCaptureStatusNone)
            parallel = execution->parallel_prefill();
    }
    // Admit resources before reserving a larger wave. Unavailable owners,
    // capture and unaligned geometry never acquire optional FP32 capacity.
    tyloi::tensor::DenseTensor workspace;
    const auto release_parallel = [&] {
        if (parallel) {
            execution->disable_parallel_prefill();
            parallel.reset();
        }
    };
    const auto minimum_workspace = [&] {
        workspace = {};
        // release() returns the managed charge immediately, but cudaFreeAsync
        // pages may still be cached. Only the optional-resource failure path
        // waits and trims them before retrying the original allocation.
        default_context(weight.get_device())->reclaim_idle_memory();
        workspace = projection_workspace(weight, workspace_tokens, source.scalar_type());
    };
    try {
        workspace = projection_workspace(weight, workspace_tokens, source.scalar_type(), 1, bool(parallel));
    } catch (const tyloi::engine::ResourceExhausted&) {
        if (!parallel)
            throw;
        release_parallel();
        (void)cudaGetLastError();
        minimum_workspace();
    }
    if (parallel && workspace.nbytes() / tile_bytes < 2) {
        release_parallel();
        if (workspace.nbytes() > original_bytes)
            minimum_workspace();
    }
    for (std::int64_t start = 0; start < tokens; start += 65535) {
        const int count = static_cast<int>(std::min<std::int64_t>(65535, tokens - start));
        if (parallel && count >= 128) {
            int status;
            {
                std::lock_guard<std::mutex> lease(parallel->mutex);
                status = mfq_tq_float_gemm_parallel(kernel_view, source.data_ptr<float>() + start * neuron_len,
                                                    result.data_ptr<float>() + start * out, count, workspace.data_ptr(),
                                                    workspace.nbytes(), int(parallel->streams.size()),
                                                    parallel->handles.data(), parallel->streams.data(), parallel->ready,
                                                    parallel->done.data(), mfq_current_cuda_stream());
            }
            if (status == 0)
                continue;
            if (status != -2 && status != cudaErrorMemoryAllocation && status != 1000 + CUBLAS_STATUS_ALLOC_FAILED)
                tq_detail::status(status);
            release_parallel();
            (void)cudaGetLastError();
            minimum_workspace();
        }
        // Even a capture, resource failure or insufficient free-memory cap
        // keeps the original SGEMM shape when the exact parallel mode is on.
        const auto bytes = workspace.defined() ? workspace.nbytes() : std::size_t{0};
        project_tokens(kernel_view, gemm,
                       static_cast<const std::uint8_t*>(source.data_ptr()) + start * neuron_len * element,
                       static_cast<std::uint8_t*>(result.data_ptr()) + start * out * element, count,
                       tq_detail::dtype(input.scalar_type()), workspace.defined() ? workspace.data_ptr() : nullptr,
                       parallel_requested ? std::min(bytes, original_bytes) : bytes);
    }
    return result;
}
tyloi::tensor::DenseTensor tyloi::cuda::tq::project_prefill_residual(const encoding::TqTensor& weight,
                                                                     const tyloi::tensor::DenseTensor& input,
                                                                     const tyloi::tensor::DenseTensor& residual) {
    const auto rows = weight.size(0), columns = weight.size(1);
    if (input.dim() != 2 || input.size(1) != columns || input.scalar_type() != tyloi::tensor::kFloat16 ||
        !input.is_contiguous() || input.device() != weight.device() ||
        !can_prefill_f16_residual(input.size(0), rows, columns, weight.device(), residual))
        return {};
    const MfqCudaGuard guard(weight.get_device());
    const auto stream = current_stream(weight.get_device());
    const auto tile = std::min<std::int64_t>(
        65535, prefill_weight_rows(rows, columns * sizeof(std::uint16_t), 32, weight.get_device()));
    tyloi::tensor::DenseTensor decoded, output, scratch;
    try {
        output = empty_like(residual);
        decoded = empty({tile, columns}, input.options());
    } catch (const tyloi::engine::ResourceExhausted&) {
        return {};
    }
    for (const auto& tensor : {weight.image(), input, residual})
        mfq_cuda_record_stream(tensor, stream);
    const auto packed = view(weight);
    auto& blas = default_context(weight.get_device())->blas(stream.stream());
    for (std::int64_t first = 0; first < rows; first += tile) {
        const auto count = std::min(tile, rows - first);
        tq_detail::status(mfq_tq_decode_rows(packed, static_cast<int>(first), static_cast<int>(count),
                                             decoded.data_ptr(), stream.stream()));
        prefill_f16_residual_tile(input, decoded, residual, output, first, count, blas.get(), scratch);
    }
    return output;
}

tyloi::tensor::DenseTensor tyloi::cuda::tq::groupwise(const ::tyloi::encoding::TqTensor& weight, BlasResources* blas,
                                                      tyloi::tensor::DenseTensor input, std::int64_t groups) {
    input.require_dense();
    if (!input.is_cuda())
        throw std::invalid_argument("TQ grouped input must match the weight's group rows and width");
    if (!weight.is_cuda()) {
        const auto promoted = promote_tq(weight, input.device());
        return groupwise(promoted, blas, std::move(input), groups);
    }
    const auto out = weight.size(0), neuron_len = weight.size(1);
    if (input.get_device() != weight.get_device() || groups < 1 || groups > INT_MAX || out % groups ||
        input.dim() < 2 || input.size(-1) != neuron_len || input.size(-2) != groups || neuron_len > INT_MAX / groups)
        throw std::invalid_argument("TQ grouped input must match the weight's group rows and width");
    const auto kernel_view = view(weight);
    const MfqCudaGuard guard(weight.get_device());
    const auto source = input.contiguous();
    const auto tokens = source.numel() / (groups * neuron_len);
    const auto element = source.element_size();
    auto shape = input.sizes().vec();
    shape.pop_back();
    shape.back() = out;
    auto result = ::tyloi::cuda::empty(shape, input.options());
    const auto workspace = projection_workspace(weight, static_cast<int>(std::min<std::int64_t>(tokens, 65535)),
                                                source.scalar_type(), static_cast<int>(groups));
    const bool exact_parallel_setting = source.scalar_type() == tyloi::tensor::kFloat32 && groups == 1 && tokens >= 128;
    const auto original_bytes =
        std::max(minimum_gemm_workspace, prefill_budget_add(prefill_budget_mul(std::size_t(neuron_len), 8), 36));
    const auto available_bytes = workspace.defined() ? workspace.nbytes() : std::size_t{0};
    const auto gemm_bytes = exact_parallel_setting ? std::min(available_bytes, original_bytes) : available_bytes;
    auto* gemm = tokens >= tq_detail::gemm_min_tokens(source.scalar_type()) ? blas : nullptr;
    for (std::int64_t start = 0; start < tokens; start += 65535) {
        const int count = static_cast<int>(std::min<std::int64_t>(65535, tokens - start));
        const auto* x = static_cast<const uint8_t*>(source.data_ptr()) + start * groups * neuron_len * element;
        auto* y = static_cast<uint8_t*>(result.data_ptr()) + start * out * element;
        if (workspace.defined() && short_q8(source.scalar_type(), count)) {
            tq_detail::status(mfq_tq_q8_tokens(kernel_view, x, y, count, static_cast<int>(groups),
                                               tq_detail::dtype(source.scalar_type()), workspace.data_ptr(),
                                               workspace.nbytes(), mfq_current_cuda_stream()));
        } else if (workspace.defined() && count >= tq_detail::gemm_min_tokens(source.scalar_type())) {
            if (!gemm)
                throw std::logic_error("TQ grouped GEMM resource lease is missing");
            if (source.scalar_type() == tyloi::tensor::kFloat16)
                tq_detail::status(mfq_tq_grouped_gemm(kernel_view, x, y, count, static_cast<int>(groups),
                                                      workspace.data_ptr(), workspace.nbytes(), gemm->get(),
                                                      mfq_current_cuda_stream()));
            else
                tq_detail::status(mfq_tq_float_gemm(kernel_view, x, y, count, static_cast<int>(groups),
                                                    tq_detail::dtype(source.scalar_type()), workspace.data_ptr(),
                                                    gemm_bytes, gemm->get(), mfq_current_cuda_stream()));
        } else
            tq_detail::status(mfq_tq_grouped_tokens(kernel_view, x, y, count, static_cast<int>(groups),
                                                    tq_detail::dtype(source.scalar_type()), mfq_current_cuda_stream()));
    }
    return result;
}

tyloi::tensor::DenseTensor tyloi::cuda::tq::embedding(const ::tyloi::encoding::TqTensor& weight,
                                                      tyloi::tensor::DenseTensor ids) {
    ids.require_dense();
    if (!weight.is_cuda()) {
        const auto promoted =
            promote_tq(weight, ids.is_cuda() ? ids.device()
                                             : tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device()));
        return embedding(promoted, std::move(ids));
    }
    const auto neuron_len = weight.size(1);
    const auto kernel_view = view(weight);
    const MfqCudaGuard guard(weight.get_device());
    auto source = ids.to(weight.device()).to(tyloi::tensor::kInt64).contiguous();
    auto shape = ids.sizes().vec();
    shape.push_back(neuron_len);
    auto result = ::tyloi::cuda::empty(shape, weight.options().dtype(tyloi::tensor::kFloat16));
    for (std::int64_t start = 0; start < source.numel(); start += 65535) {
        const int count = static_cast<int>(std::min<std::int64_t>(65535, source.numel() - start));
        tq_detail::status(mfq_tq_embedding(kernel_view, source.data_ptr<std::int64_t>() + start, count,
                                           static_cast<std::uint8_t*>(result.data_ptr()) + start * neuron_len * 2, 0,
                                           mfq_current_cuda_stream()));
    }
    return result;
}

void tyloi::cuda::tq::validate_group(const std::vector<::tyloi::encoding::TqTensor>& weights) {
    if (weights.empty())
        throw std::invalid_argument("empty TQ projection group");
    const auto input = weights[0].size(1);
    if (input < 1 || input > INT_MAX)
        throw std::invalid_argument("invalid TQ group input width");
    const auto device = weights[0].device();
    std::int64_t blocks = 0, output = 0;
    for (const auto& weight : weights) {
        if (weight.size(0) < 1 || !weight.is_cuda() || weight.device() != device || weight.size(1) != input)
            throw std::invalid_argument("TQ group input widths and CUDA devices must match");
        blocks += (weight.size(0) + TRELLIS_GROUP_ROWS - 1) / TRELLIS_GROUP_ROWS;
        if (blocks > INT_MAX || output > INT_MAX - weight.size(0))
            throw std::overflow_error("TQ projection group exceeds CUDA index range");
        output += weight.size(0);
    }
}

struct TqProjectionGroup::Plan {
    struct Identity {
        std::weak_ptr<tyloi::tensor::TensorStorage> storage;
        const void* address;
        std::size_t offset;
        std::int64_t rows, columns;
        tyloi::tensor::Device device;
        tyloi::encoding::Tq layout;
    };
    std::vector<Identity> identities;
    std::vector<TrellisProjectionJob> host;
    tyloi::tensor::DenseTensor device;
    std::int64_t input = 0, output = 0;
    int blocks = 0;

    explicit Plan(const std::vector<tyloi::encoding::TqTensor>& weights) {
        tyloi::cuda::tq::validate_group(weights);
        input = weights.front().size(1);
        identities.reserve(weights.size());
        host.reserve(weights.size());
        std::int64_t block_count = 0;
        for (const auto& weight : weights) {
            block_count += (weight.size(0) + TRELLIS_GROUP_ROWS - 1) / TRELLIS_GROUP_ROWS;
            if (block_count > INT_MAX)
                throw std::overflow_error("TQ grouped projection has too many output tiles");
            host.push_back({tyloi::cuda::tq::view(weight), output, static_cast<int>(block_count)});
            identities.push_back({weight.storage(), weight.image().data_ptr(), weight.byte_offset(), weight.size(0),
                                  weight.size(1), weight.device(), weight.layout()});
            output += weight.size(0);
        }
        blocks = static_cast<int>(block_count);
        const MfqCudaGuard guard(weights.front().get_device());
        const auto bytes = static_cast<std::int64_t>(host.size() * sizeof(TrellisProjectionJob));
        const tyloi::cuda::ResidentAllocationScope resident;
        device =
            tyloi::cuda::from_blob(host.data(), {bytes}, tyloi::tensor::TensorOptions().dtype(tyloi::tensor::kUInt8))
                .clone()
                .to(weights.front().device(), false, false)
                .contiguous();
    }
};

TqProjectionGroup::TqProjectionGroup(std::vector<tyloi::encoding::TqTensor> weights)
    : weights_(std::move(weights)), plan_(std::make_shared<Plan>(weights_)) {}

TqProjectionGroup::TqProjectionGroup(std::vector<tyloi::encoding::TqTensor> weights, std::shared_ptr<const Plan> plan)
    : weights_(std::move(weights)), plan_(std::move(plan)) {}

bool TqProjectionGroup::expired(const Plan& plan) {
    return std::ranges::any_of(plan.identities, [](const auto& identity) { return identity.storage.expired(); });
}

bool TqProjectionGroup::matches(const Plan& plan, const std::vector<tyloi::encoding::TqTensor>& weights) {
    if (weights.size() != plan.identities.size())
        return false;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const auto& a = plan.identities[i];
        const auto& b = weights[i];
        const auto& x = a.layout;
        const auto& y = b.layout();
        if (a.rows != b.size(0) || a.columns != b.size(1) || a.device != b.device() ||
            a.storage.owner_before(b.storage()) || b.storage().owner_before(a.storage) ||
            a.address != b.image().data_ptr() || a.offset != b.byte_offset() || x.words != y.words ||
            x.words_bytes != y.words_bytes || x.scales != y.scales || x.scales_bytes != y.scales_bytes ||
            x.relative != y.relative || x.bytes != y.bytes || x.stored_columns != y.stored_columns ||
            x.gslog != y.gslog || x.columns != y.columns)
            return false;
    }
    return true;
}

void TqProjectionGroup::retain_for_compute() const {
    const auto stream = tyloi::cuda::current_stream(plan_->device.get_device());
    const auto address = reinterpret_cast<std::uintptr_t>(stream.stream());
    const auto owner = stream.lifetime();
    plan_->device.record_stream(address, owner);
    for (const auto& weight : weights_)
        weight.record_stream(address, owner);
    if (auto* window = tyloi::cuda::DecodeWindow::recording())
        window->workspace<TqProjectionGroup>(plan_.get(),
                                             [this] { return std::make_shared<TqProjectionGroup>(*this); });
}

void TqProjectionGroup::join_prefix(std::size_t count) {
    if (count < 1 || count > weights_.size())
        throw std::invalid_argument("invalid TQ joined prefix");
    joined_prefix_ = count;
    joined_rows_ = 0;
    for (std::size_t i = 0; i < count; ++i)
        joined_rows_ += weights_[i].size(0);
}

std::vector<tyloi::tensor::DenseTensor> TqProjectionGroup::forward(tyloi::cuda::BlasResources* blas,
                                                                   tyloi::tensor::DenseTensor input,
                                                                   TqGemmResources* execution) const {
    input.require_dense();
    if (!defined() || !input.is_cuda() || input.device() != plan_->device.device() || input.size(-1) != plan_->input)
        throw std::invalid_argument("TQ group input shape or device differs");
    const MfqCudaGuard guard(input.get_device());
    retain_for_compute();
    const auto input_width = plan_->input, output_width = plan_->output;
    const auto source = input.contiguous();
    const auto tokens = source.numel() / input_width;
    const auto join = [&](std::vector<tyloi::tensor::DenseTensor> values) {
        if (joined_prefix_ > 1) {
            auto combined = ::tyloi::cuda::cat(
                std::vector<tyloi::tensor::DenseTensor>(values.begin(), values.begin() + joined_prefix_), -1);
            values.erase(values.begin(), values.begin() + joined_prefix_);
            values.insert(values.begin(), std::move(combined));
        }
        return values;
    };
    if (tokens >= tq_detail::gemm_min_tokens(source.scalar_type())) {
        std::vector<tyloi::tensor::DenseTensor> result;
        result.reserve(weights_.size());
        for (const auto& weight : weights_)
            result.push_back(tyloi::cuda::tq::project(weight, blas, source, execution));
        return join(std::move(result));
    }
    if (tokens > 1 || short_q8(source.scalar_type(), tokens)) {
        // Projection-major storage gives every output a contiguous view,
        // while one static row plan fuses all parallel token-reuse kernels.
        auto output = ::tyloi::cuda::empty({tokens * output_width}, source.options());
        const auto* jobs = reinterpret_cast<const TrellisProjectionJob*>(plan_->device.data_ptr());
        const bool q8 = short_q8(source.scalar_type(), tokens) && weights_.size() < 65535;
        if (q8) {
            const bool column_scaled = std::any_of(plan_->host.begin(), plan_->host.end(),
                                                   [](const auto& job) { return job.weight.columns != 0; });
            const auto slots = column_scaled ? weights_.size() + 1 : 1;
            const auto bytes = q8_workspace_bytes(input_width, tokens, slots);
            auto workspace =
                ::tyloi::cuda::empty({workspace_length(bytes)}, source.options().dtype(tyloi::tensor::kUInt8));
            tq_detail::status(mfq_tq_q8_parallel_tokens(
                plan_->host.data(), jobs, static_cast<int>(weights_.size()), plan_->blocks, source.data_ptr(),
                output.data_ptr(), static_cast<int>(tokens), static_cast<int>(input_width),
                tq_detail::dtype(source.scalar_type()), workspace.data_ptr(), workspace.nbytes(),
                joined_prefix_ > 1 ? static_cast<int>(joined_prefix_) : 0, static_cast<int>(joined_rows_),
                mfq_current_cuda_stream()));
        } else
            tq_detail::status(
                mfq_tq_parallel_tokens(jobs, static_cast<int>(weights_.size()), plan_->blocks, source.data_ptr(),
                                       output.data_ptr(), static_cast<int>(tokens), static_cast<int>(input_width),
                                       tq_detail::dtype(source.scalar_type()), mfq_current_cuda_stream()));
        std::vector<tyloi::tensor::DenseTensor> result;
        result.reserve(weights_.size());
        std::int64_t offset = 0;
        for (std::size_t i = 0; i < weights_.size();) {
            const auto count = q8 && i == 0 ? joined_prefix_ : 1;
            std::int64_t rows = 0;
            for (std::size_t j = 0; j < count; ++j)
                rows += weights_[i + j].size(0);
            auto shape = input.sizes().vec();
            shape.back() = rows;
            result.push_back(output.narrow(0, offset * tokens, rows * tokens).reshape(shape));
            offset += rows;
            i += count;
        }
        return q8 ? result : join(std::move(result));
    }
    auto shape = input.sizes().vec();
    shape.back() = output_width;
    auto output = ::tyloi::cuda::empty(shape, input.options());
    const auto element = source.element_size();
    for (std::int64_t start = 0; start < tokens; start += 65535) {
        const int count = static_cast<int>(std::min<std::int64_t>(65535, tokens - start));
        tq_detail::status(mfq_tq_parallel(
            reinterpret_cast<const TrellisProjectionJob*>(plan_->device.data_ptr()), static_cast<int>(weights_.size()),
            plan_->blocks, static_cast<const std::uint8_t*>(source.data_ptr()) + start * input_width * element,
            static_cast<std::uint8_t*>(output.data_ptr()) + start * output_width * element, count,
            static_cast<int>(input_width), static_cast<int>(output_width), tq_detail::dtype(input.scalar_type()),
            mfq_current_cuda_stream()));
    }
    std::vector<tyloi::tensor::DenseTensor> result;
    result.reserve(weights_.size());
    std::int64_t offset = 0;
    for (std::size_t i = 0; i < weights_.size();) {
        const auto count = i == 0 ? joined_prefix_ : 1;
        std::int64_t rows = 0;
        for (std::size_t j = 0; j < count; ++j)
            rows += weights_[i + j].size(0);
        result.push_back(output.narrow(-1, offset, rows));
        offset += rows;
        i += count;
    }
    return result;
}

tyloi::tensor::DenseTensor TqProjectionGroup::swiglu(tyloi::cuda::BlasResources* blas, tyloi::tensor::DenseTensor input,
                                                     TqGemmResources* execution) const {
    input.require_dense();
    if (weights_.size() != 2 || weights_[0].size(0) != weights_[1].size(0) || !input.is_cuda() ||
        input.device() != plan_->device.device() || input.size(-1) != plan_->input)
        throw std::invalid_argument("TQ SwiGLU group requires two matching projections");
    const MfqCudaGuard guard(input.get_device());
    retain_for_compute();
    const auto input_width = plan_->input;
    const auto source = input.contiguous();
    if (source.numel() / input_width >= tq_detail::gemm_min_tokens(source.scalar_type())) {
        const auto gate = tyloi::cuda::tq::project(weights_[0], blas, source, execution),
                   up = tyloi::cuda::tq::project(weights_[1], blas, source, execution);
        return silu_mul_cuda(gate, up);
    }
    const auto rows = weights_[0].size(0);
    auto shape = input.sizes().vec();
    shape.back() = rows;
    auto output = ::tyloi::cuda::empty(shape, input.options());
    const auto tokens = source.numel() / input_width;
    const auto element = source.element_size();
    for (std::int64_t start = 0; start < tokens; start += 65535) {
        const int count = static_cast<int>(std::min<std::int64_t>(65535, tokens - start));
        tq_detail::status(
            mfq_tq_swiglu_tokens(tyloi::cuda::tq::view(weights_[0]), tyloi::cuda::tq::view(weights_[1]),
                                 static_cast<const std::uint8_t*>(source.data_ptr()) + start * input_width * element,
                                 static_cast<std::uint8_t*>(output.data_ptr()) + start * rows * element, count,
                                 tq_detail::dtype(input.scalar_type()), mfq_current_cuda_stream()));
    }
    return output;
}
