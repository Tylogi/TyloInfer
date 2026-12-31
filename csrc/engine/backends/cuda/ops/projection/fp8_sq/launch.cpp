#include "backend.h"
#include "engine/backends/cuda/kernels/projection/sq/fp8_raw.h"
#include "engine/tensor/encoding/sq/tensor.h"
#include <stdexcept>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>
namespace raw = ::tyloi::cuda::fp8_sq_raw;
namespace {
using Layout = raw::Layout;
constexpr int kDirectPackedMaxRows = 48;
void validate_metadata(const tyloi::tensor::DenseTensor& blob, const tyloi::tensor::DenseTensor& row_q,
                       const tyloi::tensor::DenseTensor& row_symbol_byte_offsets, const Layout& layout, bool mxfp8) {
    if (!(blob.is_cuda() && blob.scalar_type() == tyloi::tensor::kUInt8 && blob.dim() == 1 && blob.is_contiguous()))
        throw std::runtime_error("FP8-SQ blob must be contiguous rank-1 CUDA uint8");
    if (!(row_q.is_cuda() && row_q.get_device() == blob.get_device() && row_q.scalar_type() == tyloi::tensor::kUInt8 &&
          row_q.dim() == 1 && row_q.is_contiguous() && row_q.numel() == layout.outputs &&
          row_symbol_byte_offsets.is_cuda() && row_symbol_byte_offsets.get_device() == blob.get_device() &&
          row_symbol_byte_offsets.scalar_type() == tyloi::tensor::kInt32 && row_symbol_byte_offsets.dim() == 1 &&
          row_symbol_byte_offsets.is_contiguous() && row_symbol_byte_offsets.numel() == layout.outputs))
        throw std::runtime_error("FP8-SQ row metadata must be matching CUDA arrays");
    if (!(layout.outputs > 0 && layout.width > 0 && layout.block_rows > 0 && layout.block_columns > 0 &&
          layout.scale_row_offset >= 0 && layout.scale_row_offset < layout.block_rows &&
          layout.scale_rows ==
              (std::int64_t(layout.outputs) + layout.scale_row_offset + layout.block_rows - 1) / layout.block_rows &&
          layout.scale_columns == (layout.width + layout.block_columns - 1) / layout.block_columns &&
          layout.palettes < layout.symbols && layout.symbols <= layout.scales &&
          layout.scales < static_cast<std::size_t>(blob.numel())))
        throw std::runtime_error("FP8-SQ layout metadata is inconsistent");
    const std::size_t scale_count = static_cast<std::size_t>(layout.scale_rows) * layout.scale_columns;
    const std::size_t scale_itemsize = mxfp8 || layout.scale_kind == 1 ? 1 : layout.scale_kind == 4 ? 4 : 2;
    if (!(scale_count <= (static_cast<std::size_t>(blob.numel()) - layout.scales) / scale_itemsize))
        throw std::runtime_error("FP8-SQ scale payload exceeds its blob");
    if (mxfp8) {
        if (!(layout.scale_kind == 1 && ((layout.block_rows == 1 && layout.block_columns == 32) ||
                                         (layout.block_rows == 32 && layout.block_columns == 32) ||
                                         (layout.block_rows == 128 && layout.block_columns == 128))))
            throw std::runtime_error("MXFP8-SQ scale contract is invalid");
    } else {
        if (!(layout.block_rows == 128 && layout.block_columns == 128 &&
              (layout.scale_kind == 2 || layout.scale_kind == 3 || layout.scale_kind == 4)))
            throw std::runtime_error("FP8-128SQ scale contract is invalid");
    }
}

Layout make_layout(std::int64_t outputs, std::int64_t width, std::int64_t block_rows, std::int64_t block_columns,
                   std::int64_t scale_rows, std::int64_t scale_columns, std::int64_t scale_kind, std::int64_t palettes,
                   std::int64_t symbols, std::int64_t scales) {
    if (!(outputs > 0 && outputs <= std::numeric_limits<int>::max() && width > 0 &&
          width <= std::numeric_limits<int>::max() && block_rows > 0 && block_rows <= std::numeric_limits<int>::max() &&
          block_columns > 0 && block_columns <= std::numeric_limits<int>::max() && scale_rows > 0 &&
          scale_rows <= std::numeric_limits<int>::max() && scale_columns > 0 &&
          scale_columns <= std::numeric_limits<int>::max() && palettes >= 0 && symbols >= 0 && scales >= 0))
        throw std::runtime_error("FP8-SQ host layout exceeds CUDA limits");
    return {
        static_cast<int>(outputs),         static_cast<int>(width),
        static_cast<int>(block_rows),      static_cast<int>(block_columns),
        static_cast<int>(scale_rows),      static_cast<int>(scale_columns),
        static_cast<int>(scale_kind),      static_cast<std::size_t>(palettes),
        static_cast<std::size_t>(symbols), static_cast<std::size_t>(scales),
    };
}

template <bool MXFP8>
tyloi::tensor::DenseTensor dequant(tyloi::tensor::DenseTensor blob, tyloi::tensor::DenseTensor row_q,
                                   tyloi::tensor::DenseTensor row_symbol_byte_offsets, Layout layout, bool fp32) {
    validate_metadata(blob, row_q, row_symbol_byte_offsets, layout, MXFP8);
    const MfqCudaGuard guard(blob.device());
    auto output = ::tyloi::cuda::empty({layout.outputs, layout.width},
                                       blob.options().dtype(fp32 ? tyloi::tensor::kFloat32 : tyloi::tensor::kFloat16));
    const auto stream = mfq_current_cuda_stream();
    raw::dequant(blob.data_ptr<std::uint8_t>(), row_q.data_ptr<std::uint8_t>(),
                 row_symbol_byte_offsets.data_ptr<std::int32_t>(), output.data_ptr(), layout, MXFP8, fp32, stream);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

void launch_dense_gemm_nt(const tyloi::tensor::DenseTensor& input, const tyloi::tensor::DenseTensor& weight,
                          tyloi::tensor::DenseTensor& output, cudaStream_t stream) {
    auto handle = mfq_current_cublas_handle();
    if (!(cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS))
        throw std::runtime_error("FP8-SQ cublasSetStream failed");
    const bool half = input.scalar_type() == tyloi::tensor::kFloat16;
    if (!(raw::gemm(handle, input.data_ptr(), weight.data_ptr(), output.data_ptr(), int(input.size(0)),
                    int(input.size(1)), int(weight.size(0)),
                    half ? ::tyloi::cuda::NumericType::f16 : ::tyloi::cuda::NumericType::f32,
                    stream) == CUBLAS_STATUS_SUCCESS))
        throw std::runtime_error(half ? "FP8-SQ FP16 GEMM failed" : "FP8-SQ FP32 GEMM failed");
}
template <bool MXFP8>
tyloi::tensor::DenseTensor matmul(tyloi::tensor::DenseTensor blob, tyloi::tensor::DenseTensor row_q,
                                  tyloi::tensor::DenseTensor row_symbol_byte_offsets, tyloi::tensor::DenseTensor input,
                                  Layout layout) {
    validate_metadata(blob, row_q, row_symbol_byte_offsets, layout, MXFP8);
    if (!(input.is_cuda() && input.get_device() == blob.get_device() && input.dim() == 2 && input.is_contiguous() &&
          input.size(1) == layout.width && input.size(0) <= std::numeric_limits<int>::max() &&
          (input.scalar_type() == tyloi::tensor::kFloat16 || input.scalar_type() == tyloi::tensor::kFloat32)))
        throw std::runtime_error("FP8-SQ activation must be contiguous rank-2 CUDA FP16/FP32");
    const MfqCudaGuard guard(blob.device());
    tyloi::tensor::DenseTensor output = ::tyloi::cuda::empty({input.size(0), layout.outputs}, input.options());
    const int rows = static_cast<int>(input.size(0));
    if (rows == 0)
        return output;
    const auto stream = mfq_current_cuda_stream();
    if (rows > kDirectPackedMaxRows) {
        // The decoded matrix is a transient workspace owned by this call.  It
        // is never cached or attached to the packed weight.
        auto weight = dequant<MXFP8>(blob, row_q, row_symbol_byte_offsets, layout,
                                     input.scalar_type() == tyloi::tensor::kFloat32);
        launch_dense_gemm_nt(input, weight, output, stream);
        TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
        return output;
    }
    raw::matmul(blob.data_ptr<std::uint8_t>(), row_q.data_ptr<std::uint8_t>(),
                row_symbol_byte_offsets.data_ptr<std::int32_t>(), input.data_ptr(), output.data_ptr(), layout, rows,
                MXFP8,
                input.scalar_type() == tyloi::tensor::kFloat32 ? ::tyloi::cuda::NumericType::f32
                                                               : ::tyloi::cuda::NumericType::f16,
                stream);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

template <bool MXFP8>
void routed_matmul(tyloi::tensor::DenseTensor blob, tyloi::tensor::DenseTensor row_q,
                   tyloi::tensor::DenseTensor row_symbol_byte_offsets, tyloi::tensor::DenseTensor input,
                   tyloi::tensor::DenseTensor expert_ids, tyloi::tensor::DenseTensor expert_local,
                   std::int64_t n_experts, std::int64_t local_experts, std::int64_t out_per_expert, Layout layout,
                   tyloi::tensor::DenseTensor output) {
    validate_metadata(blob, row_q, row_symbol_byte_offsets, layout, MXFP8);
    if (!(layout.outputs == local_experts * out_per_expert && input.is_cuda() &&
          input.get_device() == blob.get_device() && input.is_contiguous() &&
          input.scalar_type() == tyloi::tensor::kFloat16 && (input.dim() == 2 || input.dim() == 3) &&
          input.size(-1) == layout.width && expert_ids.is_cuda() && expert_ids.get_device() == blob.get_device() &&
          expert_ids.is_contiguous() && expert_ids.scalar_type() == tyloi::tensor::kInt32 && expert_ids.dim() == 2 &&
          expert_ids.size(0) == input.size(0) && expert_local.is_cuda() &&
          expert_local.get_device() == blob.get_device() && expert_local.is_contiguous() &&
          expert_local.scalar_type() == tyloi::tensor::kInt32 && expert_local.dim() == 1 &&
          expert_local.numel() == n_experts && output.is_cuda() && output.get_device() == blob.get_device() &&
          output.is_contiguous() && output.scalar_type() == tyloi::tensor::kFloat16 &&
          output.sizes() == tyloi::tensor::IntArrayRef({expert_ids.size(0), expert_ids.size(1), out_per_expert}) &&
          (input.dim() == 2 || input.size(1) == expert_ids.size(1)) && n_experts > 0 &&
          n_experts <= std::numeric_limits<int>::max() && local_experts > 0 &&
          local_experts <= std::numeric_limits<int>::max() && out_per_expert > 0 &&
          out_per_expert <= std::numeric_limits<int>::max()))
        throw std::runtime_error("FP8-SQ routed matmul requires matching contiguous CUDA FP16 tensors");
    if (!(expert_ids.numel() <= std::numeric_limits<int>::max()))
        throw std::runtime_error("FP8-SQ route count exceeds CUDA limits");
    if (expert_ids.numel() == 0)
        return;
    const MfqCudaGuard guard(blob.device());
    raw::routed(blob.data_ptr<std::uint8_t>(), row_q.data_ptr<std::uint8_t>(),
                row_symbol_byte_offsets.data_ptr<std::int32_t>(), input.data_ptr(), output.data_ptr(),
                expert_ids.data_ptr<std::int32_t>(), expert_local.data_ptr<std::int32_t>(), layout,
                int(expert_ids.numel()), int(expert_ids.size(1)), int(n_experts), int(local_experts),
                int(out_per_expert), input.dim() == 2, MXFP8, mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace
tyloi::tensor::DenseTensor fp8_sq_native_dequant_cuda(const tyloi::encoding::Fp8SqTensor& weight, bool fp32) {
    auto layout = make_layout(weight.out, weight.neuron_len, weight.block_rows, weight.block_columns, weight.scale_rows,
                              weight.scale_columns, weight.scale_kind, weight.palettes_offset, weight.symbols_offset,
                              weight.scales_offset);
    layout.scale_row_offset = static_cast<int>(weight.scale_row_offset);
    if (weight.dtype == "MXFP8-SQ")
        return dequant<true>(weight.blob, weight.row_q, weight.row_symbol_byte_offsets, layout, fp32);
    if (weight.dtype == "FP8-128SQ")
        return dequant<false>(weight.blob, weight.row_q, weight.row_symbol_byte_offsets, layout, fp32);
    throw std::invalid_argument("invalid native FP8-SQ dtype");
}

tyloi::tensor::DenseTensor fp8_sq_native_matmul_cuda(const tyloi::encoding::Fp8SqTensor& weight,
                                                     tyloi::tensor::DenseTensor input) {
    auto layout = make_layout(weight.out, weight.neuron_len, weight.block_rows, weight.block_columns, weight.scale_rows,
                              weight.scale_columns, weight.scale_kind, weight.palettes_offset, weight.symbols_offset,
                              weight.scales_offset);
    layout.scale_row_offset = static_cast<int>(weight.scale_row_offset);
    if (weight.dtype == "MXFP8-SQ")
        return matmul<true>(weight.blob, weight.row_q, weight.row_symbol_byte_offsets, std::move(input), layout);
    if (weight.dtype == "FP8-128SQ")
        return matmul<false>(weight.blob, weight.row_q, weight.row_symbol_byte_offsets, std::move(input), layout);
    throw std::invalid_argument("invalid native FP8-SQ dtype");
}
tyloi::tensor::DenseTensor mxfp8_sq_dequant_cuda(tyloi::tensor::DenseTensor blob, tyloi::tensor::DenseTensor row_q,
                                                 tyloi::tensor::DenseTensor row_symbol_byte_offsets,
                                                 std::int64_t outputs, std::int64_t width, std::int64_t block_rows,
                                                 std::int64_t block_columns, std::int64_t scale_rows,
                                                 std::int64_t scale_columns, std::int64_t palettes_offset,
                                                 std::int64_t symbols_offset, std::int64_t scales_offset, bool fp32) {
    return dequant<true>(std::move(blob), std::move(row_q), std::move(row_symbol_byte_offsets),
                         make_layout(outputs, width, block_rows, block_columns, scale_rows, scale_columns, 1,
                                     palettes_offset, symbols_offset, scales_offset),
                         fp32);
}

tyloi::tensor::DenseTensor fp8_128_sq_dequant_cuda(tyloi::tensor::DenseTensor blob, tyloi::tensor::DenseTensor row_q,
                                                   tyloi::tensor::DenseTensor row_symbol_byte_offsets,
                                                   std::int64_t outputs, std::int64_t width, std::int64_t scale_kind,
                                                   std::int64_t palettes_offset, std::int64_t symbols_offset,
                                                   std::int64_t scales_offset, bool fp32) {
    return dequant<false>(std::move(blob), std::move(row_q), std::move(row_symbol_byte_offsets),
                          make_layout(outputs, width, 128, 128, (outputs + 127) / 128, (width + 127) / 128, scale_kind,
                                      palettes_offset, symbols_offset, scales_offset),
                          fp32);
}

tyloi::tensor::DenseTensor mxfp8_sq_matmul_cuda(tyloi::tensor::DenseTensor blob, tyloi::tensor::DenseTensor row_q,
                                                tyloi::tensor::DenseTensor row_symbol_byte_offsets,
                                                tyloi::tensor::DenseTensor input, std::int64_t outputs,
                                                std::int64_t width, std::int64_t block_rows, std::int64_t block_columns,
                                                std::int64_t scale_rows, std::int64_t scale_columns,
                                                std::int64_t palettes_offset, std::int64_t symbols_offset,
                                                std::int64_t scales_offset) {
    return matmul<true>(std::move(blob), std::move(row_q), std::move(row_symbol_byte_offsets), std::move(input),
                        make_layout(outputs, width, block_rows, block_columns, scale_rows, scale_columns, 1,
                                    palettes_offset, symbols_offset, scales_offset));
}

tyloi::tensor::DenseTensor fp8_128_sq_matmul_cuda(tyloi::tensor::DenseTensor blob, tyloi::tensor::DenseTensor row_q,
                                                  tyloi::tensor::DenseTensor row_symbol_byte_offsets,
                                                  tyloi::tensor::DenseTensor input, std::int64_t outputs,
                                                  std::int64_t width, std::int64_t scale_kind,
                                                  std::int64_t palettes_offset, std::int64_t symbols_offset,
                                                  std::int64_t scales_offset) {
    return matmul<false>(std::move(blob), std::move(row_q), std::move(row_symbol_byte_offsets), std::move(input),
                         make_layout(outputs, width, 128, 128, (outputs + 127) / 128, (width + 127) / 128, scale_kind,
                                     palettes_offset, symbols_offset, scales_offset));
}

void mxfp8_sq_moe_matmul_cuda(tyloi::tensor::DenseTensor blob, tyloi::tensor::DenseTensor row_q,
                              tyloi::tensor::DenseTensor row_symbol_byte_offsets, tyloi::tensor::DenseTensor input,
                              tyloi::tensor::DenseTensor expert_ids, tyloi::tensor::DenseTensor expert_local,
                              std::int64_t n_experts, std::int64_t local_experts, std::int64_t out_per_expert,
                              std::int64_t width, std::int64_t block_rows, std::int64_t block_columns,
                              std::int64_t scale_rows, std::int64_t scale_columns, std::int64_t palettes_offset,
                              std::int64_t symbols_offset, std::int64_t scales_offset,
                              tyloi::tensor::DenseTensor output) {
    routed_matmul<true>(std::move(blob), std::move(row_q), std::move(row_symbol_byte_offsets), std::move(input),
                        std::move(expert_ids), std::move(expert_local), n_experts, local_experts, out_per_expert,
                        make_layout(local_experts * out_per_expert, width, block_rows, block_columns, scale_rows,
                                    scale_columns, 1, palettes_offset, symbols_offset, scales_offset),
                        std::move(output));
}

void fp8_128_sq_moe_matmul_cuda(tyloi::tensor::DenseTensor blob, tyloi::tensor::DenseTensor row_q,
                                tyloi::tensor::DenseTensor row_symbol_byte_offsets, tyloi::tensor::DenseTensor input,
                                tyloi::tensor::DenseTensor expert_ids, tyloi::tensor::DenseTensor expert_local,
                                std::int64_t n_experts, std::int64_t local_experts, std::int64_t out_per_expert,
                                std::int64_t width, std::int64_t scale_kind, std::int64_t palettes_offset,
                                std::int64_t symbols_offset, std::int64_t scales_offset,
                                tyloi::tensor::DenseTensor output) {
    routed_matmul<false>(std::move(blob), std::move(row_q), std::move(row_symbol_byte_offsets), std::move(input),
                         std::move(expert_ids), std::move(expert_local), n_experts, local_experts, out_per_expert,
                         make_layout(local_experts * out_per_expert, width, 128, 128,
                                     (local_experts * out_per_expert + 127) / 128, (width + 127) / 128, scale_kind,
                                     palettes_offset, symbols_offset, scales_offset),
                         std::move(output));
}
