#include "tensor.h"

#include "engine/backends/cuda/ops/projection/quant_linear.h"
#include "engine/tensor/encoding/sq/fp8_blob.h"

tyloi::tensor::DenseTensor fp8_sq_native_dequant_cuda(const tyloi::encoding::Fp8SqTensor&, bool);
tyloi::tensor::DenseTensor fp8_sq_native_matmul_cuda(const tyloi::encoding::Fp8SqTensor&, tyloi::tensor::DenseTensor);

namespace tyloi::cuda {

tensor::DenseTensor sq_matmul(const encoding::Fp8SqTensor& weight, tensor::DenseTensor x) {
    if (!weight.blob.is_cuda())
        return dense_projection(std::move(x), dequant_fp8_sq(weight, true));
    auto shape = x.sizes().vec();
    const auto original_dtype = x.scalar_type();
    auto source = x.reshape({-1, x.size(-1)});
    if (source.scalar_type() != tensor::kFloat16 && source.scalar_type() != tensor::kFloat32)
        source = source.to(tensor::kFloat16);
    auto output = fp8_sq_native_matmul_cuda(weight, source.contiguous());
    if (original_dtype == tensor::kBFloat16)
        output = output.to(original_dtype);
    shape.back() = weight.out;
    return output.reshape(shape);
}

} // namespace tyloi::cuda

tyloi::tensor::DenseTensor dequant_fp8_sq(const tyloi::encoding::Fp8SqTensor& weight, bool fp32) {
    if (!weight.blob.is_cuda()) {
        auto output =
            ::tyloi::cuda::empty({weight.out, weight.neuron_len}, weight.blob.options().dtype(tyloi::tensor::kFloat32));
        const auto* blob = weight.blob.data_ptr<uint8_t>();
        const auto layout =
            !weight.palettes_offset || weight.scale_row_offset
                ? tyloi::encoding::fp8sq::Layout{weight.dtype == "MXFP8-SQ"
                                                     ? tyloi::encoding::fp8sq::Family::Mxfp8
                                                     : tyloi::encoding::fp8sq::Family::Fp8Block128,
                                                 static_cast<tyloi::encoding::fp8sq::ScaleKind>(weight.scale_kind),
                                                 weight.format_version,
                                                 int(weight.out),
                                                 int(weight.neuron_len),
                                                 int(weight.block_rows),
                                                 int(weight.block_columns),
                                                 int(weight.scale_rows),
                                                 int(weight.scale_columns),
                                                 0,
                                                 std::size_t(weight.palettes_offset),
                                                 std::size_t(weight.symbols_offset),
                                                 std::size_t(weight.scales_offset),
                                                 std::size_t(weight.blob.nbytes())}
                : tyloi::encoding::fp8sq::parse(weight.dtype, blob, weight.blob.numel());
        mfq_parallel_for(0, weight.out, 1, [&](int64_t begin, int64_t end) {
            for (auto row = begin; row < end; ++row) {
                for (int64_t column = 0; column < weight.neuron_len; ++column) {
                    output.data_ptr<float>()[row * weight.neuron_len + column] = tyloi::encoding::fp8sq::decode_cpu(
                        blob, layout, weight.row_q.data_ptr<uint8_t>()[row],
                        weight.row_symbol_byte_offsets.data_ptr<int32_t>()[row], row + weight.scale_row_offset, column);
                }
            }
        });
        return output.to(fp32 ? tyloi::tensor::kFloat32 : tyloi::tensor::kFloat16);
    }
    if (!weight.palettes_offset || weight.scale_row_offset)
        return fp8_sq_native_dequant_cuda(weight, fp32);
    if (weight.dtype == "MXFP8-SQ") {
        return mxfp8_sq_dequant_cuda(weight.blob, weight.row_q, weight.row_symbol_byte_offsets, weight.out,
                                     weight.neuron_len, weight.block_rows, weight.block_columns, weight.scale_rows,
                                     weight.scale_columns, weight.palettes_offset, weight.symbols_offset,
                                     weight.scales_offset, fp32);
    }
    if (weight.dtype == "FP8-128SQ") {
        return fp8_128_sq_dequant_cuda(weight.blob, weight.row_q, weight.row_symbol_byte_offsets, weight.out,
                                       weight.neuron_len, weight.scale_kind, weight.palettes_offset,
                                       weight.symbols_offset, weight.scales_offset, fp32);
    }
    throw std::runtime_error("unsupported FP8-SQ dequant dtype");
}
