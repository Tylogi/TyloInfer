#include "backend.h"
#include "engine/backends/cuda/kernels/norm/raw.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
constexpr int NORM_BD = 256;
tyloi::cuda::NumericType raw_type(tyloi::tensor::ScalarType type) {
    if (type == tyloi::tensor::kFloat32)
        return tyloi::cuda::NumericType::f32;
    if (type == tyloi::tensor::kFloat16)
        return tyloi::cuda::NumericType::f16;
    if (type == tyloi::tensor::kBFloat16)
        return tyloi::cuda::NumericType::bf16;
    throw std::invalid_argument("unsupported norm dtype");
}
} // namespace

tyloi::tensor::DenseTensor rms_norm_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor weight, double eps) {
    if (!(x.is_cuda() && x.is_contiguous() &&
          (x.scalar_type() == tyloi::tensor::kFloat32 || x.scalar_type() == tyloi::tensor::kFloat16 ||
           x.scalar_type() == tyloi::tensor::kBFloat16)))
        throw std::runtime_error("rms_norm: x must be cuda contiguous f32/f16/bf16");
    if (!(weight.is_cuda() && weight.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("weight must be cuda f32");
    int D = (int)x.size(-1);
    int N = (int)(x.numel() / D);
    auto out = ::tyloi::cuda::empty(x.sizes(), x.options().dtype(tyloi::tensor::kFloat32));
    tyloi::cuda::norm_raw::rms(x.data_ptr(), weight.data_ptr<float>(), out.data_ptr(), N, D, float(eps), 0.0f,
                               raw_type(x.scalar_type()), tyloi::cuda::NumericType::f32, mfq_current_cuda_stream());
    return out;
}

tyloi::tensor::DenseTensor rms_norm_concat_pair_cuda(const tyloi::tensor::DenseTensor& left,
                                                     const tyloi::tensor::DenseTensor& right,
                                                     const tyloi::tensor::DenseTensor& weight, double eps) {
    using namespace tyloi;
    if (!left.is_cuda() || left.dim() != 3 || left.sizes() != right.sizes() || right.device() != left.device() ||
        weight.device() != left.device() || left.scalar_type() != tyloi::tensor::kFloat32 ||
        right.scalar_type() != tyloi::tensor::kFloat32 || weight.scalar_type() != tyloi::tensor::kFloat32 ||
        !weight.is_contiguous() || left.stride(2) != 1 || right.stride(2) != 1 || left.size(2) <= 0 ||
        weight.numel() != left.size(2))
        throw std::invalid_argument("invalid CUDA RMSNorm pair geometry");
    const auto batch = left.size(0), tokens = left.size(1), width = left.size(2), rows = left.numel() / width;
    if (rows > std::numeric_limits<int>::max() || width > std::numeric_limits<int>::max())
        throw std::invalid_argument("RMSNorm pair geometry exceeds CUDA launch bounds");
    const MfqCudaGuard guard(left.device());
    auto output = cuda::empty({batch, tokens, 2 * width}, left.options());
    if (!rows)
        return output;
    cuda::norm_raw::rms_concat(left.data_ptr<float>(), right.data_ptr<float>(), weight.data_ptr<float>(),
                               output.data_ptr<float>(), int(rows), int(tokens), int(width), left.stride(0),
                               left.stride(1), right.stride(0), right.stride(1), float(eps), mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

tyloi::tensor::DenseTensor rms_norm_offset_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor weight,
                                                double eps, double weight_offset) {
    if (!(x.is_cuda() && x.is_contiguous() &&
          (x.scalar_type() == tyloi::tensor::kFloat32 || x.scalar_type() == tyloi::tensor::kFloat16 ||
           x.scalar_type() == tyloi::tensor::kBFloat16)))
        throw std::runtime_error("rms_norm_offset: x must be cuda contiguous f32/f16/bf16");
    if (!(weight.is_cuda() && weight.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("weight must be cuda f32");
    int D = (int)x.size(-1);
    int N = (int)(x.numel() / D);
    auto out = ::tyloi::cuda::empty(x.sizes(), x.options().dtype(tyloi::tensor::kFloat32));
    tyloi::cuda::norm_raw::rms(x.data_ptr(), weight.data_ptr<float>(), out.data_ptr(), N, D, float(eps),
                               float(weight_offset), raw_type(x.scalar_type()), tyloi::cuda::NumericType::f32,
                               mfq_current_cuda_stream());
    return out;
}

tyloi::tensor::DenseTensor rms_norm_f16_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor weight,
                                             double eps, double weight_offset) {
    if (!(x.is_cuda() && x.is_contiguous() && x.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("rms_norm_f16: x must be cuda contiguous f16");
    if (!(weight.is_cuda() && weight.is_contiguous() && weight.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("rms_norm_f16: weight must be cuda contiguous f32");
    int D = (int)x.size(-1);
    int N = (int)(x.numel() / D);
    if (!(weight.numel() == D))
        throw std::runtime_error("rms_norm_f16: weight length mismatch");
    auto out = ::tyloi::cuda::empty_like(x);
    tyloi::cuda::norm_raw::rms(x.data_ptr(), weight.data_ptr<float>(), out.data_ptr(), N, D, float(eps),
                               float(weight_offset), raw_type(x.scalar_type()), tyloi::cuda::NumericType::f16,
                               mfq_current_cuda_stream());
    return out;
}

tyloi::tensor::DenseTensor gdn_rms_norm_gate_cuda(tyloi::tensor::DenseTensor attended, tyloi::tensor::DenseTensor gate,
                                                  tyloi::tensor::DenseTensor weight, double eps, bool silu_gate,
                                                  bool output_half) {
    if (!(attended.is_cuda() && attended.is_contiguous() && attended.dim() == 4 &&
          attended.scalar_type() == tyloi::tensor::kFloat32 && attended.size(0) > 0 && attended.size(1) > 0 &&
          attended.size(2) > 0 && attended.size(3) > 0 && std::isfinite(eps) && eps > 0))
        throw std::runtime_error("gdn_rms_norm_gate: expected nonempty contiguous CUDA f32 [batch,heads,tokens,width]");
    const auto batch = attended.size(0), heads = attended.size(1), tokens = attended.size(2), width = attended.size(3);
    const auto rows = attended.numel() / width;
    if (!(heads <= std::numeric_limits<int>::max() && tokens <= std::numeric_limits<int>::max() &&
          width <= std::numeric_limits<int>::max() && rows <= std::numeric_limits<int>::max()))
        throw std::runtime_error("gdn_rms_norm_gate: geometry exceeds CUDA launch bounds");
    if (!(gate.is_cuda() && gate.device() == attended.device() && gate.dim() == 3 && gate.size(0) == batch &&
          gate.size(1) == tokens && gate.size(2) == heads * width && gate.stride(2) == 1 &&
          gate.stride(1) >= heads * width && (batch == 1 || gate.stride(0) >= tokens * gate.stride(1)) &&
          (gate.scalar_type() == tyloi::tensor::kFloat16 || gate.scalar_type() == tyloi::tensor::kFloat32)))
        throw std::runtime_error(
            "gdn_rms_norm_gate: expected row-strided CUDA f16/f32 [batch,tokens,heads*width] gate");
    if (!(weight.is_cuda() && weight.device() == attended.device() && weight.is_contiguous() &&
          weight.scalar_type() == tyloi::tensor::kFloat32 && weight.dim() == 1 && weight.numel() == width))
        throw std::runtime_error("gdn_rms_norm_gate: expected CUDA f32 width-vector weight");
    MfqCudaGuard guard(attended.device());
    auto output =
        ::tyloi::cuda::empty({batch, tokens, heads * width},
                             attended.options().dtype(output_half ? tyloi::tensor::kFloat16 : tyloi::tensor::kFloat32));
    const bool warp_tail = width == 128 && tokens >= 2 && tokens <= 8;
    tyloi::cuda::norm_raw::gdn_gate(attended.data_ptr<float>(), gate.data_ptr(), weight.data_ptr<float>(),
                                    output.data_ptr(), int(rows), int(heads), int(tokens), int(width), eps, silu_gate,
                                    warp_tail, gate.stride(0), gate.stride(1), raw_type(gate.scalar_type()),
                                    output_half ? tyloi::cuda::NumericType::f16 : tyloi::cuda::NumericType::f32,
                                    mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

tyloi::tensor::DenseTensor grouped_gated_rms_norm_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor gate,
                                                       tyloi::tensor::DenseTensor weight, int64_t group_size,
                                                       double eps) {
    if (!(x.is_cuda() && x.is_contiguous() && x.dim() > 0 && gate.is_cuda() && gate.is_contiguous() &&
          gate.device() == x.device() && gate.sizes() == x.sizes()))
        throw std::runtime_error("grouped_gated_rms_norm: x and gate must be matching contiguous CUDA tensors");
    if (!((x.scalar_type() == tyloi::tensor::kFloat32 || x.scalar_type() == tyloi::tensor::kFloat16 ||
           x.scalar_type() == tyloi::tensor::kBFloat16) &&
          (gate.scalar_type() == tyloi::tensor::kFloat32 || gate.scalar_type() == tyloi::tensor::kFloat16 ||
           gate.scalar_type() == tyloi::tensor::kBFloat16)))
        throw std::runtime_error("grouped_gated_rms_norm: x and gate dtypes must be f32, f16 or bf16");
    const int64_t total_width = x.size(-1);
    if (!(group_size > 0 && total_width % group_size == 0))
        throw std::runtime_error("grouped_gated_rms_norm: group_size must divide the last dimension");
    if (!(weight.is_cuda() && weight.is_contiguous() && weight.device() == x.device() &&
          weight.scalar_type() == tyloi::tensor::kFloat32 && weight.dim() == 1 && weight.numel() == total_width))
        throw std::runtime_error("grouped_gated_rms_norm: weight must be contiguous CUDA f32 of the input width");
    auto output = ::tyloi::cuda::empty_like(x);
    const int64_t blocks = x.numel() / group_size;
    if (blocks == 0)
        return output;
    tyloi::cuda::norm_raw::grouped_gated(x.data_ptr(), gate.data_ptr(), weight.data_ptr<float>(), output.data_ptr(),
                                         blocks, int(group_size), int(total_width / group_size), float(eps),
                                         raw_type(x.scalar_type()), raw_type(gate.scalar_type()),
                                         mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

tyloi::tensor::DenseTensor grouped_rms_norm_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor weight,
                                                 int64_t group, double eps, double weight_offset) {
    if (!(x.is_cuda() && x.is_contiguous() && x.dim() > 0 && group > 0 && x.size(-1) > 0 && x.size(-1) % group == 0 &&
          (x.scalar_type() == tyloi::tensor::kFloat16 || x.scalar_type() == tyloi::tensor::kFloat32)))
        throw std::runtime_error("grouped_rms_norm: input must be contiguous cuda f16/f32 with complete groups");
    if (!(weight.is_cuda() && weight.device() == x.device() && weight.is_contiguous() &&
          weight.scalar_type() == tyloi::tensor::kFloat32 && weight.dim() == 1 && weight.numel() == x.size(-1)))
        throw std::runtime_error("grouped_rms_norm: weight must be contiguous cuda f32 with input width");
    const int rows = static_cast<int>(x.numel() / group);
    const int width = static_cast<int>(group), weight_rows = static_cast<int>(x.size(-1) / group);
    auto output = ::tyloi::cuda::empty_like(x);
    if (rows == 0)
        return output;
    tyloi::cuda::norm_raw::grouped(x.data_ptr(), weight.data_ptr<float>(), output.data_ptr(), rows, width, weight_rows,
                                   float(eps), float(weight_offset), raw_type(x.scalar_type()),
                                   mfq_current_cuda_stream());
    return output;
}

tyloi::tensor::DenseTensor qwen_rms_norm_bf16_cuda(tyloi::tensor::DenseTensor input, tyloi::tensor::DenseTensor weight,
                                                   double eps, double weight_offset) {
    if (!(input.is_cuda() && input.is_contiguous() && input.scalar_type() == tyloi::tensor::kBFloat16))
        throw std::runtime_error("qwen_rms_norm_bf16: input must be cuda contiguous bf16");
    if (!(weight.is_cuda() && weight.is_contiguous() && weight.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("qwen_rms_norm_bf16: weight must be cuda contiguous f32");
    const int D = (int)input.size(-1);
    const int64_t count = input.numel();
    if (!(D > 0 && weight.numel() == D))
        throw std::runtime_error("qwen_rms_norm_bf16: weight length mismatch");
    const int N = (int)(count / D);
    auto stream = mfq_current_cuda_stream();
    auto output = ::tyloi::cuda::empty_like(input);
    tyloi::cuda::norm_raw::qwen_bf16(input.data_ptr(), weight.data_ptr<float>(), output.data_ptr(), N, D, float(eps),
                                     float(weight_offset), stream);
    return output;
}

std::vector<tyloi::tensor::DenseTensor> qwen_rms_norm_pair_bf16_cuda(tyloi::tensor::DenseTensor first,
                                                                     tyloi::tensor::DenseTensor second,
                                                                     tyloi::tensor::DenseTensor first_weight,
                                                                     tyloi::tensor::DenseTensor second_weight,
                                                                     double eps, double weight_offset) {
    if (!(first.is_cuda() && first.is_contiguous() && first.scalar_type() == tyloi::tensor::kBFloat16 &&
          second.is_cuda() && second.is_contiguous() && second.scalar_type() == tyloi::tensor::kBFloat16))
        throw std::runtime_error("paired Qwen RMSNorm inputs must be cuda contiguous bf16");
    if (!(first_weight.is_cuda() && first_weight.is_contiguous() &&
          first_weight.scalar_type() == tyloi::tensor::kFloat32 && second_weight.is_cuda() &&
          second_weight.is_contiguous() && second_weight.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("paired Qwen RMSNorm weights must be cuda contiguous f32");
    const int D = (int)first.size(-1);
    if (!(D > 0 && second.size(-1) == D && first_weight.numel() == D && second_weight.numel() == D))
        throw std::runtime_error("paired Qwen RMSNorm widths must match");
    const int64_t first_count = first.numel();
    const int64_t total_count = first_count + second.numel();
    const int64_t total_rows = total_count / D;
    auto squared = ::tyloi::cuda::empty({total_rows, D}, first.options().dtype(tyloi::tensor::kFloat32));
    const int blocks = (int)std::min<int64_t>((total_count + NORM_BD - 1) / NORM_BD, 65535);
    auto stream = mfq_current_cuda_stream();
    tyloi::cuda::norm_raw::qwen_pair_square(first.data_ptr(), second.data_ptr(), squared.data_ptr<float>(), first_count,
                                            total_count, blocks, stream);
    auto mean = squared.mean(-1, true);
    auto first_output = ::tyloi::cuda::empty_like(first);
    auto second_output = ::tyloi::cuda::empty_like(second);
    tyloi::cuda::norm_raw::qwen_pair_finish(first.data_ptr(), second.data_ptr(), mean.data_ptr<float>(),
                                            first_weight.data_ptr<float>(), second_weight.data_ptr<float>(),
                                            first_output.data_ptr(), second_output.data_ptr(), first_count, total_count,
                                            D, blocks, float(eps), float(weight_offset), stream);
    return {first_output, second_output};
}

tyloi::tensor::DenseTensor minicpm_qk_norm_rope_cache_write_bf16_cuda(
    tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k, tyloi::tensor::DenseTensor v,
    tyloi::tensor::DenseTensor q_weight, tyloi::tensor::DenseTensor k_weight, tyloi::tensor::DenseTensor rope_pos,
    tyloi::tensor::DenseTensor write_pos, tyloi::tensor::DenseTensor cos, tyloi::tensor::DenseTensor sin,
    tyloi::tensor::DenseTensor k_cache, tyloi::tensor::DenseTensor v_cache, double eps, double weight_offset) {
    const auto bf16 = tyloi::tensor::kBFloat16;
    if (!(q.is_cuda() && k.is_cuda() && v.is_cuda() && q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
          q.scalar_type() == bf16 && k.scalar_type() == bf16 && v.scalar_type() == bf16))
        throw std::runtime_error("minicpm_qk_norm_rope_kv: q/k/v must be cuda contiguous bf16");
    if (!(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && q.size(0) == k.size(0) && q.size(1) == 32 && k.size(1) == 8 &&
          q.size(2) == 1 && k.size(2) == 1 && q.size(3) == 128 && k.size(3) == 128 && k.sizes() == v.sizes()))
        throw std::runtime_error("minicpm_qk_norm_rope_kv: expected Bx32x1x128 Q and Bx8x1x128 K/V");
    if (!(q_weight.is_cuda() && k_weight.is_cuda() && q_weight.is_contiguous() && k_weight.is_contiguous() &&
          q_weight.scalar_type() == tyloi::tensor::kFloat32 && k_weight.scalar_type() == tyloi::tensor::kFloat32 &&
          q_weight.numel() == 128 && k_weight.numel() == 128))
        throw std::runtime_error("minicpm_qk_norm_rope_kv: norm weights must be cuda contiguous f32[128]");
    if (!(k_cache.is_cuda() && v_cache.is_cuda() && k_cache.is_contiguous() && v_cache.is_contiguous() &&
          k_cache.scalar_type() == bf16 && v_cache.scalar_type() == bf16 && k_cache.sizes() == v_cache.sizes() &&
          k_cache.dim() == 4 && k_cache.size(0) == k.size(0) && k_cache.size(1) == 8 && k_cache.size(3) == 128))
        throw std::runtime_error("minicpm_qk_norm_rope_kv: cache shape mismatch");
    if (!(rope_pos.is_cuda() && write_pos.is_cuda() && rope_pos.is_contiguous() && write_pos.is_contiguous() &&
          rope_pos.scalar_type() == tyloi::tensor::kInt64 && write_pos.scalar_type() == tyloi::tensor::kInt64 &&
          rope_pos.numel() == 1 && write_pos.numel() == 1))
        throw std::runtime_error("minicpm_qk_norm_rope_kv: positions must be cuda contiguous int64[1]");
    if (!(cos.is_cuda() && sin.is_cuda() && cos.is_contiguous() && sin.is_contiguous() &&
          cos.scalar_type() == tyloi::tensor::kFloat32 && sin.scalar_type() == tyloi::tensor::kFloat32 &&
          cos.sizes() == sin.sizes() && cos.dim() == 2 && cos.size(1) == 64))
        throw std::runtime_error("minicpm_qk_norm_rope_kv: cos/sin must be matching f32 tables");

    auto stream = mfq_current_cuda_stream();
    auto q_out = ::tyloi::cuda::empty_like(q);
    const int B = (int)q.size(0);
    tyloi::cuda::norm_raw::minicpm_qk(q.data_ptr(), k.data_ptr(), v.data_ptr(), q_weight.data_ptr<float>(),
                                      k_weight.data_ptr<float>(), rope_pos.data_ptr<int64_t>(),
                                      write_pos.data_ptr<int64_t>(), cos.data_ptr<float>(), sin.data_ptr<float>(),
                                      q_out.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), B, int(cos.size(0)),
                                      int(k_cache.size(2)), float(eps), float(weight_offset), stream);
    return q_out;
}

std::vector<tyloi::tensor::DenseTensor> rms_norm_pair_f16_f32_offset_cuda(tyloi::tensor::DenseTensor first,
                                                                          tyloi::tensor::DenseTensor second,
                                                                          tyloi::tensor::DenseTensor first_weight,
                                                                          tyloi::tensor::DenseTensor second_weight,
                                                                          double eps, double weight_offset) {
    if (!(first.is_cuda() && first.is_contiguous() && first.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("paired RMSNorm first input must be CUDA contiguous fp16");
    if (!(second.is_cuda() && second.is_contiguous() && second.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("paired RMSNorm second input must be CUDA contiguous fp16");
    if (!(first_weight.is_cuda() && first_weight.is_contiguous() &&
          first_weight.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("paired RMSNorm first weight must be CUDA contiguous fp32");
    if (!(second_weight.is_cuda() && second_weight.is_contiguous() &&
          second_weight.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("paired RMSNorm second weight must be CUDA contiguous fp32");
    const int D = (int)first.size(-1);
    if (!(second.size(-1) == D))
        throw std::runtime_error("paired RMSNorm widths must match");
    if (!(first_weight.numel() == D && second_weight.numel() == D))
        throw std::runtime_error("paired RMSNorm weight lengths must match the input width");
    const int first_rows = (int)(first.numel() / D);
    const int second_rows = (int)(second.numel() / D);
    auto output_options = first.options().dtype(tyloi::tensor::kFloat32);
    auto first_out = ::tyloi::cuda::empty(first.sizes(), output_options);
    auto second_out = ::tyloi::cuda::empty(second.sizes(), output_options);
    tyloi::cuda::norm_raw::rms_pair_f16_f32(first.data_ptr(), second.data_ptr(), first_weight.data_ptr<float>(),
                                            second_weight.data_ptr<float>(), first_out.data_ptr<float>(),
                                            second_out.data_ptr<float>(), first_rows, second_rows, D, float(eps),
                                            float(weight_offset), mfq_current_cuda_stream());
    return {first_out, second_out};
}

tyloi::tensor::DenseTensor l2_norm_cuda(tyloi::tensor::DenseTensor x, double eps) {
    if (!(x.is_cuda() && x.is_contiguous() && x.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("l2_norm: x must be cuda contiguous f32");
    int D = (int)x.size(-1);
    int N = (int)(x.numel() / D);
    auto out = ::tyloi::cuda::empty_like(x);
    tyloi::cuda::norm_raw::l2(x.data_ptr<float>(), out.data_ptr<float>(), N, D, float(eps), mfq_current_cuda_stream());
    return out;
}
