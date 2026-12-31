#include "backend.h"
#include "engine/backends/cuda/kernels/moe/raw.h"
#include <stdexcept>
#include <sstream>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>
namespace {
void check_same_device(const tyloi::tensor::DenseTensor& first, const tyloi::tensor::DenseTensor& value,
                       const char* name) {
    if (!(value.device() == first.device())) {
        std::ostringstream failure;
        failure << name << " must be on " << first.device();
        throw std::runtime_error(failure.str());
    }
}
} // namespace
std::vector<tyloi::tensor::DenseTensor> moe_topk_cuda(tyloi::tensor::DenseTensor logits, int64_t top_k,
                                                      bool use_sigmoid, bool use_sqrt_softplus, bool normalize,
                                                      bool delayed_softmax,
                                                      MfqOptional<tyloi::tensor::DenseTensor> bias, double norm_floor,
                                                      double scale) {
    if (!(logits.is_cuda() && logits.is_contiguous() && logits.dim() == 2))
        throw std::runtime_error("logits must be contiguous CUDA [tokens, experts]");
    if (!(logits.scalar_type() == tyloi::tensor::kFloat32 || logits.scalar_type() == tyloi::tensor::kFloat16 ||
          logits.scalar_type() == tyloi::tensor::kBFloat16))
        throw std::runtime_error("logits must be float16, bfloat16 or float32");
    const int rows = static_cast<int>(logits.size(0));
    const int experts = static_cast<int>(logits.size(1));
    if (!(rows > 0 && experts > 0))
        throw std::runtime_error("logits dimensions must be nonzero");
    if (!(top_k >= 1 && top_k <= 32 && top_k <= experts))
        throw std::runtime_error("top_k must be in [1, min(32, experts)]");
    if (!(!(normalize && delayed_softmax)))
        throw std::runtime_error("selected-weight normalization and delayed softmax are mutually exclusive");
    if (!(!(use_sigmoid && delayed_softmax)))
        throw std::runtime_error("sigmoid routing and delayed softmax are mutually exclusive");
    if (!(!(use_sqrt_softplus && delayed_softmax)))
        throw std::runtime_error("sqrt-softplus routing and delayed softmax are mutually exclusive");
    if (!(!(use_sigmoid && use_sqrt_softplus)))
        throw std::runtime_error("sigmoid and sqrt-softplus routing are mutually exclusive");
    const float* bias_ptr = nullptr;
    int bias_stride = 0;
    if (bias.has_value()) {
        auto& value = bias.value();
        if (!(value.is_cuda() && value.is_contiguous() && value.scalar_type() == tyloi::tensor::kFloat32 &&
              (value.numel() == experts || (value.dim() == 2 && value.size(0) == rows && value.size(1) == experts))))
            throw std::runtime_error("bias must be contiguous CUDA float32 [experts] or [tokens, experts]");
        check_same_device(logits, value, "bias");
        bias_ptr = value.data_ptr<float>();
        bias_stride = value.numel() == experts ? 0 : experts;
    }

    auto ids = ::tyloi::cuda::empty({rows, top_k}, logits.options().dtype(tyloi::tensor::kInt32));
    auto weights = ::tyloi::cuda::empty({rows, top_k}, logits.options().dtype(tyloi::tensor::kFloat32));
    const cudaStream_t stream = mfq_current_cuda_stream();
    using Kernel = tyloi::cuda::moe_raw::RouterKernel;
    Kernel kernel = Kernel::generic;
    if (rows == 1 && experts == 128 && top_k == 8 && logits.scalar_type() == tyloi::tensor::kFloat32 && !bias_ptr &&
        !use_sigmoid && !normalize && delayed_softmax && scale == 1.0)
        kernel = Kernel::fixed_128;
    else if (rows == 1 && experts == 256 && top_k == 8 && logits.scalar_type() == tyloi::tensor::kFloat32 &&
             !bias_ptr && !use_sigmoid && !use_sqrt_softplus && !normalize && delayed_softmax && scale == 1.0)
        kernel = Kernel::fixed_256;
    else if (rows == 1 && experts == 256 && top_k == 6 && logits.scalar_type() == tyloi::tensor::kFloat32 &&
             logits.scalar_type() == tyloi::tensor::kFloat32 && !use_sigmoid && use_sqrt_softplus && normalize &&
             !delayed_softmax)
        kernel = Kernel::fixed_sqrt_256;
    else {
        if ((rows == 1 || rows <= 6) && experts == 512 && top_k == 10 && !bias_ptr && !use_sigmoid &&
            !use_sqrt_softplus && normalize && !delayed_softmax)
            kernel = Kernel::fixed_512;
        else {
            if (experts <= 512)
                kernel = Kernel::cached;
        }
    }
    tyloi::cuda::moe_raw::Router args{logits.data_ptr(),
                                      bias_ptr,
                                      ids.data_ptr<int32_t>(),
                                      weights.data_ptr<float>(),
                                      rows,
                                      experts,
                                      bias_stride,
                                      int(top_k),
                                      use_sigmoid,
                                      use_sqrt_softplus,
                                      normalize,
                                      delayed_softmax,
                                      float(norm_floor),
                                      float(scale),
                                      logits.scalar_type() == tyloi::tensor::kFloat16 ? tyloi::cuda::NumericType::f16
                                      : logits.scalar_type() == tyloi::tensor::kBFloat16
                                          ? tyloi::cuda::NumericType::bf16
                                          : tyloi::cuda::NumericType::f32,
                                      kernel};
    tyloi::cuda::moe_raw::topk(args, stream);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return {ids, weights};
}

tyloi::tensor::DenseTensor moe_sqrtsoftplus_weights_cuda(tyloi::tensor::DenseTensor logits,
                                                         tyloi::tensor::DenseTensor ids, double norm_floor,
                                                         double scale) {
    if (!(logits.is_cuda() && logits.is_contiguous() && logits.dim() == 2))
        throw std::runtime_error("logits must be contiguous CUDA [tokens, experts]");
    if (!(logits.scalar_type() == tyloi::tensor::kFloat32 || logits.scalar_type() == tyloi::tensor::kFloat16 ||
          logits.scalar_type() == tyloi::tensor::kBFloat16))
        throw std::runtime_error("logits must be float16, bfloat16 or float32");
    if (!(ids.is_cuda() && ids.is_contiguous() && ids.dim() == 2 && ids.scalar_type() == tyloi::tensor::kInt32))
        throw std::runtime_error("ids must be contiguous CUDA int32 [tokens, top_k]");
    check_same_device(logits, ids, "ids");
    if (!(ids.size(0) == logits.size(0)))
        throw std::runtime_error("ids and logits must have the same token count");
    const int rows = static_cast<int>(logits.size(0));
    const int experts = static_cast<int>(logits.size(1));
    const int top_k = static_cast<int>(ids.size(1));
    if (!(rows > 0 && experts > 0))
        throw std::runtime_error("logits dimensions must be nonzero");
    if (!(top_k >= 1 && top_k <= 32 && top_k <= experts))
        throw std::runtime_error("top_k must be in [1, min(32, experts)]");

    auto weights = ::tyloi::cuda::empty(ids.sizes(), logits.options().dtype(tyloi::tensor::kFloat32));
    tyloi::cuda::moe_raw::sqrt_weights(logits.data_ptr(), ids.data_ptr<int32_t>(), weights.data_ptr<float>(), rows,
                                       experts, top_k, float(norm_floor), float(scale),
                                       logits.scalar_type() == tyloi::tensor::kFloat16 ? tyloi::cuda::NumericType::f16
                                       : logits.scalar_type() == tyloi::tensor::kBFloat16
                                           ? tyloi::cuda::NumericType::bf16
                                           : tyloi::cuda::NumericType::f32,
                                       mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return weights;
}
tyloi::tensor::DenseTensor moe_weighted_reduce_cuda(tyloi::tensor::DenseTensor pair_output,
                                                    tyloi::tensor::DenseTensor weights) {
    const auto dtype = pair_output.scalar_type();
    if (!(pair_output.is_cuda() && pair_output.is_contiguous() &&
          (dtype == tyloi::tensor::kFloat16 || dtype == tyloi::tensor::kBFloat16 || dtype == tyloi::tensor::kFloat32) &&
          pair_output.dim() == 3))
        throw std::runtime_error("pair_output must be contiguous CUDA f16/bf16/f32 [tokens, routes, width]");
    if (!(weights.is_cuda() && weights.is_contiguous() && weights.scalar_type() == tyloi::tensor::kFloat32 &&
          weights.dim() == 2))
        throw std::runtime_error("weights must be contiguous CUDA float32 [tokens, routes]");
    if (!(pair_output.size(0) == weights.size(0) && pair_output.size(1) == weights.size(1)))
        throw std::runtime_error("pair_output and weights leading dimensions must match");
    check_same_device(pair_output, weights, "weights");
    const int tokens = static_cast<int>(pair_output.size(0));
    const int routes = static_cast<int>(pair_output.size(1));
    const int width = static_cast<int>(pair_output.size(2));
    auto output = ::tyloi::cuda::empty({tokens, width}, pair_output.options());
    const auto type = dtype == tyloi::tensor::kFloat16    ? tyloi::cuda::NumericType::f16
                      : dtype == tyloi::tensor::kBFloat16 ? tyloi::cuda::NumericType::bf16
                                                          : tyloi::cuda::NumericType::f32;
    tyloi::cuda::moe_raw::reduce(pair_output.data_ptr(), weights.data_ptr<float>(), output.data_ptr(), tokens, routes,
                                 width, type, mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

tyloi::tensor::DenseTensor moe_swiglu_sigmoid_table_cuda() {
    auto table = ::tyloi::cuda::empty(
        {2, 65536}, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat16));
    tyloi::cuda::moe_raw::sigmoid_table(table.data_ptr(), mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return table;
}

tyloi::tensor::DenseTensor moe_swiglu_rounded_cuda(tyloi::tensor::DenseTensor gate, tyloi::tensor::DenseTensor up,
                                                   tyloi::tensor::DenseTensor sigmoid_table) {
    if (!(gate.is_cuda() && up.is_cuda() && gate.get_device() == up.get_device() && gate.is_contiguous() &&
          up.is_contiguous() && gate.scalar_type() == tyloi::tensor::kFloat16 &&
          up.scalar_type() == tyloi::tensor::kFloat16 && gate.dim() == 3 && gate.sizes() == up.sizes()))
        throw std::runtime_error(
            "rounded SwiGLU requires matching contiguous CUDA float16 [tokens,routes,width] projections");
    if (!(gate.size(0) > 0 && gate.size(1) > 0 && gate.size(2) > 0))
        throw std::runtime_error("rounded SwiGLU dimensions must be positive");
    if (!(sigmoid_table.is_cuda() && sigmoid_table.get_device() == gate.get_device() && sigmoid_table.is_contiguous() &&
          sigmoid_table.scalar_type() == tyloi::tensor::kFloat16 && sigmoid_table.dim() == 2 &&
          sigmoid_table.size(0) == 2 && sigmoid_table.size(1) == 65536))
        throw std::runtime_error(
            "rounded SwiGLU requires its canonical float/double sigmoid table on the projection device");
    auto output = ::tyloi::cuda::empty(gate.sizes(), gate.options());
    tyloi::cuda::moe_raw::rounded(gate.data_ptr(), up.data_ptr(), sigmoid_table.data_ptr(), output.data_ptr(),
                                  gate.numel(), gate.size(0) * gate.size(1) > 1, mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

tyloi::tensor::DenseTensor moe_swiglu_split_cuda(tyloi::tensor::DenseTensor gate_up) {
    if (!(gate_up.is_cuda() && gate_up.is_contiguous() && gate_up.scalar_type() == tyloi::tensor::kFloat16 &&
          gate_up.dim() == 3))
        throw std::runtime_error("gate_up must be contiguous CUDA float16 [tokens, routes, 2 * width]");
    if (!(gate_up.size(2) > 0 && gate_up.size(2) % 2 == 0))
        throw std::runtime_error("gate_up width must be positive and even");
    const int tokens = static_cast<int>(gate_up.size(0));
    const int routes = static_cast<int>(gate_up.size(1));
    const int width = static_cast<int>(gate_up.size(2) / 2);
    if (!(tokens > 0 && routes > 0))
        throw std::runtime_error("gate_up leading dimensions must be nonzero");
    auto output = ::tyloi::cuda::empty({tokens, routes, width}, gate_up.options());
    tyloi::cuda::moe_raw::glu(gate_up.data_ptr(), output.data_ptr(), tokens * routes, width, false,
                              mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

tyloi::tensor::DenseTensor moe_geglu_split_cuda(tyloi::tensor::DenseTensor gate_up) {
    if (!(gate_up.is_cuda() && gate_up.is_contiguous() && gate_up.scalar_type() == tyloi::tensor::kFloat16 &&
          gate_up.dim() >= 2))
        throw std::runtime_error("gate_up must be contiguous CUDA float16 [..., 2 * width]");
    if (!(gate_up.size(-1) > 0 && gate_up.size(-1) % 2 == 0))
        throw std::runtime_error("gate_up width must be positive and even");
    const int width = static_cast<int>(gate_up.size(-1) / 2);
    const int64_t rows64 = gate_up.numel() / (2 * width);
    if (!(rows64 > 0 && rows64 <= INT_MAX))
        throw std::runtime_error("gate_up row count is unsupported");
    auto shape = gate_up.sizes().vec();
    shape.back() = width;
    auto output = ::tyloi::cuda::empty(shape, gate_up.options());
    tyloi::cuda::moe_raw::glu(gate_up.data_ptr(), output.data_ptr(), static_cast<int>(rows64), width, true,
                              mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

tyloi::tensor::DenseTensor moe_apply_expert_scale_cuda(tyloi::tensor::DenseTensor weights,
                                                       tyloi::tensor::DenseTensor ids,
                                                       tyloi::tensor::DenseTensor scales) {
    if (!(weights.is_cuda() && weights.is_contiguous() && weights.scalar_type() == tyloi::tensor::kFloat32 &&
          weights.dim() == 2))
        throw std::runtime_error("weights must be contiguous CUDA float32 [tokens, routes]");
    if (!(ids.is_cuda() && ids.is_contiguous() && ids.scalar_type() == tyloi::tensor::kInt32 &&
          ids.sizes() == weights.sizes()))
        throw std::runtime_error("ids must be contiguous CUDA int32 with the same shape as weights");
    if (!(scales.is_cuda() && scales.is_contiguous() && scales.scalar_type() == tyloi::tensor::kFloat32 &&
          scales.dim() == 1))
        throw std::runtime_error("scales must be contiguous CUDA float32 [experts]");
    check_same_device(weights, ids, "ids");
    check_same_device(weights, scales, "scales");
    const int64_t total64 = weights.numel();
    if (!(total64 <= INT_MAX))
        throw std::runtime_error("expert scale tensor is too large");
    tyloi::cuda::moe_raw::expert_scale(weights.data_ptr<float>(), ids.data_ptr<int32_t>(), scales.data_ptr<float>(),
                                       static_cast<int>(total64), mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return weights;
}

tyloi::tensor::DenseTensor moe_add_shared_gate_cuda(tyloi::tensor::DenseTensor routed,
                                                    tyloi::tensor::DenseTensor shared,
                                                    tyloi::tensor::DenseTensor gate_logits) {
    if (!(routed.is_cuda() && routed.is_contiguous() && routed.scalar_type() == tyloi::tensor::kFloat16 &&
          routed.dim() == 2))
        throw std::runtime_error("routed must be contiguous CUDA float16 [tokens, width]");
    if (!(shared.is_cuda() && shared.is_contiguous() && shared.scalar_type() == tyloi::tensor::kFloat16 &&
          shared.sizes() == routed.sizes()))
        throw std::runtime_error("shared must match routed as contiguous CUDA float16");
    if (!(gate_logits.is_cuda() && gate_logits.is_contiguous() &&
          gate_logits.scalar_type() == tyloi::tensor::kFloat32 && gate_logits.dim() == 2 &&
          gate_logits.size(0) == routed.size(0) && gate_logits.size(1) == 1))
        throw std::runtime_error("gate_logits must be contiguous CUDA float32 [tokens, 1]");
    check_same_device(routed, shared, "shared");
    check_same_device(routed, gate_logits, "gate_logits");
    const int rows = static_cast<int>(routed.size(0));
    const int width = static_cast<int>(routed.size(1));
    auto output = ::tyloi::cuda::empty_like(routed);
    tyloi::cuda::moe_raw::add_shared(routed.data_ptr(), shared.data_ptr(), gate_logits.data_ptr<float>(),
                                     output.data_ptr(), rows, width, mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

tyloi::tensor::DenseTensor moe_weighted_reduce_shared_gate_cuda(tyloi::tensor::DenseTensor pair_output,
                                                                tyloi::tensor::DenseTensor weights,
                                                                tyloi::tensor::DenseTensor shared,
                                                                tyloi::tensor::DenseTensor gate_logits) {
    if (!(pair_output.is_cuda() && pair_output.is_contiguous() &&
          pair_output.scalar_type() == tyloi::tensor::kFloat16 && pair_output.dim() == 3))
        throw std::runtime_error("pair_output must be contiguous CUDA float16 [tokens, routes, width]");
    if (!(weights.is_cuda() && weights.is_contiguous() && weights.scalar_type() == tyloi::tensor::kFloat32 &&
          weights.dim() == 2 && pair_output.size(0) == weights.size(0) && pair_output.size(1) == weights.size(1)))
        throw std::runtime_error("weights must match pair_output as contiguous CUDA float32 [tokens, routes]");
    if (!(shared.is_cuda() && shared.is_contiguous() && shared.scalar_type() == tyloi::tensor::kFloat16 &&
          shared.dim() == 2 && shared.size(0) == pair_output.size(0) && shared.size(1) == pair_output.size(2)))
        throw std::runtime_error("shared must be contiguous CUDA float16 [tokens, width]");
    if (!(gate_logits.is_cuda() && gate_logits.is_contiguous() &&
          gate_logits.scalar_type() == tyloi::tensor::kFloat32 && gate_logits.dim() == 2 &&
          gate_logits.size(0) == pair_output.size(0) && gate_logits.size(1) == 1))
        throw std::runtime_error("gate_logits must be contiguous CUDA float32 [tokens, 1]");
    check_same_device(pair_output, weights, "weights");
    check_same_device(pair_output, shared, "shared");
    check_same_device(pair_output, gate_logits, "gate_logits");
    const int tokens = static_cast<int>(pair_output.size(0));
    const int routes = static_cast<int>(pair_output.size(1));
    const int width = static_cast<int>(pair_output.size(2));
    auto output = ::tyloi::cuda::empty({tokens, width}, pair_output.options());
    tyloi::cuda::moe_raw::reduce_shared(pair_output.data_ptr(), weights.data_ptr<float>(), shared.data_ptr(),
                                        gate_logits.data_ptr<float>(), output.data_ptr(), tokens, routes, width,
                                        mfq_current_cuda_stream());
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

namespace {
void build_expert_map(const tyloi::tensor::DenseTensor& ids, int experts, int tile_m,
                      tyloi::tensor::DenseTensor& counts, tyloi::tensor::DenseTensor& cursors,
                      tyloi::tensor::DenseTensor& ids_dst, tyloi::tensor::DenseTensor& expert_bounds,
                      tyloi::tensor::DenseTensor& tile_bounds, tyloi::tensor::DenseTensor& tile_experts,
                      cudaStream_t stream, tyloi::tensor::DenseTensor* secondary_tile_bounds = nullptr,
                      tyloi::tensor::DenseTensor* secondary_tile_experts = nullptr, int secondary_tile_m = 0,
                      tyloi::tensor::DenseTensor* tertiary_tile_bounds = nullptr,
                      tyloi::tensor::DenseTensor* tertiary_tile_experts = nullptr, int tertiary_tile_m = 0) {
    const int pairs = static_cast<int>(ids.numel());
    const bool has_secondary = secondary_tile_bounds != nullptr;
    const bool has_tertiary = tertiary_tile_bounds != nullptr;
    if (!(has_secondary == (secondary_tile_experts != nullptr)))
        throw std::runtime_error("secondary tile bounds and experts must be provided together");
    if (!(!has_secondary || secondary_tile_m > 0))
        throw std::runtime_error("secondary_tile_m must be positive");
    if (!(has_tertiary == (tertiary_tile_experts != nullptr)))
        throw std::runtime_error("tertiary tile bounds and experts must be provided together");
    if (!(!has_tertiary || tertiary_tile_m > 0))
        throw std::runtime_error("tertiary_tile_m must be positive");
    if (!(counts.is_cuda() && counts.is_contiguous() && counts.scalar_type() == tyloi::tensor::kInt32 &&
          counts.numel() >= experts))
        throw std::runtime_error("counts workspace is too small");
    if (!(cursors.is_cuda() && cursors.is_contiguous() && cursors.scalar_type() == tyloi::tensor::kInt32 &&
          cursors.numel() >= experts))
        throw std::runtime_error("cursors workspace is too small");
    if (!(ids_dst.is_cuda() && ids_dst.is_contiguous() && ids_dst.scalar_type() == tyloi::tensor::kInt32 &&
          ids_dst.numel() >= pairs))
        throw std::runtime_error("ids_dst workspace is too small");
    if (!(expert_bounds.is_cuda() && expert_bounds.is_contiguous() &&
          expert_bounds.scalar_type() == tyloi::tensor::kInt32 && expert_bounds.numel() >= experts + 1))
        throw std::runtime_error("expert_bounds workspace is too small");
    if (!(tile_bounds.is_cuda() && tile_bounds.is_contiguous() && tile_bounds.scalar_type() == tyloi::tensor::kInt32 &&
          tile_bounds.numel() >= experts + 1))
        throw std::runtime_error("tile_bounds workspace is too small");
    if (!(tile_experts.is_cuda() && tile_experts.is_contiguous() &&
          tile_experts.scalar_type() == tyloi::tensor::kInt32 && tile_experts.numel() >= pairs))
        throw std::runtime_error("tile_experts workspace is too small");
    if (has_secondary) {
        if (!(secondary_tile_bounds->is_cuda() && secondary_tile_bounds->is_contiguous() &&
              secondary_tile_bounds->scalar_type() == tyloi::tensor::kInt32 &&
              secondary_tile_bounds->numel() >= experts + 1))
            throw std::runtime_error("secondary tile_bounds workspace is too small");
        if (!(secondary_tile_experts->is_cuda() && secondary_tile_experts->is_contiguous() &&
              secondary_tile_experts->scalar_type() == tyloi::tensor::kInt32 &&
              secondary_tile_experts->numel() >= pairs))
            throw std::runtime_error("secondary tile_experts workspace is too small");
    }
    if (has_tertiary) {
        if (!(tertiary_tile_bounds->is_cuda() && tertiary_tile_bounds->is_contiguous() &&
              tertiary_tile_bounds->scalar_type() == tyloi::tensor::kInt32 &&
              tertiary_tile_bounds->numel() >= experts + 1))
            throw std::runtime_error("tertiary tile_bounds workspace is too small");
        if (!(tertiary_tile_experts->is_cuda() && tertiary_tile_experts->is_contiguous() &&
              tertiary_tile_experts->scalar_type() == tyloi::tensor::kInt32 && tertiary_tile_experts->numel() >= pairs))
            throw std::runtime_error("tertiary tile_experts workspace is too small");
    }
    check_same_device(ids, counts, "counts");
    check_same_device(ids, cursors, "cursors");
    check_same_device(ids, ids_dst, "ids_dst");
    check_same_device(ids, expert_bounds, "expert_bounds");
    check_same_device(ids, tile_bounds, "tile_bounds");
    check_same_device(ids, tile_experts, "tile_experts");
    if (has_secondary) {
        check_same_device(ids, *secondary_tile_bounds, "secondary_tile_bounds");
        check_same_device(ids, *secondary_tile_experts, "secondary_tile_experts");
    }
    if (has_tertiary) {
        check_same_device(ids, *tertiary_tile_bounds, "tertiary_tile_bounds");
        check_same_device(ids, *tertiary_tile_experts, "tertiary_tile_experts");
    }

    int32_t* secondary_bounds_ptr = has_secondary ? secondary_tile_bounds->data_ptr<int32_t>() : nullptr;
    int32_t* secondary_experts_ptr = has_secondary ? secondary_tile_experts->data_ptr<int32_t>() : nullptr;
    int32_t* tertiary_bounds_ptr = has_tertiary ? tertiary_tile_bounds->data_ptr<int32_t>() : nullptr;
    int32_t* tertiary_experts_ptr = has_tertiary ? tertiary_tile_experts->data_ptr<int32_t>() : nullptr;

    tyloi::cuda::moe_raw::RouteMap map{ids.data_ptr<int32_t>(),
                                       counts.data_ptr<int32_t>(),
                                       cursors.data_ptr<int32_t>(),
                                       ids_dst.data_ptr<int32_t>(),
                                       expert_bounds.data_ptr<int32_t>(),
                                       tile_bounds.data_ptr<int32_t>(),
                                       tile_experts.data_ptr<int32_t>(),
                                       secondary_bounds_ptr,
                                       secondary_experts_ptr,
                                       tertiary_bounds_ptr,
                                       tertiary_experts_ptr,
                                       pairs,
                                       experts,
                                       tile_m,
                                       secondary_tile_m,
                                       tertiary_tile_m};
    tyloi::cuda::moe_raw::build_map(map, stream);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace
std::vector<tyloi::tensor::DenseTensor> moe_build_expert_map_cuda(tyloi::tensor::DenseTensor ids, int64_t n_experts,
                                                                  int64_t tile_m) {
    if (!(ids.is_cuda() && ids.is_contiguous() && ids.scalar_type() == tyloi::tensor::kInt32 && ids.dim() == 2))
        throw std::runtime_error("ids must be contiguous CUDA int32 [tokens, routes]");
    if (!(n_experts > 0 && n_experts <= 4096))
        throw std::runtime_error("n_experts must be in [1, 4096]");
    if (!(tile_m > 0 && tile_m <= 1024))
        throw std::runtime_error("tile_m must be in [1, 1024]");
    const int experts = static_cast<int>(n_experts);
    const int pairs = static_cast<int>(ids.numel());
    auto options = ids.options();
    auto counts = ::tyloi::cuda::empty({experts}, options);
    auto cursors = ::tyloi::cuda::empty({experts}, options);
    auto ids_dst = ::tyloi::cuda::empty({pairs}, options);
    auto expert_bounds = ::tyloi::cuda::empty({experts + 1}, options);
    auto tile_bounds = ::tyloi::cuda::empty({experts + 1}, options);
    auto tile_experts = ::tyloi::cuda::empty({pairs}, options);
    const cudaStream_t stream = mfq_current_cuda_stream();
    build_expert_map(ids, experts, static_cast<int>(tile_m), counts, cursors, ids_dst, expert_bounds, tile_bounds,
                     tile_experts, stream);
    return {ids_dst, expert_bounds, tile_bounds, tile_experts, counts};
}
std::vector<tyloi::tensor::DenseTensor> moe_build_expert_maps_cuda(tyloi::tensor::DenseTensor ids, int64_t n_experts,
                                                                   int64_t tile_m, int64_t secondary_tile_m,
                                                                   int64_t tertiary_tile_m) {
    if (!(ids.is_cuda() && ids.is_contiguous() && ids.scalar_type() == tyloi::tensor::kInt32 && ids.dim() == 2))
        throw std::runtime_error("ids must be contiguous CUDA int32 [tokens, routes]");
    if (!(n_experts > 0 && n_experts <= 4096))
        throw std::runtime_error("n_experts must be in [1, 4096]");
    if (!(tile_m > 0 && tile_m <= 1024 && secondary_tile_m > 0 && secondary_tile_m <= 1024))
        throw std::runtime_error("tile sizes must be in [1, 1024]");
    if (!(tertiary_tile_m >= 0 && tertiary_tile_m <= 1024))
        throw std::runtime_error("tertiary tile size must be zero or in [1, 1024]");
    const int experts = static_cast<int>(n_experts);
    const int pairs = static_cast<int>(ids.numel());
    auto options = ids.options();
    auto counts = ::tyloi::cuda::empty({experts}, options);
    auto cursors = ::tyloi::cuda::empty({experts}, options);
    auto ids_dst = ::tyloi::cuda::empty({pairs}, options);
    auto expert_bounds = ::tyloi::cuda::empty({experts + 1}, options);
    auto tile_bounds = ::tyloi::cuda::empty({experts + 1}, options);
    auto tile_experts = ::tyloi::cuda::empty({pairs}, options);
    auto secondary_tile_bounds = ::tyloi::cuda::empty({experts + 1}, options);
    auto secondary_tile_experts = ::tyloi::cuda::empty({pairs}, options);
    const bool has_tertiary = tertiary_tile_m > 0;
    tyloi::tensor::DenseTensor tertiary_tile_bounds;
    tyloi::tensor::DenseTensor tertiary_tile_experts;
    if (has_tertiary) {
        tertiary_tile_bounds = ::tyloi::cuda::empty({experts + 1}, options);
        tertiary_tile_experts = ::tyloi::cuda::empty({pairs}, options);
    }
    const cudaStream_t stream = mfq_current_cuda_stream();
    build_expert_map(ids, experts, static_cast<int>(tile_m), counts, cursors, ids_dst, expert_bounds, tile_bounds,
                     tile_experts, stream, &secondary_tile_bounds, &secondary_tile_experts,
                     static_cast<int>(secondary_tile_m), has_tertiary ? &tertiary_tile_bounds : nullptr,
                     has_tertiary ? &tertiary_tile_experts : nullptr, static_cast<int>(tertiary_tile_m));
    std::vector<tyloi::tensor::DenseTensor> result{ids_dst, expert_bounds,         tile_bounds,           tile_experts,
                                                   counts,  secondary_tile_bounds, secondary_tile_experts};
    if (has_tertiary) {
        result.push_back(tertiary_tile_bounds);
        result.push_back(tertiary_tile_experts);
    }
    return result;
}
