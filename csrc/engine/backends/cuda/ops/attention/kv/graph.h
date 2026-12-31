#pragma once

#include "engine/state/kv/view.h"

#include <limits>

namespace tyloi::cuda {

// A graph retains these fixed backing tensors and updates positions/lengths on
// device. Packed rows use the ordinary quantized attention path, not the dense
// contiguous-tail kernels. This checks storage only; callers own head ratios,
// query geometry and the lifetime of the captured backing.
inline bool supports_contiguous_kv_graph(const state::KvView& cache, tensor::Device device) {
    if (!device.is_cuda() || !cache.defined() || cache.paged() || cache.ring || cache.batch <= 0 || cache.heads <= 0 ||
        cache.head_dim <= 0 || (cache.dtype != tensor::kFloat16 && cache.dtype != tensor::kBFloat16) ||
        !state::kv_bits_valid(cache.quantization.bits))
        return false;
    const auto packed = cache.quantization.enabled();
    // Dense cached attention accepts at most 512 columns. TurboQuant rotates
    // rows to a power of two and has kernels through rotation width 1024.
    if (cache.head_dim > (packed ? 1024 : 512))
        return false;
    const auto key_width =
        packed ? state::kv_packed_width(int(cache.head_dim), cache.quantization.key_bits()) : cache.head_dim;
    const auto value_width =
        packed ? state::kv_packed_width(int(cache.head_dim), cache.quantization.value_bits()) : cache.head_dim;
    const auto dtype = packed ? tensor::kInt32 : cache.dtype;
    const auto valid = [&](const tensor::Tensor& tensor, std::int64_t width) {
        return tensor && !tensor.is_encoded() && tensor.device() == device && tensor.is_contiguous() &&
               tensor.dim() == 4 && tensor.scalar_type() == dtype && tensor.size(0) == cache.batch &&
               tensor.size(1) == cache.heads && tensor.size(2) > 0 &&
               tensor.size(2) <= std::numeric_limits<int>::max() && tensor.size(3) == width;
    };
    return valid(cache.physical_key, key_width) && valid(cache.physical_value, value_width) &&
           cache.physical_key.size(2) == cache.physical_value.size(2);
}

} // namespace tyloi::cuda
