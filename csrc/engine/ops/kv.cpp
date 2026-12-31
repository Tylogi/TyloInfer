#include "engine/ops/kv_storage.h"

#if TYLOINFER_HAS_CUDA
#include "engine/backends/cuda/ops/attention/kv/storage.h"
#endif

#include <limits>
#include <stdexcept>
#include <utility>

namespace tyloi::ops {

tensor::Tensor storage_view(const tensor::Tensor& arena, std::size_t offset, std::span<const std::int64_t> shape,
                            tensor::ScalarType dtype) {
    const auto* dense = arena.representation<tensor::DenseTensor>();
    const auto width = tensor::scalar_size(dtype);
    if (!dense || !dense->defined() || dense->is_encoded() || !dense->is_contiguous() ||
        dense->scalar_type() != tensor::kUInt8 || dense->dim() != 1 || !width ||
        (!dense->device().is_cuda() && dense->device() != tensor::Device{tensor::DeviceType::cpu, 0}) || offset % width)
        throw std::invalid_argument("storage view requires a contiguous CPU or CUDA byte arena");
    auto view = tensor::make_contiguous_view(nullptr, shape, dtype, dense->device());
    if (offset > dense->nbytes() || view.nbytes() > dense->nbytes() - offset ||
        offset > std::numeric_limits<std::size_t>::max() - dense->byte_offset())
        throw std::out_of_range("storage view exceeds its arena");
    return tensor::Tensor{dense->alias(view, dense->byte_offset() + offset)};
}

void bind_kv_chunk(tensor::Tensor keys, tensor::Tensor values, std::size_t index, const tensor::Tensor& key_chunk,
                   const tensor::Tensor& value_chunk) {
#if TYLOINFER_HAS_CUDA
    cuda::ops::bind_kv_chunk(std::move(keys), std::move(values), index, key_chunk, value_chunk);
#else
    throw std::invalid_argument("KV chunk pointer binding requires CUDA");
#endif
}

std::size_t gather_kv(std::span<const KvGatherRow> rows, const KvGatherWorkspace& workspace, const void* mapped_host) {
#if TYLOINFER_HAS_CUDA
    return cuda::ops::gather_kv(rows, workspace, mapped_host);
#else
    throw std::invalid_argument("fixed KV gather requires CUDA");
#endif
}

} // namespace tyloi::ops
