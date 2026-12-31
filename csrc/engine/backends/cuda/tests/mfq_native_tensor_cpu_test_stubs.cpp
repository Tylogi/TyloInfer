#include "engine/backends/cuda/native/tensor/tensor.h"

#include <stdexcept>

namespace tyloi::cuda {

tensor::DenseTensor empty_cuda(std::span<const std::int64_t>, const tensor::TensorOptions&) {
    throw std::runtime_error("CUDA is unavailable in the host-only tensor test");
}

tensor::DenseTensor empty_pinned(std::span<const std::int64_t>, const tensor::TensorOptions&) {
    throw std::runtime_error("pinned memory is unavailable in the host-only tensor test");
}

tensor::DenseTensor copy_or_convert_cuda(const tensor::DenseTensor&, const tensor::TensorOptions&) {
    throw std::runtime_error("CUDA is unavailable in the host-only tensor test");
}

void fill_cuda(tensor::DenseTensor&, double) {
    throw std::runtime_error("CUDA is unavailable in the host-only tensor test");
}

void copy_cuda(tensor::DenseTensor&, const tensor::DenseTensor&, bool) {
    throw std::runtime_error("CUDA is unavailable in the host-only tensor test");
}

tensor::DenseTensor make_contiguous_cuda(const tensor::DenseTensor&) {
    throw std::runtime_error("CUDA is unavailable in the host-only tensor test");
}

tensor::DenseTensor mean_cuda(const tensor::DenseTensor&, std::int64_t, bool) {
    throw std::runtime_error("CUDA is unavailable in the host-only tensor test");
}

#define TYLOINFER_HOST_CUDA_STUB(name, signature)                                                                      \
    tensor::DenseTensor name signature { throw std::runtime_error("CUDA is unavailable in the host-only tensor test"); }

TYLOINFER_HOST_CUDA_STUB(reduce_cuda, (const tensor::DenseTensor&, std::int64_t, bool, int))
TYLOINFER_HOST_CUDA_STUB(unary_cuda, (const tensor::DenseTensor&, int, double, double))
TYLOINFER_HOST_CUDA_STUB(binary_cuda, (const tensor::DenseTensor&, const tensor::DenseTensor&, int))
TYLOINFER_HOST_CUDA_STUB(scalar_binary_cuda, (const tensor::DenseTensor&, double, int, bool))
TYLOINFER_HOST_CUDA_STUB(index_select_cuda, (const tensor::DenseTensor&, std::int64_t, const tensor::DenseTensor&))
TYLOINFER_HOST_CUDA_STUB(gather_cuda, (const tensor::DenseTensor&, std::int64_t, const tensor::DenseTensor&))
TYLOINFER_HOST_CUDA_STUB(repeat_cuda, (const tensor::DenseTensor&, std::span<const std::int64_t>))
TYLOINFER_HOST_CUDA_STUB(repeat_interleave_cuda, (const tensor::DenseTensor&, std::int64_t, std::int64_t))
TYLOINFER_HOST_CUDA_STUB(masked_select_cuda, (const tensor::DenseTensor&, const tensor::DenseTensor&))

#undef TYLOINFER_HOST_CUDA_STUB

void scatter_cuda(tensor::DenseTensor&, std::int64_t, const tensor::DenseTensor&, const tensor::DenseTensor&, bool) {
    throw std::runtime_error("CUDA is unavailable in the host-only tensor test");
}
void index_copy_cuda(tensor::DenseTensor&, std::int64_t, const tensor::DenseTensor&, const tensor::DenseTensor&) {
    throw std::runtime_error("CUDA is unavailable in the host-only tensor test");
}
void index_fill_cuda(tensor::DenseTensor&, std::int64_t, const tensor::DenseTensor&, double) {
    throw std::runtime_error("CUDA is unavailable in the host-only tensor test");
}
void masked_fill_cuda(tensor::DenseTensor&, const tensor::DenseTensor&, double) {
    throw std::runtime_error("CUDA is unavailable in the host-only tensor test");
}

bool equal(const tensor::DenseTensor&, const tensor::DenseTensor&) {
    throw std::runtime_error("CUDA is unavailable in the host-only tensor test");
}
tensor::DenseTensor where(const tensor::DenseTensor&, const tensor::DenseTensor&, double) {
    throw std::runtime_error("CUDA is unavailable in the host-only tensor test");
}
tensor::DenseTensor arange(std::int64_t, const tensor::TensorOptions&) {
    throw std::runtime_error("CUDA is unavailable in the host-only tensor test");
}
tensor::DenseTensor operator<=(const tensor::DenseTensor&, const tensor::DenseTensor&) {
    throw std::runtime_error("CUDA is unavailable in the host-only tensor test");
}
tensor::DenseTensor operator+(const tensor::DenseTensor&, const tensor::DenseTensor&) {
    throw std::runtime_error("CUDA is unavailable in the host-only tensor test");
}
tensor::DenseTensor operator+(const tensor::DenseTensor&, double) {
    throw std::runtime_error("CUDA is unavailable in the host-only tensor test");
}

} // namespace tyloi::cuda
