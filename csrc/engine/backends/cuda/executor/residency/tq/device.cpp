#include "engine/backends/cuda/native/tensor/backend.h"
#include <climits>
#include "engine/weights/tables/tq.h"
::tyloi::encoding::TqTensor tq_view(::tyloi::DenseTensor image, const tyloi::TqLayout& layout, std::int64_t columns) {
    if (columns < 1 || columns > layout.width || layout.rows > INT_MAX || layout.width > INT_MAX)
        throw std::invalid_argument("invalid TQ CUDA logical shape");
    return ::tyloi::encoding::tq_tensor(image, layout.rows, columns, tq_image_layout(layout));
}

::tyloi::encoding::TqTensor promote_tq(const ::tyloi::encoding::TqTensor& weight, const ::tyloi::Device& device) {
    auto image = weight.image().to(device, false, false).contiguous();
    return ::tyloi::encoding::tq_tensor(image, weight.size(0), weight.size(1), weight.layout());
}

::tyloi::encoding::TqTensor to_device_tq(const std::vector<std::uint8_t>& blob, std::int64_t columns, int device,
                                         bool cuda) {
    const tyloi::TqLayout layout(blob.data(), blob.size());
    const auto image = tq_image(blob, layout);
    const MfqCudaGuard guard(device);
    auto storage =
        ::tyloi::cuda::from_blob(const_cast<std::uint8_t*>(image.data()), {static_cast<std::int64_t>(image.size())},
                                 ::tyloi::TensorOptions().dtype(::tyloi::kUInt8))
            .clone();
    if (cuda) {
        storage = storage.to(::tyloi::Device(::tyloi::kCUDA, device), false, false).contiguous();
    }
    return tq_view(std::move(storage), layout, columns);
}
