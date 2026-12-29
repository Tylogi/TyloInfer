#include "tests/support/check.h"
#include "engine/tensor/tensor.h"

#include <array>
#include <cstdint>
#include <stdexcept>

using test_check::require;

int main() {
    using tyloi::Device;
    using tyloi::DeviceType;
    using tyloi::ScalarType;

    std::array<std::uint16_t, 24> storage{};
    const std::array<std::int64_t, 3> shape = {2, 3, 4};
    const auto source =
        tyloi::make_contiguous_view(storage.data(), shape, ScalarType::float16, Device{DeviceType::cuda, 1});
    require(source.defined());
    require(source.rank == 3);
    require(source.size(-1) == 4);
    require(source.stride(0) == 12);
    require(source.numel() == 24);
    require(source.nbytes() == 48);
    require(source.is_contiguous());

    const std::array<std::int64_t, 2> inferred = {-1, 6};
    const auto reshaped = tyloi::reshape_view(source, inferred);
    require(reshaped.size(0) == 4);
    require(reshaped.size(1) == 6);
    require(reshaped.is_contiguous());

    const auto transposed = tyloi::transpose_view(reshaped, 0, 1);
    require(transposed.size(0) == 6);
    require(transposed.size(1) == 4);
    require(!transposed.is_contiguous());

    bool rejected = false;
    try {
        const std::array<std::int64_t, 2> incompatible = {5, 5};
        (void)tyloi::reshape_view(source, incompatible);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected);

    rejected = false;
    try {
        const std::array<std::int64_t, 2> ambiguous = {-1, -1};
        (void)tyloi::reshape_view(source, ambiguous);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected);
}
