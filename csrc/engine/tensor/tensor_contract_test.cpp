#include "engine/tensor/encoding/encoded.h"

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <std::size_t N>
std::shared_ptr<tyloi::tensor::TensorStorage> storage(std::array<std::uint8_t, N>& bytes, int* stream_calls = nullptr) {
    auto result = std::make_shared<tyloi::tensor::TensorStorage>();
    result->owner = std::shared_ptr<void>(std::make_shared<std::array<std::uint8_t, N>>(bytes));
    result->base = result->owner.get();
    result->bytes = bytes.size();
    if (stream_calls) {
        result->record_stream = [stream_calls](std::uintptr_t, std::shared_ptr<void>) { ++*stream_calls; };
    }
    return result;
}

class PairEncoded final : public tyloi::encoding::EncodedTensor {
  public:
    PairEncoded(tyloi::tensor::DenseTensor values, tyloi::tensor::DenseTensor scales)
        : values_(std::move(values)), scales_(std::move(scales)) {}
    std::vector<const tyloi::tensor::DenseTensor*> buffers() const override { return {&values_, &scales_}; }

  protected:
    std::shared_ptr<tyloi::encoding::EncodedTensor> cloned() const override {
        return std::make_shared<PairEncoded>(*this);
    }
    const tyloi::tensor::DenseTensor& primary() const override { return values_; }
    std::int64_t logical_rows() const override { return 2; }
    std::int64_t logical_columns() const override { return 4; }

  private:
    tyloi::tensor::DenseTensor values_;
    tyloi::tensor::DenseTensor scales_;
};

void test_scalar_precision() {
    auto data = std::make_shared<std::uint64_t>(UINT64_MAX);
    auto backing = std::make_shared<tyloi::tensor::TensorStorage>();
    backing->owner = data;
    backing->base = data.get();
    backing->bytes = sizeof(*data);
    auto view = tyloi::tensor::make_contiguous_view(data.get(), std::array<std::int64_t, 1>{1},
                                                    tyloi::tensor::ScalarType::uint64, tyloi::tensor::Device{});
    require(tyloi::tensor::DenseTensor(backing, view).item<std::uint64_t>() == *data, "uint64 scalar lost precision");
    view.scalar_type = tyloi::tensor::kInt64;
    *data = INT64_MAX;
    require(tyloi::tensor::DenseTensor(backing, view).item<std::int64_t>() == INT64_MAX, "int64 scalar lost precision");
}

void test_view_overflow_boundaries() {
    const std::array<std::int64_t, 2> too_wide = {std::numeric_limits<std::int64_t>::max(), 2};
    bool rejected = false;
    try {
        (void)tyloi::tensor::make_contiguous_view(nullptr, too_wide, tyloi::tensor::kUInt8, tyloi::tensor::Device{});
    } catch (const std::overflow_error&) {
        rejected = true;
    }
    require(rejected, "contiguous stride overflow must be rejected");

    std::array<std::uint8_t, 8> bytes{};
    auto backing = storage(bytes);
    auto view = tyloi::tensor::make_contiguous_view(backing->base, std::array<std::int64_t, 2>{2, 4},
                                                    tyloi::tensor::kUInt8, tyloi::tensor::Device{});
    rejected = false;
    try {
        (void)tyloi::tensor::reshape_view(view, too_wide);
    } catch (const std::overflow_error&) {
        rejected = true;
    }
    require(rejected, "reshape element overflow must be rejected");
}

void test_empty_and_zero_element_handles() {
    tyloi::tensor::Tensor empty;
    require(!empty.defined() && empty.numel() == 0, "empty handle semantics changed");
    std::array<std::uint8_t, 1> bytes{};
    auto backing = storage(bytes);
    auto zero_view = tyloi::tensor::make_contiguous_view(backing->base, std::array<std::int64_t, 1>{0},
                                                         tyloi::tensor::kUInt8, tyloi::tensor::Device{});
    tyloi::tensor::Tensor zero{tyloi::tensor::DenseTensor(backing, zero_view)};
    require(zero.defined() && zero.numel() == 0, "zero-element tensor must remain defined");
}

void test_backing_dedup_and_encoded_lifetime() {
    std::array<std::uint8_t, 8> bytes{};
    int stream_calls = 0;
    auto backing = storage(bytes, &stream_calls);
    const auto view = tyloi::tensor::make_contiguous_view(backing->base, std::array<std::int64_t, 1>{8},
                                                          tyloi::tensor::kUInt8, tyloi::tensor::Device{});
    const tyloi::tensor::DenseTensor first(backing, view);
    const tyloi::tensor::DenseTensor second = first.alias(view, 0);
    const std::array<const tyloi::tensor::DenseTensor*, 2> aliases = {&first, &second};
    require(tyloi::tensor::backing_bytes(aliases) == bytes.size(), "aliased backing must be counted once");

    PairEncoded encoded(first, second);
    require(encoded.backing_nbytes() == bytes.size(), "encoded backing must deduplicate physical storage");
    encoded.record_stream(7, std::make_shared<int>(1));
    require(stream_calls == 2, "all encoded buffers must record stream lifetime");
}

} // namespace

int main() {
    test_scalar_precision();
    test_view_overflow_boundaries();
    test_empty_and_zero_element_handles();
    test_backing_dedup_and_encoded_lifetime();
}
