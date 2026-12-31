#include "tests/support/check.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/memory/host.h"

#include <array>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <future>
#include <vector>

using tyloi::test::require;

int main() {
    using namespace tyloi::cuda;
    using namespace tyloi;

    const auto before = memory::tensor_host_bytes.load();
    tyloi::tensor::DenseTensor retained_view;
    {
        auto storage = empty({16}, tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kFloat32));
        retained_view = storage.narrow(0, 3, 4);
        require(memory::tensor_host_bytes.load() == before + 16 * sizeof(float));
    }
    require(memory::tensor_host_bytes.load() == before + 16 * sizeof(float));
    retained_view = {};
    require(memory::tensor_host_bytes.load() == before);

    auto values = zeros({2, 3, 4}, tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kFloat32));
    require(values.defined());
    require(values.is_cpu());
    require(values.is_contiguous());
    require(values.numel() == 24);
    values.fill_(3.0);
    require(values.data_ptr<float>()[17] == 3.0f);

    auto empty_blob =
        from_blob(static_cast<void*>(nullptr), {0}, tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kFloat32));
    require(empty_blob.defined());
    require(empty_blob.numel() == 0);
    require(empty_blob.clone().numel() == 0);
    bool rejected_null_nonempty = false;
    try {
        (void)from_blob(static_cast<void*>(nullptr), {1},
                        tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kFloat32));
    } catch (const std::invalid_argument&) {
        rejected_null_nonempty = true;
    }
    require(rejected_null_nonempty);

    const auto reshaped = values.reshape({4, 6});
    require(reshaped.size(0) == 4);
    require(reshaped.size(1) == 6);
    require(reshaped.data_ptr() == values.data_ptr());

    const auto transposed = reshaped.transpose(0, 1);
    require(transposed.size(0) == 6);
    require(transposed.size(1) == 4);
    require(!transposed.is_contiguous());

    const auto selected = values.narrow(1, 1, 2).select(2, 3);
    require(selected.size(0) == 2);
    require(selected.size(1) == 2);
    require(selected.byte_offset() == (4 + 3) * sizeof(float));

    auto copy = values.clone();
    require(copy.data_ptr() != values.data_ptr());
    require(copy.data_ptr<float>()[17] == 3.0f);
    copy.zero_();
    require(copy.data_ptr<float>()[17] == 0.0f);
    require(values.data_ptr<float>()[17] == 3.0f);

    auto scalar = full({1}, 9.0, tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kInt64));
    require(scalar.item<std::int64_t>() == 9);

    auto sequence = tyloi::cuda::tensor<float>({0, 1, 2, 3, 4, 5}).reshape({2, 3});
    auto materialized = sequence.transpose(0, 1).reshape({6});
    const std::array<float, 6> expected{0, 3, 1, 4, 2, 5};
    for (std::size_t index = 0; index < expected.size(); ++index) {
        require(materialized.data_ptr<float>()[index] == expected[index]);
    }

    auto half = tyloi::cuda::tensor<float>({1.5f, -2.25f}).to(tyloi::tensor::kFloat16);
    require(std::abs(half.select(0, 0).item<float>() - 1.5f) == 0.0f);
    require(std::abs(half.select(0, 1).item<float>() + 2.25f) == 0.0f);
    auto restored = half.to(tyloi::tensor::kFloat32);
    require(restored.data_ptr<float>()[0] == 1.5f);
    require(restored.data_ptr<float>()[1] == -2.25f);

    auto dtype_only = sequence.to(tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kFloat64));
    require(dtype_only.is_cpu());
    require(dtype_only.scalar_type() == tyloi::tensor::kFloat64);
    auto like_options = tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kInt32);
    auto like_dtype_only = empty_like(sequence, &like_options);
    require(like_dtype_only.device() == sequence.device());
    require(like_dtype_only.scalar_type() == tyloi::tensor::kInt32);

    const auto serialized = pickle_save(sequence);
    const auto roundtrip = pickle_load(serialized).toTensor();
    require(roundtrip.sizes() == sequence.sizes());
    require(roundtrip.scalar_type() == sequence.scalar_type());
    require(roundtrip.data_ptr<float>()[5] == 5.0f);

    // A live narrow view must keep its block out of the idle pool, even
    // when the original tensor is released and another worker allocates.
    const auto fixed_host_bytes = memory::tensor_host_bytes.load();
    const auto options = tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kUInt8);
    constexpr std::int64_t large_bytes = (2u << 20) + 17;
    auto large = empty({large_bytes}, options);
    auto* original = large.data_ptr<std::uint8_t>();
    original[0] = 71;
    original[large_bytes - 1] = 93;
    auto retained = large.narrow(0, 0, large_bytes);
    large = {};
    auto separate = empty({large_bytes}, options);
    require(separate.data_ptr() != original && retained.data_ptr<std::uint8_t>()[0] == 71);
    retained = {};
    auto reused = empty({large_bytes}, options);
    require(reused.data_ptr() == original && reused.nbytes() == large_bytes);
    require(reused.data_ptr<std::uint8_t>()[large_bytes - 1] == 93);
    reused = {};
    separate = {};

    std::vector<std::future<void>> workers;
    for (int worker = 0; worker < 8; ++worker)
        workers.push_back(std::async(std::launch::async, [&, worker] {
            for (int repeat = 0; repeat < 24; ++repeat) {
                auto value = empty({large_bytes}, options);
                auto* bytes = value.data_ptr<std::uint8_t>();
                bytes[0] = std::uint8_t(worker);
                bytes[large_bytes - 1] = std::uint8_t(repeat);
                auto view = value.narrow(0, 0, large_bytes);
                value = {};
                require(view.data_ptr<std::uint8_t>()[0] == worker &&
                        view.data_ptr<std::uint8_t>()[large_bytes - 1] == repeat);
            }
        }));
    for (auto& worker : workers)
        worker.get();
    {
        std::vector<tyloi::tensor::DenseTensor> allocations;
        for (int i = 0; i < 20; ++i)
            allocations.push_back(empty({4u << 20}, options));
    }
    // Background retirement remains charged until its physical free ends.
    // Pressure trim must release all idle storage without touching live views.
    require(memory::tensor_host_bytes.load() <= fixed_host_bytes + (64u << 20));
    tyloi::memory::trim_host_cache();
    require(memory::tensor_host_bytes.load() == fixed_host_bytes);
}
