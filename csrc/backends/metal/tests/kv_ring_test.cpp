#include "engine/backends/metal/executor/executor.h"
#include "engine/backends/metal/native/stream.h"
#include "engine/ops/ops.h"
#include "engine/state/kv/view.h"

#include <mlx/mlx.h>
#include <array>
#include <iostream>
#include <stdexcept>

namespace {
using namespace tyloi;
const tyloi::tensor::Device device{tyloi::tensor::DeviceType::metal};

void append(bool grow) {
    auto cache = state::allocate_kv(1, 2, 5, 1, true, device, tyloi::tensor::kFloat32);
    state::RingKvAppend unchanged;
    const auto original_key = cache.physical_key, original_value = cache.physical_value;
    unchanged.preserve(cache, 5);
    unchanged.finish(0);
    if (!cache.physical_key.same_view(original_key) || !cache.physical_value.same_view(original_value))
        throw std::runtime_error("unchanged ring was replaced");

    constexpr std::array<std::int64_t, 4> shape{1, 2, 1, 1};
    auto write = [&](int row) {
        const auto values = ops::cast(ops::full(shape, row, device), tyloi::tensor::kFloat32);
        cache.physical_key = ops::update_slice(cache.physical_key, values, 2, row % cache.physical_key.size(2));
        cache.physical_value =
            ops::update_slice(cache.physical_value, ops::cast(ops::full(shape, -row, device), tyloi::tensor::kFloat32),
                              2, row % cache.physical_value.size(2));
    };
    for (int row = 12; row < 16; ++row)
        write(row);
    state::RingKvAppend pending;
    pending.preserve(cache, 5);
    if (grow)
        cache = state::resize_ring_kv(cache, 9, 16, 4);
    for (int row = 16; row < 18; ++row)
        write(row);
    pending.finish(18);
    if (cache.physical_key.size(2) != 5 || cache.physical_value.size(2) != 5)
        throw std::runtime_error("append did not restore ring capacity");
    const auto keys = ops::read_floats(cache.physical_key), values = ops::read_floats(cache.physical_value);
    for (int head = 0; head < 2; ++head)
        for (int row = 14; row < 18; ++row) {
            const auto slot = head * 5 + row % 5;
            if (keys[slot] != float(row) || values[slot] != float(-row))
                throw std::runtime_error("append lost wrapped history or new KV rows");
        }
    const auto finished_key = cache.physical_key, finished_value = cache.physical_value;
    pending.finish(18);
    if (!cache.physical_key.same_view(finished_key) || !cache.physical_value.same_view(finished_value))
        throw std::runtime_error("completed append was restored twice");
}
} // namespace

int main() {
    try {
        namespace mx = mlx::core;
        mx::set_default_device(mx::Device::gpu);
        auto stream = std::make_shared<metal::Stream>(mx::default_stream(mx::Device::gpu));
        metal::Executor executor(stream);
        auto execution = executor.enter();
        append(false);
        append(true);
        executor.drain();
        std::cout << "Metal ring append: lazy updates, resize and wrapped history PASS\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
