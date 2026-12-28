#include "quantization.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/config.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

namespace tyloi::cuda {
tyloi::state::KvQuantization cuda_kv_quantization() { return tyloi::engine::kv_quantization(); }
std::string cuda_kv_quantization_tag() { return tyloi::engine::kv_quantization_tag(); }

namespace {
struct TableCache {
    std::mutex mutex;
    std::map<std::tuple<int, int, bool>, KvQuantizationTables> values;
};
} // namespace

KvQuantizationTables kv_quantization_tables(int width, int bits, bool value, const ::tyloi::Device& device) {
    static const auto owner = std::make_shared<const int>(0);
    int ordinal = 0;
    TYLOINFER_CUDA_CHECK(cudaGetDevice(&ordinal));
    auto cache = Executor::current().operator_resources().get<TableCache>(
        owner, ordinal, [] { return std::make_shared<TableCache>(); });
    std::lock_guard guard(cache->mutex);
    auto& cached = cache->values;
    const auto key = std::make_tuple(width, bits, value);
    if (auto found = cached.find(key); found != cached.end())
        return found->second;
    // Same deterministic sphere codebook and signed Hadamard rotation as Metal v1.
    constexpr int grid = 32768;
    const int levels = 1 << bits;
    std::vector<double> points(grid), weights(grid), cumulative(grid);
    double total = 0;
    for (int i = 0; i < grid; ++i) {
        const double x = -1.0 + 1e-6 + (2.0 - 2e-6) * i / (grid - 1);
        points[i] = x;
        weights[i] = std::pow(1.0 - x * x, (width - 3) / 2.0);
        cumulative[i] = total += weights[i];
    }
    std::vector<float> centers(levels), signs(width);
    for (int i = 0; i < levels; ++i) {
        const auto at = std::lower_bound(cumulative.begin(), cumulative.end(), total * (i + 0.5) / levels);
        centers[i] = float(points[std::min(grid - 1, int(at - cumulative.begin()))]);
    }
    for (int iteration = 0; iteration < 100; ++iteration) {
        std::vector<double> sums(levels, 0), masses(levels, 0);
        int cell = 0;
        for (int i = 0; i < grid; ++i) {
            while (cell + 1 < levels && points[i] > (centers[cell] + centers[cell + 1]) * 0.5)
                ++cell;
            sums[cell] += points[i] * weights[i];
            masses[cell] += weights[i];
        }
        double change = 0;
        for (int i = 0; i < levels; ++i)
            if (masses[i] > 0) {
                const float next = float(sums[i] / masses[i]);
                change = std::max(change, std::abs(double(next - centers[i])));
                centers[i] = next;
            }
        if (change < 1e-6)
            break;
    }
    uint32_t state = 0x6d2b79f5u ^ uint32_t(width * 7919 + (value ? 1 : 0));
    for (auto& sign : signs) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        sign = state & 1 ? 1.f : -1.f;
    }
    const auto copy = [&](const std::vector<float>& source) {
        auto cpu = ::tyloi::cuda::empty({int64_t(source.size())},
                                        ::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kFloat32));
        std::copy(source.begin(), source.end(), cpu.data_ptr<float>());
        return cpu.to(device);
    };
    const ResidentAllocationScope resident;
    KvQuantizationTables result{copy(centers), copy(signs)};
    // A cached table can be reused by a different execution stream.
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_get_current_cuda_stream()));
    cached.emplace(key, result);
    return result;
}
} // namespace tyloi::cuda
