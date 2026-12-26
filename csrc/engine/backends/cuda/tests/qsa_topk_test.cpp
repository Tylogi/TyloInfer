#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/graph.h"
#include "engine/backends/cuda/executor/executor.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
using namespace tyloi::cuda;
using Tensor = ::tyloi::DenseTensor;
namespace {
Tensor data(std::vector<int64_t> shape, int salt, float scale) {
    int64_t count = 1;
    for (auto x : shape)
        count *= x;
    std::vector<float> values(count);
    for (int64_t i = 0; i < count; ++i)
        values[i] = std::sin(float(i) * .173f + salt) * scale;
    return ::tyloi::cuda::tensor(values).reshape(shape).to(::tyloi::kCUDA);
}
void topk_block_reference(bool sanitizer = false) {
    // Exercise the threshold path (block masks), including multiple reduction
    // stages, independently of the separate production token-sort algorithm.
    const auto stream = mfq_current_cuda_stream();
    int cases = 0;
    const auto run = [&](int pools, int rows, int pool, int count) {
        auto scores = data({1, rows, pools}, 737, .7f);
        auto positions = ::tyloi::cuda::zeros({rows}, scores.options().dtype(::tyloi::kInt64));
        Tensor output, tokens;
        Graph graph;
        const auto compute = [&] {
            output = mfq_qwen4_exp::live_topk_selected_blocks(scores, positions, pool, count, count * pool);
            tokens = mfq_qwen4_exp::live_topk_selected_tokens(scores, positions, pool, count, count * pool);
        };
        {
            GraphWarmupScope warm(default_context(mfq_current_cuda_device()), stream);
            compute();
        }
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
        output = {};
        tokens = {};
        graph.capture_begin_shared();
        compute();
        graph.capture_end();
        for (int mode = 0; mode < 4; ++mode)
            for (int64_t start : {int64_t(-1), int64_t(0), int64_t(count) * pool - 1, int64_t(count) * pool,
                                  int64_t(pools) * pool / 2, int64_t(pools) * pool - 2, int64_t(4096), int64_t(4158),
                                  int64_t(5115), int64_t(5119), int64_t(5123)}) {
                auto host = data({1, rows, pools}, 737 + mode, .7f).cpu().contiguous();
                auto* values = host.data_ptr<float>();
                for (int i = 0; i < rows * pools; ++i) {
                    if (mode == 1)
                        values[i] = float(i % 7);
                    if (mode == 2)
                        values[i] = (i & 1) ? -0.f : 0.f;
                    if (mode == 3)
                        values[i] = (i % 3) ? INFINITY : -INFINITY;
                }
                scores.copy_(host.to(::tyloi::kCUDA));
                std::vector<int64_t> live(rows);
                for (int row = 0; row < rows; ++row)
                    live[row] = std::min(int64_t(pools) * pool - 1, std::max(int64_t(-1), start + row));
                positions.copy_(::tyloi::cuda::tensor(live).to(::tyloi::kCUDA));
                output.fill_(-123456);
                graph.replay();
                auto actual = output.cpu().contiguous();
                const auto selected = tokens.cpu().contiguous();
                const auto* blocks = actual.data_ptr<int32_t>();
                const int slots = int(actual.size(2));
                for (int row = 0; row < rows; ++row) {
                    const int visible = int((live[row] + 1) / pool);
                    std::vector<int> order(visible);
                    std::iota(order.begin(), order.end(), 0);
                    std::stable_sort(order.begin(), order.end(),
                                     [&](int a, int b) { return values[row * pools + a] > values[row * pools + b]; });
                    order.resize(std::min(count, visible));
                    std::vector<int64_t> expected, expanded;
                    for (auto id : order)
                        for (int t = 0; t < pool; ++t)
                            expected.push_back(int64_t(id) * pool + t);
                    for (int64_t t = int64_t(visible) * pool; t <= live[row]; ++t)
                        expected.push_back(t);
                    if (visible > count) {
                        const auto* ids = selected.data_ptr<int32_t>() + row * selected.size(2);
                        if (!std::equal(expected.begin(), expected.end(), ids))
                            throw std::runtime_error("Token top-k changed the stable attention reduction order");
                    }
                    for (int slot = 0; slot < slots; ++slot) {
                        const int id = blocks[(row * slots + slot) * 2];
                        const auto mask = uint32_t(blocks[(row * slots + slot) * 2 + 1]);
                        if (id < 0) {
                            if (mask)
                                throw std::runtime_error("Invalid block has nonempty token mask");
                            continue;
                        }
                        for (int t = 0; t < 32; ++t)
                            if (mask & (uint32_t(1) << t)) {
                                if (t >= pool)
                                    throw std::runtime_error("Selected block mask exceeds pooling width");
                                expanded.push_back(int64_t(id) * pool + t);
                            }
                    }
                    std::sort(expected.begin(), expected.end());
                    std::sort(expanded.begin(), expanded.end());
                    if (expected != expanded)
                        throw std::runtime_error("Block top-k differs from independent stable CPU selection");
                }
                ++cases;
            }
    };
    if (sanitizer) {
        run(2048, 63, 4, 512);
        run(8193, 3, 4, 512);
    } else {
        run(2048, 63, 4, 512);
        for (int pools : {17, 257, 513, 1025, 2049, 4096, 4097, 8193})
            for (int rows : {1, 4})
                for (int pool : {1, 4, 32})
                    run(pools, rows, pool, std::min(512, pools));
        for (int count : {1, 31, 64, 1024})
            run(8193, 3, 4, count);
    }
    std::cout << "QSA block top-k independent CPU stable-sort/changing graph/partial warp/multistage cases=" << cases
              << " exact PASS\n";
}

} // namespace
int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
        return 77;
    try {
        Executor executor({}, mfq_current_cuda_device());
        auto scope = executor.enter();
        auto context = default_context(mfq_current_cuda_device());
        const auto stream = mfq_current_cuda_stream();
        context->begin_graph_pool(stream);
        struct Release {
            std::shared_ptr<Context> c;
            cudaStream_t s;
            ~Release() { c->end_graph_pool(s); }
        } release{context, stream};
        topk_block_reference(argc == 2 && std::string(argv[1]) == "--sanitizer");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
