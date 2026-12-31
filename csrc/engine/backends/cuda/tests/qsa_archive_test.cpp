#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/graph.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
using namespace tyloi;
namespace tb = tyloi::cuda;
namespace tq = tyloinfer::qsa;
void ck(int e) {
    if (e)
        throw std::runtime_error(cudaGetErrorString(cudaError_t(e)));
}
void equal(const tyloi::tensor::DenseTensor& a, const tyloi::tensor::DenseTensor& b) {
    auto x = a.cpu(), y = b.cpu();
    if (x.nbytes() != y.nbytes() || std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes()))
        throw std::runtime_error("archive/live index bytes differ");
}
int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    MfqCudaGuard guard(0);
    tb::Executor executor({}, 0);
    auto scope = executor.enter();
    auto stream = mfq_current_cuda_stream();
    int cases = 0;
    for (int width : {1, 31, 128, 257})
        for (bool mapped : {false, true}) {
            const auto f = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
            const auto i16 = f.dtype(tyloi::tensor::kInt16);
            auto input = tb::zeros({width}, f), pos = tb::full({1}, 4096, f.dtype(tyloi::tensor::kInt64));
            auto codes = tb::full({2048, width}, 23, i16), expected = codes.clone();
            auto scales = tb::full({2048}, 37, i16), es = scales.clone(), zero = tb::full({2048}, 17, i16),
                 ez = zero.clone();
            auto archive = tb::full({width + 10}, 71, i16), ea = archive.clone();
            uint16_t* host = nullptr;
            uint16_t* device = nullptr;
            if (mapped) {
                ck(cudaHostAlloc(&host, (width + 10) * 2, cudaHostAllocMapped));
                ck(cudaHostGetDevicePointer(&device, host, 0));
                std::fill(host, host + width + 10, 71);
            }
            auto* target = mapped ? device : archive.data_ptr<uint16_t>();
            tb::Graph graph;
            graph.prepare_memory();
            graph.capture_begin();
            ck(tq::indexer_affine16_append(input.data_ptr<float>(), expected.data_ptr<int16_t>(),
                                           es.data_ptr<uint16_t>(), ez.data_ptr<int16_t>(), pos.data_ptr<int64_t>(),
                                           width, stream, true));
            ck(tq::tq_archive_indexer(expected.data_ptr<int16_t>(), es.data_ptr<uint16_t>(), ez.data_ptr<int16_t>(),
                                      reinterpret_cast<uint8_t*>(ea.data_ptr()), 8, 1, width, 0,
                                      pos.data_ptr<int64_t>(), stream, true));
            ck(tq::indexer_affine16_append_archive(input.data_ptr<float>(), codes.data_ptr<int16_t>(),
                                                   scales.data_ptr<uint16_t>(), zero.data_ptr<int16_t>(),
                                                   pos.data_ptr<int64_t>(), width, target + 4, stream));
            graph.capture_end();
            for (int step = 0; step < 126; ++step) {
                std::vector<float> values(width);
                for (int d = 0; d < width; ++d)
                    values[d] = step % 7 == 0 ? 0 : std::sin(float(d) * .731f + step) * float(1 + (step % 13));
                input.copy_(tb::tensor(values, f));
                pos.copy_(tb::tensor(std::vector<int64_t>{4096 + (step < 63 ? step : 125 - step)}, pos.options()));
                graph.replay();
                ck(cudaStreamSynchronize(stream));
                equal(codes, expected);
                equal(scales, es);
                equal(zero, ez);
                if (mapped) {
                    auto e = ea.cpu();
                    if (std::memcmp(host, e.data_ptr(), e.nbytes()))
                        throw std::runtime_error("mapped archive or guard bytes differ");
                } else
                    equal(archive, ea);
                ++cases;
            }
            graph.reset();
            if (mapped)
                ck(cudaFreeHost(host));
        }
    std::cout << "PASS affine_archive_exact cases=" << cases
              << " mapped_and_device=1 unchanged_incomplete_blocks=1 changed_input_position_replay=1\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
