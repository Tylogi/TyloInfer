// Host dispatch and graph lifetime coverage for the HC -> GDN input boundary.
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/native/graph.h"
#include <fstream>
#include <filesystem>
#include <chrono>
#include <iostream>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <limits>
using namespace tyloi;
namespace g = tyloi::cuda::gguf;
void ck(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
void same(const tyloi::tensor::DenseTensor& a, const tyloi::tensor::DenseTensor& b, int c, int step, int output) {
    auto x = a.cpu(), y = b.cpu();
    if (x.nbytes() != y.nbytes() || std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes())) {
        std::size_t changed = 0, first = x.nbytes();
        for (std::size_t i = 0; i < std::min(x.nbytes(), y.nbytes()); ++i)
            if (x.data_ptr<unsigned char>()[i] != y.data_ptr<unsigned char>()[i]) {
                ++changed;
                first = std::min(first, i);
            }
        double error = 0, magnitude = 0;
        if (output >= 0 && x.numel() == y.numel()) {
            const auto xf = x.to(tyloi::tensor::kFloat32), yf = y.to(tyloi::tensor::kFloat32);
            for (std::int64_t i = 0; i < xf.numel(); ++i) {
                if (!std::isfinite(xf.data_ptr<float>()[i]) || !std::isfinite(yf.data_ptr<float>()[i]))
                    throw std::runtime_error("eager/replay produced nonfinite projection output");
                error = std::max(error, std::abs(double(xf.data_ptr<float>()[i]) - yf.data_ptr<float>()[i]));
                magnitude = std::max(magnitude, std::abs(double(yf.data_ptr<float>()[i])));
            }
            // Eager autotuning can choose separate projections while capture
            // batches them. Their FP32 reductions can differ by a few ULPs.
            if (x.scalar_type() == tyloi::tensor::kFloat32 &&
                error <= 8 * std::numeric_limits<float>::epsilon() * std::max(1., magnitude))
                return;
        }
        throw std::runtime_error("eager/replay mismatch case=" + std::to_string(c) + " step=" + std::to_string(step) +
                                 " output=" + std::to_string(output) + " changed_bytes=" + std::to_string(changed) +
                                 " first_byte=" + std::to_string(first) + " max_error=" + std::to_string(error) +
                                 " magnitude=" + std::to_string(magnitude));
    }
}
int main(int argc, char** argv) try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    const auto directory =
        argc == 2
            ? std::filesystem::path(argv[1])
            : std::filesystem::temp_directory_path() /
                  ("tyloinfer-hc-gdn-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(directory);
    const MfqCudaGuard guard(0);
    cuda::Executor executor({}, 0);
    const auto execution = executor.enter();
    const auto owner = cuda::stream_from_pool(false, 0);
    const cuda::StreamGuard use(owner);
    const auto stream = owner.stream();
    std::ofstream bytes(directory / "dispatch-bytes.bin", std::ios::binary);
    int checks = 0;
    for (int c = 0; c < 10; ++c) {
        const int width = c == 5 ? 1024 : 2048, tokens = c == 3 ? 2 : c == 4 ? 4 : 1;
        const auto dtype = c == 2   ? tyloi::tensor::kFloat16
                           : c == 9 ? tyloi::tensor::kBFloat16
                                    : tyloi::tensor::kFloat32;
        std::vector<int> rows{8192, 4096, 32, 32};
        if (c == 1)
            std::rotate(rows.begin(), rows.begin() + 2, rows.end());
        if (c == 6)
            rows.pop_back();
        if (c == 7)
            rows[3] = 33;
        std::vector<tyloi::encoding::GgmlQuantizedTensor> weights;
        for (size_t j = 0; j < rows.size(); ++j) {
            tyloi::encoding::GgmlQuantizedTensor w;
            w.out = rows[j];
            w.neuron_len = width;
            w.type = c == 8 && j == 3 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
            w.row_bytes = ggml_row_size(w.type, width);
            auto host =
                cuda::empty({int64_t(w.out * w.row_bytes)},
                            tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kUInt8));
            const int block = w.type == GGML_TYPE_Q8_0 ? 34 : 18;
            auto* data = host.data_ptr<unsigned char>();
            for (size_t i = 0; i < host.nbytes(); i += block) {
                data[i] = 0;
                data[i + 1] = 0x18;
                for (int k = 2; k < block; ++k)
                    data[i + k] = static_cast<unsigned char>((i * 13 + k * 17 + j * 7) % 255);
            }
            w.packed = host.to(tyloi::tensor::kCUDA);
            weights.push_back(std::move(w));
        }
        auto input =
            cuda::empty({1, tokens, width}, tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCUDA).dtype(dtype));
        auto refresh = [&](int step) {
            auto host =
                cuda::empty(input.sizes(), input.options().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
            for (int64_t i = 0; i < host.numel(); ++i)
                host.data_ptr<float>()[i] = std::sin(float(i) * .127f + float(step)) * (step == 3 ? 50.f : 1.f);
            input.copy_(host.to(dtype).to(tyloi::tensor::kCUDA));
        };
        auto run = [&](g::ProjectionInput& packet) {
            packet = g::prepare_input(weights, input);
            return g::project_input(packet, weights);
        };
        cuda::Graph graph;
        graph.prepare_memory();
        refresh(0);
        g::ProjectionInput packet;
        auto output = run(packet);
        ck(cudaStreamSynchronize(stream));
        output.clear();
        packet = {};
        graph.capture_begin();
        output = run(packet);
        graph.capture_end();
        for (int step = 0; step < 8; ++step) {
            refresh(step);
            graph.replay();
            ck(cudaStreamSynchronize(stream));
            g::ProjectionInput eager_packet;
            const auto eager = run(eager_packet);
            same(packet.native, eager_packet.native, c, step, -1);
            ++checks;
            for (size_t i = 0; i < output.size(); ++i) {
                same(output[i], eager[i], c, step, int(i));
                ++checks;
            }
            auto save = [&](const tyloi::tensor::DenseTensor& tensor) {
                auto cpu = tensor.cpu();
                bytes.write(static_cast<const char*>(cpu.data_ptr()), cpu.nbytes());
            };
            save(packet.native);
            for (const auto& value : output)
                save(value);
        }
        graph.reset();
        std::cout << "case=" << c << " tokens=" << tokens << " columns=" << width << " dtype=" << int(dtype)
                  << " PASS\n";
    }
    if (!bytes.good())
        throw std::runtime_error("snapshot write failed");
    std::cout << "dispatch_graph_eager_checks=" << checks << " PASS\n";
    bytes.close();
    if (argc != 2)
        std::filesystem::remove_all(directory);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
