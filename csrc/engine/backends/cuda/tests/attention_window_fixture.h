#pragma once

#include "capture_fixture.h"
#include "engine/backends/cuda/native/tensor/backend.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyloi::cuda::test::attention_window {

namespace tb = ::tyloi::cuda;

inline tensor::DenseTensor data(std::vector<int64_t> shape, int salt, float scale = .03f) {
    int64_t n = 1;
    for (auto dim : shape)
        n *= dim;
    std::vector<float> values(n);
    for (int64_t i = 0; i < n; ++i)
        values[i] = std::sin(float(i) * .173f + salt) * scale;
    return tb::tensor(values).reshape(shape).to(tensor::kFloat16).to(tensor::kCUDA);
}
inline tensor::Tensor linear(int in, int out, int salt) { return data({out, in}, salt); }
inline void equal(const tensor::DenseTensor& a, const tensor::DenseTensor& b, const char* label,
                  float tolerance = 2e-4f, float relative = 5e-3f) {
    if (a.defined() != b.defined())
        throw std::runtime_error(std::string(label) + " presence mismatch");
    if (!a.defined())
        return;
    auto x = a.contiguous().to(tensor::kCPU).to(tensor::kFloat32),
         y = b.contiguous().to(tensor::kCPU).to(tensor::kFloat32);
    if (x.sizes() != y.sizes())
        throw std::runtime_error(std::string(label) + " shape mismatch");
    for (int64_t i = 0; i < x.numel(); ++i)
        if (!std::isfinite(x.data_ptr<float>()[i]) || std::abs(x.data_ptr<float>()[i] - y.data_ptr<float>()[i]) >
                                                          tolerance + relative * std::abs(y.data_ptr<float>()[i]))
            throw std::runtime_error(std::string(label) + " differs at " + std::to_string(i) +
                                     " actual=" + std::to_string(x.data_ptr<float>()[i]) +
                                     " expected=" + std::to_string(y.data_ptr<float>()[i]));
}
struct Cell {
    tensor::DenseTensor x, pos, output;
    DecodeWindow window;
    Cell(int t, int width) : window(mfq_current_cuda_stream()) {
        x = data({1, t, width}, 0);
        pos = tb::zeros({t}, x.options().dtype(tensor::kInt64));
    }
};
} // namespace tyloi::cuda::test::attention_window
