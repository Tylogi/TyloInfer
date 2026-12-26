#include "engine/weights/encoding/mx/blob.h"
#include "engine/weights/prepare/quant.h"
#include "engine/backends/cuda/ops/projection/quant.h"
#include "engine/backends/cuda/ops/projection/mx/tensor.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace tb = tyloi::cuda;
namespace {
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
float decode(uint8_t raw) {
    const int exponent = (raw >> 3) & 15, mantissa = raw & 7;
    const float magnitude =
        exponent ? std::ldexp(1 + float(mantissa) / 8, exponent - 7) : std::ldexp(float(mantissa), -9);
    return raw & 128 ? -magnitude : magnitude;
}
void verify(const tyloi::DenseTensor& value, const std::vector<float>& expected) {
    const auto actual = value.to(tyloi::kCPU).to(tyloi::kFloat32).contiguous();
    require(actual.numel() == expected.size(), "MXFP8 output shape differs");
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (!std::isfinite(actual.data_ptr<float>()[i]) ||
            std::abs(actual.data_ptr<float>()[i] - expected[i]) > 2e-4f + 1e-3f * std::abs(expected[i]))
            throw std::runtime_error("MXFP8 independent oracle mismatch at " + std::to_string(i) +
                                     " actual=" + std::to_string(actual.data_ptr<float>()[i]) +
                                     " expected=" + std::to_string(expected[i]));
}
template <typename Project>
void verify_token_rows(const tyloi::DenseTensor& value, const tyloi::DenseTensor& input, Project project) {
    const auto actual = value.cpu().contiguous();
    const auto row_bytes = std::size_t(actual.size(1)) * actual.element_size();
    for (int64_t row = 0; row < input.size(0); ++row) {
        const auto single = project(input.narrow(0, row, 1)).cpu().contiguous();
        if (std::memcmp(static_cast<const std::byte*>(actual.data_ptr()) + row * row_bytes, single.data_ptr(),
                        row_bytes))
            throw std::runtime_error("MXFP8 multi-token summation differs from single-token projection rows=" +
                                     std::to_string(input.size(0)) + " width=" + std::to_string(input.size(-1)));
    }
}
void check(int block_rows, int block_columns, int outputs, int width, int groups = 1, bool shifted = false,
           bool shifted_input = false) {
    std::vector<uint8_t> blob{'M', 'X', 'T', '1', 1, 8, 0, 0};
    const int scale_rows = (outputs + block_rows - 1) / block_rows, scale_columns = width / block_columns;
    for (uint64_t d : {uint64_t(outputs), uint64_t(width), uint64_t(outputs), uint64_t(width), uint64_t(scale_rows),
                       uint64_t(scale_columns)}) {
        const auto at = blob.size();
        blob.resize(at + 8);
        std::memcpy(blob.data() + at, &d, 8);
    }
    for (int i = 0; i < outputs * width; ++i) {
        const auto raw = uint8_t((i * 37 + 11) % 240);
        blob.push_back((raw & 127) == 127 ? uint8_t(raw - 1) : raw);
    }
    for (int i = 0; i < scale_rows * scale_columns; ++i)
        blob.push_back(uint8_t(119 + (i * 7) % 5));
    auto cpu = tyloi::mxfp8::unpack(blob);
    require(cpu.block_rows == block_rows && cpu.block_columns == block_columns, "MXFP8 scale block was discarded");
    auto weight = to_device_mxfp8(cpu, true);
    if (shifted) {
        auto backing = tb::empty({weight.values.numel() + 1}, weight.values.options());
        auto values = backing.narrow(0, 1, weight.values.numel()).reshape(weight.values.sizes().vec());
        values.copy_(weight.values);
        weight.values = std::move(values);
    }
    std::vector<float> dense(outputs * width);
    for (int n = 0; n < outputs; ++n)
        for (int k = 0; k < width; ++k)
            dense[std::size_t(n) * width + k] = float(mfq_half(
                decode(cpu.values[std::size_t(n) * width + k]) *
                std::ldexp(1.0f, int(cpu.scales[(n / block_rows) * scale_columns + k / block_columns]) - 127)));
    verify(mxfp8_dequant_cuda(weight.values, weight.scales), dense);
    verify(mxfp8_cpu_reference(weight), dense);
    CudaProfiler profiler;
    for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 17, 31, 32, 33, 63, 64, 65, 129}) {
        std::vector<float> input(std::size_t(m) * groups * width), expected(std::size_t(m) * outputs);
        for (std::size_t i = 0; i < input.size(); ++i)
            input[i] = float(int(i * 13 % 17) - 8) / 32;
        const int per = outputs / groups;
        for (int row = 0; row < m; ++row)
            for (int n = 0; n < outputs; ++n) {
                double sum = 0;
                for (int k = 0; k < width; ++k)
                    sum += double(input[(std::size_t(row) * groups + n / per) * width + k]) *
                           dense[std::size_t(n) * width + k];
                expected[std::size_t(row) * outputs + n] = float(sum);
            }
        auto x = tb::tensor(input).reshape({m, groups, width}).to(tyloi::kFloat16).to(tyloi::kCUDA);
        if (shifted_input) {
            auto backing = tb::empty({x.numel() + 1}, x.options());
            auto shifted_x = backing.narrow(0, 1, x.numel()).reshape(x.sizes().vec());
            shifted_x.copy_(x);
            x = std::move(shifted_x);
        }
        if (groups == 1) {
            x = x.reshape({m, width});
            verify(mxfp8_matmul(profiler, weight, x), expected);
            const auto precise = mxfp8_matmul_f32(profiler, weight, x);
            verify(precise, expected);
            if (m <= 8)
                verify_token_rows(precise, x, [&](const auto& row) { return mxfp8_matmul_f32(profiler, weight, row); });
            verify(mxfp8_matmul(profiler, to_device_mxfp8(cpu, false), x.to(tyloi::kCPU)), expected);
        } else {
            verify(mxfp8_groupwise_matmul(profiler, weight, x, groups), expected);
            const auto precise = mxfp8_groupwise_matmul_f32(profiler, weight, x, groups);
            verify(precise, expected);
            if (m <= 8)
                verify_token_rows(precise, x, [&](const auto& row) {
                    return mxfp8_groupwise_matmul_f32(profiler, weight, row, groups);
                });
            if (m > 8)
                verify(mxfp8_groupwise_matmul(profiler, to_device_mxfp8(cpu, false), x.to(tyloi::kCPU), groups),
                       expected);
        }
    }
    auto input_slice = slice_mxfp8_cpu(cpu, TensorParallelAxis::Input, block_columns, width);
    require(input_slice.block_columns == block_columns && input_slice.block_rows == block_rows &&
                input_slice.scales.size() == std::size_t(scale_rows) * (scale_columns - 1),
            "MXFP8 input slice scale geometry changed");
    const int first = block_rows == 1 ? 3 : block_rows;
    auto output_slice = slice_mxfp8_cpu(cpu, TensorParallelAxis::Output, first, outputs);
    require(output_slice.scales.size() == std::size_t((outputs - first + block_rows - 1) / block_rows) * scale_columns,
            "MXFP8 output slice scale geometry changed");
    std::cout << "MXFP8 " << block_rows << 'x' << block_columns << " outputs=" << outputs << " width=" << width
              << " groups=" << groups << " PASS\n";
}
} // namespace
void check_mxfp4_routes(int tokens, int outputs, int width, bool routed) {
    constexpr int experts = 5, pool = 3, routes = 3;
    const std::vector<int32_t> local{1, -1, 2, 0, -1};
    const int pairs = tokens * routes;
    std::vector<int32_t> ids(pairs), compact, bounds{0}, tile_bounds{0}, tile_experts;
    for (int i = 0; i < pairs; ++i)
        ids[i] = (i * i + 3 * i + i / 7) % experts;
    for (int expert = 0; expert < experts; ++expert) {
        for (int i = 0; i < pairs; ++i)
            if (ids[i] == expert)
                compact.push_back(i);
        const int count = int(compact.size()) - bounds.back();
        bounds.push_back(int(compact.size()));
        tile_bounds.push_back(tile_bounds.back() + (count + 7) / 8);
        for (int i = 0; i < (count + 7) / 8; ++i)
            tile_experts.push_back(expert);
    }
    std::vector<uint8_t> values(std::size_t(pool) * outputs * width / 2);
    std::vector<uint8_t> scales(std::size_t(pool) * outputs * width / 32);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = uint8_t((i * 157 + 23) % 256);
    for (std::size_t i = 0; i < scales.size(); ++i)
        scales[i] = uint8_t(119 + (i * 7) % 9);
    std::vector<float> input(std::size_t(routed ? pairs : tokens) * width), expected(std::size_t(pairs) * outputs, -7);
    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = float(int(i * 13 % 29) - 14) / 32;
    constexpr float magnitude[]{0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (int pair = 0; pair < pairs; ++pair)
        if (local[ids[pair]] >= 0)
            for (int n = 0; n < outputs; ++n) {
                const int neuron = local[ids[pair]] * outputs + n;
                double sum = 0;
                for (int k = 0; k < width; ++k) {
                    const auto code = (values[std::size_t(neuron) * (width / 2) + k / 2] >> ((k & 1) * 4)) & 15;
                    const float weight =
                        (code & 8 ? -magnitude[code & 7] : magnitude[code & 7]) *
                        std::ldexp(1.0f, int(scales[std::size_t(neuron) * (width / 32) + k / 32]) - 127);
                    sum += double(input[std::size_t(routed ? pair : pair / routes) * width + k]) * weight;
                }
                expected[std::size_t(pair) * outputs + n] = float(sum);
            }
    const auto u8 = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8);
    auto packed = tb::tensor(values).reshape({pool * outputs, width / 2}).to(tyloi::kCUDA);
    auto scale = tb::tensor(scales).reshape({pool * outputs, width / 32}).to(tyloi::kCUDA);
    auto x = tb::tensor(input).to(tyloi::kFloat16).to(tyloi::kCUDA);
    x = routed ? x.reshape({tokens, routes, width}) : x.reshape({tokens, width});
    auto route_ids = tb::tensor(ids).reshape({tokens, routes}).to(tyloi::kCUDA);
    auto locals = tb::tensor(local).to(tyloi::kCUDA);
    auto positions = tb::tensor(compact).to(tyloi::kCUDA), starts = tb::tensor(bounds).to(tyloi::kCUDA);
    auto tiles = tb::tensor(tile_bounds).to(tyloi::kCUDA), owners = tb::tensor(tile_experts).to(tyloi::kCUDA);
    auto empty = tb::empty({0}, u8.dtype(tyloi::kInt32));
    for (bool grouped : {false, true}) {
        auto output = tb::full({tokens, routes, outputs}, -7, u8.dtype(tyloi::kFloat16));
        auto result =
            mxfp4_moe_grouped_matmul_pool_f16_cuda(packed, scale, x, route_ids, locals, experts, pool, outputs, width,
                                                   output, grouped ? positions : empty, starts, tiles, owners);
        verify(result, expected);
    }
    std::cout << "MXFP4 routes tokens=" << tokens << " outputs=" << outputs << " width=" << width
              << " routed=" << routed << " PASS\n";
}

int main(int argc, char** argv) try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        return 77;
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    const auto execution = executor.enter();
    if (argc == 2 && std::string(argv[1]) == "--mxfp4-only") {
        for (bool routed : {false, true})
            for (const auto shape : {std::array<int, 3>{1, 19, 32}, std::array<int, 3>{7, 65, 96},
                                     std::array<int, 3>{33, 65, 96}, std::array<int, 3>{129, 57, 512}})
                check_mxfp4_routes(shape[0], shape[1], shape[2], routed);
        return 0;
    }
    check(128, 128, 137, 256);
    check(32, 32, 65, 96);
    check(128, 128, 137, 256, 1, true);
    check(32, 32, 65, 96, 1, true);
    check(1, 32, 65, 96, 1, true);
    check(1, 32, 65, 96);
    check(128, 128, 137, 2048);
    check(32, 32, 65, 160);
    check(128, 128, 137, 256, 1, false, true);
    check(32, 32, 96, 96, 3);
    check(1, 32, 96, 96, 3);
    check(128, 128, 384, 256, 3);
    check(32, 32, 288, 160, 3, true);
    check_mxfp4_routes(129, 65, 96, false);
    check_mxfp4_routes(129, 65, 96, true);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
