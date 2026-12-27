#include "engine/backends/cuda/kernels/ggml/common.cuh"
#include "engine/backends/cuda/kernels/projection/gguf/quantize.cuh"
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

template <bool IntegerMaximum, bool StoreSum = true> __global__ void encode(const float* input, block_q8_1* output) {
    const int i = int(blockIdx.x) * 32 + int(threadIdx.x);
    tyloi::cuda::gguf::store_q8<IntegerMaximum, StoreSum>(input[i], i, output);
}

static void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    constexpr int blocks = 1024;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> input(blocks * 32);
    std::uint32_t random = 173;
    for (int block = 0; block < blocks; ++block)
        for (int lane = 0; lane < 32; ++lane) {
            random = random * 1664525u + 1013904223u;
            float value = float(int(random >> 16) - 32768) / 16384.f;
            switch (block % 12) {
            case 0:
                value = lane & 1 ? -0.f : 0.f;
                break;
            case 1:
                value *= 1e-35f;
                break;
            case 2:
                value *= 1e7f;
                break;
            case 3:
                value = nan;
                break;
            case 4:
                if (lane % 3 == 0)
                    value = nan;
                break;
            case 5:
                if (lane % 3 == 0)
                    value = inf;
                break;
            case 6:
                if (lane % 3 == 0)
                    value = -inf;
                break;
            case 7:
                value = lane & 1 ? -inf : inf;
                break;
            case 8:
                value = lane & 1 ? nan : 0.f;
                break;
            case 9:
                value = lane & 1 ? 65504.f : -65504.f;
                break;
            default:
                break;
            }
            input[block * 32 + lane] = value;
        }
    float* device_input = nullptr;
    block_q8_1* device_output = nullptr;
    check(cudaMalloc(&device_input, input.size() * sizeof(float)));
    check(cudaMalloc(&device_output, 4 * blocks * sizeof(block_q8_1)));
    check(cudaMemcpy(device_input, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
    encode<false><<<blocks, 32>>>(device_input, device_output);
    encode<true><<<blocks, 32>>>(device_input, device_output + blocks);
    encode<false, false><<<blocks, 32>>>(device_input, device_output + 2 * blocks);
    encode<true, false><<<blocks, 32>>>(device_input, device_output + 3 * blocks);
    check(cudaGetLastError());
    std::vector<block_q8_1> output(4 * blocks);
    check(cudaMemcpy(output.data(), device_output, output.size() * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
    check(cudaFree(device_output));
    check(cudaFree(device_input));
    for (int block = 0; block < blocks; ++block) {
        if (std::memcmp(&output[block], &output[blocks + block], sizeof(block_q8_1)))
            throw std::runtime_error("Q8 integer maximum changed a code, scale or sum in block " +
                                     std::to_string(block));
        for (int variant : {2, 3}) {
            const auto& packed = output[variant * blocks + block];
            if (std::memcmp(output[block].qs, packed.qs, sizeof(packed.qs)) ||
                __half_as_ushort(__low2half(output[block].ds)) != __half_as_ushort(__low2half(packed.ds)) ||
                __half_as_ushort(__high2half(packed.ds)) != 0)
                throw std::runtime_error("Q8 symmetric packet changed a code or scale");
        }
    }
    std::cout << "Q8 reduction preserves codes, scales and sums, including non-finite inputs PASS\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
