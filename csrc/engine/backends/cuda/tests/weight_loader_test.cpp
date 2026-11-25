#include "execution_fixture.h"
#include "engine/ops/ops.h"
#include "engine/weights/loader.h"
#include "memory_tensor_source.h"

#include <iostream>

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static void check_dense_loading() {
    using namespace tyloi::cuda;
    using namespace tyloi;
    MemoryTensorSource source;
    TestExecution execution;
    const auto gpu = execution.weights.loader(source, {}, {.target = execution.device});
    const auto cpu = gpu.for_layer(Device(kCPU));
    const uint32_t rank = 2;
    const int64_t shape[] = {2, 2};
    const size_t header = sizeof(rank) + sizeof(shape);
    auto same = [](const Tensor& actual, const DenseTensor& expected) {
        const auto value = actual.dense().cpu().contiguous();
        return value.scalar_type() == expected.scalar_type() && value.sizes() == expected.sizes() &&
               std::memcmp(value.data_ptr(), expected.data_ptr(), expected.nbytes()) == 0;
    };
    for (const auto &[name, dtype] : std::vector<std::pair<std::string, ScalarType>>{
             {"BF16", kBFloat16}, {"F16", kFloat16}, {"F32", kFloat32}, {"I64", kInt64}, {"I32", kInt32}}) {
        const auto expected = tensor(std::vector<float>{-3.25, 0, 1.125, 7}).reshape({2, 2}).to(dtype);
        source.records[0].dtype = name;
        source.records[0].stored_dtype = name;
        source.bytes.resize(header + expected.nbytes());
        std::memcpy(source.bytes.data(), &rank, sizeof(rank));
        std::memcpy(source.bytes.data() + sizeof(rank), shape, sizeof(shape));
        std::memcpy(source.bytes.data() + header, expected.data_ptr(), expected.nbytes());
        source.records[0].nbytes = source.bytes.size();
        if (name == "F32" || name == "F16" || name == "BF16") {
            for (const auto& loader : {gpu, cpu}) {
                const auto linear = loader.weight("weight");
                check(linear.device() == loader.placement.target && same(linear, expected),
                      "linear loader changed dtype, values or placement");
            }
            if (name == "F32") {
                const Tensor input = tensor(std::vector<float>{1, 2}).reshape({1, 2}).to(execution.device);
                const auto reference = tensor(std::vector<float>{-3.25, 15.125}).reshape({1, 2});
                const auto linear = gpu.weight("weight");
                check(same(tyloi::ops::project(input, linear), reference), "loaded linear output changed");
                const auto verify_group = [&](const std::vector<Tensor>& group) {
                    const auto outputs = tyloi::ops::project_group(input, group);
                    check(outputs.size() == 2 && same(outputs[0], reference) && same(outputs[1], reference),
                          "loaded projection group output changed");
                };
                verify_group(gpu.group({"weight", "weight"}));
                verify_group(gpu.gate_up({"weight", "weight"}, linear));
            }
        }
        const auto native = gpu.native("weight");
        check(native.device() == execution.device && same(native, expected), "dense native dtype/value changed");
        const auto promoted = name == "BF16" || name == "F16" ? kFloat32 : dtype;
        for (const auto& loader : {gpu, cpu}) {
            const auto value = loader.tensor("weight");
            check(value.device() == loader.placement.target && value.scalar_type() == promoted &&
                      same(value, expected.to(promoted)), "dense load placement/promotion changed");
        }
    }
    const auto valid = source.bytes;
    auto rejects = [&] {
        source.records[0].nbytes = source.bytes.size();
        bool rejected = false;
        try { (void)cpu.host("weight"); }
        catch (const std::exception&) { rejected = true; }
        check(rejected, "malformed dense tensor accepted");
    };
    for (size_t size : {size_t(0), size_t(3), header - 1, valid.size() - 1}) {
        source.bytes = valid;
        source.bytes.resize(size);
        rejects();
    }
    for (int64_t extent : {int64_t(-1), std::numeric_limits<int64_t>::max()}) {
        source.bytes = valid;
        std::memcpy(source.bytes.data() + sizeof(rank), &extent, sizeof(extent));
        rejects();
    }
}

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    try {
        check_dense_loading();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        std::cout << "PASS: dense and linear loading preserve dtype, placement, outputs and validation\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
