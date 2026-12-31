#include "engine/weights/loader.h"
#include "routed_loader_integration_cases.h"
#include "tq_projection_cases.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/cache.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "execution_fixture.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/models/common/load.h"
#include "engine/tensor/encoding/dense/blob.h"

#include <cstdint>

namespace tyloi::cuda::test {

void verify_target_mlp_loan() {
    using models::DenseFfnRole;
    const auto require = [](bool condition, const char* message) {
        if (!condition)
            throw std::runtime_error(message);
    };
    TestExecution execution;
    const auto device = execution.device;
    int can_map = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device.index));
    constexpr std::int64_t width = 1024;
    RoutedLoaderSource source;
    const auto header = encoding::dense::prefix({width, width});
    for (const auto* name : {"mlp.gate.weight", "mlp.up.weight", "mlp.down.weight"}) {
        RoutedLoaderSource::Bytes bytes;
        for (auto byte : header)
            bytes.push_back(static_cast<std::uint8_t>(byte));
        bytes.insert(bytes.end(), width * width * sizeof(std::uint16_t), 0);
        for (auto index = header.size() + 1; index < bytes.size(); index += sizeof(std::uint16_t))
            bytes[index] = 0x1c;
        source.add(name, "F16", {width, width}, std::move(bytes));
    }
    Residency cache;
    cache.begin_load();
    const auto loader = tyloi::weights::Loader(source, cache, {}, {.target = device});
    models::ModelConfig config;
    config.hidden_size = config.intermediate_size = width;
    const auto load = [&](DenseFfnRole role, tensor::Device placement) {
        const auto placed = loader.for_layer(placement);
        TransformerWeightLoader projections{placed};
        return models::load_dense_ffn(projections, config, "mlp.", role);
    };
    const auto shared = load(DenseFfnRole::shared_expert, device);
    const auto predictor = load(DenseFfnRole::predictor, device);
    const auto auxiliary = load(DenseFfnRole::auxiliary, device);
    const auto cpu_target = load(DenseFfnRole::target_layer, tensor::Device(tensor::kCPU));
    require(shared.down().is_cuda() && predictor.down().is_cuda() && auxiliary.down().is_cuda() &&
                cpu_target.down().is_cpu() && !cache.has_dense_projections(),
            "target MLP registration consumed a draft, shared, auxiliary, or CPU projection");

    const auto gpu = tensor::TensorOptions{}.device(device).dtype(tensor::kFloat16);
    auto target = load(DenseFfnRole::target_layer, device);
    require(cache.has_dense_projections(), "CUDA target MLP was not registered by the common loader");
    if (!can_map)
        return;

    auto retained = target.gate_up();
    retained.push_back(target.down());
    auto wider = cuda::full({width + 1, width}, .0625f, gpu);
    models::Mlp sliced;
    sliced.down() = tensor::Tensor(wider.narrow(0, 1, width));
    sliced = models::assemble_mlp(loader, std::move(sliced), DenseFfnRole::target_layer);
    wider = {};
    const auto input = cuda::full({1, width}, .25f, gpu);
    const auto output = [&] { return models::mlp(target, input).dense().to(tensor::kCPU, tensor::kFloat32); };
    const auto reference = output();
    const auto assert_output = [&] {
        const auto result = output();
        require(std::equal(reference.data_ptr<float>(), reference.data_ptr<float>() + width, result.data_ptr<float>()),
                "target MLP produced different output after its backing moved");
    };

    const auto context = cuda::default_context(device.index);
    const auto old_limit = context->memory_stats().limit;
    try {
        context->reclaim_idle_memory();
        const auto live = std::max(context->resident_memory_usage(), context->memory_stats().allocated);
        const auto weight_bytes = target.down().buffers().front()->nbytes();
        context->set_memory_limit(live + weight_bytes / 2);
        const auto borrow = [&] {
            cache.borrow_dense(device, context->available_memory() + weight_bytes / 2, 0, [](std::size_t) {});
        };
        borrow();
        require(!cache.has_borrowed_dense(), "dense loan replaced a retained tensor or a sliced backing");
        retained.clear();
        borrow();
        require(cache.has_borrowed_dense(), "released target MLP did not lend a device backing");
        const auto* sliced_target = &sliced;
        for (const auto* excluded : {&shared, &predictor, &auxiliary, sliced_target})
            require(excluded->down().buffers().front()->storage()->device.is_cuda(),
                    "dense loan replaced an excluded projection");
        context->set_memory_limit(old_limit);
        assert_output();
        cache.restore_dense(device, 0);
        require(!cache.has_borrowed_dense(), "target MLP did not return its loan");
        assert_output();
    } catch (...) {
        context->set_memory_limit(old_limit);
        throw;
    }
}

} // namespace tyloi::cuda::test
