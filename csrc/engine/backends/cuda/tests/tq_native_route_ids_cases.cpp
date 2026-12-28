#include "engine/weights/loader.h"
#include "routed_graph_route_dtype_cases.h"
#include "engine/weights/moe/profile.h"
#include "routed_loader_integration_cases.h"
#include "tq_projection_cases.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/residency.h"

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gguf_storage_fixture.h"
#include "engine/backends/cuda/kernels/projection/tq/ops.h"

namespace tyloi::cuda::test {

void verify_tq_native_route_ids(const std::shared_ptr<TqTable>& table, Executor& executor) {
    using namespace routed_graph_route_dtype_detail;
    constexpr int model_width = 256, expert_count = 8, route_count = 3;
    const Device device(kCUDA, mfq_current_cuda_device());
    const TensorOptions options = TensorOptions{}.device(device);
    {
        auto views = cuda::zeros({3 * std::int64_t(sizeof(TrellisProjectionView))}, options.dtype(kUInt8));
        const auto* descriptors = views.data_ptr<TrellisProjectionView>();
        auto slots = cuda::empty_like(views);
        auto prepared = cuda::empty({2 * std::int64_t(sizeof(TrellisIndexedProjectionJob))}, options.dtype(kUInt8));
        auto* jobs = prepared.data_ptr<TrellisIndexedProjectionJob>();
        const auto ids = cuda::zeros({1}, options.dtype(kInt16));
        const auto ready = cuda::zeros({1}, options.dtype(kUInt8));
        const auto stream = mfq_current_cuda_stream();
        require(mfq_tq_snapshot_resident_slots_native(
                    descriptors, descriptors + 1, descriptors + 2, ready.data_ptr<std::uint8_t>(), ids.data_ptr(),
                    sizeof(std::int16_t), slots.data_ptr<TrellisProjectionView>(), 1, 1, stream) == -1 &&
                    mfq_tq_prepare_resident_indexed_native(descriptors, descriptors + 1, descriptors + 2,
                                                           ids.data_ptr(), sizeof(std::int16_t), jobs, jobs + 1, 1, 1,
                                                           1, model_width, model_width, model_width, 1, stream) == -1,
                "Native TQ snapshot accepted an unsupported two-byte ID");
    }
    const Setting fraction("TYLOINFER_MOE_RAM_PCIE_FRACTION", "1");
    const Setting overlap("TYLOINFER_ROUTED_RESIDENT_OVERLAP", "1");
    const Setting host_budget("TYLOINFER_MOE_HOST_CACHE_BYTES", "1048576");
    const auto budget = 3 * weights::routed_upload_stride(table->expert_image_bytes(0, model_width));
    RoutedLoaderSource source;
    const std::array names{"model.block.0.mlp.experts.gate.weight", "model.block.0.mlp.experts.up.weight",
                           "model.block.0.mlp.experts.down.weight"};
    const auto wire = table->slice_rows(0, expert_count * model_width);
    for (const auto* name : names)
        source.add(name, "TQ", {expert_count, model_width, model_width}, wire);
    Residency owner;
    owner.begin_load();
    owner.configure(budget, {}, false, {});
    const auto loader = tyloi::weights::Loader(source, owner, {}, {.target = device});
    const auto bank = [&](int role) { return loader.routed(names[role], 0, expert_count, model_width, model_width); };
    const auto banks = tq_banks(bank(0), bank(1), bank(2));
    const auto cache = weights::expert_images(Tensor(banks.down), device)->cache;
    cache->prime_sources(device, 0, {});
    executor.drain();
    require(cache->resident_bytes() == budget, "Native TQ routes fixture needs one resident group");

    const auto verify = [&](bool fixed, int rows, bool native, bool strided) {
        const Setting transfer("TYLOINFER_ROUTED_GRAPH_DMA", native ? "1" : "0");
        auto input = cuda::full({rows, model_width}, .0125, options.dtype(kFloat16));
        const auto scores = cuda::full({rows, route_count}, .5, options.dtype(kFloat32));
        std::array<DenseTensor, 3> narrow_outputs;
        std::size_t narrow_nodes = 0;
        for (const auto dtype : {kInt32, kInt64}) {
            auto ids = strided ? cuda::empty({rows, route_count, 2}, options.dtype(dtype)).select(2, 1)
                               : cuda::empty({rows, route_count}, options.dtype(dtype));
            require(ids.is_contiguous() != strided, "Native TQ route fixture lost its ID strides");
            const auto pattern = [&](int step) {
                std::vector<std::int64_t> selected(rows * route_count);
                for (int row = 0; row < rows; ++row)
                    for (int route = 0; route < route_count; ++route)
                        selected[row * route_count + route] = (route + row + step) % expert_count;
                return selected;
            };
            const auto publish = [&](const std::vector<std::int64_t>& selected) {
                ids.copy_(cuda::tensor(selected, options.dtype(kInt64)).to(dtype).reshape({rows, route_count}));
            };
            const auto forward = [&] { return banks.forward(*executor.tq(), input, ids, scores); };
            publish(pattern(0));
            auto output = cuda::empty_like(input);
            DecodeWindow window(mfq_current_cuda_stream());
            gguf_storage_test::capture_window(window, [&] { output.copy_(forward()); });
            require(window.valid() && window.nodes(), "Native TQ route test did not capture");
            if (dtype == kInt32)
                narrow_nodes = window.nodes();
            else
                require(window.nodes() == narrow_nodes, "INT32 TQ routes captured a separate widening node");
            const auto& layers = RoutedGraphRegistry::of(window).layers;
            require(layers.size() == 1, "Native TQ route graph installed extra stages");
            const auto& stage = *layers.begin()->second;
            require(stage.uses_staging() == !fixed && window.can_enqueue_device_only() == fixed,
                    "Native TQ route graph selected the wrong residency path");
            if (!fixed)
                require(stage.workspace->copy->use_dma == native && stage.resident_table &&
                            stage.host_ids.scalar_type() == dtype,
                        "Expected native-width mixed TQ route stage and transport");
            for (int step = 0; step < 3; ++step) {
                const auto selected = pattern(step);
                publish(selected);
                input.fill_(.0125 + .001 * step);
                const auto eager = forward().clone();
                window.run();
                if (!fixed)
                    require(stage.route_ids == selected, "Published native TQ IDs differ from the router output");
                close(output, eager);
                auto result = output.cpu();
                if (dtype == kInt32)
                    narrow_outputs[step] = std::move(result);
                else
                    require(std::memcmp(result.data_ptr(), narrow_outputs[step].data_ptr(), result.nbytes()) == 0,
                            "INT32 and INT64 TQ graph results differ bitwise");
            }
            if (fixed)
                continue;
            auto invalid = pattern(0);
            invalid[0] = expert_count;
            publish(invalid);
            bool cancelled = false;
            try {
                window.run();
            } catch (const std::out_of_range&) {
                cancelled = true;
            }
            require(cancelled, "Native TQ route graph lost invalid-ID cancellation");
        }
    };

    for (const int rows : {1, 3})
        for (const bool strided : {false, true})
            for (const bool native : {false, true})
                verify(false, rows, native, strided);

    const auto fully_resident_bytes = cache->cache_demand();
    cache->resize(fully_resident_bytes);
    cache->prime_sources(device, 0, {});
    executor.drain();
    require(fully_resident_bytes > budget && cache->resident_bytes() == fully_resident_bytes,
            "Native TQ routes fixture could not keep all experts on CUDA");
    for (const int rows : {1, 3})
        for (const bool strided : {false, true}) {
            verify(true, rows, false, strided);
        }
    std::cout << "Native TQ IDs M1/M3, INT32/INT64, contiguous/strided, fixed/mapped/DMA, eager/replay/cancel PASS\n";
}

} // namespace tyloi::cuda::test
