#include "capture_fixture.h"
#include "execution_fixture.h"
#include "memory_tensor_source.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/ops/ffn.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/tensor/encoding/dense/blob.h"
#include "engine/weights/loader.h"
#include "engine/weights/moe/spec.h"
#include "engine/backends/cuda/executor/residency/float_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

void check_floating_expert_graph_type(tyloi::ScalarType route_type) {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    struct OverlapOption {
        std::optional<std::string> previous = gpu::env_value("TYLOINFER_ROUTED_RESIDENT_OVERLAP");
        OverlapOption() { gpu::env_set("TYLOINFER_ROUTED_RESIDENT_OVERLAP", "1"); }
        ~OverlapOption() {
            if (previous)
                gpu::env_set("TYLOINFER_ROUTED_RESIDENT_OVERLAP", previous->c_str());
            else
                gpu::env_clear("TYLOINFER_ROUTED_RESIDENT_OVERLAP");
        }
    } overlap;
    const auto require = [](bool condition, const char* error) {
        if (!condition)
            throw std::runtime_error(error);
    };
    TestExecution execution;
    constexpr std::int64_t width = 32, experts = 4, rows = 3, routes = 2;
    constexpr auto activation = ops::MlpActivation::silu_gated;
    const std::vector<std::int64_t> shape{experts, width, width};
    const auto header = dense::prefix(shape);
    const std::array names{"model.block.0.mlp.experts.gate.weight", "model.block.0.mlp.experts.up.weight",
                           "model.block.0.mlp.experts.down.weight"};
    std::array<Tensor, 3> banks, native;
    std::array<const FloatingExpertBank*, 3> images{};
    auto& weights = execution.weights;
    weights.begin_load();
    for (std::size_t role = 0; role < names.size(); ++role) {
        std::vector<float> values(experts * width * width);
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = (float((i * 13 + i / width + 7 * (i / (width * width)) + role * 3) % 21) - 10) / 64;
        const auto payload = gpu::tensor(values, TensorOptions{}.dtype(kFloat32)).to(kBFloat16).contiguous();
        MemoryTensorSource source;
        source.bytes.resize(header.size() + payload.nbytes());
        source.records[0] = {names[role], "BF16", "BF16", shape, source.bytes.size()};
        std::memcpy(source.bytes.data(), header.data(), header.size());
        std::memcpy(source.bytes.data() + header.size(), payload.data_ptr(), payload.nbytes());
        const auto loader = tyloi::weights::Loader(source, weights, {}, {.target = execution.device});
        banks[role] = loader.routed(names[role], 0, experts, width, width);
        native[role] = loader.native(names[role]);
        images[role] = banks[role].representation<FloatingExpertBank>();
        require(images[role] && !images[role]->resident_addresses.defined(),
                "floating Graph fixture requires evictable expert banks");
    }
    const auto cache = images[0]->cache;
    require(cache && images[1]->cache == cache && images[2]->cache == cache &&
                images[0]->source_id != images[1]->source_id && images[1]->source_id != images[2]->source_id,
            "floating Graph fixture did not register separate banks in a common cache");
    std::size_t budget = 0;
    for (const auto* image : images)
        budget += tyloi::weights::routed_upload_stride(image->bytes(0));
    const auto options = TensorOptions{}.device(execution.device);
    std::vector<float> values(rows * width);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = (float((i * 11 + i / 3) % 19) - 9) / 16;
    auto input = gpu::tensor(values, options.dtype(kFloat32)).to(kFloat16).reshape({rows, width});
    const auto scores = gpu::tensor(std::vector<float>{.75f, .25f, .375f, .625f, .5f, .5f}, options.dtype(kFloat32))
                            .reshape({rows, routes});
    const std::array selected{std::vector<std::int32_t>{0, 1, 1, 0, 0, 1}, std::vector<std::int32_t>{3, 2, 3, 2, 2, 3}};
    auto ids = gpu::tensor(selected.front(), options.dtype(kInt32)).to(route_type).reshape({rows, routes});
    const auto run = [&](const auto& expert_weights) {
        tyloi::weights::ExpertBatch batch(std::span{expert_weights}.first(2), expert_weights[2], ids, 0, rows,
                                          activation);
        const auto routed = ops::Ffn::routed(input, scores, batch, {.activation = activation});
        return ops::Ffn::combine(routed, scores, {}).dense();
    };
    require(gpu::routed_graph_requirements(std::span{banks}.first(2), banks[2], activation, execution.device, rows,
                                           routes, 1),
            "floating bank rejected the shared FFN Graph");
    cache->resize(0);
    DenseTensor actual;
    gpu::DecodeWindow window(mfq_current_cuda_stream());
    gpu::test::capture_test_window(window, [&] { actual = run(banks); }, [] {}, [&] { actual = {}; });
    const auto& stages = gpu::RoutedGraphRegistry::of(window).layers;
    require(window.valid() && stages.size() == 1 && stages.begin()->second->resident_table.has_value(),
            "floating Graph bypassed the common resident/streamed stage");
    const auto stage = stages.begin()->second;
    DenseTensor previous;
    for (std::size_t step = 0; step < selected.size(); ++step) {
        const std::int64_t hot = step == 0 ? 0 : 2;
        const std::int64_t cold = hot + 1;
        const std::array hot_only{hot};
        ids.copy_(gpu::tensor(selected[step], options.dtype(kInt32)).to(route_type).reshape({rows, routes}));
        const auto expected = run(native).to(kFloat32).cpu().contiguous();
        execution.executor.drain();
        cache->resize(0);
        cache->resize(budget);
        for (const auto* image : images) {
            auto prepared = cache->prepare(*image, hot_only);
            prepared.wait();
            prepared.retire();
        }
        execution.executor.drain();
        const auto transferred = cache->streamed_bytes();
        window.run();
        require(cache->streamed_bytes() > transferred && stage->resident_routes.size() == 1 &&
                    stage->resident_routes.front() == hot && stage->selected.size() == 1 &&
                    stage->selected.front() == cold,
                "floating Graph did not keep one expert resident and upload the other");
        const auto plan = tyloi::weights::group_expert_rows(ids, experts, true);
        for (std::size_t role = 0; role < banks.size(); ++role) {
            const auto resident = stage->resident_addresses[role].cpu();
            const auto streamed = stage->addresses[role].cpu();
            const auto* left = resident.data_ptr<std::uint64_t>();
            const auto* right = streamed.data_ptr<std::uint64_t>();
            require(left[hot] && !left[cold] && !right[hot] && right[cold],
                    "floating Graph did not publish exclusive resident and streamed address tables");
            if (role != 0)
                continue;
            for (const auto& [table, present] :
                 {std::pair{stage->resident_addresses[role], hot}, std::pair{stage->addresses[role], cold}}) {
                const auto pairs =
                    gpu::project_indexed_experts(banks[role], table, plan, input).to(kFloat32).cpu().contiguous();
                for (std::size_t slot = 0; slot < selected[step].size(); ++slot) {
                    if (selected[step][slot] == present)
                        continue;
                    const auto* absent = pairs.data_ptr<float>() + slot * width;
                    require(std::all_of(absent, absent + width, [](float value) { return value == 0.f; }),
                            "floating Graph projection produced values for a null address");
                }
            }
        }
        require(actual.scalar_type() == kBFloat16, "floating Graph changed the output dtype");
        const auto output = actual.to(kFloat32).cpu().contiguous();
        require(output.sizes() == expected.sizes(), "floating Graph output shape changed");
        for (std::int64_t i = 0; i < output.numel(); ++i) {
            const auto got = output.data_ptr<float>()[i], want = expected.data_ptr<float>()[i];
            require(std::isfinite(got) && std::isfinite(want) && std::abs(got - want) <= .002f + .01f * std::abs(want),
                    "floating Graph output differs from native eager FFN");
        }
        if (previous.defined())
            require(std::memcmp(previous.data_ptr(), output.data_ptr(), output.nbytes()) != 0,
                    "changed floating routes produced stale Graph output");
        previous = output;
    }
    std::cout << "floating routed BF16 Graph, bounded partial residency, changing routes and null projections PASS\n";
}

void check_floating_expert_graph() {
    check_floating_expert_graph_type(tyloi::kInt32);
    check_floating_expert_graph_type(tyloi::kInt64);
}
