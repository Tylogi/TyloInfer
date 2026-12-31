#include "routed_expert_cases.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/ops/ffn/experts/gguf_cpu.h"
#include "gguf_storage_fixture.h"

#include "engine/backends/cuda/executor/graph/routed.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"
#include "engine/ops/ops.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <optional>
#include <utility>
#include <vector>

#include "gguf_cpu_expert_contract_cases.h"
#include "engine/backends/cuda/ops/ffn/experts/host.h"


namespace tyloi::cuda::test::host_expert_math {

using gguf_storage_test::require;

HostExpertActivation activation(double limit = 0) {
    return {::tyloi::ops::MlpActivation::silu_gated, limit, SwiGluExpression::sigmoid_product};
}

void verify_gguf(tensor::Device device) {
    namespace fixture_math = gguf_cpu_expert_contract_detail;
    if (!cpu::gguf::available()) {
        std::cout << "shared host GGUF arithmetic skipped: required CPU ISA unavailable\n";
        return;
    }
    int cases = 0;
    for (const auto type : {GGML_TYPE_IQ4_NL, GGML_TYPE_Q2_0}) {
        fixture_math::Fixture fixture(device, type);
        const std::array weights{tensor::Tensor(fixture.banks[0]), tensor::Tensor(fixture.banks[1]),
                                 tensor::Tensor(fixture.banks[2])};
        const auto views = fixture.views();
        for (const int rows : {1, 2, 3, 6, 16})
            for (const int pattern : {0, 2}) {
                const auto input = fixture_math::input_for(rows, device);
                const auto ids32 = fixture_math::pattern_ids(rows, pattern);
                const std::vector<std::int64_t> ids(ids32.begin(), ids32.end());
                const auto expected = fixture_math::cpu_pairs(fixture, input, ids32);
                auto plan = HostExpertMath::plan(weights, tensor::kFloat16, activation());
                require(bool(plan) && plan->shared_input, "shared host math lost compatible GGUF input preparation");
                require(!HostExpertMath::plan(weights, tensor::kFloat32, activation()),
                        "shared host math silently changed an F32 projection boundary");
                RoutedHostBuffers buffers(rows, fixture_math::routes, fixture_math::width, fixture_math::width);
                buffers.input.copy_(input.cpu().to(tensor::kFloat32));
                HostExpertMath math(buffers, views, std::move(*plan));
                const auto transferred = fixture.cache->streamed_bytes();
                for (const std::size_t quota : {std::size_t{0}, std::size_t{1}, std::size_t{3}}) {
                    buffers.values.fill_(-13);
                    std::vector<std::int64_t> missing =
                        pattern ? std::vector<std::int64_t>{0} : std::vector<std::int64_t>{0, 1, 2};
                    const auto initial = missing.size();
                    std::vector<std::vector<std::int64_t>> slots(missing.size());
                    for (std::size_t i = 0; i < missing.size(); ++i)
                        for (std::size_t pair = 0; pair < ids.size(); ++pair)
                            if (ids[pair] == missing[i])
                                slots[i].push_back(static_cast<std::int64_t>(pair));
                    const auto selected = math.select(ids, missing, quota, &slots);
                    require(selected == std::min(initial, quota) && selected + missing.size() == initial,
                            "shared host quota did not partition complete experts");
                    require(slots.size() == missing.size(), "host selection left stale GPU route groups");
                    for (std::size_t i = 0; i < slots.size(); ++i) {
                        require(!slots[i].empty(), "host selection erased a retained GPU expert's routes");
                        for (const auto pair : slots[i])
                            require(ids[pair] == missing[i],
                                    "host selection paired a GPU image with another expert's rows");
                    }
                    if (selected)
                        math.prepare_workspace();
                    memory::HostAllocationProfile reused;
                    {
                        const memory::HostAllocationProbe allocations(reused);
                        math.prepare_workspace();
                        math.run();
                    }
                    require(reused.pinned_calls == 0 && reused.pool_hits == 0 && reused.pool_misses == 0 &&
                                reused.new_calls == 0,
                            selected ? "prepared host workspace allocated again during CPU math"
                                     : "an unassigned host lane allocated arithmetic workspace");
                    for (std::size_t pair = 0; pair < ids.size(); ++pair) {
                        const bool active = std::ranges::find(missing, ids[pair]) == missing.end();
                        const auto mask = buffers.masks.data_ptr<std::uint32_t>()[pair / fixture_math::routes];
                        require(bool(mask & (1u << (pair % fixture_math::routes))) == active,
                                "shared host selection lost a repeated router slot");
                        const auto* actual = buffers.values.data_ptr<float>() + pair * fixture_math::width;
                        if (active)
                            require(!std::memcmp(actual, expected.data() + pair * fixture_math::width,
                                                 fixture_math::width * sizeof(float)),
                                    "shared host GGUF rows changed serial arithmetic bytes");
                        else
                            for (int column = 0; column < fixture_math::width; ++column)
                                require(actual[column] == -13.f, "unselected host expert wrote output pairs");
                    }
                    ++cases;
                }
                require(fixture.cache->streamed_bytes() == transferred,
                        "shared host arithmetic uploaded expert weights");
            }
    }
    require(cases == 60, "shared host GGUF contract count changed");
    std::cout << "shared host GGUF: prepared/reused workspace, unchanged serial bytes, quotas, duplicate slots "
                 "M1/2/3/6/16 cases="
              << cases << " PASS\n";
}

} // namespace tyloi::cuda::test::host_expert_math
