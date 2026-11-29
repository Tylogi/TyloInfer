#include "engine/generation/sequence.h"
#include "engine/generation/prefill/budget.h"
#if TYLOINFER_HAS_CUDA
#include "engine/weights/cache/cache.h"
#endif
#include "engine/weights/cache/routed_prefill_admission.h"

#include <array>
#include <cassert>
#include <limits>

namespace {

std::vector<std::pair<tyloi::Device, std::size_t>> graph_growth() {
    return {{tyloi::Device{tyloi::kCPU}, 4096}};
}

tyloi::StepSequence<int> graph_step() {
    co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit, nullptr, graph_growth()};
    co_yield 7;
}

void check_startup_prefill_admission() {
    constexpr std::array<std::int64_t, 4> order{4, 3, 0, 2};
    constexpr std::array<std::size_t, 5> required{0, 0, 0, 19, 61};
    std::array<std::size_t, 5> reclaimable{99, 22, 38, 0, 0};
    const auto select = [&](std::size_t available) {
        return tyloi::weights::plan_startup_prefill(required.size(), order, available,
            [&](std::int64_t expert) { return required[expert] == 0; },
            [&](std::int64_t expert) { return required[expert]; },
            [&](std::int64_t expert) { return reclaimable[expert]; });
    };
    const auto exact = select(20);
    assert(exact.prefix == 3 && (exact.victims == std::vector<std::int64_t>{1, 2}));
    const auto spare = select(58);
    assert(spare.prefix == 3 && (spare.victims == std::vector<std::int64_t>{1}));
    reclaimable[2] = 0;
    const auto blocked = select(20);
    assert(blocked.prefix == 0 && blocked.victims.empty());
}

} // namespace

int main() {
    using namespace tyloi::engine;
    check_startup_prefill_admission();
#if TYLOINFER_HAS_CUDA
    // A dense-only cache needs compute space, without the expert staging reserve.
    const tyloi::weights::Cache dense;
    const auto dense_budget = dense.prefill_budget(false);
    assert(dense_budget.reserve_bytes == 0 && dense_budget.transfer_bytes == 0);
#endif
    auto steps = graph_step();
    auto admission = steps.next();
    assert(admission.graph && admission.graph->growth == graph_growth());
    admission = {};
    const auto result = steps.next();
    assert(result.value == 7 && !steps.next());

    constexpr std::size_t row=327680, fixed=std::size_t(2)<<30;
    const auto memory=[&](int tokens) {return fixed+std::size_t(tokens)*row;};
    assert(select_prefill_chunk(131072,8192,memory(8192),fixed,row)==8192);
    assert(select_prefill_chunk(4096,8192,memory(8192),fixed,row)==4096);
    assert(select_prefill_chunk(8192,2048,memory(8192),fixed,row)==2048);
    assert(select_prefill_chunk(8192,8192,memory(4100),fixed,row)==4096);
    assert(select_prefill_chunk(8192,8192,memory(256)-1,fixed,row)==0);
    assert(select_prefill_chunk(8192,8192,fixed-1,fixed,row)==0);
    assert(select_prefill_chunk(17,8192,memory(17),fixed,row)==17);
    assert(select_prefill_chunk(17,8192,memory(16),fixed,row)==0);
    assert(select_prefill_chunk(8192,999999,memory(16384),fixed,row)==8192);
    // More transfer storage must reduce the compute tile. A later request can
    // grow back to 8192; the policy never latches an earlier low-memory result.
    assert(select_prefill_chunk(8192,8192,memory(8192),fixed+4096*row,row)==4096);
    assert(select_prefill_chunk(8192,8192,memory(8192),fixed,row)==8192);
    // The largest state can require a new, discontinuously larger backing allocation.
    const auto stepped_fit = [&](std::int64_t rows) {
        const auto growth = rows > 4096 ? 2048 * row : 0;
        return memory(int(rows)) + growth <= memory(5200);
    };
    assert(select_prefill_chunk(8192, stepped_fit) == 4096);
    assert(select_prefill_chunk(8192, [](std::int64_t rows) { return rows <= 8192; }) == 8192);
    assert(select_prefill_chunk(17, [](std::int64_t rows) { return rows <= 17; }) == 17);
    assert(select_prefill_chunk(17, [](std::int64_t rows) { return rows <= 16; }) == 0);
    const auto maximum=std::numeric_limits<std::size_t>::max();
    assert(prefill_budget_add(maximum-100,101)==maximum);
    assert(select_prefill_chunk(8192,8192,maximum,maximum,row)==0);
    const PrefillWorkspace workspace{fixed,row};
    const auto attention=[&](int64_t rows) {
        return workspace.bytes(rows,std::size_t(std::min<int64_t>(rows,512))*row);
    };
    assert(select_prefill_chunk(8192,8192,memory(4608),attention,false)==4096);
    assert(select_prefill_chunk(8192,8192,memory(256),attention,true)==128);
    assert(select_prefill_chunk(8192,8192,memory(256),attention,false)==0);
    assert(!prefill_layer_major_saves_transfers(16384,0,4096,32768,655360));
    assert(!prefill_layer_major_saves_transfers(16384,0,8192,32768,1));
    assert(prefill_layer_major_saves_transfers(262144,0,4096,32768,655360));
    assert(!prefill_layer_major_saves_transfers(4096,262144,4096,32768,655360));
    for(int rows=0;rows<10000;++rows) {
        const auto result=select_prefill_chunk(8192,8192,memory(rows),fixed,row);
        assert(result>=0 && result<=8192 && result<=rows);
        assert(result==0 || result%256==0);
    }
}
