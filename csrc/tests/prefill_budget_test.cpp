#include "tests/support/check.h"
#include "engine/generation/sequence.h"
#include "engine/generation/prefill/budget.h"
#if TYLOINFER_HAS_CUDA
#include "engine/residency.h"
#endif
#include "engine/backends/cuda/executor/residency/prefill_admission.h"

#include <array>
#include <limits>

using tyloi::test::require;

namespace {

std::vector<std::pair<tyloi::tensor::Device, std::size_t>> graph_growth() {
    return {{tyloi::tensor::Device{tyloi::tensor::kCPU}, 4096}};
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
        return tyloi::weights::plan_startup_prefill(
            required.size(), order, available, [&](std::int64_t expert) { return required[expert] == 0; },
            [&](std::int64_t expert) { return required[expert]; },
            [&](std::int64_t expert) { return reclaimable[expert]; });
    };
    const auto exact = select(20);
    require(exact.prefix == 3 && (exact.victims == std::vector<std::int64_t>{1, 2}));
    const auto spare = select(58);
    require(spare.prefix == 3 && (spare.victims == std::vector<std::int64_t>{1}));
    reclaimable[2] = 0;
    const auto blocked = select(20);
    require(blocked.prefix == 0 && blocked.victims.empty());
}

} // namespace

int main() {
    using namespace tyloi::engine;
    check_startup_prefill_admission();
#if TYLOINFER_HAS_CUDA
    // A dense-only cache needs compute space, without the expert staging reserve.
    const tyloi::Residency dense;
    const auto dense_budget = dense.prefill_budget(false);
    require(dense_budget.reserve_bytes == 0 && dense_budget.transfer_bytes == 0);
#endif
    auto steps = graph_step();
    auto admission = steps.next();
    require(admission.graph && admission.graph->growth == graph_growth());
    admission = {};
    const auto result = steps.next();
    require(result.value == 7 && !steps.next());

    constexpr std::size_t row = 327680, fixed = std::size_t(2) << 30;
    const auto memory = [&](int tokens) { return fixed + std::size_t(tokens) * row; };
    require(select_prefill_chunk(131072, 8192, memory(8192), fixed, row) == 8192);
    require(select_prefill_chunk(4096, 8192, memory(8192), fixed, row) == 4096);
    require(select_prefill_chunk(8192, 2048, memory(8192), fixed, row) == 2048);
    require(select_prefill_chunk(8192, 8192, memory(4100), fixed, row) == 4096);
    require(select_prefill_chunk(8192, 8192, memory(256) - 1, fixed, row) == 0);
    require(select_prefill_chunk(8192, 8192, fixed - 1, fixed, row) == 0);
    require(select_prefill_chunk(17, 8192, memory(17), fixed, row) == 17);
    require(select_prefill_chunk(17, 8192, memory(16), fixed, row) == 0);
    require(select_prefill_chunk(8192, 999999, memory(16384), fixed, row) == 8192);
    // More transfer storage must reduce the compute tile. A later request can
    // grow back to 8192; the policy never latches an earlier low-memory result.
    require(select_prefill_chunk(8192, 8192, memory(8192), fixed + 4096 * row, row) == 4096);
    require(select_prefill_chunk(8192, 8192, memory(8192), fixed, row) == 8192);
    // The largest state can require a new, discontinuously larger backing allocation.
    const auto stepped_fit = [&](std::int64_t rows) {
        const auto growth = rows > 4096 ? 2048 * row : 0;
        return memory(int(rows)) + growth <= memory(5200);
    };
    require(select_prefill_chunk(8192, stepped_fit) == 4096);
    require(select_prefill_chunk(8192, [](std::int64_t rows) { return rows <= 8192; }) == 8192);
    require(select_prefill_chunk(17, [](std::int64_t rows) { return rows <= 17; }) == 17);
    require(select_prefill_chunk(17, [](std::int64_t rows) { return rows <= 16; }) == 0);
    const auto maximum = std::numeric_limits<std::size_t>::max();
    require(prefill_budget_add(maximum - 100, 101) == maximum);
    require(select_prefill_chunk(8192, 8192, maximum, maximum, row) == 0);
    const auto attention = [&](int64_t rows) {
        return prefill_budget_add(memory(int(rows)),
                                  prefill_budget_mul(std::size_t(std::min<int64_t>(rows, 512)), row));
    };
    require(select_prefill_chunk(8192, [&](int64_t rows) { return attention(rows) <= memory(4608); }) == 4096);
    require(select_prefill_chunk(8192, [&](int64_t rows) { return attention(rows) <= memory(256); }) == 0);
    for (int rows = 0; rows < 10000; ++rows) {
        const auto result = select_prefill_chunk(8192, 8192, memory(rows), fixed, row);
        require(result >= 0 && result <= 8192 && result <= rows);
        require(result == 0 || result % 256 == 0);
    }
}
