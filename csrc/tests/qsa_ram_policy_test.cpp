#include "engine/state/kv/qsa/ram_policy.h"
#include <algorithm>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>
namespace tq = tyloinfer::qsa;
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
void shared_workspace_budget() {
    constexpr std::size_t MiB = 1ULL << 20;
    // The old inverse requested only 16 MiB here. The pending 32 MiB
    // workspace still left every layer below its 4 MiB payload requirement.
    const auto old = tq::ram_kv_reclaim_bytes(0, 64 * MiB, 64 * MiB);
    require(tq::ram_kv_shared_budget(old, 64 * MiB, 48 * MiB, 12, 32 * MiB) < 4 * MiB,
            "Workspace regression no longer exercises an insufficient reclaim");
    const auto fixed = tq::ram_kv_shared_reclaim_bytes(0, 64 * MiB, 48 * MiB, 12, 32 * MiB, 4 * MiB);
    require(fixed && *fixed == 48 * MiB &&
                tq::ram_kv_shared_budget(*fixed, 64 * MiB, 48 * MiB, 12, 32 * MiB) == 4 * MiB,
            "Shared reclaim omitted pending workspace or counted allocation overhead twice");

    std::size_t cases = 0;
    const std::array<std::optional<std::size_t>, 4> caps{std::nullopt, 0, 13, 71};
    for (std::size_t physical = 0; physical <= 12; ++physical)
        for (std::size_t logical : {std::size_t(0), std::size_t(5), std::size_t(17)})
            for (std::size_t count : {std::size_t(1), std::size_t(2), std::size_t(5)})
                for (std::size_t workspace : {std::size_t(0), std::size_t(1), std::size_t(7), std::size_t(23)})
                    for (const auto cap : caps)
                        for (std::size_t target = 0; target <= 12; ++target) {
                            // Small independent arithmetic and a bounded exhaustive
                            // search establish the minimum; do not mirror the inverse.
                            const auto budget = [&](std::size_t free) {
                                auto total = ((free > workspace ? free - workspace : 0) + physical) * 4 / 5;
                                if (cap)
                                    total = std::min(total, *cap);
                                const auto overhead = physical > logical ? physical - logical : 0;
                                return total > overhead ? (total - overhead) / count : 0;
                            };
                            std::optional<std::size_t> first;
                            for (std::size_t free = 0; free <= 128; ++free)
                                if (budget(free) >= target) {
                                    first = free;
                                    break;
                                }
                            for (std::size_t free :
                                 {std::size_t(0), std::size_t(1), std::size_t(7), std::size_t(31), std::size_t(128)}) {
                                require(tq::ram_kv_shared_budget(free, physical, logical, count, workspace, cap) ==
                                            budget(free),
                                        "Shared RAM budget changed workspace, rounding or total cap semantics");
                                const auto reclaim = tq::ram_kv_shared_reclaim_bytes(free, physical, logical, count,
                                                                                     workspace, target, cap);
                                require(reclaim.has_value() == first.has_value(),
                                        "Shared RAM inverse misclassified an explicit cap");
                                if (reclaim) {
                                    require(*reclaim == (*first > free ? *first - free : 0),
                                            "Shared RAM inverse did not return the exact shortage");
                                    require(tq::ram_kv_shared_budget(free + *reclaim, physical, logical, count,
                                                                     workspace, cap) >= target,
                                            "Exact shared RAM reclaim still leaves a layer below its target");
                                    if (*reclaim)
                                        require(budget(free + *reclaim - 1) < target,
                                                "Shared RAM reclaim exceeded the minimum");
                                }
                                ++cases;
                            }
                        }
    const auto maximum = std::numeric_limits<std::size_t>::max();
    require(tq::ram_kv_shared_reclaim_bytes(0, 0, 0, 0, maximum, 0) == std::optional<std::size_t>(0),
            "An empty worker reserved or reclaimed RAM");
    require(!tq::ram_kv_shared_reclaim_bytes(0, 0, 0, 0, 0, 1), "A worker without active layers received capacity");
    require(!tq::ram_kv_shared_reclaim_bytes(0, 0, 0, 2, 0, maximum), "Shared payload multiplication overflowed");
    require(!tq::ram_kv_shared_reclaim_bytes(0, maximum, 0, 1, 0, 1), "Shared physical overhead addition overflowed");
    require(!tq::ram_kv_shared_reclaim_bytes(0, 0, 0, 1, 0, maximum),
            "Unrepresentable 20 percent reserve was accepted");
    require(!tq::ram_kv_shared_reclaim_bytes(0, 0, 0, 1, maximum, 1),
            "Pending workspace overflowed the free RAM target");
    const auto largest = maximum / 5 * 4 + maximum % 5 * 4 / 5;
    const auto reclaim = tq::ram_kv_shared_reclaim_bytes(0, maximum, maximum, 1, maximum, largest, largest);
    require(reclaim && !*reclaim && tq::ram_kv_shared_budget(0, maximum, maximum, 1, maximum, largest) == largest,
            "An already fitting large pool incorrectly reclaimed workspace RAM");
    require(!tq::ram_kv_shared_reclaim_bytes(0, maximum, maximum, 1, 0, largest + 1),
            "An unrepresentable shared pool target was accepted");
    require(!tq::ram_kv_shared_reclaim_bytes(0, 0, 0, 2, 0, 3, 5), "A total cap was mistaken for a per-layer cap");
    const auto capped = tq::ram_kv_shared_reclaim_bytes(0, 0, 0, 2, 7, 3, 6);
    require(capped && *capped == 15 && tq::ram_kv_shared_budget(*capped, 0, 0, 2, 7, 6) == 3,
            "An exactly fitting explicit cap rejected required workspace");
    std::printf("QSA shared RAM workspace inverse, exact reclaim and cap boundaries PASS cases=%zu\n", cases);
}
std::vector<tq::RamPressureBlock> fixture(std::size_t count = 8192) {
    std::vector<tq::RamPressureBlock> b(count);
    for (std::size_t i = 0; i < count; ++i) {
        b[i].id = i;
        b[i].last_access = (i * 257) % count;
        b[i].bytes = {8192, 4144, 2088};
    }
    return b;
}
void check_plan(const std::vector<tq::RamPressureBlock>& original, const tq::RamPressurePlan& plan,
                tq::RamPressureConfig config) {
    auto current = original;
    std::array<std::uint64_t, 4> tokens{};
    std::size_t bytes = 0;
    for (const auto& b : current) {
        tokens[unsigned(b.tier)] += b.tokens;
        if (unsigned(b.tier) < 3)
            bytes += b.bytes[unsigned(b.tier)];
    }
    for (const auto& action : plan.actions) {
        const auto from = unsigned(action.from), to = unsigned(action.to);
        require(to == from + 1, "A pressure action skipped a precision tier");
        std::vector<std::size_t> eligible;
        for (std::size_t i = 0; i < current.size(); ++i)
            if (current[i].tier == action.from && !current[i].pinned && current[i].tokens == 4)
                eligible.push_back(i);
        std::sort(eligible.begin(), eligible.end(), [&](auto a, auto b) {
            return current[a].last_access != current[b].last_access ? current[a].last_access < current[b].last_access
                                                                    : current[a].id < current[b].id;
        });
        require(action.blocks.size() <= eligible.size() &&
                    std::equal(action.blocks.begin(), action.blocks.end(), eligible.begin()),
                "A pressure action violated LRU order");
        if (to < 3)
            require(action.tokens == config.quantize_tokens, "Quantization did not use the configured complete batch");
        else {
            require(config.ssd_enabled, "Disabled SSD received an eviction");
            require(tokens[0] <= plan.minimum_fp16 || tokens[0] - plan.minimum_fp16 < config.quantize_tokens,
                    "FP16 was not near its floor before SSD eviction");
            require(tokens[1] <= plan.minimum_affine8 || tokens[1] - plan.minimum_affine8 < config.quantize_tokens,
                    "Affine8 was not near its floor before SSD eviction");
        }
        std::size_t saved = 0;
        std::uint64_t moved = 0;
        for (auto i : action.blocks) {
            auto& b = current[i];
            require(b.tier == action.from && !b.pinned, "An action reused a stale block");
            saved += b.bytes[from] - (to < 3 ? b.bytes[to] : 0);
            moved += b.tokens;
            b.tier = action.to;
        }
        require(saved == action.saved_bytes && moved == action.tokens, "Pressure action accounting differs");
        bytes -= saved;
        tokens[from] -= moved;
        tokens[to] += moved;
        if (from == 0)
            require(tokens[0] >= plan.minimum_fp16, "FP16 retention fell below its budget-adjusted floor");
        if (from == 1)
            require(tokens[1] >= plan.minimum_affine8, "Affine8 retention fell below its budget-adjusted floor");
    }
    require(bytes == plan.ram_bytes && tokens == plan.tokens, "Final pressure accounting differs");
}
int main() try {
    shared_workspace_budget();
    constexpr std::size_t MiB = 1ULL << 20;
    require(tq::ram_kv_budget(8 * MiB, 32 * MiB) == 32 * MiB, "RAM reserve shrank with KV growth");
    require(tq::ram_kv_budget(3 * MiB, 2 * MiB) == 4 * MiB, "RAM reserve did not track other process usage");
    // Independently test the smallest reclaim against the existing budget,
    // including allocator overhead and logical images awaiting allocation.
    for (std::size_t physical = 0; physical < 100; ++physical)
        for (std::size_t logical = 0; logical < 100; ++logical)
            for (std::size_t free = 0; free < 100; ++free) {
                const auto n = tq::ram_kv_reclaim_bytes(free, physical, logical);
                const auto target = std::max(physical, logical);
                require(tq::ram_kv_budget(free + n, physical) >= target, "Reclaimed RAM still violates the reserve");
                if (n)
                    require(tq::ram_kv_budget(free + n - 1, physical) < target,
                            "RAM prefix reclamation exceeded the required shortage");
            }
    require(tq::ram_kv_reclaim_bytes(8 * MiB, 32 * MiB, 30 * MiB) == 0, "A fitting KV pool requested prefix eviction");
    require(tq::ram_kv_reclaim_bytes(7 * MiB, 32 * MiB, 30 * MiB) == MiB,
            "Pinned allocation overhead was omitted from the reserve");
    const auto maximum = std::numeric_limits<std::size_t>::max();
    require(tq::ram_kv_reclaim_bytes(0, maximum, maximum) == maximum / 4 + 1, "Large reserve arithmetic overflowed");
    require(tq::ram_kv_reclaim_bytes(0, 0, maximum) == maximum, "Unrepresentable reclaim did not saturate");
    auto blocks = fixture();
    int cases = 0;
    const auto unconstrained = tq::plan_ram_pressure(blocks, 64 * MiB, {2048, true});
    require(unconstrained.minimum_fp16 == 1640 && unconstrained.minimum_affine8 == 4916,
            "An affordable cache changed its protected fractions");
    ++cases;
    {
        auto input = blocks;
        for (auto& block : input)
            block.tier = tq::RamKvTier::Affine8;
        const tq::RamPressureConfig config{2048, true, tq::RamKvTier::Affine8};
        const auto plan = tq::plan_ram_pressure(input, 8 * MiB, config);
        check_plan(input, plan, config);
        require(plan.fits() && !plan.minimum_fp16 && plan.minimum_affine8 == 3280 &&
                    plan.tokens[1] >= plan.minimum_affine8 && plan.tokens[2] && plan.tokens[3],
                "INT8 minimum fell below ten percent under SSD pressure");
        ++cases;
    }
    // Keep only a short live tail in RAM while growing SSD history to 1M.
    // Historical tokens must not create an unbounded high-precision floor.
    std::uint64_t previous_fp16 = 0, previous_affine8 = 0;
    for (std::size_t count : {std::size_t(16384), std::size_t(65536), std::size_t(262144)}) {
        auto input = fixture(count);
        for (std::size_t i = 0; i < count - 4096; ++i)
            input[i].tier = tq::RamKvTier::Ssd;
        const auto bounded = tq::plan_ram_pressure(input, 16 * MiB, {2048, true});
        require(bounded.fits(), "SSD history made budget-adjusted precision floors unfit");
        require(bounded.tokens[0] >= bounded.minimum_fp16 && bounded.tokens[1] >= bounded.minimum_affine8,
                "Long-context pressure discarded a protected tier");
        if (previous_fp16)
            require(bounded.minimum_fp16 == previous_fp16 && bounded.minimum_affine8 == previous_affine8,
                    "Precision floors grew with SSD-only history");
        previous_fp16 = bounded.minimum_fp16;
        previous_affine8 = bounded.minimum_affine8;
        const auto smaller = tq::plan_ram_pressure(input, 8 * MiB, {2048, true});
        require(smaller.minimum_fp16 <= bounded.minimum_fp16 && smaller.minimum_affine8 <= bounded.minimum_affine8,
                "Precision floors ignored a smaller RAM budget");
        const auto disabled = tq::plan_ram_pressure(fixture(count), 16 * MiB, {2048, false});
        require(!disabled.fits() && disabled.needs_ssd, "Disabled SSD accepted excess live RAM");
        ++cases;
    }
    // Full low-bit residency has priority over higher-precision protection.
    // An independently sized budget fits TQ4 plus two complete batch tails.
    {
        const auto input = fixture(32768);
        const auto base = input.size() * input.front().bytes[2];
        const auto tails = 2 * 512 * input.front().bytes[0];
        for (bool ssd : {false, true}) {
            const auto plan = tq::plan_ram_pressure(input, base + tails, {2048, ssd});
            check_plan(input, plan, {2048, ssd});
            require(plan.fits() && plan.tokens[3] == 0,
                    "A fitting all-TQ4 context was evicted to SSD for precision floors");
        }
    }
    for (bool ssd : {false, true})
        for (auto canonical : {tq::RamKvTier::Fp16, tq::RamKvTier::Affine8, tq::RamKvTier::Tq4}) {
            auto input = blocks;
            for (auto& b : input)
                b.tier = canonical;
            tq::RamPressureConfig config;
            config.ssd_enabled = ssd;
            config.canonical_tier = canonical;
            for (std::size_t budget : {64 * MiB, 48 * MiB, 30 * MiB, 16 * MiB, 8 * MiB, std::size_t(0)}) {
                const auto plan = tq::plan_ram_pressure(input, budget, config);
                check_plan(input, plan, config);
                if (budget == 64 * MiB)
                    require(plan.fits() && plan.actions.empty(), "Fitting RAM cache was needlessly quantized");
                if (canonical == tq::RamKvTier::Fp16 && budget == 16 * MiB)
                    require(ssd ? plan.fits() : plan.needs_ssd, "SSD overflow decision differs");
                if (canonical == tq::RamKvTier::Tq4 && ssd)
                    require(plan.fits(), "Fixed TQ4 failed to spill to SSD");
                ++cases;
            }
        }
    auto pinned = blocks;
    for (auto& b : pinned)
        b.pinned = true;
    {
        auto fixed = fixture(4);
        for (auto& block : fixed)
            block.tier = tq::RamKvTier::Affine8;
        const auto bytes = fixed.front().bytes[1];
        auto config = tq::RamPressureConfig{2048, true, tq::RamKvTier::Affine8, false};
        const auto spilled = tq::plan_ram_pressure(fixed, 2 * bytes, config);
        require(spilled.fits() && spilled.actions.size() == 1 && spilled.tokens[2] == 0,
                "Fixed INT8 must spill encoded bytes directly");
        require(spilled.actions.front().from == tq::RamKvTier::Affine8 &&
                    spilled.actions.front().to == tq::RamKvTier::Ssd && spilled.tokens[3] == 8,
                "Fixed INT8 spilled from a different precision");
        config.ssd_enabled = false;
        const auto exhausted = tq::plan_ram_pressure(fixed, 2 * bytes, config);
        require(!exhausted.fits() && exhausted.needs_ssd && exhausted.actions.empty(),
                "Fixed INT8 demoted without SSD");
        ++cases;
    }
    auto plan = tq::plan_ram_pressure(pinned, MiB, {2048, true});
    require(!plan.fits() && plan.needs_readers && plan.actions.empty(), "Active readers were discarded under pressure");
    ++cases;
    auto tail = blocks;
    tail.back().tokens = 3;
    plan = tq::plan_ram_pressure(tail, 16 * MiB, {2048, true});
    check_plan(tail, plan, {2048, true});
    for (const auto& action : plan.actions)
        require(std::find(action.blocks.begin(), action.blocks.end(), tail.size() - 1) == action.blocks.end(),
                "An incomplete microblock was requantized");
    ++cases;
    auto existing = blocks;
    for (std::size_t i = 0; i < existing.size() / 2; ++i)
        existing[i].tier = tq::RamKvTier::Ssd;
    plan = tq::plan_ram_pressure(existing, 8 * MiB, {2048, true});
    check_plan(existing, plan, {2048, true});
    ++cases;
    for (std::size_t count : {std::size_t(0), std::size_t(1), std::size_t(17), std::size_t(512)}) {
        auto small = fixture(count);
        plan = tq::plan_ram_pressure(small, 0, {2048, true});
        check_plan(small, plan, {2048, true});
        ++cases;
    }
    bool rejected = false;
    try {
        tq::ram_kv_budget(std::numeric_limits<std::size_t>::max(), 1);
    } catch (const std::overflow_error&) {
        rejected = true;
    }
    require(rejected, "Overflowed RAM availability was accepted");
    ++cases;
    rejected = false;
    try {
        tq::plan_ram_pressure(blocks, MiB, {2047, true});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Partial quantization batches were accepted");
    ++cases;
    require(tq::ram_precision_target(0, {0, 0, 0}, tq::RamKvTier::Fp16) == 0, "Empty KV retained a RAM reservation");
    require(tq::ram_precision_target(1, {1024, 512, 256}, tq::RamKvTier::Fp16) == 1024,
            "Short KV lost its bounded precision tail");
    require(tq::ram_precision_target(10000, {10240000, 5120000, 2560000}, tq::RamKvTier::Tq4) == 2560000,
            "TQ4 reservation grew beyond its payload");
    for (auto canonical : {tq::RamKvTier::Fp16, tq::RamKvTier::Affine8, tq::RamKvTier::Tq4}) {
        auto fixed = fixture(32);
        for (auto& b : fixed)
            b.tier = canonical;
        tq::RamPressureConfig config;
        config.canonical_tier = canonical;
        config.adaptive_precision = false;
        auto plan = tq::plan_ram_pressure(fixed, 0, config);
        require(!plan.fits() && plan.actions.empty() && plan.needs_ssd,
                "Fixed precision was silently demoted without SSD");
        config.ssd_enabled = true;
        plan = tq::plan_ram_pressure(fixed, 0, config);
        require(plan.fits() && plan.tokens[3] == 128, "Fixed precision did not spill its original images");
        for (const auto& action : plan.actions)
            require(action.from == canonical && action.to == tq::RamKvTier::Ssd,
                    "Fixed precision requested a codec instead of moving its original image");
        ++cases;
    }
    std::printf("QSA Auto/fixed precision, RAM reserve, LRU, batch tails and SSD policy PASS cases=%d\n", cases);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
