#include "routed_contract_cases.h"
#include "routed_unique_coverage_cases.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/weights/moe/metrics.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::cuda::test {
namespace routed_speculative_contract_detail {
using routed_coverage_fixture::check;
using History = weights::RouteHistory;

void stats_equal(const History::Stats& value, const History::Stats& expected) {
    check(value.observed == expected.observed && value.windows == expected.windows &&
              value.committed == expected.committed && value.discarded == expected.discarded &&
              value.cancels == expected.cancels && value.heat_routes == expected.heat_routes,
          "public route journal changed an exact observed/accepted/discarded/cancel/heat count");
}

void exact_journal_matrix() {
    constexpr int bundles = 2;
    int cases = 0;
    for (int experts : {1, 17, 257, 1024, 7})
        for (int rows : {1, 2, 3, 4, 8, 32})
            for (int routes : {1, 5, 10})
                for (int diversity : {0, 3, 53})
                    for (int accepted : {0, 1, rows})
                        for (bool cancelled : {false, true})
                            for (bool single_sequence : {false, true})
                                for (auto mode : {History::HeatMode::count, History::HeatMode::unique,
                                                  History::HeatMode::normalized, History::HeatMode::executed}) {
                                    History history({{experts, true}, {experts, true}}, mode, 1.f);
                                    std::array<std::vector<std::int32_t>, bundles> ids;
                                    std::vector<std::uint8_t> keep(rows, 0);
                                    std::fill_n(keep.begin(), accepted, std::uint8_t(1));
                                    history.begin(rows);
                                    for (int bundle = 0; bundle < bundles; ++bundle) {
                                        ids[bundle].resize(rows * routes);
                                        for (int row = 0; row < rows; ++row)
                                            for (int route = 0; route < routes; ++route)
                                                ids[bundle][row * routes + route] =
                                                    ((row * diversity + route + bundle) * 31 + 7) % experts;
                                        history.observe(bundle, ids[bundle], rows);
                                    }
                                    stats_equal(history.stats(), {});
                                    for (int bundle = 0; bundle < bundles; ++bundle)
                                        for (int expert = 0; expert < experts; ++expert)
                                            check(history.total_heat(bundle, expert) == 0,
                                                  "uncommitted routes trained expert heat");
                                    const auto selected = history.selected(keep);
                                    check(selected.size() == std::size_t(accepted * routes * bundles),
                                          "route journal accepted the wrong route count");
                                    std::size_t index = 0;
                                    for (int row = 0; row < accepted; ++row)
                                        for (int bundle = 0; bundle < bundles; ++bundle)
                                            for (int route = 0; route < routes; ++route, ++index)
                                                check(selected[index].bundle == std::size_t(bundle) &&
                                                          selected[index].expert == ids[bundle][row * routes + route],
                                                      "accepted route publication lost token/bundle/router order");

                                    std::vector<std::pair<std::size_t, std::int32_t>> touched;
                                    if (!cancelled)
                                        history.publish_recency(keep, single_sequence, [&](auto bundle, auto expert) {
                                            touched.emplace_back(bundle, expert);
                                        });
                                    std::vector<std::pair<std::size_t, std::int32_t>> expected_touches;
                                    if (!cancelled && accepted)
                                        for (int bundle = 0; bundle < bundles; ++bundle)
                                            for (int row = 0; row < (single_sequence ? rows : accepted); ++row)
                                                for (int route = 0; route < routes; ++route)
                                                    expected_touches.emplace_back(bundle,
                                                                                  ids[bundle][row * routes + route]);
                                    std::set<std::pair<std::size_t, std::int32_t>> last_seen;
                                    std::vector<std::pair<std::size_t, std::int32_t>> final_order;
                                    for (auto touch = expected_touches.rbegin(); touch != expected_touches.rend();
                                         ++touch)
                                        if (last_seen.insert(*touch).second)
                                            final_order.push_back(*touch);
                                    std::reverse(final_order.begin(), final_order.end());
                                    check(touched == final_order, "public route journal changed the final recency "
                                                                  "order or touched cancelled rows");

                                    History::Stats expected;
                                    std::array<std::vector<float>, bundles> heat;
                                    for (auto& values : heat)
                                        values.assign(experts, 0.f);
                                    if (cancelled) {
                                        history.discard();
                                        expected.discarded = rows * routes * bundles;
                                        expected.cancels = 1;
                                    } else {
                                        expected.windows = 1;
                                        expected.committed = accepted * routes * bundles;
                                        expected.discarded = (rows - accepted) * routes * bundles;
                                        const int heated_rows =
                                            mode == History::HeatMode::executed && single_sequence && accepted
                                                ? rows
                                                : accepted;
                                        const bool unique =
                                            mode == History::HeatMode::unique || mode == History::HeatMode::normalized;
                                        for (int bundle = 0; bundle < bundles; ++bundle) {
                                            std::vector<int> counts(experts);
                                            for (int row = 0; row < heated_rows; ++row)
                                                for (int route = 0; route < routes; ++route)
                                                    ++counts[ids[bundle][row * routes + route]];
                                            const auto distinct = std::count_if(counts.begin(), counts.end(),
                                                                                [](int n) { return n > 0; });
                                            expected.observed += heated_rows * routes;
                                            expected.heat_routes += unique ? distinct : heated_rows * routes;
                                            const float normalized =
                                                distinct ? float(heated_rows * routes) / float(distinct) : 0.f;
                                            for (int expert = 0; expert < experts; ++expert)
                                                if (counts[expert])
                                                    heat[bundle][expert] = mode == History::HeatMode::normalized
                                                                               ? normalized
                                                                           : unique ? 1.f
                                                                                    : float(counts[expert]);
                                        }
                                        const auto result = history.commit(keep, single_sequence);
                                        check(result.routes == expected.committed &&
                                                  result.heat_routes == expected.heat_routes,
                                              "route journal commit returned incorrect exact counts");
                                    }
                                    check(!history.pending(), "resolved route journal remained pending");
                                    stats_equal(history.stats(), expected);
                                    for (int bundle = 0; bundle < bundles; ++bundle)
                                        for (int expert = 0; expert < experts; ++expert)
                                            check(history.total_heat(bundle, expert) == heat[bundle][expert],
                                                  "route journal changed an expert frequency");
                                    history.flush();
                                    for (int bundle = 0; bundle < bundles; ++bundle)
                                        check(std::memcmp(history.heat(bundle).data(), heat[bundle].data(),
                                                          experts * sizeof(float)) == 0,
                                              "route journal changed FP32 heat when publishing a completed window");
                                    history.discard();
                                    check(history.commit({}).routes == 0, "empty route commit produced routes");
                                    stats_equal(history.stats(), expected);
                                    ++cases;
                                }
    std::cout << "public route journal exact accepted/observed/cancel/unique/executed counts PASS cases=" << cases
              << '\n';
}

void publication_and_learning() {
    // Replacement of one published row is an overwrite, not another visit.
    for (bool single : {false, true}) {
        History history({{7, true}}, History::HeatMode::executed, 1.f);
        history.begin(4);
        history.observe(0, std::array<std::int32_t, 4>{1, 1, 2, 3}, 2, false, 0, 4, false);
        history.observe(0, std::array<std::int32_t, 4>{4, 5, 5, 4}, 2, false, 2, 4, true);
        history.observe(0, std::array<std::int32_t, 2>{6, 6}, 1, false, 3, 4, true);
        const std::array<std::uint8_t, 4> keep{1, 0, 1, 0};
        const auto selected = history.selected(keep);
        check(selected.size() == 2 && selected[0].expert == 4 && selected[1].expert == 5,
              "disabled-learning rows leaked into the accepted cache transaction");
        std::vector<std::int32_t> touched;
        history.publish_recency(keep, single, [&](auto, auto expert) { touched.push_back(expert); });
        check(touched == (single ? std::vector<std::int32_t>{4, 5, 6} : std::vector<std::int32_t>{4, 5}),
              "split route publication lost replacement rows or learned disabled rows");
        const auto result = history.commit(keep, single);
        check(result.routes == 4 && result.heat_routes == std::uint64_t(single ? 4 : 2),
              "split route publication changed exact accepted/heat counts");
        stats_equal(history.stats(), {std::uint64_t(single ? 4 : 2), 1, 4, 4, 0, std::uint64_t(single ? 4 : 2)});
        check(history.total_heat(0, 1) == 0 && history.total_heat(0, 4) == 1 && history.total_heat(0, 5) == 1 &&
                  history.total_heat(0, 6) == (single ? 2 : 0),
              "overwritten or disabled routes contaminated expert heat");
    }
    History history({{3, true}}, History::HeatMode::count, 1.f);
    history.observe(0, {}, 0);
    stats_equal(history.stats(), {});
    history.seed(0, std::array{16777216.f, 0.f, 0.f});
    std::array<std::int32_t, 64> repeated{};
    history.observe(0, repeated, 64);
    check(history.total_heat(0, 0) == 16777280.f && history.stats().observed == 64,
          "route window aggregation lost repeated expert frequency at an FP32 boundary");
    history.flush();
    history.flush();
    check(history.heat(0, 0) == 16777280.f, "repeated flush duplicated route heat");
    const auto before = history.stats();
    const auto old_heat = history.heat(0, 0);
    bool rejected = false;
    try {
        history.observe(0, std::array<std::int32_t, 3>{1, -1, 2}, 1);
    } catch (const std::out_of_range&) {
        rejected = true;
    }
    check(rejected && history.total_heat(0, 0) == old_heat && history.total_heat(0, 1) == 0,
          "invalid ordinary route partially changed expert history");
    stats_equal(history.stats(), before);
    history.begin(3);
    history.observe(0, std::array<std::int32_t, 1>{1}, 1, false, 1, 3);
    rejected = false;
    try {
        (void)history.selected(std::array<std::uint8_t, 3>{1, 0, 0});
    } catch (const std::logic_error&) {
        rejected = true;
    }
    check(rejected && history.pending(), "route commit accepted an unpublished row or damaged its pending window");
    rejected = false;
    try {
        (void)history.commit(std::array<std::uint8_t, 3>{0, 2, 0});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected && history.pending(), "route commit accepted a nonbinary mask");
    history.discard();
    auto after = before;
    after.discarded = 1;
    after.cancels = 1;
    stats_equal(history.stats(), after);
}

void pending_consumers(tensor::Device device) {
    using routed_coverage_fixture::Fixture;
    for (auto dtype : {tensor::kInt32, tensor::kInt64})
        for (int roles : {2, 3}) {
            Fixture fixture(device, roles, roles * 3, roles * 3, 3);
            auto sample = cuda::empty({3, 1}, tensor::TensorOptions{}.device(tensor::kCPU).dtype(dtype));
            for (int expert = 0; expert < 3; ++expert) {
                if (dtype == tensor::kInt32)
                    sample.data_ptr<std::int32_t>()[expert] = expert;
                else
                    sample.data_ptr<std::int64_t>()[expert] = expert;
            }
            std::uint64_t reads = 0;
            // A warmup commit, cancellation and zero acceptance must all leave
            // the cache empty even when consumers explicitly request admission.
            for (int resolution = 0; resolution < 3; ++resolution) {
                fixture.cache->set_learning(resolution != 0);
                fixture.cache->begin_routes(3);
                fixture.cache->observe_routes(fixture.roles, sample, 0, 3, false, 0, 1);
                for (int expert = 0; expert < 3; ++expert)
                    fixture.verify(expert, true);
                fixture.cache->admit_routes(device, 0);
                check(fixture.cache->resident_bytes() == 0,
                      "pending speculative consumers admitted experts before route acceptance");
                if (resolution == 1)
                    fixture.cache->discard_routes();
                else
                    fixture.cache->commit_routes(std::array<std::uint8_t, 3>{std::uint8_t(resolution == 0), 0, 0},
                                                 true);
                fixture.cache->set_learning(true);
                fixture.cache->admit_routes(device, 0);
                check(fixture.cache->resident_bytes() == 0,
                      "warmup, cancelled or zero-accepted routes trained cache admission");
                const auto current_reads = routed_coverage_fixture::metric(*fixture.cache, "ssd_expert_read_count");
                if (!resolution)
                    reads = static_cast<std::uint64_t>(current_reads);
                check(current_reads == roles * 3 && current_reads == reads,
                      "speculative consumers lost a reusable source or repeated its cold read");
            }
        }
}

void erased_snapshot(tensor::Device device) {
    using routed_coverage_fixture::Fixture;
    for (int roles : {2, 3}) {
        Fixture fixture(device, roles, roles * 3, roles * 3, 3);
        for (std::int64_t expert = 0; expert < 3; ++expert)
            fixture.verify(expert, true);
        weights::RoutedResidentSnapshot snapshot;
        std::vector<std::uint64_t> addresses(roles * 3);
        fixture.cache->refresh_resident(fixture.roles, addresses, snapshot);
        check(std::ranges::all_of(addresses, [](auto address) { return address != 0; }),
              "stale-snapshot fixture did not seed all complete resident experts");
        const auto initial_generation = snapshot.generation();
        fixture.cache->refresh_resident(fixture.roles, addresses, snapshot);
        check(snapshot.generation() == initial_generation, "unchanged resident snapshot rebuilt its generation");
        const auto reads = routed_coverage_fixture::metric(*fixture.cache, "ssd_expert_read_count");
        const auto sample = cuda::zeros({3, 1}, tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kInt32));
        fixture.cache->begin_routes(3);
        fixture.cache->observe_routes(fixture.roles, sample, 0, 3, false, 0, 1);
        fixture.verify(0); // Real speculative consumers must not change recency/admission.
        fixture.cache->resize(0);
        fixture.cache->refresh_resident(fixture.roles, addresses, snapshot);
        check(snapshot.generation() == initial_generation + 1 &&
                  std::ranges::none_of(addresses, [](auto address) { return address != 0; }),
              "resident snapshot kept an erased image identity");
        // Resolve the original observation after every saved image has gone.
        // The current cache searches keys at commit; it stores no LRU node in
        // the route history. A stale observation cannot revive erased storage.
        fixture.cache->commit_routes(std::array<std::uint8_t, 3>{1, 0, 0}, true);
        fixture.cache->refresh_resident(fixture.roles, addresses, snapshot);
        check(fixture.cache->resident_bytes() == 0 && snapshot.generation() == initial_generation + 1 &&
                  std::ranges::none_of(addresses, [](auto address) { return address != 0; }),
              "speculative commit revived an erased cache node or resident address");
        // Reuse the same snapshot and source bank after the commit. Its next
        // publication must refer only to the new complete image identity.
        fixture.cache->resize(roles * Fixture::bytes);
        fixture.verify(0, true);
        fixture.cache->refresh_resident(fixture.roles, addresses, snapshot);
        check(snapshot.generation() == initial_generation + 2,
              "resident snapshot failed to publish its newly installed image generation");
        for (int role = 0; role < roles; ++role)
            for (int expert = 0; expert < 3; ++expert)
                check(bool(addresses[role * 3 + expert]) == (expert == 0),
                      "resident snapshot retained an erased role or lost its new complete image");
        check(routed_coverage_fixture::metric(*fixture.cache, "ssd_expert_read_count") == reads,
              "snapshot replacement reread a source already retained in public RAM cache");
        fixture.verify(0);
    }
}
} // namespace routed_speculative_contract_detail

void verify_routed_journal_contract() {
    routed_speculative_contract_detail::exact_journal_matrix();
    routed_speculative_contract_detail::publication_and_learning();
}

void verify_routed_speculative_contract(tensor::Device device) {
    verify_routed_journal_contract();
    routed_speculative_contract_detail::pending_consumers(device);
    routed_speculative_contract_detail::erased_snapshot(device);
    std::cout << "public speculative contracts: exact journal counts, split/disabled publication, erased snapshot "
                 "identities PASS\n";
}
} // namespace tyloi::cuda::test
