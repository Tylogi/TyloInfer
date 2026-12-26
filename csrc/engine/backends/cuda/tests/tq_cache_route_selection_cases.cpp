#include "tq_cache_cases.h"

#include "engine/weights/moe/residency/prefill_routes.h"
#include "engine/weights/moe/residency/retention.h"
#include "engine/weights/cache/routed_admission.h"
#include "gguf_cpu_expert_contract_cases.h"
#include "gguf_storage_fixture.h"
#include "routed_graph_route_dtype_cases.h"
#include "routed_loader_integration_cases.h"

#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace tyloi::cuda::test::tq_cache_cases {

namespace ops = ::tyloi::ops;

void verify_prompt_routes() {
    using namespace tyloi;
    engine::RouteHistory history({{3, true}, {3, true}}, engine::RouteHistory::HeatMode::count,
                                 engine::expert_usage_retention);
    const std::array rows{2, 3};
    weights::PrefillRouteJournal prompt(rows);
    const std::array<std::int32_t, 3> first{0, 0, 2};
    const std::array<std::int32_t, 2> last{2, 2};
    const std::array<std::int32_t, 5> repeated{1, 1, 2, 2, 2};
    prompt.observe(0, 3, first, 3, 0, 5, 0, 2);
    prompt.observe(0, 3, last, 2, 3, 5, 0, 2);
    prompt.observe(0, 3, repeated, 5, 0, 5, 1, 2);
    prompt.observe(1, 3, repeated, 5, 0, 5, 0, 2);
    const auto& complete = std::as_const(prompt);
    const auto counts = complete.refill_heat(0, false);
    const auto tail = complete.refill_heat(0, true);
    const auto newest_two = 1.f + engine::expert_usage_decay(1);
    const auto newest_three = newest_two + engine::expert_usage_decay(2);
    check(counts.scores == std::vector{engine::expert_prefill_usage(2, 5), engine::expert_prefill_usage(2, 5),
                                       engine::expert_prefill_usage(6, 5)} &&
              counts.margin == engine::expert_replacement_margin * engine::expert_prefill_usage(1, 5),
          "prompt refill scores did not combine every request and visit");
    check(tail.scores.size() == 3 && tail.margin == counts.margin &&
              std::abs(tail.scores[0] - counts.scores[0] - newest_two) < 1e-5f &&
              std::abs(tail.scores[1] - counts.scores[1] - newest_two) < 1e-5f &&
              std::abs(tail.scores[2] - counts.scores[2] - 2.f * newest_three) < 1e-5f,
          "cold refill did not use each request's own tail positions");
    check(complete.refill_heat(1, true).scores.empty() && complete.refill_heat(2, false).scores.empty(),
          "missing prompt visits contributed refill scores");
    const std::array<std::uint8_t, 2> accepted{0, 1};
    const std::array<std::int32_t, 1> decoded{1};
    history.seed(0, std::array{1.f, 2.f, 0.f});
    history.observe(0, decoded, 1);
    check(prompt.commit(history, accepted, false), "complete prompt routes were not published");
    check(history.heat(0, 1) == 2.f && history.total_heat(0, 1) == 3.f && history.heat(0, 2) == 0.f,
          "warm prompt replaced decode observations");
    const auto warm_heat = engine::expert_prefill_usage(6, 3) + 2.f * newest_three;
    check(history.refill_heat(0, 0) == 1.f && history.refill_heat(0, 1) == 3.f &&
              std::abs(history.refill_heat(0, 2) - warm_heat) < 1e-5f,
          "cancelled packed lane affected expert heat");
    check(history.refill_heat(1, 2) == 0, "partial repeated visit affected expert heat");

    weights::PrefillRouteJournal cancelled(rows);
    cancelled.observe(0, 3, repeated, 5, 0, 5);
    const std::array<std::uint8_t, 2> rejected{0, 0};
    check(!cancelled.commit(history, rejected, true) && std::abs(history.refill_heat(0, 2) - warm_heat) < 1e-5f,
          "cancelled prompt replaced refill heat");
    history.clear_refill_heat(0);
    check(history.refill_heat(0, 2) == 0.f && history.total_heat(0, 1) == 3.f,
          "finished refill changed decode observations");

    weights::PrefillRouteJournal cold(rows);
    const std::array<std::int32_t, 5> split{2, 2, 1, 1, 0};
    cold.observe(0, 3, std::span{split}.first(3), 3, 0, 5);
    cold.observe(0, 3, std::span{split}.last(2), 2, 3, 5);
    cold.displace(0, 1);
    check(cold.commit(history, accepted, true) && history.heat(0, 2) == 0 &&
              history.heat(0, 0) == engine::expert_prefill_usage(1, 3) + 1.f &&
              std::abs(history.heat(0, 1) - engine::expert_prefill_usage(2, 3) - engine::expert_usage_decay(1) -
                       engine::expert_usage_decay(2)) < 1e-5f,
          "cold prompt did not preserve the accepted request's route positions");
    const auto displaced = cold.take_displacements();
    check(displaced.bundles.size() == 1 && displaced.bundles[0] && history.refill_heat(0, 1) == history.heat(0, 1) &&
              history.refill_margin(0) > 0.f,
          "cold prompt did not price its vacant expert slots using the accepted decode heat");
}

void live_route_selection() {
    using namespace tyloi::weights;
    RoutedAdmission admission;
    {
        std::vector<RoutedAdmission::Candidate> candidates;
        for (std::size_t bundle = 0; bundle < 3; ++bundle) {
            for (std::size_t expert = 0; expert < 2; ++expert) {
                RoutedAdmission::Candidate candidate{bundle, expert, expert ? 0.f : 10.f, !expert, {}};
                for (std::size_t role = 0; role < 3; ++role)
                    candidate.images.push_back(
                        {100 * bundle + 10 * expert + role, 128, 128, !expert, !expert, bool(expert), true});
                candidates.push_back(std::move(candidate));
            }
        }
        const auto plan = [&]() -> const auto& {
            return admission.plan(candidates, 0, 4096, 4096, 512, 16, true, 0, [](auto&) {});
        };
        check(plan().size() == 1, "live exchanges exceeded the paid packet with reverse-copy staging");
        for (auto& candidate : candidates)
            for (auto& image : candidate.images)
                image.source = true;
        check(plan().size() == 3, "backed resident victims were charged for unnecessary reverse copies");
    }
    {
        std::array<RoutedAdmission::Candidate, 2> pair;
        pair[0] = {0, 0, 10.f, true, {}};
        pair[1] = {0, 1, 0.f, false, {}};
        constexpr std::array<std::size_t, 3> old_capacities{512, 1024, 768};
        constexpr std::array<std::size_t, 3> new_capacities{1024, 512, 768};
        for (std::size_t role = 0; role < 3; ++role) {
            pair[0].images.push_back({200 + role, new_capacities[role] - 1, new_capacities[role], true, true});
            pair[1].images.push_back(
                {100 + role, old_capacities[role] - 1, old_capacities[role], true, true, true, true});
        }
        const auto& planned = admission.plan(pair, 0, 0, 0, 0, 1, true, 0, [](auto&) {});
        check(planned.size() == 1 && planned[0].incoming == 0 && planned[0].outgoing == 1 &&
                  *RoutedAdmission::role_slot_mapping(pair[0], pair[1]) == std::array<std::size_t, 3>{1, 0, 2},
              "shared planner rejected a whole expert whose opaque slots admit a role bijection");
        pair[0].images = pair[1].images;
        check(*RoutedAdmission::role_slot_mapping(pair[0], pair[1]) == std::array<std::size_t, 3>{0, 1, 2},
              "shared role matching changed an existing identity-compatible layout");
        pair[0].images[0].capacity = 1280;
        check(!RoutedAdmission::role_slot_mapping(pair[0], pair[1]),
              "shared role matching invented capacity outside the paid victim slots");
    }
    ExpertRetentionIndex index;
    const std::array<std::uint64_t, 3> sources{1, 1, 2};
    index.reserve(sources);
    index.bind(sources, 0, 4);
    std::map<std::uint64_t, int> entries{
        {(1ULL << 32) | 1, 0}, {(2ULL << 32) | 1, 0}, {(1ULL << 32) | 2, 0}, {(2ULL << 32) | 4, 0}};
    std::size_t inspected = 0;
    const auto census = [&](std::size_t revision) {
        return admission.resident_roles(
            index, revision, 4, entries,
            [&](auto key) {
                ++inspected;
                return std::optional{key};
            },
            [](const auto& value) -> const auto& { return value; });
    };
    const auto resident = census(1);
    const auto required = RoutedAdmission::role_count(sources);
    ExpertRetention item{0, 0, 256, 1.f, false};
    check(required == 2 && resident[0].count == 0 && resident[1].count == 2 && resident[2].count == 1 &&
              resident[3].count == 0 && resident[1].slots[0] == &entries.at((1ULL << 32) | 1) &&
              resident[1].slots[1] == &entries.at((2ULL << 32) | 1) && resident[2].slots[1] == nullptr,
          "shared resident census miscounted merged roles or included an absent expert");
    const std::array<ExpertRetention, 4> experts{
        {{0, 0, 256, 2.5f, false}, {1, 0, 256, 1.f, true}, {2, 0, 256, 20.f, false}, {3, 1, 256, 30.f, false}}};
    const auto challenger = RoutedAdmission::hottest_missing(experts, resident, 0);
    check(challenger == 2.5f, "resident and foreign experts inflated the incoming heat bound");
    check(!RoutedAdmission::live_candidate(item, resident[0].count, required, challenger) &&
              RoutedAdmission::live_candidate(item, resident[1].count, required, challenger) &&
              !RoutedAdmission::live_candidate(item, resident[2].count, required, challenger),
          "live selection inspected an ineligible expert or lost an exact-margin exchange");
    check(!RoutedAdmission::live_candidate(experts[1], resident[1].count, required, 2.49f),
          "unchallenged resident was included in the candidate snapshot");
    item.heat = tyloi::engine::expert_min_admission_heat;
    check(RoutedAdmission::live_candidate(item, resident[0].count, required, challenger),
          "live selection lost a candidate at the heat threshold");
    item.retained = true;
    item.heat = 0.f;
    check(RoutedAdmission::live_candidate(item, resident[2].count, required, challenger),
          "live selection lost a retained partial expert");
    const auto new_image = (2ULL << 32) | 2;
    entries.emplace(new_image, 0);
    admission.resident_changed(index, 2, new_image, [&] { return &entries.at(new_image); });
    check(census(2)[2].count == 2 && inspected == 4, "known slot mutation rebuilt the entire census");
    entries.erase(new_image);
    check(census(3)[2].count == 1 && inspected == 8, "untracked slot mutation kept a stale placement");

    std::vector<RoutedAdmission::Candidate> candidates;
    const auto add = [&](std::size_t capacity, float heat, bool resident, bool mapped) {
        const auto id = candidates.size();
        RoutedAdmission::Candidate entry{0, id, heat, false, {}};
        entry.images.push_back({id, 128, capacity, true, mapped, resident});
        candidates.push_back(std::move(entry));
    };
    add(512, 8.f, false, true);
    add(256, 8.f, false, false);
    add(512, 0.f, true, false);
    add(256, 0.f, true, false);
    const auto plan = [&](std::size_t room) -> const auto& {
        return admission.plan(candidates, 0, 0, room, 0, 1, true, 0, [](auto&) {});
    };
    const auto& with_room = plan(128);
    check(with_room.size() == 1 && with_room[0].incoming == 1 && with_room[0].outgoing == 3,
          "live ranking wasted a larger slot for equal gains");
    const auto& without_room = plan(0);
    check(without_room.size() == 1 && without_room[0].incoming == 0 && without_room[0].outgoing == 2,
          "live ranking stopped at an exchange with insufficient packet space");
    candidates[0].heat = candidates[1].heat = 2.f;
    candidates[2].images[0].source = candidates[3].images[0].source = true;
    const auto& with_packing_cost = plan(128);
    check(with_packing_cost.size() == 1 && with_packing_cost[0].incoming == 0,
          "an exchange requiring host packing used the same margin as a mapped source");
    candidates[0].heat = candidates[1].heat = 8.f;
    candidates[2].images[0].capacity = 256;
    check(plan(0).empty(), "live ranking reused a stale slot capacity after relocation");

    candidates.clear();
    add(256, 3.2f, false, false);
    add(256, 3.1f, false, false);
    add(256, 0.f, true, false);
    add(256, .2f, true, false);
    std::array<int, 4> donor_inspections{};
    bool first_backed = false;
    const auto cost_plan = [&](std::size_t host_room) -> const auto& {
        donor_inspections.fill(0);
        return admission.plan(candidates, 0, 256, host_room, 0, 2, true, 0, [&](auto& image) {
            ++donor_inspections.at(std::size_t(image.key));
            image.source = image.key == (first_backed ? 2u : 3u);
        });
    };
    const auto& alternate_donor = cost_plan(256);
    check(alternate_donor.size() == 1 && alternate_donor[0].incoming == 0 && alternate_donor[0].outgoing == 3,
          "live ranking discarded a hot incoming expert instead of trying a backed donor");
    check(donor_inspections == std::array<int, 4>{0, 0, 1, 1},
          "live ranking repeatedly inspected a rejected donor or inspected incoming sources");
    first_backed = true;
    const auto& changed_backing = cost_plan(256);
    check(changed_backing.size() == 1 && changed_backing[0].incoming == 0 && changed_backing[0].outgoing == 2 &&
              donor_inspections == std::array<int, 4>{0, 0, 1, 1},
          "live ranking reused donor backing state from a previous round");
    check(cost_plan(0).empty(), "cost-aware donor selection bypassed the final host workspace budget");

    RoutedAdmission::Candidate spare{0, 0, tyloi::engine::expert_min_admission_heat, false, {}};
    spare.images.push_back({1, 128, 256, true, true, false});
    check(!spare.select_for_refill(false) && !RoutedAdmission::fits_new_slots(spare, 256),
          "a non-prompt boundary admitted an unretained candidate");
    check(spare.select_for_refill(true) && RoutedAdmission::fits_new_slots(spare, 256),
          "prompt-hot RAM source did not use spare expert capacity");
    spare.images[0].source = false;
    check(!RoutedAdmission::fits_new_slots(spare, 256), "spare refill attempted a file read");
}

} // namespace tyloi::cuda::test::tq_cache_cases
