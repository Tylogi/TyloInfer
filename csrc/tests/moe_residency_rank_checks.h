#pragma once
#include "engine/weights/moe/policy.h"
#include <array>
#include <cstdint>

namespace tyloi::test {

inline int residency_rank_checks() {
    using Ranker = tyloi::weights::MoeResidencyRanker;
    using Expert = Ranker::Expert;
    const auto identity = [](const Expert& expert) {
        return std::tuple{expert.bundle, expert.expert, expert.projection};
    };
    const auto signature = [&](const Ranker::Pair& pair) {
        return std::tuple{pair.gain, identity(pair.incoming), identity(pair.outgoing)};
    };
    std::uint32_t random = 719;
    const auto next = [&] {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        return random;
    };
    int cases = 0;
    for (bool projections : {false, true})
        for (int layers : {1, 3, 48})
            for (int experts : {1, 7, 512}) {
                std::vector<std::vector<Expert>> layout(12);
                for (int b = 0; b < layers; ++b)
                    for (int e = 0; e < experts; ++e)
                        for (int p = 0; p < (projections ? 3 : 1); ++p)
                            layout[(b + e + p) % 11].push_back({b, e, projections ? p : -1});
                Ranker ranker(layout);
                std::vector<float> heat(std::size_t(layers) * experts);
                std::vector<std::array<int, 3>> states(heat.size());
                auto get_heat = [&](const Expert& e) { return heat[std::size_t(e.bundle) * experts + e.expert]; };
                auto get_state = [&](const Expert& e) {
                    const auto& s = states[std::size_t(e.bundle) * experts + e.expert];
                    return e.projection >= 0 ? s[e.projection] : s[0] == s[1] && s[1] == s[2] ? s[0] : -1;
                };
                // Reuse one selector through empty/cold/hot/split, ties, threshold
                // boundaries and changing tier ownership.
                for (int round = 0; round < 24; ++round) {
                    for (std::size_t i = 0; i < heat.size(); ++i) {
                        heat[i] = round % 6 == 0 ? 0.0f : round % 6 == 1 ? 2.0f : float(next() % 25) * 0.5f;
                        for (auto& state : states[i])
                            state = round % 6 == 2 ? 0 : round % 6 == 3 ? 1 : int(next() % 2);
                    }
                    std::vector<Ranker::Pair> expected;
                    for (auto group : layout) {
                        const auto colder = [&](const Expert& left, const Expert& right) {
                            return std::tuple{get_heat(left), identity(left)} <
                                   std::tuple{get_heat(right), identity(right)};
                        };
                        std::sort(group.begin(), group.end(), colder);
                        std::vector<Expert> residents, candidates;
                        for (const auto& expert : group) {
                            const auto state = get_state(expert);
                            if (state == 1)
                                residents.push_back(expert);
                            if (state == 0 && get_heat(expert) >= tyloi::weights::expert_min_admission_heat)
                                candidates.push_back(expert);
                        }
                        auto incoming = candidates.rbegin();
                        for (const auto& outgoing : residents) {
                            if (incoming == candidates.rend())
                                break;
                            const auto gain = get_heat(*incoming) - get_heat(outgoing);
                            if (gain < tyloi::weights::expert_replacement_margin)
                                break;
                            expected.push_back({*incoming++, outgoing, gain});
                        }
                    }
                    auto actual = ranker.rank(get_heat, get_state);
                    if (!std::is_sorted(actual.begin(), actual.end(), [](auto a, auto b) { return a.gain > b.gain; }))
                        throw std::runtime_error("expert ranking changed priority order");
                    const auto order = [&](const auto& a, const auto& b) { return signature(a) < signature(b); };
                    std::sort(expected.begin(), expected.end(), order);
                    std::sort(actual.begin(), actual.end(), order);
                    if (!std::equal(expected.begin(), expected.end(), actual.begin(), actual.end(),
                                    [&](const auto& a, const auto& b) { return signature(a) == signature(b); }))
                        throw std::runtime_error("cached expert ranking changed ordered candidates");
                    ++cases;
                }
            }
    tyloi::weights::MoeResidencyRanker empty({});
    if (!empty.rank([](auto) { return 0.0f; }, [](auto) { return 0; }).empty())
        throw std::runtime_error("empty expert topology produced candidates");
    bool rejected = false;
    try {
        tyloi::weights::MoeResidencyRanker invalid({{{0, 0, 3}}});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("invalid expert topology accepted");
    return cases + 2;
}

} // namespace tyloi::test
