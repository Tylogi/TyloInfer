#include "engine/generation/mtp/policy.h"
#include "engine/generation/mtp/cohort_policy.h"
#include "engine/generation/mtp/history_lookup.h"
#include "engine/generation/mtp/sampling.h"
#include <array>
#include <bit>
#include <iostream>
#include <source_location>

namespace {
void require(bool ok, const std::source_location location = std::source_location::current()) {
    if (!ok) {
        std::cerr << "MTP policy test failed at line " << location.line() << std::endl;
        throw std::runtime_error("MTP policy test failed");
    }
}
template <class F> void rejects(F&& fn) {
    bool rejected = false;
    try {
        fn();
    } catch (const std::exception&) {
        rejected = true;
    }
    require(rejected);
}
} // namespace

#include "mtp_probability_policy_test.h"
#include "mtp_resident_policy_test.h"
#include "mtp_deferred_weights_test.h"

int main() {
    check_deferred_predictor_weights();
    check_probability_depth_policy();
    check_resident_depth_policy();
    using namespace tyloi::engine::mtp;
    {
        HistoryLookup lookup;
        std::vector<std::int64_t> h{1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6};
        require(HistoryLookup::eligible(true, false, false));
        require(!HistoryLookup::eligible(false, false, false));
        require(!HistoryLookup::eligible(true, true, false));
        require(!HistoryLookup::eligible(true, false, true));
        require(lookup.propose(h, 0, 10).empty());
        require(lookup.propose(h, 3, 9).empty());
        require(std::ranges::equal(lookup.propose(h, 3, 10), std::array{7, 8, 9}));
        // A verifier accepting only one token must continue from the committed prefix.
        h.push_back(7);
        require(std::ranges::equal(lookup.propose(h, 2, 10), std::array{8, 9}));
        h.push_back(3);
        require(lookup.propose(h, 2, 10).empty());
        HistoryLookup other;
        const std::array<std::int64_t, 6> short_prompt{1, 2, 3, 4, 5, 6};
        require(other.propose(short_prompt, 3, 10).empty());
        const std::array<std::int64_t, 13> media{1, 2, 3, 4, 5, 6, -1, 1, 2, 3, 4, 5, 6};
        require(other.propose(media, 1, 10).empty());
    }
    {
        const auto packed = [](float probability, std::uint32_t token) {
            return std::int64_t((std::uint64_t(std::bit_cast<std::uint32_t>(probability)) << 32) | token);
        };
        const std::array rows{packed(.9f, 9), packed(.1f, 4), packed(.8f, 5), packed(.99f, 0)};
        std::vector<std::int32_t> tokens;
        take_greedy_block(std::span(rows).first(3), 10, tokens, false);
        require(tokens == std::vector<std::int32_t>({9, 4, 5}));
        tokens.clear();
        take_greedy_block(std::span(rows).last(1), 10, tokens, false);
        require(tokens == std::vector<std::int32_t>({0}));
        tokens.clear();
        take_greedy_block(rows, 10, tokens, true);
        require(tokens == std::vector<std::int32_t>({9}));
        rejects([&] { take_greedy_block(rows, 9, tokens, false); });
        rejects([&] { take_greedy_block({}, 10, tokens, false); });
        const std::array walks{packed(1.f, 1), packed(1.f, 2), packed(1.f, 3),
                               packed(1.f, 4), packed(.1f, 5), packed(.1f, 6)};
        require(greedy_block_width(walks, 3, 10., 16.) == 1);
        require(greedy_block_width(walks, 3, 10., 13.) == 3);
        require(greedy_block_width(std::span(walks).first(3), 3, {}, {}) == 3);
        require(greedy_block_width(std::span(walks).last(3), 3, {}, {}) == 1);
        require(greedy_block_width(std::span(walks).first(3), 3, 10., 16., 2) == 1);
        require(greedy_block_width(std::span(walks).first(3), 3, 10., 16., 3) == 3);
        const std::array confident{packed(1.f, 1), packed(1.f, 2), packed(1.f, 3), packed(1.f, 4),
                                   packed(1.f, 5), packed(1.f, 6), packed(1.f, 7)};
        require(greedy_block_width(confident, 7, 5., 7., 7, 1.) == 7);
        require(greedy_block_width(confident, 7, 5., 7., 7, .25) == 3);
        require(greedy_block_width(confident, 7, 5., 7., 3, 1.) == 3);
        rejects([&] { greedy_block_width(confident, 7, 5., 7., 7, 1.1); });
        rejects([&] { greedy_block_width(walks, 4, {}, {}); });
        rejects([&] { greedy_block_width(walks, 3, {}, {}, 4); });
    }
    {
        require(block_tail_depth(6, 7, 7, true, true) == 7);
        require(block_tail_depth(6, 7, 6, true, true) == 3);
        require(block_tail_depth(6, 7, 7, true, false) == 3);
        require(block_tail_depth(6, 7, 7, false, true) == 2);
        require(block_tail_depth(2, 7, 7, true, true) == 1);
        require(block_tail_depth(0, 7, 7, true, true) == 0);
        const std::array<std::int32_t, 7> drafts{1, 2, 3, 4, 5, 6, 7};
        for (std::size_t keep = 1; keep <= drafts.size() + 1; ++keep) {
            for (std::size_t accepted = 0; accepted <= drafts.size(); ++accepted) {
                ChainVerification result{accepted, 8, accepted == drafts.size()};
                bound_verified_output(result, drafts, keep);
                require(result.accepted_drafts == std::min(keep - 1, accepted));
                require(result.next_token == (accepted < keep ? 8 : drafts[keep - 1]));
                require(result.bonus == (accepted == drafts.size() && keep > accepted));
            }
        }
        ChainVerification result{};
        rejects([&] { bound_verified_output(result, drafts, 0); });
    }
    {
        GenerationStats stats;
        require(chain_extension_pays(stats, 2));
        stats.cycles = 100;
        stats.accepted_tokens = 150;
        stats.depth_cycles[2] = 60;
        stats.depth_cycles[3] = 40;
        stats.position_drafted[2] = 40;
        stats.position_accepted[2] = 10;
        stats.measured_depth_ms[2] = 6.;
        require(chain_extension_pays(stats, 2));
        stats.measured_depth_ms[3] = 7.;
        require(!chain_extension_pays(stats, 2));
        stats.position_accepted[2] = 20;
        require(chain_extension_pays(stats, 2));
        stats.position_accepted[2] = 0;
        stats.cycles = 112;
        require(chain_extension_pays(stats, 2));
        stats.cycles = 113;
        stats.position_drafted[2] = 8;
        require(chain_extension_pays(stats, 2));
        require(chain_extension_pays(stats, stats.position_drafted.size()));
    }
    {
        // Graph initialization never prices a window. Only a changing
        // expert cache requires the extra ordinary baseline before widening.
        struct Trial {
            int transfer_step, ordinary_steps, shallow_steps;
        };
        // Rechecking ordinary latency also repeats the first draft width.
        for (const auto [transfer_step, ordinary_steps, shallow_steps] :
             {Trial{-1, 3, 3}, Trial{0, 10, 4}, Trial{4, 8, 4}}) {
            CohortPolicy group({"a", "b"}, 3, 0, false);
            std::uint64_t bytes = 0;
            group.begin_graph_calibration(bytes);
            CohortPolicy::Clock::time_point now{};
            int plain = 0, shallow = 0;
            for (int step = 0; step < 30; ++step) {
                group.set_probe_horizon(512 - step, 1);
                const int depth = group.depth();
                if (depth > 1)
                    break;
                const auto start = now;
                now += std::chrono::milliseconds(step == 0 ? 150 : depth ? 14 : 10);
                if (step == transfer_step)
                    ++bytes;
                group.check_transfers([&] { return bytes; });
                const std::array<BatchAcceptance, 2> accepted{{{depth, depth}, {depth, depth}}};
                group.observe(depth, accepted, start, now, step != 0, false);
                if (step && depth)
                    ++shallow;
                if (step && !depth)
                    ++plain;
            }
            require(group.depth() == 2 && group.cost(0) == 10.);
            require(plain == ordinary_steps && shallow == shallow_steps);
            group.check_transfers([]() -> std::uint64_t { throw std::runtime_error("stale transfer probe"); });
        }
    }
    {
        std::vector<std::int32_t> tokens;
        assign_tokens(tokens, std::array<std::int64_t, 2>{0, 7}, 8);
        require(tokens == std::vector<std::int32_t>{0, 7});
        rejects([&] { assign_tokens(tokens, std::array<std::int64_t, 1>{-1}, 8); });
        rejects([&] { assign_tokens(tokens, std::array<std::int64_t, 1>{8}, 8); });
        rejects([&] { assign_tokens(tokens, std::array<std::int64_t, 1>{INT64_C(1) << 32}, INT64_MAX); });
    }
    {
        // The first draft has already paid for its graph. With little output
        // left, the second cannot recoup a new graph even at full acceptance.
        using Clock = v1::BatchDepthPolicy::Clock;
        v1::BatchDepthPolicy policy({"a", "b"}, 3);
        Clock::time_point now{};
        bool installed = false;
        for (int step = 0; step < 18; ++step) {
            policy.set_probe_horizon(18);
            const auto depth = policy.depth();
            require(depth <= 1);
            const auto start = now;
            const bool cold = depth && !installed;
            now += std::chrono::milliseconds((depth ? 54 : 50) + (cold ? 200 : 0));
            policy.observe(depth, std::array<int, 2>{depth, depth}, start, now, !cold, false);
            installed |= cold;
        }
        require(installed && policy.cost(1) == 54.);
    }
    {
        v1::BatchDepthPolicy policy({"unprofitable-width"}, 3);
        policy.set_probe_horizon(4096, 1);
        v1::BatchDepthPolicy::Clock::time_point now{};
        std::array<bool, 4> installed{};
        std::array<int, 4> samples{};
        for (int step = 0; step < 100; ++step) {
            const int depth = policy.depth();
            const auto started = now;
            const auto cost = depth == 0 ? 10 : depth == 1 ? 15 : depth == 2 ? 50 : 20;
            if (depth && !installed[depth]) {
                installed[depth] = true;
                now += std::chrono::milliseconds(cost + 40);
                policy.observe(depth, std::array<int, 1>{depth}, started, now, false, false);
                continue;
            }
            ++samples[depth];
            now += std::chrono::milliseconds(cost);
            policy.observe(depth, std::array<int, 1>{depth}, started, now, true, false);
        }
        require(samples[1] > 0 && samples[2] == 1 && samples[3] > 0);
    }
    {
        v1::BatchDepthPolicy policy({"warming-target-cache"}, 3);
        policy.set_probe_horizon(256, 1);
        v1::BatchDepthPolicy::Clock::time_point now{};
        bool drafted = false, installed = false;
        int refreshed = 0;
        for (int step = 0; step < 50; ++step) {
            const int depth = policy.depth();
            require(depth <= 1);
            const auto started = now;
            if (depth && !installed) {
                installed = true;
                now += std::chrono::milliseconds(72);
                policy.observe(depth, std::array<int, 1>{1}, started, now, false, false);
                continue;
            }
            if (!depth && drafted)
                ++refreshed;
            now += std::chrono::milliseconds(depth ? 22 : drafted ? 10 : 30);
            policy.observe(depth, std::array<int, 1>{depth ? 1 : 0}, started, now, true, false);
            drafted |= depth != 0;
        }
        require(installed && drafted && refreshed >= 5);
        require(policy.cost(0) == 10.);
    }
    {
        v1::BatchDepthPolicy policy({"temporary-ordinary"}, 3);
        policy.set_probe_horizon(256, 1);
        policy.start_parked(128);
        require(!policy.can_release_verification_workspace());
        policy.set_probe_horizon(129, 1);
        require(!policy.can_release_verification_workspace());
        policy.set_probe_horizon(128, 1);
        require(policy.can_release_verification_workspace());
        policy.verification_workspace_checked(true);
        require(!policy.can_release_verification_workspace());
        policy.start_parked(16);
        policy.set_probe_horizon(64, 1);
        require(!policy.can_release_verification_workspace());
        policy.set_probe_horizon(8, 1);
        require(policy.can_release_verification_workspace());
    }
    {
        using namespace std::chrono_literals;
        for (const int lanes : {1, 3}) {
            CohortPolicy resident(std::vector<std::string>(lanes, "resident"), 5, 0, true);
            CohortPolicy::Clock::time_point now{};
            const auto observe = [&](int depth, std::chrono::milliseconds elapsed) {
                const auto start = now;
                now += elapsed;
                std::vector<BatchAcceptance> samples(lanes, {depth, depth});
                resident.observe(depth, samples, start, now, true, false);
            };
            for (int step = 0; step < 5; ++step)
                observe(0, 10ms);
            require(resident.depth() == 5);
            // A cold first Metal width must not suppress the predictor for
            // the rest of a short response, even with a bounded horizon.
            resident.set_probe_horizon(80, 5);
            observe(5, 400ms);
            require(!resident.cost(5) && resident.depth() == 5 && !resident.remaining());
            for (int step = 0; step < 3; ++step)
                observe(5, 25ms);
            require(resident.cost(5) == 25. && resident.depth() == 4 && resident.parks() == 0);
            require(resident.depth(2) == 2 && resident.depth(0) == 0);
            require(!resident.can_release_verification_workspace());
        }
    }
    {
        // The public scheduler adapter preserves CUDA's graph and residency
        // accounting, including horizon-limited probes and interruption.
        CohortPolicy shared({"one", "two"}, 5, 1, false);
        v1::BatchDepthPolicy cuda({"one", "two"}, 5, 1);
        CohortPolicy::Clock::time_point now{};
        for (int step = 0; step < 100; ++step) {
            shared.set_probe_horizon(200 - step, 5);
            cuda.set_probe_horizon(200 - step, 5);
            const int depth = shared.depth();
            require(depth == cuda.depth());
            const std::array<int, 2> accepted{depth, depth / 2};
            const std::array<BatchAcceptance, 2> samples{{{depth, accepted[0]}, {depth, accepted[1]}}};
            const auto start = now;
            now += std::chrono::milliseconds(12 + 3 * depth);
            const bool stable = step % 13 != 0, interrupted = step % 23 == 0;
            shared.observe(depth, samples, start, now, stable, interrupted);
            cuda.observe(depth, depth ? std::span<const int>(accepted) : std::span<const int>{}, start, now, stable,
                         interrupted);
            require(shared.parks() == cuda.parks() && shared.remaining() == cuda.remaining());
            require(shared.cost(depth) == cuda.cost(depth));
            require(shared.can_release_verification_workspace() == cuda.can_release_verification_workspace());
            if (shared.can_release_verification_workspace()) {
                shared.verification_workspace_checked(true);
                cuda.verification_workspace_checked(true);
            }
        }
    }
    {
        BatchDepthPolicy policy({"short", "long"}, 5, 1);
        using namespace std::chrono_literals;
        const BatchDepthPolicy::Clock::time_point zero{};
        const std::array<BatchAcceptance, 2> standard{{{0, 0}, {0, 0}}};
        for (int step = 0; step < 5; ++step)
            policy.observe(standard, zero + step * 10ms, zero + (step + 1) * 10ms, true, false, 0);
        require(policy.depth() == 5 && policy.cost(0) == 10.);
        const std::array<BatchAcceptance, 2> ragged{{{1, 0}, {4, 3}}};
        policy.observe(ragged, zero + 50ms, zero + 62ms, true, false, 3);
        policy.observe(ragged, zero + 62ms, zero + 74ms, true, false, 3);
        require(policy.cost(3) == 12. && !policy.cost(1) && !policy.cost(4));
        policy.observe(ragged, zero + 74ms, zero + 100ms, false, false, 3);
        require(policy.cost(3) == 12.);
    }
    {
        // Initialization invalidates timing, while its completed token
        // decisions remain real observations. The next valid cycle must be
        // usable immediately; unrelated gaps and interrupted work cannot
        // contaminate a newly selected width's cost or yield.
        v1::BatchDepthPolicy policy({"complete-cycles"}, 3);
        using Clock = v1::BatchDepthPolicy::Clock;
        Clock::time_point zero{};
        const std::array<int, 1> full{3}, miss{0}, two{2}, one{1};
        policy.observe(3, full, zero, zero + std::chrono::seconds(5), false, false);
        require(!policy.cost(3) && policy.committed_tokens(3) == 4.);
        policy.observe(3, miss, zero + std::chrono::seconds(10),
                       zero + std::chrono::seconds(10) + std::chrono::milliseconds(24), true, false);
        require(policy.cost(3) == 24. && policy.committed_tokens(3) > 2.);
        policy.observe(2, two, zero + std::chrono::seconds(20),
                       zero + std::chrono::seconds(20) + std::chrono::milliseconds(22), true, false);
        require(policy.cost(2) == 22. && policy.committed_tokens(2) == 3.);
        policy.observe(2, miss, zero, zero + std::chrono::hours(1), true, true);
        require(policy.cost(2) == 22. && policy.committed_tokens(2) == 3.);
        policy.observe(2, one, zero + std::chrono::seconds(30),
                       zero + std::chrono::seconds(30) + std::chrono::milliseconds(18), true, false);
        require(policy.cost(2) == 20. && policy.committed_tokens(2) < 3.);
        rejects([&] { policy.committed_tokens(4); });
    }
    {
        DepthController block(7, nullptr, 7.0, 1.03, true, 60.0, true);
        DepthController serial(7, nullptr, 7.0, 1.03, true, 60.0);
        require(block.depth() == 7 && serial.depth() == 1);
        // Maintenance cannot price a draft window or advance its sweep.
        block.observe(7, 0, 1000.0, false);
        require(block.depth() == 7 && !block.measured_cycle_ms(7));
        std::array<bool, 8> measured{};
        int rounds = 0;
        while (block.warming_up() && rounds++ < 64) {
            const int depth = block.depth();
            measured[depth] = true;
            // One proposal alone loses; the constant block setup is
            // amortized by wider verification. Low shallow acceptance
            // must not suppress their measurement.
            block.observe(depth, depth / 2, depth ? 18.0 + depth : 12.0);
        }
        require(rounds < 64 && !block.warming_up());
        for (int depth = 0; depth <= 7; ++depth)
            require(measured[depth] && block.measured_cycle_ms(depth));
    }
    {
        for (bool batch : {false, true}) {
            PolicyState state;
            AdaptivePolicy fixed(3, &state, true, batch, 3);
            require(static_cast<const DepthPolicy&>(fixed).fixed_depth() == 3);
            for (int i = 0; i < 40; ++i) {
                fixed.observe(3, 0, 1000.0);
                fixed.observe_plain(1.0);
                require(fixed.depth() == 3 && fixed.maximum_depth() == 3 && !fixed.parked());
                require(fixed.parks() == 0 && fixed.reentries() == 0);
                require(fixed.measured_cycle_ms(3).value_or(0) == 1000.0);
            }
        }
    }
    {
        // An eight-row block verifies seven drafts. Exercise high-index cost,
        // acceptance and smoothing storage through real policy transitions.
        DepthController scalar(7);
        require(scalar.maximum_depth() == 7);
        for (int cycle = 0; cycle < 150; ++cycle) {
            const int depth = scalar.depth();
            scalar.observe(depth, depth, 20.0 + 2.0 * depth);
        }
        require(scalar.measured_cycle_ms(7).has_value());
        v1::BatchDepthPolicy batch({"block"}, 7);
        using Clock = v1::BatchDepthPolicy::Clock;
        Clock::time_point now{};
        bool used_widest = false;
        for (int cycle = 0; cycle < 150; ++cycle) {
            const int depth = batch.depth();
            used_widest |= depth == 7;
            const auto started = now;
            now += std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double, std::milli>(20.0 + 2.0 * depth));
            const std::array<int, 1> accepted{depth};
            batch.observe(depth, accepted, started, now, true, false);
        }
        require(batch.maximum() == 7 && used_widest && batch.cost(7).has_value());
        BatchDepthPolicy current({"block"}, 7);
        require(current.maximum() == 7);
    }
    {
        using Clock = v1::BatchDepthPolicy::Clock;
        for (const auto length : {160, 1600}) {
            v1::BatchDepthPolicy policy({"one", "two", "three", "four"}, 3);
            Clock::time_point now{};
            std::array<bool, 4> tried{};
            int remaining = length;
            while (remaining > 0) {
                policy.set_probe_horizon(remaining);
                const auto depth = policy.depth();
                const bool capture = depth && !tried[depth];
                const auto start = now;
                now += std::chrono::milliseconds(capture ? 350 : depth ? 17 + 10 * depth : 17);
                tried[depth] = true;
                const std::array<int, 4> accepted{depth, depth, depth, depth};
                policy.observe(depth, accepted, start, now, !capture, false);
                remaining -= depth + 1;
            }
            require(tried[0] && tried[1]);
            require(tried[2] == (length > 160));
            require(tried[3] == (length > 160));
        }
    }
    {
        using Clock = v1::BatchDepthPolicy::Clock;
        v1::BatchDepthPolicy resident({"a", "b"}, 5);
        Clock::time_point now{};
        const auto observe = [&](int width, int first, int second, bool stable) {
            const auto begin = now;
            now += std::chrono::milliseconds(width ? 9 : 4);
            resident.observe(width, std::array{first, second}, begin, now, stable, false);
        };
        resident.set_probe_horizon(96, 5, true);
        require(resident.depth() == 5);
        observe(5, 5, 5, false);
        observe(5, 5, 5, true);
        require(resident.depth() == 5 && resident.depth(2) == 2 && resident.depth(0) == 0);
        require(!resident.cost(0) && resident.cost(5) == 9.);
        observe(5, 0, 4, false);
        for (int i = 0; i < 3; ++i) {
            resident.set_probe_horizon(78 - i, 5, true);
            require(resident.depth() == 0);
            observe(0, 0, 0, true);
        }
        require(resident.depth() == 5 && resident.cost(0) == 4.);
        v1::BatchDepthPolicy planned({"a", "b"}, 7);
        planned.set_probe_horizon(96, 3, true, true);
        planned.observe(3, std::array{3, 2}, now, now + std::chrono::milliseconds(12), true, false);
        require(planned.depth() == 3);
        for (int i = 0; i < 3; ++i) {
            now += std::chrono::milliseconds(12);
            planned.observe(3, std::array{0, 0}, now, now + std::chrono::milliseconds(12), true, false);
        }
        require(planned.depth() == 0);
        v1::BatchDepthPolicy mixed({"a"}, 5, 1);
        mixed.set_probe_horizon(96, 5, true);
        require(mixed.depth() == 0);
    }
    {
        using Clock = v1::BatchDepthPolicy::Clock;
        const auto test = [](int length, int plain_ms, int wide_ms, int setup_ms, std::array<int, 4> wide_accepts,
                             int released_plain_ms = 0) {
            v1::BatchDepthPolicy policy({"one", "two", "three", "four"}, 7);
            Clock::time_point now{};
            std::array<int, 8> tried{};
            bool released_before_parking = false;
            int remaining = length;
            while (remaining > 0) {
                policy.set_probe_horizon(remaining, 7);
                const auto depth = policy.depth(remaining - 1);
                if (!policy.remaining() && policy.can_release_verification_workspace()) {
                    require(depth == 0);
                    if (!released_before_parking && released_plain_ms)
                        policy.verification_workspace_checked(true);
                    released_before_parking = true;
                }
                const bool cold = depth && !tried[depth];
                ++tried[depth];
                const auto start = now;
                const auto ordinary = released_before_parking && released_plain_ms ? released_plain_ms : plain_ms;
                const auto ms = depth == 0 ? ordinary : depth == 7 ? wide_ms : 17 + 4 * depth;
                now += std::chrono::milliseconds(ms + (cold ? setup_ms : 0));
                auto accepted = wide_accepts;
                for (auto& count : accepted)
                    count = std::min(count, depth);
                policy.observe(depth, accepted, start, now, !cold, false);
                remaining -= 1 + *std::min_element(accepted.begin(), accepted.end());
            }
            return std::pair{tried, released_before_parking};
        };
        const auto [flash, flash_recheck] = test(80, 47, 350, 1100, {1, 2, 3, 4});
        require(flash_recheck && flash[0] && flash[7] == 3 && std::count(flash.begin() + 1, flash.end() - 1, 0) == 6);
        const auto [too_wide, too_wide_recheck] = test(80, 39, 414, 1100, {7, 7, 7, 7});
        require(too_wide_recheck && too_wide[0] && too_wide[7] == 2 &&
                std::count(too_wide.begin() + 1, too_wide.end() - 1, 0) == 6);
        const auto [retired, retired_recheck] = test(80, 45, 485, 1380, {1, 2, 3, 4}, 145);
        require(retired_recheck && retired[0] && retired[7] == 2 &&
                std::count(retired.begin() + 1, retired.end() - 1, 0) == 6);
        const auto [dense, dense_recheck] = test(160, 16, 56, 180, {2, 3, 3, 4});
        require(!dense_recheck);
        require(dense[0] && dense[7] && dense[3]);
        require(!dense[5] && !dense[6]);
        const auto [high_acceptance, high_recheck] = test(80, 16, 45, 180, {7, 7, 7, 7});
        require(!high_recheck && high_acceptance[0] && high_acceptance[7] > 4 &&
                std::count(high_acceptance.begin() + 1, high_acceptance.end() - 1, 0) == 6);
    }
    {
        // Only the first draft has any acceptance. A few deep failures must
        // replace the initial prior rather than making unused rows look free.
        v1::BatchDepthPolicy policy({"one"}, 3);
        using Clock = v1::BatchDepthPolicy::Clock;
        Clock::time_point now{};
        std::array<int, 6> trials{};
        const std::array<double, 4> milliseconds{20., 22., 24., 25.};
        for (int step = 0; step < 30; ++step) {
            const int depth = policy.depth();
            const int hits = depth ? (trials[depth]++ % 2) : 0;
            const auto started = now;
            now += std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double, std::milli>(milliseconds[depth]));
            const std::array<int, 1> accepted{hits};
            policy.observe(depth, accepted, started, now, true, false);
        }
        require(policy.depth() == 1);
    }
    {
        // The first ordinary samples include a cold expert cache. After the
        // cache warms, a losing draft must not keep winning against that old
        // baseline forever. All durations are synthetic and deterministic.
        v1::BatchDepthPolicy policy({"warming-cache"}, 3);
        using Clock = v1::BatchDepthPolicy::Clock;
        Clock::time_point now{};
        int probes = 0, attempts = 0;
        for (int step = 0; step < 140; ++step) {
            const int depth = policy.depth();
            const auto started = now;
            const double ms = depth ? 27. + (depth - 1) * 6. : (step < 8 ? 25. : 15.);
            now += std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(ms));
            if (!depth && step >= 8)
                ++probes;
            const std::array<int, 1> accepted{depth ? (attempts++ % 2) : 0};
            policy.observe(depth, accepted, started, now, true, false);
        }
        require(probes >= 3 && policy.cost(0).value_or(100.) < 16. && policy.parks() > 0);
    }
    {
        // A cache-pressure change slows both execution modes. Recheck scalar
        // time before suspending drafts that still improve current throughput.
        for (int maximum : {1, 3, 7}) {
            v1::BatchDepthPolicy policy({"pressure-drift"}, maximum);
            using Clock = v1::BatchDepthPolicy::Clock;
            Clock::time_point now{};
            const auto step = [&](double plain, double draft) {
                const int depth = policy.depth();
                const auto started = now;
                now += std::chrono::duration_cast<Clock::duration>(
                    std::chrono::duration<double, std::milli>(depth ? draft : plain));
                policy.observe(depth, std::array<int, 1>{depth ? 1 : 0}, started, now, true, false);
                return depth;
            };
            for (int i = 0; i < 120; ++i)
                step(8., 12.);
            int probes = 0;
            bool excluded = false;
            for (int i = 0; i < 180; ++i) {
                probes += step(30., 45.) == 0;
                if (!excluded && !policy.cost(0)) {
                    const auto started = now;
                    now += std::chrono::seconds(5);
                    policy.observe(0, std::array<int, 1>{0}, started, now, false, false);
                    require(!policy.cost(0) && !policy.parks());
                    excluded = true;
                }
            }
            require(excluded && probes >= 5 && probes <= 20);
            require(!policy.parks() && policy.cost(0) == 30.);
        }
    }
    {
        // Confirming a real loss adds one bounded baseline probe. Ordinary
        // cooldown and cross-request retry retain their existing lengths.
        v1::BatchDepthPolicy policy({"confirmed-loss"}, 3);
        using Clock = v1::BatchDepthPolicy::Clock;
        Clock::time_point now{};
        const auto step = [&](int accepted, bool stable = true) {
            const int depth = policy.depth();
            const auto started = now;
            now += std::chrono::milliseconds(stable ? (depth ? 40 : 10) : 9000);
            policy.observe(depth, std::array<int, 1>{std::min(depth, accepted)}, started, now, stable, false);
        };
        int rounds = 0;
        while (!policy.parks() && rounds++ < 40)
            step(0);
        require(policy.parks() == 1 && rounds < 40);
        require(policy.remaining() == 128 && policy.cooldown() == 256);
        step(0, false);
        require(policy.remaining() == 128);
        v1::BatchParkMemory memory;
        memory.parked(policy);
        for (int i = 0; i < 10; ++i)
            memory.tick();
        v1::BatchDepthPolicy next({"next-request"}, 3);
        memory.seed(next);
        require(next.remaining() == 118 && next.cooldown() == 256);
        require(policy.can_release_verification_workspace() && next.can_release_verification_workspace());
        policy.verification_workspace_checked(true);
        next.verification_workspace_checked(false);
        require(!policy.can_release_verification_workspace() && !next.can_release_verification_workspace());
        next.start_parked(16);
        require(next.can_release_verification_workspace());
        for (int i = 0; i < 128; ++i)
            step(0);
        require(!policy.remaining() && policy.depth() == 3);
        require(!policy.cost(1) && !policy.cost(2) && !policy.cost(3));
    }
    {
        // Refreshing the ordinary baseline must retain a profitable high-
        // acceptance depth and spend only a bounded number of control steps.
        v1::BatchDepthPolicy policy({"profitable-draft"}, 3);
        using Clock = v1::BatchDepthPolicy::Clock;
        Clock::time_point now{};
        int ordinary = 0;
        for (int step = 0; step < 600; ++step) {
            const int depth = policy.depth();
            ordinary += depth == 0;
            const auto started = now;
            const double ms = depth ? 8. + 2. * depth : 15.;
            now += std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(ms));
            const std::array<int, 1> accepted{depth};
            policy.observe(depth, accepted, started, now, true, false);
        }
        require(policy.depth() == 3 && !policy.parks() && ordinary > 5 && ordinary < 20);
    }
    {
        // Two slow exchanges in eight complete cycles belong to the cost of
        // that width. A median would discard both and report only 10 ms.
        v1::BatchDepthPolicy policy({"periodic-exchange"}, 3);
        using Clock = v1::BatchDepthPolicy::Clock;
        Clock::time_point now{};
        for (int cycle = 0; cycle < 9; ++cycle) {
            const auto started = now;
            const double ms = cycle % 4 == 0 ? 90. : 10.;
            now += std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(ms));
            const std::array<int, 1> accepted{3};
            policy.observe(3, accepted, started, now, true, false);
        }
        require(std::abs(policy.cost(3).value_or(0.) - 30.) < 1e-6);
        // A maintenance window is excluded and breaks the continuity of the
        // next sample, without removing already measured exchange costs.
        const std::array<int, 1> accepted{3};
        policy.observe(3, accepted, now, now + std::chrono::seconds(5), false, false);
        require(std::abs(policy.cost(3).value_or(0.) - 30.) < 1e-6);
    }
    {
        // A four-row window has the cheapest common case but its periodic
        // exchange makes three rows faster overall. Exercise every exchange
        // phase, including transitions, periodic baseline probes and retries.
        for (int phase = 0; phase < 4; ++phase) {
            v1::BatchDepthPolicy policy({"periodic-width"}, 3);
            using Clock = v1::BatchDepthPolicy::Clock;
            Clock::time_point now{};
            std::array<int, 4> trials{};
            int selected_three_rows = 0;
            for (int cycle = 0; cycle < 1500; ++cycle) {
                const int depth = policy.depth();
                const auto started = now;
                double ms = depth == 0 ? 10. : depth == 1 ? 12. : depth == 2 ? 14. : 18.;
                if (depth == 3 && (trials[3]++ + phase) % 4 == 0)
                    ms = 56.;
                now += std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(ms));
                const std::array<int, 1> accepted{depth};
                policy.observe(depth, accepted, started, now, true, false);
                if (cycle >= 500 && depth == 2)
                    ++selected_three_rows;
            }
            require(selected_three_rows > 850 && !policy.parks());
            require(policy.cost(3).value_or(0.) > 20.);
        }
    }
    {
        // Widths can encounter different acceptance distributions. A shallow
        // window's failed second draft must not price out a wider window
        // whose measured committed tokens per millisecond are better.
        v1::BatchDepthPolicy policy({"different-width-yields"}, 3);
        using Clock = v1::BatchDepthPolicy::Clock;
        Clock::time_point now{};
        int selected_four_rows = 0;
        for (int cycle = 0; cycle < 1200; ++cycle) {
            const int depth = policy.depth();
            const auto started = now;
            const double ms = depth == 0 ? 10. : depth == 1 ? 13.5 : depth == 2 ? 14. : 25.;
            now += std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(ms));
            const std::array<int, 1> accepted{depth == 3 ? 3 : depth ? 1 : 0};
            policy.observe(depth, accepted, started, now, true, false);
            if (cycle >= 200 && depth == 3)
                ++selected_four_rows;
        }
        require(selected_four_rows > 850 && !policy.parks());
    }
    {
        // The oldest alternative is clearly too slow. A second alternative
        // is competitive and needs a fresh sample before the five-second
        // forced exploration; the poor alternative must not block its probe.
        v1::BatchDepthPolicy policy({"eligible-rival"}, 3);
        using Clock = v1::BatchDepthPolicy::Clock;
        Clock::time_point now{};
        bool refreshed_competitor = false;
        for (int cycle = 0; cycle < 180; ++cycle) {
            const int depth = policy.depth();
            const auto started = now;
            const double ms = depth == 0 ? 15. : depth == 1 ? 20. : depth == 2 ? 22. : 25.;
            now += std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(ms));
            const std::array<int, 1> accepted{depth == 1 ? 0 : std::min(depth, 2)};
            policy.observe(depth, accepted, started, now, true, false);
            if (depth == 3 && now > Clock::time_point{} + std::chrono::seconds(2))
                refreshed_competitor = true;
        }
        require(refreshed_competitor && !policy.parks());
    }
    {
        // An initially rejected width becomes useful later in the response.
        // A cheap dormant width must recover within a short request; a width
        // too expensive even at full acceptance retains its longer deadline.
        for (bool costly : {false, true}) {
            v1::BatchDepthPolicy policy({"acceptance-drift"}, 3);
            using Clock = v1::BatchDepthPolicy::Clock;
            Clock::time_point now{};
            int recovered = 0;
            double first = 0.;
            while (now < Clock::time_point{} + std::chrono::milliseconds(2500)) {
                const int depth = policy.depth();
                const auto started = now;
                const double age = std::chrono::duration<double, std::milli>(now.time_since_epoch()).count();
                const double ms = depth == 0 ? 15. : depth == 1 ? 20. : depth == 2 ? 25. : costly ? 100. : 28.;
                const int accepted = depth == 0 ? 0 : depth == 3 ? (age >= 600. ? 3 : 0) : 1;
                if (depth == 3 && age >= 600.) {
                    ++recovered;
                    if (!first)
                        first = age;
                }
                now += std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(ms));
                policy.observe(depth, std::array<int, 1>{accepted}, started, now, true, false);
            }
            require(!policy.parks());
            if (costly)
                require(recovered == 0);
            else
                require(recovered > 30 && first < 1500. && policy.committed_tokens(3) > 3.5);
        }
    }
    {
        // Joint block proposals retain independent width history when that
        // predictor disables recency refresh. A sequential predictor uses the
        // new observation after many intervening completed decode cycles.
        for (bool refresh : {false, true}) {
            v1::BatchDepthPolicy policy({"yield-confidence"}, 3, 0, refresh);
            using Clock = v1::BatchDepthPolicy::Clock;
            Clock::time_point now{};
            const auto observe = [&](int depth, int accepted) {
                const auto started = now;
                now += std::chrono::milliseconds(20);
                policy.observe(depth, std::array<int, 1>{accepted}, started, now, true, false);
            };
            for (int i = 0; i < 3; ++i)
                observe(3, 0);
            for (int i = 0; i < 40; ++i)
                observe(1, 1);
            observe(3, 3);
            require(refresh ? policy.committed_tokens(3) > 3.5 : policy.committed_tokens(3) < 2.5);
        }
    }
    {
        GenerationStats stats;
        stats.available = stats.used = true;
        stats.depth_cycles[7] = 2;
        stats.position_drafted[6] = 2;
        stats.position_accepted[6] = 1;
        std::vector<std::pair<std::string, double>> metrics;
        append_generation_metrics(metrics, stats);
        require(std::find(metrics.begin(), metrics.end(), std::pair<std::string, double>{"mtp_depth_7_cycles", 2.0}) !=
                metrics.end());
        require(std::find(metrics.begin(), metrics.end(),
                          std::pair<std::string, double>{"mtp_position_7_acceptance_rate", .5}) != metrics.end());
    }
    {
        const std::array<int32_t, 2> draft{0, 0};
        const std::array<double, 2> first{.3, .7};
        const std::array<std::array<double, 2>, 2> next{{{.8, .2}, {.1, .9}}};
        std::array<std::array<double, 2>, 2> joint{};
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) {
                const std::array<int32_t, 3> target{a, b, 0};
                const auto selected = verify_greedy(draft, target);
                const double probability = first[a] * next[0][b];
                if (selected.accepted_drafts)
                    joint[0][b] += probability;
                else
                    for (int c = 0; c < 2; ++c)
                        joint[a][c] += probability * next[a][c];
            }
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b)
                require(std::abs(joint[a][b] - first[a] * next[a][b]) < 1e-12);
    }
    {
        // Keep CUDA on the previously measured policy, including host gaps,
        // excluded maintenance, parking and retry.
        using Clock = BatchDepthPolicy::Clock;
        AdaptivePolicy policy(3, nullptr, true, true);
        v1::BatchDepthPolicy previous({"cuda-mtp"}, 3);
        Clock::time_point cursor{};
        std::uint64_t reentries = 0;
        for (int cycle = 0; cycle < 1600; ++cycle) {
            require(policy.depth() == previous.depth());
            const int depth = policy.depth();
            const bool parked = previous.remaining() != 0;
            const bool valid = cycle % 31 != 17;
            const double ms = !valid        ? 9000.0
                              : depth == 0  ? 20.0
                              : cycle < 500 ? 10.0 + 2.0 * depth
                                            : 35.0 + 30.0 * depth;
            const auto started = cursor + std::chrono::microseconds(400);
            cursor =
                started + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(ms));
            const std::array<int, 1> accepted{depth};
            previous.observe(depth, accepted, started, cursor, valid, false);
            if (parked)
                policy.observe_plain_window(started, cursor, valid);
            else
                policy.observe_window(depth, depth, started, cursor, valid);
            if (parked && !previous.remaining())
                ++reentries;
            require(policy.depth() == previous.depth() && policy.parked() == bool(previous.remaining()));
            require(policy.parks() == previous.parks() && policy.reentries() == reentries);
            for (int width = 0; width <= 3; ++width)
                require(policy.measured_cycle_ms(width) == previous.cost(width));
            if (cycle == 499)
                require(policy.parks() == 0);
        }
        require(policy.parks() > 0 && policy.reentries() > 0);
        std::cout << "CUDA v1 policy matches 1600 timed windows, exclusions and retries\n";
    }
    {
        // Wide-window caches can warm without a 10% change in scalar cost.
        // Use complete four-cycle costs, including the periodic expensive
        // exchange, before comparing speculation with the unchanged baseline.
        for (int phase = 0; phase < 4; ++phase)
            for (bool profitable : {false, true}) {
                DepthController controller(3, nullptr, 7.0, 1.03, true);
                while (controller.warming_up()) {
                    const int depth = controller.depth();
                    controller.observe(depth, depth, depth ? 40.0 + 30.0 * depth : 20.0);
                }
                for (int i = 0; i < 128; ++i)
                    controller.observe(3, 3, 130.0);
                const double normal = profitable ? 48.0 : 68.0, expected = normal * 1.25;
                for (int i = 0; i < 4; ++i) {
                    controller.observe(3, 3, (i + phase) % 4 == 3 ? normal * 2 : normal);
                    const auto measured = *controller.measured_cycle_ms(3);
                    controller.observe(3, 3, 9000.0, false);
                    require(*controller.measured_cycle_ms(3) == measured);
                }
                std::cout << "wide cache-warm cost phase=" << phase << " measured=" << *controller.measured_cycle_ms(3)
                          << " expected=" << expected << " losing=" << controller.speculation_losing() << std::endl;
                require(std::abs(*controller.measured_cycle_ms(3) - expected) < 1e-12);
                require(controller.speculation_losing() != profitable);
            }
    }
    {
        // Scalar decode warms substantially after the first wide replay.
        // Revalidate that old wide cost before parking against a hot baseline.
        for (bool profitable : {false, true}) {
            DepthController controller(3, nullptr, 7.0, 1.03, true);
            while (controller.warming_up()) {
                const int depth = controller.depth();
                controller.observe(depth, depth, depth == 0 ? 30.0 : depth == 1 ? 40.0 : depth == 2 ? 55.0 : 70.0);
            }
            require(*controller.measured_cycle_ms(3) == 70.0);
            for (int i = 0; i < 4; ++i)
                controller.observe(0, 0, 15.0);
            for (int i = 0; i < 24; ++i) {
                const int depth = controller.depth();
                controller.observe(depth, depth,
                                   depth == 0   ? 15.0
                                   : profitable ? (depth == 1   ? 24.0
                                                   : depth == 2 ? 34.0
                                                                : 40.0)
                                   : depth == 1 ? 40.0
                                   : depth == 2 ? 55.0
                                                : 70.0);
            }
            std::cout << "cache-warm revalidation baseline=" << *controller.measured_cycle_ms(0)
                      << " wide=" << *controller.measured_cycle_ms(3) << " depth=" << controller.depth() << std::endl;
            require(*controller.measured_cycle_ms(3) == (profitable ? 40.0 : 70.0) &&
                    controller.speculation_losing() != profitable && (controller.depth() > 0) == profitable);
        }
        DepthController stable(3, nullptr, 7.0, 1.03, true);
        while (stable.warming_up()) {
            const int depth = stable.depth();
            stable.observe(depth, depth, depth == 0 ? 30.0 : 40.0 + 10.0 * depth);
        }
        for (int i = 0; i < 4; ++i)
            stable.observe(0, 0, 27.6);
        for (int i = 0; i < 12; ++i) {
            const int depth = stable.depth();
            stable.observe(depth, depth, depth == 0 ? 27.6 : 40.0 + 10.0 * depth);
        }
        require(*stable.measured_cycle_ms(3) == 70.0);
    }
    {
        // The plain loop also pays the four-window expert-exchange cycle.
        // A median-based loop tax must not make profitable MTP park again.
        for (int phase = 0; phase < 4; ++phase)
            for (double speculative_ms : {38.0, 44.0}) {
                PolicyState state;
                // Isolate time comparison from a fresh 60% acceptance prior.
                DepthController seed(1, nullptr, 7.0, 1.03, true);
                while (seed.warming_up()) {
                    const int depth = seed.depth();
                    seed.observe(depth, depth, depth ? 100.0 : 20.0);
                }
                for (int i = 0; i < 128; ++i)
                    seed.observe(1, 1, 100.0);
                state.remember(seed);
                AdaptivePolicy policy(1, &state, true);
                for (int cycle = 0; cycle < 256 && !policy.parked(); ++cycle) {
                    const int depth = policy.depth();
                    policy.observe(depth, depth, depth ? 100.0 : 20.0);
                }
                require(policy.parked());
                for (int i = 0; i < 128; ++i)
                    policy.observe_plain((i + phase) % 4 == 3 ? 32.0 : 16.0);
                require(!policy.parked() && policy.reentries() == 1);
                int baseline = 0;
                for (int cycle = 0; cycle < 128 && !policy.parked(); ++cycle) {
                    const int depth = policy.depth();
                    policy.observe(depth, depth, depth ? speculative_ms : (++baseline % 4 ? 16.0 : 32.0));
                }
                std::cout << "periodic plain-loop tax speculative_ms=" << speculative_ms
                          << " parked=" << policy.parked() << std::endl;
                require(policy.parked() == (speculative_ms > 40.0));
            }
    }
    {
        AdaptivePolicy policy(3, nullptr, true);
        for (int cycle = 0; cycle < 300 && !policy.parked(); ++cycle) {
            const auto depth = policy.depth();
            policy.observe(depth, depth, depth ? 80.0 + 30.0 * depth : 20.0);
        }
        require(policy.parked() && *policy.measured_cycle_ms(0) == 20.0);
        for (int i = 0; i < 64; ++i)
            policy.observe_plain(40.0);
        require(policy.parked() && *policy.measured_cycle_ms(0) > 39.9);
        const auto baseline = *policy.measured_cycle_ms(0);
        policy.observe_plain(9000.0, false);
        require(*policy.measured_cycle_ms(0) == baseline);
        for (int i = 0; i < 62; ++i)
            policy.observe_plain(40.0);
        require(policy.parked() && policy.reentries() == 0);
        policy.observe_plain(40.0);
        require(!policy.parked() && policy.reentries() == 1 && policy.depth() == 1);
        require(*policy.measured_cycle_ms(0) > 39.9);
    }
    {
        DepthController controller(3);
        const std::array<int, 9> sweep{3, 2, 1, 0, 0, 0, 3, 2, 1};
        for (int depth : sweep) {
            require(controller.depth() == depth);
            controller.observe(depth, depth, depth ? 20.0 + depth : 20.0);
        }
        require(!controller.warming_up());
        require(std::fabs(controller.conditional_acceptance(0) - (1.0 - 0.4 * std::pow(0.92, 6))) < 1e-12);
        require(std::fabs(*controller.measured_cycle_ms(3) - 23.0) < 1e-12);
        require(std::fabs(*controller.measured_cycle_ms(0) - 20.0) < 1e-12);
        const double before = *controller.measured_cycle_ms(3);
        controller.observe(3, 3, 100.0);
        const double alpha = 0.25 * (1.0 - std::exp(-100.0 / 400.0));
        require(std::fabs(*controller.measured_cycle_ms(3) - ((1 - alpha) * before + alpha * 100.0)) < 1e-12);
        DepthController inherited(3, &controller);
        inherited.observe(3, 0, 90.0);
        require(*inherited.measured_cycle_ms(3) == 90.0);
        DepthController fixed(1);
        fixed.observe(1, 0, 100.0);
        require(fixed.depth() == 1 && !fixed.warming_up() && !fixed.should_exit());
        require(!fixed.measured_cycle_ms(0));
        DepthController maintenance(3);
        maintenance.observe(3, 0, 9999.0, false);
        require(maintenance.depth() == 3 && maintenance.warming_up());
        require(!maintenance.measured_cycle_ms(3));
        rejects([&] { controller.conditional_acceptance(-1); });
        rejects([&] { controller.measured_cycle_ms(4); });
    }
    {
        // Reproduce the cold 8K request: 657 ms at depth 3, then progressively
        // faster lower widths. A short startup resweep must replace that cost
        // without waiting five seconds for stale-depth exploration.
        DepthController controller(3);
        for (const auto [depth, ms] : std::array<std::pair<int, double>, 6>{
                 {{3, 657.0}, {2, 189.0}, {1, 60.0}, {0, 60.0}, {0, 30.0}, {0, 20.0}}}) {
            require(controller.depth() == depth);
            controller.observe(depth, depth, ms);
        }
        require(controller.warming_up() && controller.depth() == 3);
        controller.observe(3, 3, 9000.0, false);
        require(controller.depth() == 3 && *controller.measured_cycle_ms(3) == 657.0);
        for (int depth : {3, 2, 1}) {
            require(controller.depth() == depth);
            controller.observe(depth, depth, 20.0 + 5.0 * depth);
        }
        require(!controller.warming_up() && controller.depth() > 1);
        require(*controller.measured_cycle_ms(3) == 35.0);
        // Consistently slow speculation still loses; calibration must not
        // force MTP when its actual per-token cost exceeds ordinary decode.
        DepthController slow(3);
        while (slow.warming_up()) {
            const auto depth = slow.depth();
            slow.observe(depth, depth, depth ? 200.0 : 20.0);
        }
        require(slow.depth() == 0 && slow.speculation_losing());
        DepthController limited(3);
        limited.observe(1, 1, 20.0);
        require(limited.depth() == 3 && limited.warming_up());
    }
    {
        PolicyState state;
        AdaptivePolicy policy(3, &state);
        for (int cycle = 0; cycle < 64 && !policy.parked(); ++cycle) {
            const int depth = policy.depth();
            policy.observe(depth, 0, depth ? 100.0 : 20.0);
        }
        require(policy.parked() && policy.parks() == 1 && policy.depth() == 0);
        for (int token = 0; token < 127; ++token)
            policy.observe_plain(19.0);
        require(policy.parked() && policy.reentries() == 0);
        policy.observe_plain(19.0);
        require(!policy.parked() && policy.reentries() == 1 && policy.depth() == 3);
        for (int cycle = 0; cycle < 64 && !policy.parked(); ++cycle) {
            const int depth = policy.depth();
            policy.observe(depth, 0, depth ? 100.0 : 20.0);
        }
        require(policy.parked() && policy.parks() == 2);
        for (int token = 0; token < 255; ++token)
            policy.observe_plain(19.0);
        require(policy.parked());
        policy.observe_plain(19.0);
        require(!policy.parked() && policy.reentries() == 2);
        for (int cycle = 0; cycle < 500; ++cycle) {
            if (policy.parked())
                policy.observe_plain(20.0);
            else
                policy.observe(policy.depth(), policy.depth(), policy.depth() ? 21.0 : 20.0);
        }
        require(!policy.parked() && policy.depth() > 0);
    }
    {
        AdaptivePolicy policy(3);
        for (int cycle = 0; cycle < 64 && !policy.parked(); ++cycle) {
            const auto depth = policy.depth();
            if (depth)
                policy.observe(depth, 0, 100.0);
            else
                policy.observe_plain(20.0);
        }
        require(policy.measured_cycle_ms(0).value_or(0) == 20.0);
        require(policy.parked());
        for (int token = 0; token < 128; ++token)
            policy.observe_plain(20.0);
        require(policy.reentries() == 1 && policy.depth() > 0);
    }
    {
        DepthController latency(3, nullptr, 7.0, 1.15, true, 60.0);
        require(latency.depth() == 1);
        latency.observe(1, 1, 45.0); // Projected three-row window is still cold.
        require(latency.depth() == 0);
        latency.observe(0, 0, 1.0, false); // Maintenance cannot advance calibration.
        require(latency.depth() == 0 && !latency.measured_cycle_ms(0));
        for (int i = 0; i < 4; ++i)
            latency.observe(0, 0, 30.0);
        require(latency.depth() == 1);
        latency.observe(1, 1, 39.0);
        require(latency.depth() == 2);
        latency.observe(2, 2, 51.0);
        require(latency.depth() == 2);
        latency.observe(2, 2, 44.0);
        latency.observe(1, 1, 39.0);
        require(latency.depth() == 3);
        DepthController sampled(3, nullptr, 7.0, 1.15, true, 60.0);
        int calibration = 0;
        while (sampled.warming_up() && calibration < 20) {
            const auto depth = sampled.depth();
            sampled.observe(depth, 0, depth ? 38.0 : 25.0);
            ++calibration;
        }
        require(calibration < 14 && !sampled.warming_up() && sampled.depth() == 0);
        require(!sampled.measured_cycle_ms(2) && !sampled.measured_cycle_ms(3));
        for (int i = 0; i < 5; ++i) {
            require(!sampled.should_exit());
            sampled.observe(0, 0, 25.0);
        }
        require(!sampled.should_exit());
        sampled.observe(0, 0, 25.0);
        require(sampled.should_exit());
        // Deferred widths remain eligible for exploration when conditions change.
        bool revisited = false;
        for (int i = 0; i < 400; ++i) {
            const int depth = sampled.depth();
            if (depth > 1) {
                revisited = true;
                break;
            }
            sampled.observe(depth, depth, depth ? 28.0 : 25.0);
        }
        require(revisited);
        DepthController refreshed(3, nullptr, 7.0, 1.15, true);
        int baselines = 0;
        while (refreshed.warming_up()) {
            const int depth = refreshed.depth();
            const double ms = depth ? 50.0 + depth * 5.0 : (++baselines <= 4 ? 60.0 : 25.0);
            refreshed.observe(depth, 0, ms);
        }
        require(baselines == 8 && *refreshed.measured_cycle_ms(0) == 25.0 && refreshed.depth() == 0);
        DepthController gradual(3, nullptr, 7.0, 1.15, true);
        const std::array<int, 18> sweep{1, 0, 0, 0, 0, 1, 2, 3, 3, 2, 1, 3, 2, 1, 0, 0, 0, 0};
        int step = 0;
        for (int depth : sweep) {
            require(gradual.depth() == depth);
            gradual.observe(depth, depth, 1000.0, false);
            require(gradual.depth() == depth && gradual.warming_up());
            const double ms = step == 0 ? 70.0 : 20.0 + 5.0 * depth;
            gradual.observe(depth, depth, ms);
            if (++step == 9)
                require(gradual.warming_up());
        }
        require(!gradual.warming_up() && gradual.depth() > 1);
        require(*gradual.measured_cycle_ms(3) == 35.0);
        DepthController continuation(3, &gradual, 7.0, 1.15, true);
        for (int depth : std::array<int, 15>{1, 0, 0, 0, 0, 1, 2, 3, 3, 2, 1, 0, 0, 0, 0}) {
            require(continuation.depth() == depth);
            continuation.observe(depth, depth, 20.0 + 5.0 * depth);
        }
        require(!continuation.warming_up());
        PolicyState state;
        AdaptivePolicy policy(3, &state, true);
        require(policy.depth() == 1);
        for (int cycle = 0; cycle < 96 && !policy.parked(); ++cycle)
            policy.observe(policy.depth(), 0, policy.depth() ? 100.0 : 20.0);
        require(policy.parked());
        for (int i = 0; i < 128; ++i)
            policy.observe_plain(20.0);
        require(!policy.parked() && policy.depth() == 1);
    }
    {
        // One maintenance-sized exchange every four windows is real decode
        // work. Its average is 20 ms, so a 19 ms/token speculative path wins.
        // Taking the minimum 16 ms incorrectly parks that profitable path.
        for (const double speculative_ms : {38.0, 45.0}) {
            DepthController periodic(1, nullptr, 7.0, 1.03, true);
            int baseline = 0;
            while (periodic.warming_up()) {
                const auto depth = periodic.depth();
                periodic.observe(depth, depth, 9000.0, false);
                periodic.observe(depth, depth, depth ? speculative_ms : (++baseline % 4 ? 16.0 : 32.0));
            }
            require(*periodic.measured_cycle_ms(0) == 20.0);
            for (int i = 0; i < 128; ++i)
                periodic.observe(1, 1, speculative_ms);
            require(periodic.speculation_losing() == (speculative_ms > 40.0));
            DepthController inherited(1, &periodic, 7.0, 1.03, true);
            baseline = 0;
            while (inherited.warming_up()) {
                const auto depth = inherited.depth();
                inherited.observe(depth, depth, depth ? speculative_ms : (++baseline % 4 ? 16.0 : 32.0));
            }
            require(*inherited.measured_cycle_ms(0) == 20.0);
        }
    }
    {
        // Cold calibration says 25 ms; a warm scalar path actually takes
        // 10 ms. It is initially too far behind to be selected as a rival.
        // A mandatory periodic probe must discover that speculation loses.
        DepthController warmed(1, nullptr, 7.0, 1.03, true);
        while (warmed.warming_up()) {
            const auto depth = warmed.depth();
            warmed.observe(depth, depth, depth ? 35.0 : 25.0);
        }
        int plain_probes = 0;
        for (int cycle = 0; cycle < 100; ++cycle) {
            const auto depth = warmed.depth();
            plain_probes += depth == 0;
            warmed.observe(depth, depth, depth ? 35.0 : 10.0);
        }
        require(plain_probes >= 4 && *warmed.measured_cycle_ms(0) == 10.0);
        require(warmed.depth() == 0 && warmed.speculation_losing());
    }
    {
        // A shared predictor cost makes depth-one extrapolation pessimistic:
        // 1.875 / 32.4 loses against 1 / 15.9, while wider windows can win.
        DepthController controller(3, nullptr, 7.0, 1.15, true, 60.0);
        bool tried_two = false, tried_three = false;
        for (int cycle = 0; cycle < 120 && (controller.warming_up() || !tried_three); ++cycle) {
            const int depth = controller.depth();
            tried_two = tried_two || depth == 2;
            tried_three = tried_three || depth == 3;
            const double ms = depth == 0 ? 15.9 : depth == 1 ? 32.4 : depth == 2 ? 38.0 : 44.0;
            controller.observe(depth, depth, ms);
            require(!controller.should_exit());
        }
        require(tried_two && tried_three);
        require(controller.measured_cycle_ms(2) && controller.measured_cycle_ms(3));
        while (controller.warming_up()) {
            const int depth = controller.depth();
            controller.observe(depth, depth, depth == 0 ? 15.9 : depth == 1 ? 32.4 : depth == 2 ? 38.0 : 44.0);
        }
        require(*controller.measured_cycle_ms(2) == 38.0 && *controller.measured_cycle_ms(3) == 44.0);
    }
    {
        PolicyState state;
        auto cuda = state.begin(1, true), generic = state.begin(1, false);
        for (int cycle = 0; cycle < 128; ++cycle) {
            for (auto* controller : {&cuda, &generic}) {
                const auto depth = controller->warming_up() ? controller->depth() : 1;
                controller->observe(depth, depth, depth ? 28.0 : 15.0);
            }
        }
        cuda.observe(0, 0, 15.0);
        generic.observe(0, 0, 15.0);
        // 2/28 is 7.1% faster than 1/15. CUDA must retain that benefit;
        // the generic backend still requires its original 15% margin.
        require(!cuda.speculation_losing() && !cuda.should_exit());
        require(generic.speculation_losing());
    }
    {
        PolicyState state;
        DepthController controller(2);
        while (controller.warming_up())
            controller.observe(controller.depth(), 0, 30.0);
        ParkState park;
        {
            tyloi::engine::PrefillActivity activity;
            require(tyloi::engine::PrefillActivity::recent());
            park.park(controller);
            require(park.baseline_ms == 0.0);
            park.tokens_remaining = 0;
            require(!park.probe_ready());
        }
        require(tyloi::engine::PrefillActivity::recent() && !park.probe_ready());
    }
    {
        const std::array<int32_t, 4> drafts{11, 12, 13, 14};
        const std::array<int32_t, 5> partial{11, 12, 99, 14, 15};
        const auto result = verify_greedy(drafts, partial);
        require(result.accepted_drafts == 2 && result.next_token == 99 && !result.bonus);
        const std::array<int32_t, 5> complete{11, 12, 13, 14, 15};
        const auto bonus_result = verify_greedy(drafts, complete);
        require(bonus_result.accepted_drafts == 4 && bonus_result.next_token == 15 && bonus_result.bonus);
        rejects([&] { verify_greedy(drafts, std::span<const int32_t>(partial).first(4)); });
        rejects([&] { verify_greedy(std::span<const int32_t>{}, std::span<const int32_t>{}); });
    }
    {
        const std::array<int32_t, 2> drafts{0, 1};
        const std::vector<std::vector<float>> proposal{{.5f, .5f}, {.25f, .75f}};
        const std::vector<std::vector<float>> target{{.75f, .25f}, {.5f, .5f}, {0.f, 1.f}};
        const std::array<double, 2> accept_all{.5, .5};
        const auto accepted = verify_stochastic_chain(drafts, proposal, target, accept_all, .5);
        require(accepted.accepted_drafts == 2 && accepted.next_token == 1 && accepted.bonus);
        const std::array<double, 2> reject_second{.5, .95};
        const auto rejected = verify_stochastic_chain(drafts, proposal, target, reject_second, .5);
        require(rejected.accepted_drafts == 1 && rejected.next_token == 0 && !rejected.bonus);
    }
    {
        const std::array<int32_t, 2> drafts{10, 20};
        const std::vector<CompactDistribution> proposal{{{10, 20}, {.5f, .5f}}, {{10, 20}, {.25f, .75f}}};
        const std::vector<CompactDistribution> target{
            {{10, 20}, {.75f, .25f}}, {{10, 20}, {.5f, .5f}}, {{10, 20}, {0.f, 1.f}}};
        const std::array<double, 2> accept_all{.5, .5};
        const auto accepted = verify_compact_chain(drafts, proposal, target, accept_all, .5);
        require(accepted.accepted_drafts == 2 && accepted.next_token == 20 && accepted.bonus);
        const std::array<double, 2> reject_second{.5, .95};
        const auto rejected = verify_compact_chain(drafts, proposal, target, reject_second, .5);
        require(rejected.accepted_drafts == 1 && rejected.next_token == 10 && !rejected.bonus);

        const std::array<float, 2> logits{2.f, 1.f};
        const std::array<int64_t, 2> indices{9, 3};
        const auto compact = compact_distribution_from_topk(logits.data(), indices.data(), 2, 1.0, 1.0);
        require(compact.tokens == std::vector<int32_t>({3, 9}));
        require(sample_compact(compact, 0.0) == 3);
        rejects([&] { compact_distribution_from_topk(logits.data(), indices.data(), 2, 0.0, 1.0); });
    }
    const std::array<float, 3> q{.5f, .25f, .25f}, p{.25f, .5f, .25f}, bonus{0.f, 0.f, 1.f};
    require(verify(0, q, p, bonus, .49, .2).accepted);
    require(verify(0, q, p, bonus, .49, .2).next_token == 2);
    require(!verify(0, q, p, bonus, .5, .2).accepted);
    require(verify(0, q, p, bonus, .5, .2).next_token == 1);
    require(verify(1, q, p, bonus, .999, .2).accepted);
    require(sample(bonus, 0.) == 2 && sample(bonus, 1.) == 2);
    rejects([&] { verify(-1, q, p, bonus, .2, .3); });
    rejects([&] { verify(0, bonus, p, bonus, .2, .3); });
    rejects([&] { verify(0, q, p, bonus, NAN, .3); });
    rejects([&] { sample(std::array<float, 3>{1.f, 0.f, NAN}, 0.); });
    rejects([&] { sample(std::array<float, 3>{.1f, .1f, .1f}, 0.); });
    const std::array<float, 4> ties{1.f, 1.f, 1.f, 0.f};
    auto top = distribution(ties, 1., 2, 1.);
    require(top[0] == .5f && top[1] == .5f && top[2] == 0.f && top[3] == 0.f);
    auto nucleus = distribution(ties, 1., 2, .4);
    require(nucleus[0] == 1.f && nucleus[1] == 0.f);
    auto all = distribution(ties, 1., 0, .1);
    require(all[0] > 0.f && all[1] > 0.f && all[2] > 0.f && all[3] > 0.f);
    rejects([&] { distribution(ties, 0., 2, 1.); });
    rejects([&] { distribution(ties, 1., 5, 1.); });

    // Enumerate a deterministic uniform grid: accepted drafts plus residual
    // replacements must recover p, despite a deliberately biased proposal q.
    std::array<int, 3> histogram{};
    for (int draw = 0; draw < 400; ++draw) {
        const auto draft = sample(q, (draw + .5) / 400.);
        for (int accept = 0; accept < 100; ++accept) {
            const auto result = verify(draft, q, p, bonus, (accept + .5) / 100., .5);
            ++histogram[result.accepted ? draft : result.next_token];
        }
    }
    require(histogram[0] == 10000 && histogram[1] == 20000 && histogram[2] == 10000);

    GenerationStats stats;
    stats.used = true;
    stats.cycles = 3;
    stats.drafted_tokens = 4;
    stats.accepted_tokens = 2;
    stats.target_ms = 12.5;
    stats.head_ms = 3.25;
    stats.rollback_ms = .5;
    std::vector<std::pair<std::string, double>> metrics;
    append_generation_metrics(metrics, stats);
    const auto acceptance = std::find_if(metrics.begin(), metrics.end(),
                                         [](const auto& metric) { return metric.first == "mtp_acceptance_rate"; });
    require(acceptance != metrics.end() && acceptance->second == .5);
    for (const auto& [name, value] : std::vector<std::pair<std::string, double>>{
             {"mtp_target_ms", 12.5}, {"mtp_head_ms", 3.25}, {"mtp_rollback_ms", .5}}) {
        const auto found =
            std::find_if(metrics.begin(), metrics.end(), [&](const auto& metric) { return metric.first == name; });
        require(found != metrics.end() && found->second == value);
    }
    std::cout << "MTP sampling/acceptance/correction tests passed; 40000 exact grid checks\n";
}
