#include "engine/generation/mtp/batch_policy.h"
#include "engine/generation/mtp/policy.h"
#include "engine/generation/output.h"

#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using namespace tyloi::engine;

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void verify_greedy_windows() {
    for (int depth = 1; depth <= tyloi::memory::kMaximumReportedDraftDepth; ++depth) {
        std::vector<std::int32_t> drafts(depth);
        std::iota(drafts.begin(), drafts.end(), 1);
        auto targets = drafts;
        targets.push_back(30);
        const auto full = mtp::verify_greedy(drafts, targets);
        check(full.bonus && full.accepted_drafts == drafts.size() && full.next_token == 30,
              "fully accepted native draft lost its bonus token");
        for (int position = 0; position < depth; ++position) {
            targets[position] = 29;
            const auto partial = mtp::verify_greedy(drafts, targets);
            check(!partial.bonus && partial.accepted_drafts == std::size_t(position) && partial.next_token == 29,
                  "native draft rejection changed the verified prefix or correction");
            targets[position] = drafts[position];
        }
    }
}

void verify_stochastic_windows() {
    const std::array<std::int32_t, 2> drafts{1, 1};
    const std::vector<float> proposal{.1f, .7f, .2f};
    const std::vector<float> correction{.1f, .2f, .7f};
    const std::vector<float> bonus{1.f, 0.f, 0.f};
    const std::vector<std::vector<float>> proposals{proposal, proposal}, targets{proposal, correction, bonus};
    const std::vector<mtp::CompactDistribution> sparse_proposals{{{0, 1, 2}, proposal}, {{0, 1, 2}, proposal}};
    const std::vector<mtp::CompactDistribution> sparse_targets{
        {{0, 1, 2}, proposal}, {{0, 1, 2}, correction}, {{0}, {1.f}}};
    const auto verify = [&](double uniform, std::size_t accepted, std::int32_t token, bool use_bonus) {
        const std::array<double, 2> uniforms{0., uniform};
        const auto dense = mtp::verify_stochastic_chain(drafts, proposals, targets, uniforms, .5);
        const auto compact = mtp::verify_compact_chain(drafts, sparse_proposals, sparse_targets, uniforms, .5);
        check(dense.accepted_drafts == accepted && dense.next_token == token && dense.bonus == use_bonus,
              "stochastic native verification changed the accepted prefix");
        check(compact.accepted_drafts == dense.accepted_drafts && compact.next_token == dense.next_token &&
                  compact.bonus == dense.bonus,
              "compact verification disagrees with dense probabilities");
    };
    verify(.9, 1, 2, false);
    verify(.1, 2, 0, true);
}

void publish_verified_tokens() {
    InferenceRequest request;
    request.sampling.max_tokens = 5;
    request.stop_token_ids = {0};
    InferenceOutput output(request, nullptr, "native-eos");
    const auto emitted = output.append({1, 0, 2});
    check(emitted.token_ids == std::vector<std::int64_t>{1, 0}, "completion emitted a row after EOS");
    check(output.result.completion_tokens == 2 && output.metrics.first_step_tokens == 2 && output.stopped() &&
              output.result.finish_reason == "stop",
          "native draft output counted rows after the stop boundary");
    check(output.append({3}).token_ids.empty(), "stopped output accepted more verified rows");
    InferenceOutput limited(request, nullptr, "native-limit");
    check(limited.append({1, 2, 3, 4, 5, 6}).token_ids.size() == 5 && limited.stopped(),
          "verified window crossed the maximum output length");
}

void batch_policy() {
    mtp::BatchDepthPolicy policy({"one", "two"}, 1);
    auto now = mtp::BatchDepthPolicy::Clock::time_point{};
    const auto observe = [&](int depth, int milliseconds, bool stable = true, bool interrupted = false) {
        const auto started = now;
        now += std::chrono::milliseconds(milliseconds);
        const std::array<mtp::BatchAcceptance, 2> rejected{{{depth, 0}, {depth, 0}}};
        policy.observe(rejected, started, now, stable, interrupted);
    };
    observe(0, 500, false);
    observe(0, 500, true, true);
    if (policy.cost(0) || policy.depth())
        throw std::runtime_error("interrupted batch polluted normal calibration");
    for (int index = 0; index < 5; ++index)
        observe(0, 10);
    if (policy.depth() != 1 || policy.cost(0) != 10)
        throw std::runtime_error("batch normal warmup/median mismatch");
    policy.interrupt();
    now += std::chrono::seconds(3);
    observe(0, 10);
    if (policy.cost(0) != 10)
        throw std::runtime_error("prefill gap entered batch timing");
    for (int index = 0; index < 30 && !policy.parks(); ++index)
        observe(policy.depth(), policy.depth() ? 40 : 10);
    if (policy.depth() != 0 || policy.parks() != 1 || policy.remaining() != 128)
        throw std::runtime_error("losing batch MTP did not park");
    mtp::BatchParkMemory memory;
    memory.parked(policy);
    memory.tick();
    mtp::BatchDepthPolicy replacement({"three", "four"}, 1);
    memory.seed(replacement);
    if (replacement.remaining() != 127 || replacement.cooldown() != 256)
        throw std::runtime_error("batch membership reset park countdown");
    mtp::BatchDepthPolicy larger({"one", "two", "three"}, 1);
    memory.seed(larger);
    if (larger.remaining())
        throw std::runtime_error("smaller-batch loss parked a larger cohort");
    mtp::BatchDepthPolicy smaller({"one"}, 1);
    memory.seed(smaller);
    if (smaller.remaining())
        throw std::runtime_error("larger-batch loss parked a smaller cohort");
    mtp::BatchDepthPolicy mixed({"one", "two"}, 1, 1);
    memory.seed(mixed);
    if (mixed.remaining())
        throw std::runtime_error("pure MTP loss parked a mixed cohort");
    mixed.start_parked(64);
    memory.parked(mixed);
    mtp::BatchDepthPolicy pure({"one", "two"}, 1);
    memory.seed(pure);
    if (pure.remaining() != 127)
        throw std::runtime_error("mixed MTP verdict replaced pure MTP verdict");
    mtp::BatchDepthPolicy deeper({"one", "two"}, 3);
    memory.seed(deeper);
    if (deeper.remaining())
        throw std::runtime_error("different draft sweep inherited a park verdict");
    for (int index = 0; index < 127; ++index)
        memory.tick();
    mtp::BatchDepthPolicy expired({"one", "two"}, 1);
    memory.seed(expired);
    if (expired.remaining())
        throw std::runtime_error("batch park verdict did not expire");
    for (int index = 0; index < 128; ++index)
        observe(0, 10);
    if (policy.remaining() || policy.depth() != 1 || policy.cost(1))
        throw std::runtime_error("batch MTP did not restart a clean depth sweep");
}
void batch_policy_short_response() {
    mtp::BatchDepthPolicy policy({"one"}, 3);
    auto now = mtp::BatchDepthPolicy::Clock::time_point{};
    const std::array<double, 4> costs{22, 42.853896, 62.069792, 74.042291};
    int produced = 0;
    for (int cycle = 0; produced < 128; ++cycle) {
        const int depth = policy.depth();
        const std::array<mtp::BatchAcceptance, 1> accepted{{{depth, cycle == 7 && depth > 1 ? 1 : depth}}};
        const auto started = now;
        now += std::chrono::duration_cast<mtp::BatchDepthPolicy::Clock::duration>(
            std::chrono::duration<double, std::milli>(costs[depth]));
        policy.observe(accepted, started, now, true, false);
        produced += accepted[0].accepted + 1;
        if (policy.parks())
            throw std::runtime_error("profitable short high-acceptance MTP was parked");
    }
}
void batch_policy_adaptation() {
    using Clock = mtp::BatchDepthPolicy::Clock;
    const auto advance = [](mtp::BatchDepthPolicy& policy, Clock::time_point& now, int milliseconds) {
        const int depth = policy.depth();
        const auto started = now;
        now += std::chrono::milliseconds(milliseconds);
        const std::array<mtp::BatchAcceptance, 1> full{{{depth, depth}}};
        policy.observe(full, started, now, true, false);
    };
    {
        mtp::BatchDepthPolicy policy({"mtp"}, 3, 7);
        auto now = Clock::time_point{};
        for (int cycle = 0; cycle < 500; ++cycle)
            advance(policy, now, 10 + policy.depth() * 5);
        if (!policy.parks())
            throw std::runtime_error("mixed batch ignored ordinary-row throughput loss");
    }
    {
        mtp::BatchDepthPolicy policy({"one"}, 1);
        auto now = Clock::time_point{};
        for (int cycle = 0; cycle < 500 && !policy.parks(); ++cycle)
            advance(policy, now, policy.depth() ? 25 : 10);
        if (!policy.parks())
            throw std::runtime_error("unprofitable MTP did not park");
        mtp::BatchParkMemory memory;
        memory.parked(policy);
        for (int cycle = 0; cycle < 10 && policy.remaining(); ++cycle)
            advance(policy, now, 40);
        if (policy.remaining() || !policy.depth())
            throw std::runtime_error("refreshed profitable MTP was trapped in cooldown");
        memory.resumed(policy);
        mtp::BatchDepthPolicy next({"next"}, 1);
        memory.seed(next);
        if (next.remaining())
            throw std::runtime_error("resumed MTP left an obsolete park verdict");
    }
    {
        mtp::BatchDepthPolicy policy({"one"}, 1);
        auto now = Clock::time_point{};
        int plain = 0;
        for (int cycle = 0; cycle < 100; ++cycle) {
            const auto ms = policy.depth() ? 25 : ++plain <= 5 ? 10 : 40;
            advance(policy, now, ms);
            if (policy.parks())
                throw std::runtime_error("stale scalar baseline parked profitable MTP");
        }
        if (plain <= 5 || policy.cost(0) != 40)
            throw std::runtime_error("scalar baseline was not revalidated before parking");
    }
}
void batch_policy_observations() {
    using Sample = mtp::BatchAcceptance;
    using Clock = mtp::BatchDepthPolicy::Clock;
    const auto near = [](double actual, double expected) {
        if (std::abs(actual - expected) > 1e-10)
            throw std::runtime_error("batch MTP conditional acceptance is inconsistent");
    };
    {
        mtp::BatchDepthPolicy policy({"one"}, 3);
        const auto start = Clock::time_point{};
        const std::array<Sample, 1> full{{{3, 3}}};
        policy.observe(full, start, start + std::chrono::seconds(10), false, false);
        near(policy.conditional_acceptance(0), 1);
        near(policy.conditional_acceptance(1), 1);
        near(policy.conditional_acceptance(2), 1);
        policy.observe(full, start, start + std::chrono::seconds(20), true, true);
        near(policy.conditional_acceptance(0), 1);
        near(policy.conditional_acceptance(1), 1);
        near(policy.conditional_acceptance(2), 1);
        for (int depth = 0; depth <= 3; ++depth)
            if (policy.cost(depth))
                throw std::runtime_error("maintenance entered batch cost calibration");
        const std::array<Sample, 1> invalid{{{1, 2}}};
        bool rejected = false;
        try {
            policy.observe(invalid, start, start, true, false);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("invalid batch acceptance was admitted");
        near(policy.conditional_acceptance(0), 1);
        mtp::BatchDepthPolicy replacement({"new"}, 3);
        near(replacement.conditional_acceptance(2), .6);
    }
    {
        mtp::BatchDepthPolicy policy({"zero", "one", "two", "three"}, 3);
        const auto start = Clock::time_point{};
        const std::array<Sample, 4> mixed{{{0, 0}, {1, 1}, {3, 1}, {3, 3}}};
        policy.observe(mixed, start, start + std::chrono::seconds(10), true, false);
        near(policy.conditional_acceptance(0), 1);
        near(policy.conditional_acceptance(1), .5);
        near(policy.conditional_acceptance(2), 1);
        for (int depth = 0; depth <= 3; ++depth)
            if (policy.cost(depth))
                throw std::runtime_error("mixed draft widths polluted a single-width cost");
    }
    {
        mtp::BatchDepthPolicy policy({"one"}, 3);
        auto now = Clock::time_point{};
        const auto observe = [&](int depth, int milliseconds, int accepted = -1) {
            const auto start = now;
            now += std::chrono::milliseconds(milliseconds);
            const std::array<Sample, 1> full{{{depth, accepted < 0 ? depth : accepted}}};
            policy.observe(full, start, now, true, false);
        };
        for (int index = 0; index < 5; ++index)
            observe(0, 10);
        for (int index = 0; index < 4; ++index)
            observe(3, 25);
        if (policy.depth() != 2)
            throw std::runtime_error("batch depth transition was not exercised");
        const auto previous = policy.conditional_acceptance(2);
        observe(3, 25, 2);
        if (policy.cost(2) || policy.cost(3) != 25 || policy.conditional_acceptance(2) >= previous)
            throw std::runtime_error("queued old-depth round was attributed to the newly selected depth");
    }
    {
        mtp::BatchDepthPolicy policy({"one"}, 1);
        const auto start = Clock::time_point{};
        const std::array<Sample, 1> rejected{{{1, 0}}}, accepted{{{1, 1}}};
        policy.observe(rejected, start, start, false, false);
        near(policy.conditional_acceptance(0), 0);
        policy.observe(accepted, start, start, false, false);
        near(policy.conditional_acceptance(0), 1 / 1.92);
    }
}
} // namespace
int main() try {
    verify_greedy_windows();
    verify_stochastic_windows();
    publish_verified_tokens();
    batch_policy();
    batch_policy_short_response();
    batch_policy_adaptation();
    batch_policy_observations();
    std::cout << "Native draft verification, output boundaries and batch policy checks passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
