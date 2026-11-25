#include "engine/config.h"
#include "engine/memory/host.h"
#include "engine/ops/ops.h"
#include "engine/requests/request.h"
#include "engine/state/session/cache.h"
#include "engine/state/session/prefix_cache.h"
#include "engine/state/session/snapshot.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct State {
    std::vector<std::int64_t> tokens;
    std::string input_key;
    std::size_t bytes = 0;
};

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

const auto same_snapshot = [](const State& left, const State& right) {
    return left.tokens == right.tokens && left.input_key == right.input_key;
};

void test_host_snapshots() {
    using namespace tyloi;
    using namespace tyloi::engine;
    PrefixCacheConfig prefix;
    prefix.hot_bytes = 0;
    prefix.disk_bytes = 0;
    prefix.ram_bytes = 96;
    SessionCache cache(SessionCacheConfig{}, prefix, {}, true, 0, true, true);
    require(cache.persistent_prefix_enabled(), "RAM snapshot capability did not enable prefixes");
    const auto snapshot = [](std::int64_t token, bool with_predictor) {
        TextSessionState saved;
        saved.tokens = {token};
        saved.cache_pos = 1;
        auto& blocks = saved.payload.emplace<std::vector<HybridBlockSessionState>>();
        auto& block = blocks.emplace_back();
        block.kind = HybridBlockSessionStateKind::Recurrent;
        block.convolution = ops::zeros({1, 2}, TensorOptions().device(kCPU).dtype(kFloat32));
        block.recurrent = ops::zeros({1, 2, 2}, TensorOptions().device(kCPU).dtype(kFloat32));
        saved.bytes = block.convolution.nbytes() + block.recurrent.nbytes();
        if (with_predictor) {
            saved.mtp.emplace();
            auto& predictor = *saved.mtp;
            predictor.last_target_hidden = ops::zeros({1, 1, 2}, TensorOptions().device(kCPU).dtype(kFloat32));
            predictor.bytes = predictor.last_target_hidden.nbytes();
            saved.bytes += predictor.bytes;
        }
        return saved;
    };
    const auto metric = [&](const char* key) {
        const auto values = cache.metrics();
        const auto value = std::find_if(values.begin(), values.end(), [&](const auto& v) { return v.first == key; });
        require(value != values.end(), "RAM prefix cache metric is missing");
        return value->second;
    };
    cache.store("", snapshot(1, false));
    cache.store("", snapshot(2, true));
    require(metric("prefix_cache_ram_bytes") == 56.0 && metric("prefix_cache_ram_blocks") == 2.0,
        "resident CPU snapshots were not counted or stored without an explicit session ID");
    require(metric("prefix_cache_hot_bytes") == 0.0 && metric("prefix_cache_disk_bytes") == 0.0 &&
        cache.device_hot_bytes().empty() && cache.trim_hot(0) == 0,
        "RAM snapshots were charged to another tier");
    SessionCommand budget{};
    budget.kind = SessionCommand::Kind::budget;
    budget.ram_bytes = 32;
    require(cache.control(budget).count == 24 && metric("prefix_cache_ram_bytes") == 32.0,
        "RAM budget did not evict the oldest checkpoint");
    struct UnrelatedCache final : HostCache {
        std::size_t reclaim(std::size_t) override { ++calls; return 0; }
        int calls = 0;
    };
    auto unrelated = std::make_shared<UnrelatedCache>();
    register_host_cache(unrelated);
    cache.reserve_ram(std::numeric_limits<std::uint64_t>::max());
    require(metric("prefix_cache_ram_bytes") == 0 && unrelated->calls == 0,
        "evicting a RAM prefix reclaimed unrelated host caches");
    budget.ram_bytes = 0;
    require(cache.control(budget).count == 0 && !cache.persistent_prefix_enabled(),
        "zero RAM limit did not disable snapshot capture");
}

void test_paged_checkpoint_tail() {
    using namespace tyloi::cache;
    PrefixBlockStoreConfig config;
    config.cache_dir = "session-snapshot-checkpoint-test-data";
    config.compatibility_key = "checkpoint-tail";
    config.block_size_tokens = 4;
    config.max_disk_bytes = 0;
    config.max_hot_bytes = 4096;
    config.retain_tail_versions = 0;
    PagedPrefixCache cache(config);
    const auto page = [](std::uint8_t exact) {
        return std::make_shared<const std::vector<std::uint8_t>>(1, exact);
    };
    const std::vector<std::int64_t> append{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const auto first = cache.store({}, append.data(), 4, page(0));
    const auto short_checkpoint = cache.store(first, append.data() + 4, 3, page(1));
    const auto transfer = cache.store(first, append.data() + 4, 4, page(0));
    const std::int64_t generated = 99;
    cache.store(transfer, &generated, 1, page(1));

    std::vector<BlockHash> checked;
    const auto exact = [&](const BlockHash& hash) {
        checked.push_back(hash);
        const auto payloads = cache.blocks.load_prefix({hash});
        return !payloads.empty() && payloads.front()->front() == 1;
    };
    require(cache.match(append, {}, false).matched_tokens == 8, "transfer matching changed");
    const auto fallback = cache.match_checkpoint(append, {}, 0, exact);
    require(fallback.matched_tokens == 7 && fallback.blocks == std::vector{first, short_checkpoint},
        "full transfer page hid a shorter exact checkpoint");
    require(checked == std::vector{transfer, short_checkpoint}, "checkpoint search reread known ancestors");

    checked.clear();
    require(cache.match_checkpoint(append, {}, 7, exact).blocks.empty() && checked == std::vector{transfer},
        "checkpoint search probed a prefix at or below its bound");

    const auto longer = cache.store(transfer, append.data() + 8, 1, page(1));
    checked.clear();
    const auto longest = cache.match_checkpoint(append, {}, 0, exact);
    require(longest.matched_tokens == 9 && longest.blocks == std::vector{first, transfer, longer} &&
            checked == std::vector{longer}, "checkpoint search missed the longest usable tail");
}

} // namespace

int main() {
    test_paged_checkpoint_tail();
    test_host_snapshots();
    tyloi::engine::SessionSnapshotCache<State> cache({2, 2, 100});
    cache.store("a", {{1}, "", 10}, same_snapshot);
    cache.store("a", {{1, 2}, "", 20}, same_snapshot);
    cache.store("b", {{1}, "", 10}, same_snapshot);

    auto match = cache.find_best(
        "b", {1, 9}, 2, [](const State&) { return true; });
    require(match && match->session_id == "b", "requested session must win ties");
    cache.record_hit(*match);
    require(cache.metrics().hits == 1, "cache hit must be recorded");

    cache.store("a", {{1, 2, 3}, "", 30}, same_snapshot);
    match = cache.find_best(
        "a", {1, 9}, 2, [](const State&) { return true; });
    require(
        match && match->session_id == "b",
        "oldest per-session snapshot must be evicted");
    require(cache.fork("a", "c") == 2, "fork must copy retained snapshots");
    require(cache.metrics().sessions == 2, "fork must respect session limit");

    tyloi::engine::SessionSnapshotCache<State> budget({4, 4, 25});
    budget.store("a", {{1}, "", 10}, same_snapshot);
    budget.store("b", {{2}, "", 20}, same_snapshot);
    require(budget.metrics().sessions == 1, "byte budget must evict LRU state");
    require(budget.metrics().bytes == 20, "byte accounting must stay exact");
    require(budget.trim(10) == 20, "trim must release oversized LRU snapshots");
    require(budget.max_bytes() == 25, "trim must preserve the configured limit");
    budget.store("c", {{3}, "", 10}, same_snapshot);
    budget.store("d", {{4}, "", 10}, same_snapshot);
    require(budget.set_limit(10) == 10, "budget shrink must evict the oldest snapshot");
    require(!budget.find_best("c", {3, 9}, 2, [](const State&) { return true; }), "LRU victim must be removed");
    require(budget.find_best("d", {4, 9}, 2, [](const State&) { return true; }).has_value(), "newest snapshot must remain");
    require(budget.set_limit(0) == 10 && !budget.enabled(), "zero allowance must empty and disable the hot tier");
    return 0;
}
