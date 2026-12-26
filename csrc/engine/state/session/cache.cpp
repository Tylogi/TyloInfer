#include "engine/state/session/cache.h"

#include "engine/config.h"
#include "engine/memory/host.h"
#include "engine/models/common/mtp.h"
#include "engine/models/session/cache.h"
#include "engine/models/state.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tyloi::engine {
using Snapshot = TextSessionState;
using Restore = tyloi::state::SessionRestore;
using tyloi::models::SessionOps;

static bool same_snapshot(const Snapshot& a, const Snapshot& b) {
    return a.mtp.has_value() == b.mtp.has_value() && a.input_key == b.input_key && a.tokens == b.tokens &&
           a.media_spans == b.media_spans;
}

SessionResult SessionCache::control(const SessionCommand& command) {
    if (command.kind != SessionCommand::Kind::metrics)
        ++revision_;
    switch (command.kind) {
    case SessionCommand::Kind::fork:
        return {fork_session(command.source, command.target), {}};
    case SessionCommand::Kind::close:
        return {close_session(command.source), {}};
    case SessionCommand::Kind::clear:
        return {clear(), {}};
    case SessionCommand::Kind::trim:
        return {trim_hot(command.bytes), {}};
    case SessionCommand::Kind::budget: {
        // Disabling prefix storage at load time is stronger than a zero live budget.
        if (!prefix_enabled_)
            return {};
        if (command.disk_bytes)
            set_disk_limit(*command.disk_bytes);
        auto released = set_hot_limit(command.bytes);
        if (command.ram_bytes)
            released += set_ram_limit(*command.ram_bytes);
        return {released, {}};
    }
    case SessionCommand::Kind::metrics:
        return {0, metrics()};
    case SessionCommand::Kind::refresh:
        return {refresh_disk_index(), {}};
    case SessionCommand::Kind::memory_budget:
        throw std::invalid_argument("online resident memory budgets are unavailable for this backend");
    }
    throw std::invalid_argument("unknown session command");
}

SessionCache::SessionCache(const SessionCacheConfig& session_config, const PrefixCacheConfig& prefix_config,
                           std::shared_ptr<tyloi::cache::PagedPrefixCache> paged_cache, bool supported,
                           int disabled_reason, bool native_hot_snapshots, bool host_snapshots,
                           PrefixDecoder prefix_decoder)
    : snapshots_([&] {
          auto configuration = session_config.snapshots;
          if (!prefix_config.enabled) {
              configuration.max_bytes = 0;
          } else if (host_snapshots || native_hot_snapshots) {
              const auto limit = host_snapshots || (paged_cache && !prefix_config.hot_bytes) ? prefix_config.ram_bytes
                                                                                             : prefix_config.hot_bytes;
              configuration.max_bytes = std::min<std::uint64_t>(limit, std::numeric_limits<std::size_t>::max());
          }
          return configuration;
      }()),
      paged_cache_(prefix_config.enabled ? std::move(paged_cache) : nullptr),
      paged_bindings_(paged_cache_, snapshots_.max_sessions()),
      paged_disk_budget_(paged_cache_ ? prefix_config.disk_bytes : 0),
      paged_hot_budget_(paged_cache_ ? prefix_config.hot_bytes : 0),
      paged_ram_budget_(paged_cache_ && native_hot_snapshots ? prefix_config.ram_bytes : 0),
      prefix_enabled_(prefix_config.enabled), trace_(session_config.trace), supported_(supported),
      disabled_reason_(disabled_reason), native_hot_snapshots_(native_hot_snapshots && !host_snapshots),
      host_snapshots_(host_snapshots), prefix_decoder_(prefix_decoder ? prefix_decoder : SessionOps::load_prefix) {
    if (host_snapshots_ && paged_cache_)
        throw std::invalid_argument("host snapshots cannot replace a paged prefix cache");
}

bool SessionCache::persistent_prefix_enabled() const noexcept {
    if (!supported_ || !snapshots_.max_sessions())
        return false;
    if (paged_cache_)
        return paged_disk_budget_ || paged_ram_budget_ || paged_hot_budget_;
    return (native_hot_snapshots_ || host_snapshots_) && snapshots_.enabled();
}

void SessionCache::touch_prefix(std::span<const std::int64_t> tokens, std::string_view key) {
    if (paged_cache_ && native_hot_snapshots_ && paged_ram_budget_)
        paged_cache_->blocks.touch_hot_prefix(tokens.data(), tokens.size(), key);
}

Restore SessionCache::restore_matching(tyloi::models::State& state, const RestoreSnapshot& apply,
                                       tyloi::models::Mtp* mtp, const std::string& requested_session,
                                       const std::vector<int64_t>& prompt, size_t maximum_prefix_tokens,
                                       const std::string& input_key, const std::function<void()>& before_restore,
                                       std::span<const MediaSpan> media) {
    if (!supported_ || prompt.size() < 2)
        return {};
    if (mtp &&
        (!state.predictor || !state.predictor->belongs_to(*mtp) || !mtp->supports_session_state(*state.predictor)))
        return {};
    const auto limit = std::min(maximum_prefix_tokens, prompt.size() - 1);
    const auto restore_paged_match = [&](PagedMatch candidate) {
        if (before_restore)
            before_restore();
        return restore_paged(std::move(candidate), apply, requested_session, prompt.size());
    };
    const bool paged =
        media.empty() && paged_cache_ && snapshots_.max_sessions() && state.supports_paged_text_session_state();
    if (paged && !native_hot_snapshots_) {
        if (auto match = find_paged(prompt, limit, 0, mtp, input_key))
            return restore_paged_match(std::move(*match));
        paged_cache_->record_match(0);
    }
    if (!state.supports_text_session_state())
        return {};
    auto match = snapshots_.find_best((native_hot_snapshots_ || host_snapshots_) && requested_session.empty()
                                          ? "\x01prefix-global"
                                          : requested_session,
                                      prompt, maximum_prefix_tokens, [&](const Snapshot& saved) {
                                          return saved.input_key == input_key && (!mtp || saved.mtp.has_value()) &&
                                                 matches_media_prefix(saved.media_spans, media, saved.tokens.size());
                                      });
    // Leaving a batch graph can reclaim the matched entry before restore starts.
    const auto restore_hot = [&](Snapshot snapshot) {
        if (before_restore)
            before_restore();
        Restore restored{match->tokens(), {}};
        restored.mtp_last_target_hidden = apply(std::move(snapshot));
        snapshots_.record_hit(*match);
        if (paged_cache_ && native_hot_snapshots_)
            paged_cache_->record_match(restored.tokens);
        if (trace_)
            std::cerr << "runtime_session_cache action=hit session=" << requested_session
                      << " source=" << match->session_id << " reused_tokens=" << restored.tokens
                      << " prefill_tokens=" << prompt.size() - restored.tokens << '\n';
        return restored;
    };
    const auto hot_tokens = match ? match->tokens() : 0;
    if (paged && native_hot_snapshots_ && hot_tokens < limit) {
        std::optional<PagedMatch> candidate;
        try {
            candidate = find_paged(prompt, limit, hot_tokens, mtp, input_key);
        } catch (const std::exception& error) {
            if (!match)
                throw;
            if (trace_)
                std::cerr << "runtime_session_cache action=skip_paged error=" << error.what() << '\n';
        }
        if (candidate) {
            if (!match)
                return restore_paged_match(std::move(*candidate));
            // A longer restore may trim the hot cache while reserving active KV.
            auto fallback = *match->state;
            try {
                return restore_paged_match(std::move(*candidate));
            } catch (const std::exception& error) {
                if (trace_)
                    std::cerr << "runtime_session_cache action=skip_paged error=" << error.what() << '\n';
                return restore_hot(std::move(fallback));
            }
        }
    }
    if (match)
        return restore_hot(*match->state);
    if (paged_cache_ && native_hot_snapshots_)
        paged_cache_->record_match(0);
    return {};
}

std::optional<SessionCache::PagedMatch> SessionCache::find_paged(const std::vector<int64_t>& prompt, std::size_t limit,
                                                                 std::size_t better_than, const tyloi::models::Mtp* mtp,
                                                                 const std::string& input_key) {
    std::vector<int64_t> candidate(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(limit));
    auto& blocks = paged_cache_->blocks;
    std::shared_ptr<const tyloi::cache::PagedPrefixReadLease> checkpoint_lease;
    const auto accept = [&](const tyloi::cache::BlockHash& hash) {
        if (native_hot_snapshots_) {
            if (auto lease = blocks.borrow(hash)) {
                // The session codec determines checkpoint usability from its header.
                constexpr std::size_t header_bytes = 64;
                auto header = std::make_shared<const std::vector<std::uint8_t>>(
                    lease->read_range(0, std::min(header_bytes, lease->payload_bytes)));
                if (!SessionOps::decodable_blocks({header}, mtp != nullptr))
                    return false;
                checkpoint_lease = std::move(lease);
                return true;
            }
        }
        return SessionOps::decodable_blocks(blocks.load_prefix({hash}), mtp != nullptr) != 0;
    };
    auto match = paged_cache_->match_checkpoint(candidate, input_key, better_than, accept);
    if (match.matched_tokens <= better_than)
        return {};
    auto snapshot = prefix_decoder_(blocks, match.blocks, candidate, native_hot_snapshots_);
    if (snapshot.tokens.size() <= better_than || (mtp && !snapshot.mtp))
        return {};
    snapshot.input_key = input_key;
    return PagedMatch{std::move(snapshot), std::move(match.blocks)};
}

Restore SessionCache::restore_paged(PagedMatch match, const RestoreSnapshot& apply,
                                    const std::string& requested_session, std::size_t prompt_tokens) {
    Restore restored{match.snapshot.tokens.size(), {}};
    restored.mtp_last_target_hidden = apply(match.snapshot);
    if (native_hot_snapshots_ && !use_ram_snapshots() && snapshots_.enabled())
        snapshots_.store_prefix(requested_session, std::move(match.snapshot), same_snapshot);
    if (!requested_session.empty())
        paged_bindings_.bind(requested_session, std::move(match.blocks), restored.tokens);
    paged_cache_->record_match(restored.tokens);
    if (trace_) {
        std::cerr << "runtime_session_cache action=paged_hit session=" << requested_session
                  << " reused_tokens=" << restored.tokens << " prefill_tokens=" << prompt_tokens - restored.tokens
                  << '\n';
    }
    return restored;
}

void SessionCache::store(const std::string& session_id, Snapshot state) {
    if (!supported_)
        return;
    if (host_snapshots_) {
        if (!snapshots_.enabled() || state.bytes > snapshots_.max_bytes())
            return;
        bool host = true;
        state.tensors([&](const Tensor& value) { host &= value.device().is_cpu(); });
        if (!host)
            throw std::logic_error("RAM prefix state contains a device tensor");
    } else
        reserve_ram(state.bytes);
    const bool paged_mtp = SessionOps::paged_mtp(state);
    const bool paged_media = state.media_spans.empty() && (state.input_key.empty() || SessionOps::paged_media(state));
    if (paged_cache_ && paged_media && (!state.mtp.has_value() || paged_mtp)) {
        store_paged(session_id, state);
        if (!native_hot_snapshots_ || use_ram_snapshots())
            return;
    }
    if ((!native_hot_snapshots_ && !host_snapshots_ && session_id.empty()) || !snapshots_.enabled())
        return;
    if (state.bytes > snapshots_.max_bytes()) {
        if (trace_) {
            std::cerr << "runtime_session_cache action=skip session=" << session_id << " bytes=" << state.bytes
                      << " budget=" << snapshots_.max_bytes() << std::endl;
        }
        return;
    }
    if (use_ram_snapshots()) {
        bool host = true;
        state.tensors([&](const Tensor& tensor) { host &= tensor.device().is_cpu(); });
        if (!host)
            return;
    }
    const auto stored = snapshots_.store_prefix(session_id, std::move(state), same_snapshot);
    if (use_ram_snapshots() && stored)
        rebalance_ram();
    if (trace_ && stored) {
        std::cerr << "runtime_session_cache action=store session=" << session_id
                  << " tokens=" << stored.state->tokens.size() << " bytes=" << stored.state->bytes
                  << " snapshots=" << stored.session_snapshots << " total_bytes=" << stored.total_bytes << std::endl;
    }
}

size_t SessionCache::fork_session(const std::string& source_session, const std::string& target_session) {
    const auto copied_paged = paged_bindings_.fork(source_session, target_session);
    const auto copied_snapshots = snapshots_.fork(source_session, target_session);
    if (use_ram_snapshots())
        rebalance_ram();
    if (trace_ && copied_snapshots > 0) {
        std::cerr << "runtime_session_cache action=fork source=" << source_session << " target=" << target_session
                  << " snapshots=" << copied_snapshots << " total_bytes=" << snapshots_.metrics().bytes << std::endl;
    }
    return copied_snapshots + copied_paged;
}

size_t SessionCache::close_session(const std::string& session_id) {
    const auto released_paged = paged_bindings_.close(session_id);
    const auto released = snapshots_.close(session_id);
    if (use_ram_snapshots() && released.snapshots)
        rebalance_ram();
    if (trace_ && released.snapshots > 0) {
        std::cerr << "runtime_session_cache action=close session=" << session_id << " snapshots=" << released.snapshots
                  << " bytes=" << released.bytes << " total_bytes=" << snapshots_.metrics().bytes << std::endl;
    }
    return released.snapshots + released_paged;
}

std::vector<std::pair<std::string, double>> SessionCache::metrics() const {
    if (paged_cache_) {
        const auto value = paged_cache_->metrics();
        const auto native = snapshots_.metrics();
        const auto host = use_ram_snapshots();
        const auto hot_bytes = native_hot_snapshots_ ? (host ? 0 : native.bytes) : value.hot_bytes;
        std::vector<std::pair<std::string, double>> result{
            {"prefix_cache_supported", supported_ ? 1.0 : 0.0},
            {"prefix_cache_disabled_reason", static_cast<double>(disabled_reason_)},
            {"prefix_cache_queries", static_cast<double>(value.queries)},
            {"prefix_cache_hits", static_cast<double>(value.hits)},
            {"prefix_cache_hit_tokens", static_cast<double>(value.hit_tokens)},
            {"prefix_cache_sessions",
             static_cast<double>(std::max<std::size_t>(paged_bindings_.sessions(), native.sessions))},
            {"prefix_cache_snapshots",
             static_cast<double>(host ? value.blocks + native.snapshots
                                      : std::max<std::size_t>(value.blocks, native.snapshots))},
            {"prefix_cache_tokens", static_cast<double>(paged_bindings_.tokens() + (host ? native.tokens : 0))},
            {"prefix_cache_bytes", static_cast<double>(hot_bytes)},
            {"prefix_cache_max_sessions", static_cast<double>(snapshots_.max_sessions())},
            {"prefix_cache_max_snapshots_per_session", 1.0},
            {"prefix_cache_max_bytes", static_cast<double>(paged_hot_budget_)},
            {"prefix_cache_disk_blocks", static_cast<double>(value.disk_blocks)},
            {"prefix_cache_disk_bytes", static_cast<double>(value.disk_bytes)},
            {"prefix_cache_disk_max_bytes", static_cast<double>(paged_disk_budget_)},
            {"prefix_cache_hot_blocks",
             static_cast<double>(native_hot_snapshots_ ? (host ? 0 : native.snapshots) : value.hot_blocks)},
            {"prefix_cache_hot_bytes", static_cast<double>(hot_bytes)},
            {"prefix_cache_native_hot", native_hot_snapshots_ ? 1.0 : 0.0},
            {"prefix_cache_ram_bytes",
             static_cast<double>(native_hot_snapshots_ ? value.resident_bytes + (host ? native.bytes : 0)
                                                       : value.hot_bytes)},
            {"prefix_cache_ram_max_bytes", static_cast<double>(paged_ram_budget_)},
            {"prefix_cache_ram_blocks",
             static_cast<double>(native_hot_snapshots_ ? value.hot_blocks + (host ? native.snapshots : 0) : 0)},
            {"prefix_cache_ram_hits",
             static_cast<double>(native_hot_snapshots_ ? value.hot_hits + (host ? native.hits : 0) : 0)},
            {"prefix_cache_hot_pressure_bytes",
             static_cast<double>(native_hot_snapshots_ ? 0 : value.hot_pressure_bytes)},
            {"prefix_cache_ram_pressure_bytes",
             static_cast<double>(native_hot_snapshots_ ? value.hot_pressure_bytes + host_pressure_bytes_ : 0)},
            {"prefix_cache_dynamic_budget", 1.0},
            {"prefix_cache_pending_writes", static_cast<double>(value.pending_writes)},
            {"prefix_cache_pending_bytes", static_cast<double>(value.pending_bytes)},
            {"prefix_cache_pending_max_bytes", static_cast<double>(value.pending_max_bytes)},
            {"prefix_cache_writes", static_cast<double>(value.writes)},
            {"prefix_cache_deduplicated_writes", static_cast<double>(value.deduplicated_writes)},
            {"prefix_cache_disk_hits", static_cast<double>(value.disk_hits)},
            {"prefix_cache_hot_hits",
             static_cast<double>(native_hot_snapshots_ ? (host ? 0 : native.hits) : value.hot_hits)},
            {"prefix_cache_evictions", static_cast<double>(value.evictions)},
            {"prefix_cache_corrupt_blocks", static_cast<double>(value.corrupt_blocks)},
            {"prefix_cache_low_disk_space_skips", static_cast<double>(value.low_disk_space_skips)},
            {"prefix_cache_failed_writes", static_cast<double>(value.failed_writes)},
        };
        if (native_hot_snapshots_)
            result.emplace_back("prefix_cache_resident_sessions", static_cast<double>(native.sessions));
        return result;
    }
    const auto value = snapshots_.metrics();
    std::vector<std::pair<std::string, double>> result{
        {"prefix_cache_supported", supported_ ? 1.0 : 0.0},
        {"prefix_cache_disabled_reason", static_cast<double>(disabled_reason_)},
        {"prefix_cache_queries", static_cast<double>(value.queries)},
        {"prefix_cache_hits", static_cast<double>(value.hits)},
        {"prefix_cache_hit_tokens", static_cast<double>(value.hit_tokens)},
        {"prefix_cache_sessions", static_cast<double>(value.sessions)},
        {"prefix_cache_snapshots", static_cast<double>(value.snapshots)},
        {"prefix_cache_tokens", static_cast<double>(value.tokens)},
        {"prefix_cache_bytes", static_cast<double>(value.bytes)},
        {"prefix_cache_max_sessions", static_cast<double>(snapshots_.max_sessions())},
        {"prefix_cache_max_snapshots_per_session", static_cast<double>(snapshots_.max_snapshots_per_session())},
        {"prefix_cache_max_bytes", static_cast<double>(snapshots_.max_bytes())},
    };
    if (host_snapshots_) {
        result.insert(result.end(), {{"prefix_cache_dynamic_budget", 1.0},
                                     {"prefix_cache_ram_bytes", static_cast<double>(value.bytes)},
                                     {"prefix_cache_ram_blocks", static_cast<double>(value.snapshots)},
                                     {"prefix_cache_ram_hits", static_cast<double>(value.hits)},
                                     {"prefix_cache_ram_max_bytes", static_cast<double>(snapshots_.max_bytes())},
                                     {"prefix_cache_ram_pressure_bytes", static_cast<double>(host_pressure_bytes_)},
                                     {"prefix_cache_hot_bytes", 0.0},
                                     {"prefix_cache_hot_blocks", 0.0},
                                     {"prefix_cache_disk_bytes", 0.0},
                                     {"prefix_cache_disk_blocks", 0.0}});
    } else if (native_hot_snapshots_) {
        result.insert(result.end(), {{"prefix_cache_native_hot", 1.0},
                                     {"prefix_cache_dynamic_budget", 1.0},
                                     {"prefix_cache_hot_bytes", static_cast<double>(value.bytes)},
                                     {"prefix_cache_hot_blocks", static_cast<double>(value.snapshots)},
                                     {"prefix_cache_resident_sessions", static_cast<double>(value.sessions)},
                                     {"prefix_cache_ram_bytes", 0.0}});
    }
    return result;
}

std::map<int, std::size_t> SessionCache::device_hot_bytes() const {
    std::map<std::pair<int, std::uintptr_t>, std::size_t> allocations;
    const auto tensor = [&](const ::tyloi::Tensor& value) {
        for (const auto& storage : value.backings()) {
            if (storage->device.is_cpu())
                continue;
            const void* identity = storage->owner ? storage->owner.get() : storage->base;
            if (!identity)
                continue;
            auto& bytes = allocations[{storage->device.index, reinterpret_cast<std::uintptr_t>(identity)}];
            bytes = std::max(bytes, storage->bytes);
        }
    };
    snapshots_.visit_states([&](const Snapshot& state) { state.tensors(tensor); });
    std::map<int, std::size_t> result;
    for (const auto& [address, bytes] : allocations)
        result[address.first] += bytes;
    return result;
}

size_t SessionCache::clear() {
    const auto snapshots = snapshots_.clear();
    paged_bindings_.clear();
    if (use_ram_snapshots())
        rebalance_ram();
    return snapshots + (paged_cache_ ? paged_cache_->blocks.clear() : 0);
}

uint64_t SessionCache::trim_hot(uint64_t target_bytes) {
    if (native_hot_snapshots_)
        return use_ram_snapshots() ? 0 : snapshots_.trim(target_bytes);
    if (!paged_cache_)
        return 0;
    const auto released = paged_cache_->blocks.trim_hot(target_bytes);
    if (released > 0)
        trim_host_cache();
    return released;
}

uint64_t SessionCache::set_hot_limit(uint64_t max_bytes) {
    if (native_hot_snapshots_) {
        const bool was_host = use_ram_snapshots();
        paged_hot_budget_ = max_bytes;
        if (was_host == use_ram_snapshots())
            return was_host ? 0 : snapshots_.set_limit(max_bytes);
        const auto released = snapshots_.trim(0);
        snapshots_.set_limit(use_ram_snapshots() ? paged_ram_budget_ : max_bytes);
        return released + rebalance_ram();
    }
    if (!paged_cache_)
        return 0;
    paged_hot_budget_ = max_bytes;
    const auto released = paged_cache_->blocks.set_hot_limit(max_bytes);
    if (released > 0)
        trim_host_cache();
    return released;
}

uint64_t SessionCache::set_disk_limit(uint64_t max_bytes) {
    if (!paged_cache_)
        return 0;
    paged_disk_budget_ = max_bytes;
    return paged_cache_->blocks.set_disk_limit(max_bytes);
}

uint64_t SessionCache::set_ram_limit(uint64_t max_bytes) {
    if (host_snapshots_)
        return snapshots_.set_limit(std::min<std::uint64_t>(max_bytes, std::numeric_limits<std::size_t>::max()));
    if (!paged_cache_ || !native_hot_snapshots_)
        return 0;
    paged_ram_budget_ = max_bytes;
    const auto released = use_ram_snapshots() ? snapshots_.set_limit(max_bytes) : 0;
    return released + rebalance_ram();
}

uint64_t SessionCache::rebalance_ram() {
    const auto used = use_ram_snapshots() ? snapshots_.metrics().bytes : 0;
    const auto released =
        paged_cache_->blocks.set_hot_limit(paged_ram_budget_ - std::min<std::uint64_t>(paged_ram_budget_, used));
    if (released)
        trim_host_cache();
    return released;
}

void SessionCache::reserve_ram(uint64_t bytes) {
    if (paged_cache_ && native_hot_snapshots_ && paged_cache_->blocks.reserve_ram(bytes))
        trim_host_cache();
    if (host_snapshots_ || use_ram_snapshots()) {
        if (!bytes || !snapshots_.metrics().bytes)
            return;
        const auto available = sample_host_memory().available_host_bytes();
        const auto reserve = tyloi::cache::PrefixBlockStoreConfig{}.min_free_ram_bytes;
        const auto free = available > reserve ? available - reserve : 0;
        if (bytes > free) {
            const auto used = snapshots_.metrics().bytes;
            const auto released = snapshots_.trim(used - std::min<std::uint64_t>(used, bytes - free));
            host_pressure_bytes_ += released;
            if (released) {
                trim_host_cache();
                if (use_ram_snapshots())
                    rebalance_ram();
            }
        }
    }
}

uint64_t SessionCache::refresh_disk_index() {
    if (!paged_cache_)
        return 0;
    const auto removed = paged_cache_->blocks.refresh_disk_index();
    if (removed > 0)
        trim_host_cache();
    return removed;
}

void SessionCache::store_paged(const std::string& session_id, const Snapshot& state) {
    if (snapshots_.max_sessions() == 0 || state.tokens.empty()) {
        return;
    }
    const auto block_size = paged_cache_->block_size_tokens();
    const bool partial = SessionOps::partial_blocks(state);
    const auto full_blocks = state.tokens.size() / block_size + (partial && state.tokens.size() % block_size ? 1 : 0);
    if (full_blocks == 0)
        return;

    auto existing = paged_cache_->match(state.tokens, state.input_key, false);
    // A shorter tail cannot become the parent of a subsequent full block.
    if (existing.matched_tokens != state.tokens.size())
        existing.blocks.resize(std::min(existing.blocks.size(), existing.matched_tokens / block_size));
    if (existing.blocks.size() > full_blocks) {
        throw std::runtime_error("paged prefix match exceeds the session state");
    }
    auto blocks = std::move(existing.blocks);
    const bool final_already_stored = blocks.size() == full_blocks;
    tyloi::cache::BlockHash parent{};
    if (!blocks.empty())
        parent = blocks.back();
    // KV growth can spend the headroom available when the model was loaded.
    // Release redundant backing before encoding new RAM pages.
    if (!final_already_stored && native_hot_snapshots_ && paged_ram_budget_)
        restore_host_cache_margin();
    for (size_t index = blocks.size(); index < full_blocks; ++index) {
        const auto token_offset = index * block_size;
        const auto count = std::min(block_size, state.tokens.size() - token_offset);
        auto payload = SessionOps::encode(state, block_size, index);
        parent =
            paged_cache_->store(parent, state.tokens.data() + token_offset, count, std::move(payload), state.input_key);
        blocks.push_back(parent);
    }
    if (final_already_stored) {
        auto final = paged_cache_->blocks.load_prefix({blocks.back()});
        if (final.empty() || SessionOps::checkpoint_needs_update(final.front(), state)) {
            const auto index = full_blocks - 1, offset = index * block_size;
            const auto previous = index ? blocks[index - 1] : tyloi::cache::BlockHash{};
            const auto refreshed = paged_cache_->replace(previous, state.tokens.data() + offset,
                                                         std::min(block_size, state.tokens.size() - offset),
                                                         SessionOps::encode(state, block_size, index), state.input_key);
            if (refreshed != blocks[index])
                throw std::runtime_error("prefix checkpoint changed block identity");
        }
    }
    if (!session_id.empty()) {
        paged_bindings_.bind(session_id, std::move(blocks), partial ? state.tokens.size() : full_blocks * block_size);
    }
    if (trace_) {
        std::cerr << "runtime_session_cache action=paged_store "
                  << "session=" << session_id
                  << " tokens=" << (partial ? state.tokens.size() : full_blocks * block_size)
                  << " blocks=" << full_blocks << std::endl;
    }
}

} // namespace tyloi::engine
