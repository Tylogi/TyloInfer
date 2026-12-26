#pragma once

#include "engine/models/session/snapshot.h"
#include "engine/state/session/paged.h"
#include "engine/state/session/sessions.h"
#include "engine/state/session/snapshot.h"

#include <memory>
#include <optional>

namespace tyloi::engine {

struct SessionCacheConfig;
struct PrefixCacheConfig;

class SessionCache final : public tyloi::state::Sessions {
  public:
    using PrefixDecoder = TextSessionState (*)(tyloi::cache::PrefixBlockStore&, std::vector<tyloi::cache::BlockHash>&,
                                               const std::vector<std::int64_t>&, bool);
    explicit SessionCache(const SessionCacheConfig& session_config, const PrefixCacheConfig& prefix_config,
                          std::shared_ptr<tyloi::cache::PagedPrefixCache> paged_cache = {}, bool supported = true,
                          int disabled_reason = 0, bool native_hot_snapshots = false, bool host_snapshots = false,
                          PrefixDecoder prefix_decoder = nullptr);

    bool persistent_prefix_enabled() const noexcept override;
    bool snapshot_enabled() const noexcept override {
        return supported_ && (snapshots_.enabled() || persistent_prefix_enabled());
    }
    std::uint64_t revision() const noexcept override { return revision_; }
    bool host_snapshots() const noexcept override { return host_snapshots_; }
    bool prefer_host_capture() const noexcept override {
        return host_snapshots_ || use_ram_snapshots() || (native_hot_snapshots_ && !snapshots_.enabled());
    }
    void touch_prefix(std::span<const std::int64_t> tokens, std::string_view key) override;
    tyloi::state::SessionRestore restore_matching(tyloi::models::State& state, const RestoreSnapshot& apply,
                                                  tyloi::models::Mtp* mtp, const std::string& session,
                                                  const std::vector<std::int64_t>& prompt, std::size_t maximum_prefix,
                                                  const std::string& input_key = {},
                                                  const std::function<void()>& before_restore = {},
                                                  std::span<const MediaSpan> media = {}) override;
    void store(const std::string& session, TextSessionState state) override;
    SessionResult control(const SessionCommand& command) override;
    std::vector<std::pair<std::string, double>> metrics() const override;
    std::map<int, std::size_t> device_hot_bytes() const override;
    std::uint64_t trim_hot(std::uint64_t bytes) override;
    void reserve_ram(std::uint64_t bytes) override;

  private:
    // Non-pageable states can share the page budget when device snapshots are disabled.
    bool use_ram_snapshots() const noexcept { return native_hot_snapshots_ && paged_cache_ && !paged_hot_budget_; }
    std::uint64_t rebalance_ram();
    struct PagedMatch {
        TextSessionState snapshot;
        std::vector<tyloi::cache::BlockHash> blocks;
    };
    std::optional<PagedMatch> find_paged(const std::vector<std::int64_t>& prompt, std::size_t limit,
                                         std::size_t better_than, const tyloi::models::Mtp* mtp,
                                         const std::string& input_key);
    tyloi::state::SessionRestore restore_paged(PagedMatch match, const RestoreSnapshot& apply,
                                               const std::string& requested_session, std::size_t prompt_tokens);
    void store_paged(const std::string& session_id, const TextSessionState& state);
    std::size_t fork_session(const std::string& source, const std::string& target);
    std::size_t close_session(const std::string& session);
    std::size_t clear();
    std::uint64_t set_hot_limit(std::uint64_t bytes);
    std::uint64_t set_disk_limit(std::uint64_t bytes);
    std::uint64_t set_ram_limit(std::uint64_t bytes);
    std::uint64_t refresh_disk_index();

    SessionSnapshotCache<TextSessionState> snapshots_;
    std::shared_ptr<tyloi::cache::PagedPrefixCache> paged_cache_;
    PagedSessionBindings paged_bindings_;
    std::uint64_t paged_disk_budget_ = 0;
    std::uint64_t paged_hot_budget_ = 0;
    std::uint64_t paged_ram_budget_ = 0;
    bool prefix_enabled_ = true;
    bool trace_ = false;
    bool supported_ = true;
    int disabled_reason_ = 0;
    bool native_hot_snapshots_ = false;
    bool host_snapshots_ = false;
    PrefixDecoder prefix_decoder_ = nullptr;
    std::uint64_t host_pressure_bytes_ = 0;
    std::uint64_t revision_ = 0;
};

} // namespace tyloi::engine
