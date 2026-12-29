#include "engine/weights/moe/policy.h"
#include "engine/weights/moe/cost.h"
#include "engine/weights/moe/metrics.h"
#include "engine/weights/moe/spec.h"
#include "engine/weights/layout/prefetch.h"

#include <iterator>
#include <new>

namespace tyloi {
MoeCacheSlotBook::MoeCacheSlotBook(int capacity) : slots_(static_cast<size_t>(capacity)) {
    if (capacity <= 0) {
        throw std::invalid_argument("MoE cache capacity must be positive");
    }
    free_.reserve(static_cast<size_t>(capacity));
    for (int slot = capacity - 1; slot >= 0; --slot) {
        free_.push_back(slot);
    }
}

void MoeCacheSlotBook::prepare_resize(int capacity) {
    if (capacity <= 0)
        throw std::invalid_argument("MoE cache capacity must be positive");
    for (const auto& slot : slots_)
        if (slot.inflight || slot.pins)
            throw std::runtime_error("cannot resize an in-flight MoE cache");
    slots_.reserve(static_cast<size_t>(capacity));
    free_.reserve(static_cast<size_t>(capacity));
}

void MoeCacheSlotBook::resize(int capacity) {
    prepare_resize(capacity);
    const int previous = this->capacity();
    if (capacity < previous) {
        for (int slot = capacity; slot < previous; ++slot) {
            if (slots_[slot].key)
                erase_index(*slots_[slot].key, slot);
            erase_lru(slot);
        }
        free_.erase(std::remove_if(free_.begin(), free_.end(), [&](int slot) { return slot >= capacity; }),
                    free_.end());
    }
    slots_.resize(static_cast<size_t>(capacity));
    for (int slot = capacity - 1; slot >= previous; --slot)
        free_.push_back(slot);
}

void MoeCacheSlotBook::set_low_priority_sources(std::vector<int> sources) {
    std::sort(sources.begin(), sources.end());
    sources.erase(std::unique(sources.begin(), sources.end()), sources.end());
    low_priority_sources_ = std::move(sources);
}

int MoeCacheSlotBook::slot_for(const MoeCacheKey& key) const noexcept {
    const auto found = by_key_.find(key);
    return found == by_key_.end() ? -1 : found->second;
}

MoeCacheSlotLease MoeCacheSlotBook::acquire(const MoeCacheKey& key) {
    const auto found = by_key_.find(key);
    if (found != by_key_.end()) {
        Slot& state = checked(found->second);
        touch(found->second);
        return {found->second, state.generation, true, std::nullopt};
    }

    int slot = -1;
    std::optional<MoeCacheKey> replaced;
    if (!free_.empty()) {
        slot = free_.back();
        free_.pop_back();
    } else {
        if (!low_priority_sources_.empty())
            for (const int candidate : lru_) {
                const auto& state = slots_[static_cast<size_t>(candidate)];
                if (!state.inflight && !state.pins && state.key &&
                    std::binary_search(low_priority_sources_.begin(), low_priority_sources_.end(), state.key->source)) {
                    slot = candidate;
                    break;
                }
            }
        for (const int candidate : lru_) {
            if (slot >= 0)
                break;
            if (!slots_[static_cast<size_t>(candidate)].inflight && !slots_[static_cast<size_t>(candidate)].pins) {
                slot = candidate;
                break;
            }
        }
        if (slot < 0) {
            throw std::runtime_error("all MoE cache slots are in-flight");
        }
        Slot& state = checked(slot);
        replaced = state.key;
        if (state.key.has_value()) {
            erase_index(*state.key, slot);
        }
        erase_lru(slot);
    }

    Slot& state = checked(slot);
    ++state.generation;
    state.key = key;
    state.inflight = false;
    by_key_.emplace(key, slot);
    append_lru(slot);
    return {slot, state.generation, false, replaced};
}

bool MoeCacheSlotBook::pin(int slot, uint64_t generation) {
    auto& state = checked(slot);
    if (!state.key || state.generation != generation)
        return false;
    ++state.pins;
    return true;
}

bool MoeCacheSlotBook::unpin(int slot, uint64_t generation) {
    auto& state = checked(slot);
    if (state.generation != generation || !state.pins)
        return false;
    --state.pins;
    return true;
}

bool MoeCacheSlotBook::detach(const MoeCacheKey& key, int slot, uint64_t generation) {
    auto& state = checked(slot);
    if (!state.key || !(*state.key == key) || state.generation != generation)
        return false;
    erase_index(key, slot);
    return true;
}

void MoeCacheSlotBook::touch(int slot) {
    Slot& state = checked(slot);
    if (!state.key.has_value()) {
        throw std::runtime_error("cannot touch an empty MoE cache slot");
    }
    if (state.listed)
        lru_.splice(lru_.end(), lru_, state.position);
    else
        append_lru(slot);
}

void MoeCacheSlotBook::mark_inflight(int slot) {
    Slot& state = checked(slot);
    if (!state.key.has_value()) {
        throw std::runtime_error("cannot mark an empty MoE cache slot in-flight");
    }
    state.inflight = true;
}

bool MoeCacheSlotBook::discard(const MoeCacheKey& key, int slot, uint64_t generation) {
    Slot& state = checked(slot);
    if (!state.key.has_value() || !(*state.key == key) || state.generation != generation || state.pins) {
        return false;
    }
    erase_index(key, slot);
    state.key.reset();
    state.inflight = false;
    erase_lru(slot);
    free_.push_back(slot);
    return true;
}

bool MoeCacheSlotBook::replace(int slot, const MoeCacheKey& expected, const MoeCacheKey& replacement) {
    auto& state = checked(slot);
    if (!state.key || state.pins || !(*state.key == expected) || slot_for(expected) != slot ||
        by_key_.count(replacement))
        return false;
    by_key_.emplace(replacement, slot);
    by_key_.erase(expected);
    state.key = replacement;
    ++state.generation;
    state.inflight = false;
    if (state.listed)
        lru_.splice(lru_.end(), lru_, state.position);
    return true;
}

MoeCacheSlotBook::Replacement MoeCacheSlotBook::prepare_replace(int slot, const MoeCacheKey& expected,
                                                                const MoeCacheKey& replacement) {
    const auto& state = checked(slot);
    if (!state.key || state.pins || !(*state.key == expected) || slot_for(expected) != slot ||
        by_key_.count(replacement))
        throw std::runtime_error("MoE replacement no longer owns its slot");
    // Reserve all possible simultaneous replacements before payload writes.
    by_key_.reserve(slots_.size() * 2);
    std::unordered_map<MoeCacheKey, int, MoeCacheKeyHash> detached;
    detached.emplace(replacement, slot);
    Replacement result;
    result.slot = slot;
    result.expected = expected;
    result.replacement = replacement;
    result.generation = state.generation;
    result.incoming = detached.extract(replacement);
    return result;
}

bool MoeCacheSlotBook::replacement_valid(const Replacement& change) const {
    const auto& state = checked(change.slot);
    return !change.committed && !state.pins && state.key && *state.key == change.expected &&
           state.generation == change.generation && slot_for(change.expected) == change.slot &&
           !by_key_.count(change.replacement);
}

bool MoeCacheSlotBook::commit_replace(Replacement& change) {
    if (!replacement_valid(change))
        return false;
    auto inserted = by_key_.insert(std::move(change.incoming));
    if (!inserted.inserted) {
        change.incoming = std::move(inserted.node);
        return false;
    }
    change.original = by_key_.extract(change.expected);
    auto& state = checked(change.slot);
    state.key = change.replacement;
    ++state.generation;
    state.inflight = false;
    if (state.listed)
        lru_.splice(lru_.end(), lru_, state.position);
    change.committed = true;
    return true;
}

void MoeCacheSlotBook::rollback_replace(Replacement& change) {
    auto& state = checked(change.slot);
    if (change.committed) {
        if (!state.key || state.pins || !(*state.key == change.replacement) ||
            state.generation != change.generation + 1 || slot_for(change.replacement) != change.slot)
            throw std::runtime_error("MoE replacement changed during rollback");
        change.incoming = by_key_.extract(change.replacement);
        by_key_.insert(std::move(change.original));
        state.key = change.expected;
        state.generation = change.generation;
        change.committed = false;
    } else if (!state.key || !(*state.key == change.expected) || state.generation != change.generation)
        return;
    state.inflight = false;
}

MoeCacheSlotBook::Slot& MoeCacheSlotBook::checked(int slot) {
    if (slot < 0 || slot >= capacity()) {
        throw std::out_of_range("MoE cache slot is out of range");
    }
    return slots_[static_cast<size_t>(slot)];
}

const MoeCacheSlotBook::Slot& MoeCacheSlotBook::checked(int slot) const {
    if (slot < 0 || slot >= capacity()) {
        throw std::out_of_range("MoE cache slot is out of range");
    }
    return slots_[static_cast<size_t>(slot)];
}

void MoeCacheSlotBook::erase_index(const MoeCacheKey& key, int slot) {
    const auto found = by_key_.find(key);
    if (found != by_key_.end() && found->second == slot)
        by_key_.erase(found);
}

void MoeCacheSlotBook::erase_lru(int slot) {
    Slot& state = checked(slot);
    if (!state.listed)
        return;
    lru_.erase(state.position);
    state.listed = false;
}

void MoeCacheSlotBook::append_lru(int slot) {
    lru_.push_back(slot);
    Slot& state = checked(slot);
    state.position = std::prev(lru_.end());
    state.listed = true;
}

std::unordered_map<std::string, int> plan_moe_arena_slots(int64_t budget_bytes,
                                                          const std::vector<MoeArenaDemand>& demands) {
    if (budget_bytes <= 0) {
        throw std::invalid_argument("MoE cache budget must be positive");
    }
    if (demands.empty()) {
        throw std::invalid_argument("MoE cache planner requires at least one arena");
    }

    std::unordered_set<std::string> signatures;
    std::unordered_map<std::string, int> result;
    int64_t minimum_bytes = 0;
    long double total_registered_bytes = 0.0L;
    for (const auto& demand : demands) {
        if (demand.signature.empty() || !signatures.insert(demand.signature).second) {
            throw std::invalid_argument("MoE cache arena signatures must be unique and non-empty");
        }
        if (demand.slot_bytes <= 0 || demand.minimum_slots <= 0 || demand.registered_experts < demand.minimum_slots) {
            throw std::invalid_argument("invalid MoE cache arena demand");
        }
        if (demand.slot_bytes > std::numeric_limits<int64_t>::max() / demand.minimum_slots) {
            throw std::overflow_error("MoE cache minimum byte count overflows int64");
        }
        minimum_bytes += demand.slot_bytes * static_cast<int64_t>(demand.minimum_slots);
        total_registered_bytes +=
            static_cast<long double>(demand.slot_bytes) * static_cast<long double>(demand.registered_experts);
        result.emplace(demand.signature, demand.minimum_slots);
    }
    if (minimum_bytes > budget_bytes) {
        throw std::runtime_error("MoE cache budget is below the minimum decode working set");
    }

    int64_t used_bytes = minimum_bytes;
    for (const auto& demand : demands) {
        const long double target_bytes =
            static_cast<long double>(budget_bytes) *
            (static_cast<long double>(demand.slot_bytes) * static_cast<long double>(demand.registered_experts)) /
            total_registered_bytes;
        const int target_slots =
            std::min(demand.registered_experts,
                     std::max(demand.minimum_slots, static_cast<int>(target_bytes / demand.slot_bytes)));
        const int current = result.at(demand.signature);
        const int64_t additional_bytes = static_cast<int64_t>(target_slots - current) * demand.slot_bytes;
        if (additional_bytes <= budget_bytes - used_bytes) {
            result[demand.signature] = target_slots;
            used_bytes += additional_bytes;
        }
    }

    while (true) {
        const MoeArenaDemand* best = nullptr;
        long double best_deficit = -1.0L;
        for (const auto& demand : demands) {
            const int current = result.at(demand.signature);
            if (current >= demand.registered_experts || demand.slot_bytes > budget_bytes - used_bytes) {
                continue;
            }
            const long double deficit = static_cast<long double>(demand.registered_experts - current) /
                                        static_cast<long double>(demand.registered_experts);
            if (deficit > best_deficit) {
                best = &demand;
                best_deficit = deficit;
            }
        }
        if (best == nullptr)
            break;
        ++result.at(best->signature);
        used_bytes += best->slot_bytes;
    }

    return result;
}

} // namespace tyloi

namespace tyloi::weights {
SegmentLayout::SegmentLayout(Segments& source, std::span<const std::size_t> extents, std::size_t page) {
    if (source.experts < 1 || source.fields.empty())
        throw std::invalid_argument("expert segment layer is empty");
    if (extents.size() != source.fields.size() || !page)
        throw std::invalid_argument("invalid expert segment layout geometry");
    const auto limit = std::numeric_limits<std::size_t>::max();
    const bool variable = std::any_of(source.fields.begin(), source.fields.end(), [](const Segment& field) {
        return !field.expert_offsets.empty() || !field.expert_sizes.empty();
    });
    if (variable) {
        entry_sizes_.resize(source.experts);
        payload_sizes_.resize(source.experts);
    }
    for (std::size_t i = 0; i < source.fields.size(); ++i) {
        auto& field = source.fields[i];
        const auto extent = extents[i];
        if (variable) {
            const bool mapped = !field.expert_offsets.empty() || !field.expert_sizes.empty();
            if (mapped && (field.expert_offsets.size() != std::size_t(source.experts) ||
                           field.expert_sizes.size() != std::size_t(source.experts)))
                throw std::invalid_argument("expert segment map length differs from expert count");
            if (!mapped && (!field.expert_bytes || field.offset > extent ||
                            field.expert_bytes > (extent - field.offset) / source.experts))
                throw std::invalid_argument("expert segment lies outside its tensor");
            std::vector<std::size_t> offsets(source.experts);
            std::size_t maximum = 0;
            for (int e = 0; e < source.experts; ++e) {
                const auto bytes = field.size(e);
                const auto begin = field.begin(e);
                if (!bytes || begin > extent || bytes > extent - begin || bytes > limit - page + 1)
                    throw std::invalid_argument("expert segment lies outside its tensor");
                const auto rounded = (bytes + page - 1) / page * page;
                if (rounded > limit - entry_sizes_[e] || bytes > limit - backing_)
                    throw std::overflow_error("expert segment cache extent is too large");
                offsets[e] = entry_sizes_[e];
                entry_sizes_[e] += rounded;
                payload_sizes_[e] += bytes;
                backing_ += bytes;
                maximum = std::max(maximum, bytes);
            }
            field_offsets_.push_back(std::move(offsets));
            if (!field.expert_sizes.empty())
                field.expert_bytes = maximum;
        } else {
            if (!field.expert_bytes || field.offset > extent ||
                field.expert_bytes > (extent - field.offset) / source.experts || field.expert_bytes > limit - page + 1)
                throw std::invalid_argument("expert segment lies outside its tensor");
            const auto rounded = (field.expert_bytes + page - 1) / page * page;
            if (rounded > limit - entry_bytes_ || field.expert_bytes > (limit - backing_) / source.experts)
                throw std::overflow_error("expert segment cache extent is too large");
            offsets_.push_back(entry_bytes_);
            entry_bytes_ += rounded;
            payload_bytes_ += field.expert_bytes;
            backing_ += field.expert_bytes * source.experts;
        }
    }
    layer_bytes_ = static_cast<long double>(entry_bytes_) * source.experts;
    if (variable) {
        entry_bytes_ = *std::max_element(entry_sizes_.begin(), entry_sizes_.end());
        payload_bytes_ = *std::max_element(payload_sizes_.begin(), payload_sizes_.end());
        layer_bytes_ = 0;
        for (const auto bytes : entry_sizes_)
            layer_bytes_ += bytes;
    }
}

} // namespace tyloi::weights

namespace tyloi::engine {
RouteHistory::RouteHistory(const std::vector<Bundle>& layout, HeatMode mode, float retention)
    : mode_(mode), retention_(retention) {
    const auto mode_value = static_cast<int>(mode);
    if (mode_value < static_cast<int>(HeatMode::count) || mode_value > static_cast<int>(HeatMode::executed) ||
        !std::isfinite(retention) || retention < 0 || retention > 1)
        throw std::invalid_argument("invalid expert heat policy");
    histories_.reserve(layout.size());
    for (const auto& bundle : layout)
        add_bundle(bundle);
}

void RouteHistory::add_bundle(Bundle bundle) {
    if (bundle.experts <= 0)
        throw std::invalid_argument("invalid expert history layout");
    History history{};
    history.verified = bundle.verified;
    history.heat.resize(bundle.experts);
    history.observations.resize(bundle.experts);
    history.seen.resize((std::size_t(bundle.experts) + 63) / 64);
    histories_.push_back(std::move(history));
}

void RouteHistory::begin(int rows) {
    if (rows < 1 || rows > max_speculative_rows)
        throw std::invalid_argument("speculative route row count is out of range");
    if (pending_rows_)
        throw std::logic_error("speculative routes already pending");
    for (auto& history : histories_) {
        history.ids.clear();
        history.rows = 0;
        history.routes = 0;
        history.published.clear();
        history.learning.clear();
    }
    pending_rows_ = rows;
}

void RouteHistory::observe(std::size_t bundle, std::span<const int32_t> ids, int rows, bool independent_sequences,
                           int row_offset, int row_total, bool learning) {
    auto& history = histories_.at(bundle);
    const bool deferred = pending() && history.verified;
    if (deferred && (independent_sequences || rows < 1 || rows > pending_rows_ || ids.size() % std::size_t(rows)))
        throw std::logic_error("speculative routes do not describe one aligned sequence");
    validate_experts(history, ids);
    if (deferred) {
        if (row_total == 0)
            row_total = pending_rows_;
        if (row_offset < 0 || row_total != pending_rows_ || row_offset > row_total || rows > row_total - row_offset)
            throw std::logic_error("speculative route row coordinates are not aligned");
        const auto routes = ids.size() / std::size_t(rows);
        if (routes == 0 || routes > std::size_t(std::numeric_limits<int>::max()))
            throw std::logic_error("speculative route width is out of range");
        if (!history.rows) {
            history.rows = row_total;
            history.routes = static_cast<int>(routes);
            history.ids.assign(std::size_t(row_total) * routes, -1);
            history.published.assign(std::size_t(row_total), std::uint8_t(0));
            history.learning.assign(std::size_t(row_total), std::uint8_t(0));
        } else if (history.rows != row_total || history.routes != static_cast<int>(routes)) {
            throw std::logic_error("speculative route publication geometry changed");
        }
        std::copy(ids.begin(), ids.end(), history.ids.begin() + std::size_t(row_offset) * routes);
        std::fill(history.published.begin() + row_offset, history.published.begin() + row_offset + rows,
                  std::uint8_t(1));
        std::fill(history.learning.begin() + row_offset, history.learning.begin() + row_offset + rows,
                  std::uint8_t(learning));
    } else if (learning) {
        for (const auto expert : ids)
            history.observations[expert] += 1.0f;
        observed_ += ids.size();
    }
}

std::span<const RouteHistory::Route> RouteHistory::selected(std::span<const std::uint8_t> keep) {
    validate_keep(keep);
    selected_.clear();
    for (int row = 0; row < pending_rows_; ++row) {
        if (!keep[row])
            continue;
        for (std::size_t bundle = 0; bundle < histories_.size(); ++bundle) {
            const auto& history = histories_[bundle];
            if (row >= history.rows || !history.published[row] || !history.learning[row])
                continue;
            for (int route = 0; route < history.routes; ++route)
                selected_.push_back({bundle, history.ids[std::size_t(row) * history.routes + route]});
        }
    }
    return selected_;
}

RouteHistory::Accepted RouteHistory::commit(std::span<const std::uint8_t> keep, bool executed, bool learning) {
    validate_keep(keep);
    Accepted result;
    if (!pending())
        return result;
    const bool accepted = std::any_of(keep.begin(), keep.end(), [](std::uint8_t value) { return value != 0; });
    const bool all_rows = accepted && executed && mode_ == HeatMode::executed;
    const bool unique = mode_ == HeatMode::unique || mode_ == HeatMode::normalized;
    for (auto& history : histories_) {
        if (!history.rows)
            continue;
        std::size_t count = 0, committed = 0;
        if (unique)
            std::fill(history.seen.begin(), history.seen.end(), std::uint64_t(0));
        std::size_t distinct = 0;
        for (int row = 0; row < pending_rows_; ++row) {
            if (row >= history.rows || !history.published[std::size_t(row)])
                continue;
            if (keep[std::size_t(row)])
                committed += std::size_t(history.routes);
            if (!learning || !history.learning[std::size_t(row)] || (!all_rows && !keep[std::size_t(row)]))
                continue;
            for (int route = 0; route < history.routes; ++route) {
                const auto expert = unsigned(history.ids[std::size_t(row) * history.routes + route]);
                ++count;
                if (unique) {
                    auto& word = history.seen[expert / 64];
                    const auto bit = std::uint64_t(1) << (expert % 64);
                    if (word & bit)
                        continue;
                    word |= bit;
                }
                ++distinct;
                if (!unique)
                    history.observations[expert] += 1.0f;
            }
        }
        // Preserve total token heat while valuing each saved transfer equally.
        const float weight = mode_ == HeatMode::normalized && distinct ? float(count) / float(distinct) : 1.0f;
        for (int row = 0; unique && row < pending_rows_; ++row) {
            if (row >= history.rows || !history.published[std::size_t(row)] || !learning ||
                !history.learning[std::size_t(row)] || (!all_rows && !keep[std::size_t(row)]))
                continue;
            for (int route = 0; route < history.routes; ++route) {
                const auto expert = unsigned(history.ids[std::size_t(row) * history.routes + route]);
                if (unique) {
                    auto& word = history.seen[expert / 64];
                    const auto bit = std::uint64_t(1) << (expert % 64);
                    if (!(word & bit))
                        continue;
                    word &= ~bit;
                }
                history.observations[expert] += weight;
            }
        }
        result.routes += committed;
        result.heat_routes += distinct;
        discarded_ += std::size_t(std::count(history.published.begin(), history.published.end(), std::uint8_t(1))) *
                          history.routes -
                      committed;
        observed_ += count;
    }
    committed_ += result.routes;
    heat_routes_ += result.heat_routes;
    ++windows_;
    pending_rows_ = 0;
    return result;
}

void RouteHistory::discard() noexcept {
    if (!pending())
        return;
    for (auto& history : histories_) {
        discarded_ += std::size_t(std::count(history.published.begin(), history.published.end(), std::uint8_t(1))) *
                      history.routes;
        history.ids.clear();
        history.rows = 0;
        history.routes = 0;
        history.published.clear();
        history.learning.clear();
    }
    ++cancels_;
    pending_rows_ = 0;
}

void RouteHistory::prefill(std::size_t bundle, std::span<const int32_t> ids, int rows, int routes) {
    auto& history = histories_.at(bundle);
    if (rows < 1 || routes < 1 || ids.size() != std::size_t(rows) * routes)
        throw std::invalid_argument("invalid prefill route geometry");
    validate_experts(history, ids);
    prefill_values(history.heat, ids, rows);
    std::fill(history.observations.begin(), history.observations.end(), 0.0f);
    history.prefill_reset = false;
}

void RouteHistory::seed(std::size_t bundle, std::span<const float> heat) {
    auto& history = histories_.at(bundle);
    if (heat.size() != history.heat.size())
        throw std::invalid_argument("invalid expert profile geometry");
    std::copy(heat.begin(), heat.end(), history.heat.begin());
}

void RouteHistory::prefill_counts(std::size_t bundle, std::span<const int32_t> counts, int rows, int routes,
                                  std::span<const float> recent, bool seed_decode) {
    auto& history = histories_.at(bundle);
    validate_prefill_counts(history, counts, rows, routes, recent);
    set_prefill_heat(history, counts, rows, recent, seed_decode);
    history.accepted_prefill.clear();
}

void RouteHistory::accept_prefill_counts(std::size_t bundle, std::span<const int32_t> counts, int rows, int routes,
                                         std::span<const float> recent, bool seed_decode) {
    auto& history = histories_.at(bundle);
    validate_prefill_counts(history, counts, rows, routes, recent);
    auto& accepted = history.accepted_prefill;
    if (rows > std::numeric_limits<int>::max() - accepted.rows)
        throw std::overflow_error("accepted prefill route row count overflows");
    if (!accepted.rows) {
        accepted.counts.resize(counts.size());
        accepted.recent.resize(counts.size());
        accepted.seed_decode = seed_decode;
    }
    // Freeze the mode for this boundary. A later request cannot clear a
    // sibling's accepted prompt if the decode history became warm.
    if (!accepted.seed_decode)
        history.refill.reserve(counts.size());
    accepted.rows += rows;
    for (std::size_t expert = 0; expert < counts.size(); ++expert) {
        accepted.counts[expert] += std::uint64_t(counts[expert]);
        if (!recent.empty())
            accepted.recent[expert] += recent[expert];
    }
    set_prefill_heat(history, std::span<const std::uint64_t>{accepted.counts}, accepted.rows, accepted.recent,
                     accepted.seed_decode);
}

void RouteHistory::stage_prefill(std::size_t bundle, std::span<const int32_t> ids, int rows) {
    auto& history = histories_.at(bundle);
    if (rows < 1 || ids.empty() || ids.size() % std::size_t(rows))
        throw std::invalid_argument("invalid prefill route geometry");
    validate_experts(history, ids);
    prefill_values(history.observations, ids, rows);
    history.prefill_reset = true;
    observed_ += ids.size();
}

void RouteHistory::flush() {
    for (auto& history : histories_) {
        if (history.prefill_reset) {
            std::fill(history.heat.begin(), history.heat.end(), 0.0f);
            history.prefill_reset = false;
        }
        for (std::size_t expert = 0; expert < history.heat.size(); ++expert) {
            history.heat[expert] += history.observations[expert];
            history.observations[expert] = 0;
        }
    }
}

void RouteHistory::decay(float retention) {
    for (auto& history : histories_)
        for (float& heat : history.heat)
            heat *= retention;
}

float RouteHistory::total_heat(std::size_t bundle, int expert) const {
    const auto& history = histories_.at(bundle);
    return history.heat.at(std::size_t(expert)) + history.observations.at(std::size_t(expert));
}

float RouteHistory::refill_heat(std::size_t bundle, int expert) const {
    const auto& scores = histories_.at(bundle).refill;
    return total_heat(bundle, expert) + (scores.empty() ? 0.f : scores.at(std::size_t(expert)));
}

void RouteHistory::clear_refill_heat(std::size_t bundle) {
    auto& history = histories_.at(bundle);
    history.refill.clear();
    history.refill_margin = 0.f;
    history.accepted_prefill.clear();
}

RouteHistory::Stats RouteHistory::stats() const noexcept {
    return {observed_.load(),  windows_.load(), committed_.load(),
            discarded_.load(), cancels_.load(), heat_routes_.load()};
}

void RouteHistory::validate_prefill_counts(const History& history, std::span<const int32_t> counts, int rows,
                                           int routes, std::span<const float> recent) {
    if (rows < 1 || routes < 1 || counts.size() != history.heat.size() ||
        (!recent.empty() && recent.size() != counts.size()))
        throw std::invalid_argument("invalid prefill route geometry");
    const auto expected = std::uint64_t(rows) * std::uint64_t(routes);
    std::uint64_t total = 0;
    for (const auto count : counts) {
        if (count < 0 || std::uint64_t(count) > expected - total)
            throw std::invalid_argument("invalid prefill route counts");
        total += std::uint64_t(count);
    }
    if (total != expected)
        throw std::invalid_argument("invalid prefill route counts");
}

void RouteHistory::prefill_values(std::vector<float>& values, std::span<const int32_t> ids, int rows) {
    std::vector<std::uint64_t> counts(values.size());
    for (const auto expert : ids)
        ++counts[std::size_t(expert)];
    for (std::size_t expert = 0; expert < counts.size(); ++expert)
        values[expert] = expert_prefill_usage(counts[expert], std::size_t(rows));
}

void RouteHistory::validate_experts(const History& history, std::span<const int32_t> ids) {
    for (const auto expert : ids)
        if (unsigned(expert) >= history.heat.size())
            throw std::out_of_range("expert route is out of range");
}

void RouteHistory::validate_keep(std::span<const std::uint8_t> keep) const {
    if (!pending()) {
        if (!keep.empty())
            throw std::invalid_argument("speculative route mask has no pending window");
        return;
    }
    if (keep.size() != std::size_t(pending_rows_))
        throw std::invalid_argument("speculative route mask row count is out of range");
    if (std::any_of(keep.begin(), keep.end(), [](std::uint8_t value) { return value > 1; }))
        throw std::invalid_argument("speculative route mask contains a non-binary row");
    for (const auto& history : histories_)
        if (history.rows)
            for (std::size_t row = std::size_t(history.rows); row < keep.size(); ++row)
                if (keep[row])
                    throw std::logic_error("speculative route publication lost row alignment");
    for (const auto& history : histories_)
        if (history.rows && !history.published.empty())
            for (std::size_t row = 0; row < keep.size(); ++row)
                if (keep[row] && !history.published[row])
                    throw std::logic_error("speculative route publication lost row alignment");
}

} // namespace tyloi::engine

namespace tyloi::weights {
PrefillRouteJournal::PrefillRouteJournal(std::span<const int> request_rows) {
    for (const auto rows : request_rows) {
        if (rows <= 0 || rows > std::numeric_limits<int>::max() - offsets_.back())
            throw std::invalid_argument("invalid prefill route row count");
        offsets_.push_back(offsets_.back() + rows);
    }
}

void PrefillRouteJournal::displace(int device, std::uint64_t key) noexcept {
    if (empty())
        return;
    try {
        displacements_.devices[device].insert(key);
    } catch (const std::bad_alloc&) { /* Ordinary displacement tracking still applies. */
    }
}

void PrefillRouteJournal::inherit_displacements(PrefillRouteJournal& preceding) noexcept {
    if (empty())
        return;
    try {
        auto displaced = preceding.take_displacements();
        for (auto& [device, images] : displaced.devices)
            displacements_.devices[device].merge(images);
    } catch (const std::bad_alloc&) { /* Ordinary displacement tracking still applies. */
    }
}

void PrefillRouteJournal::observe(std::size_t bundle, std::size_t experts, std::span<const std::int32_t> ids, int rows,
                                  int offset, int total, std::int64_t visit, std::int64_t visits) {
    if (empty())
        return;
    if (samples_.size() <= bundle)
        samples_.resize(bundle + 1);
    auto& sample = samples_[bundle];
    if (sample.invalid)
        return;
    const auto expected = offsets_.back();
    const auto width = rows > 0 ? ids.size() / std::size_t(rows) : 0;
    constexpr auto max_count = std::numeric_limits<std::int32_t>::max();
    if (!experts || total != expected || !width || ids.size() % std::size_t(rows) || visit < 0 || visit >= visits ||
        std::uint64_t(visits) > std::uint64_t(max_count / expected) / width ||
        (sample.width &&
         (width != sample.width || std::size_t(visits) != sample.covered.size() || experts != sample.experts))) {
        sample.invalid = true;
        return;
    }
    if (!sample.width) {
        sample.width = width;
        sample.experts = experts;
        sample.covered.resize(std::size_t(visits));
    }
    auto& covered = sample.covered[std::size_t(visit)];
    if (offset != covered || rows > expected - covered) {
        sample.invalid = true;
        return;
    }
    if (sample.counts.empty()) {
        if (experts > sample.counts.max_size() / (offsets_.size() - 1))
            throw std::overflow_error("prefill route count storage overflows");
        sample.counts.resize((offsets_.size() - 1) * experts);
        sample.recent.resize(sample.counts.size());
    }
    static const auto tail = [] {
        std::vector<float> weights;
        const auto decay = engine::expert_usage_decay(1);
        for (float weight = 1.f; weight >= .01f; weight *= decay)
            weights.push_back(weight);
        return weights;
    }();
    const auto end = offset + rows;
    auto request = std::size_t(std::upper_bound(offsets_.begin(), offsets_.end(), offset) - offsets_.begin() - 1);
    for (auto row = offset; row < end; ++request) {
        const auto request_end = offsets_[request + 1];
        const auto next = std::min(end, request_end);
        for (const auto id : ids.subspan(std::size_t(row - offset) * width, std::size_t(next - row) * width)) {
            if (id < 0 || std::size_t(id) >= experts)
                throw std::out_of_range("invalid prefill route expert ID");
            ++sample.counts[request * experts + std::size_t(id)];
        }
        for (auto recent = std::max(row, request_end - static_cast<int>(tail.size())); recent < next; ++recent) {
            const auto weight = tail[std::size_t(request_end - 1 - recent)];
            for (const auto id : ids.subspan(std::size_t(recent - offset) * width, width))
                sample.recent[request * experts + std::size_t(id)] += weight;
        }
        row = next;
    }
    covered = end;
}

PrefillRouteJournal::RefillHeat PrefillRouteJournal::refill_heat(std::size_t bundle, bool include_tail) const {
    if (bundle >= samples_.size() || !complete(samples_[bundle]))
        return {};
    const auto& sample = samples_[bundle];
    const auto rows = std::size_t(offsets_.back());
    RefillHeat heat{std::vector<float>(sample.experts),
                    engine::expert_replacement_margin * engine::expert_prefill_usage(1, rows)};
    for (std::size_t expert = 0; expert < sample.experts; ++expert) {
        std::uint64_t count = 0;
        float recent = 0.f;
        for (std::size_t index = expert; index < sample.counts.size(); index += sample.experts) {
            count += sample.counts[index];
            if (include_tail)
                recent += sample.recent[index];
        }
        heat.scores[expert] = engine::expert_prefill_usage(count, rows) + recent;
    }
    return heat;
}

bool PrefillRouteJournal::commit(engine::RouteHistory& history, std::span<const std::uint8_t> accepted,
                                 bool seed_decode) {
    if (empty())
        return false;
    if (accepted.size() != offsets_.size() - 1)
        throw std::invalid_argument("prefill acceptance count differs from its requests");
    int rows = 0;
    for (std::size_t i = 0; i < accepted.size(); ++i)
        if (accepted[i])
            rows += offsets_[i + 1] - offsets_[i];
    if (!rows)
        return false;
    const auto first = std::size_t(
        std::find_if(accepted.begin(), accepted.end(), [](std::uint8_t keep) { return keep != 0; }) - accepted.begin());
    if (!displacements_.devices.empty())
        displacements_.bundles.resize(samples_.size());
    bool published = false;
    for (std::size_t bundle = 0; bundle < samples_.size(); ++bundle) {
        auto& sample = samples_[bundle];
        if (!complete(sample))
            continue;
        const auto total = std::span(sample.counts).subspan(first * sample.experts, sample.experts);
        auto recent = std::span(sample.recent).subspan(first * sample.experts, sample.experts);
        for (std::size_t request = first + 1; request < accepted.size(); ++request) {
            if (!accepted[request])
                continue;
            const auto* selected = sample.counts.data() + request * sample.experts;
            for (std::size_t expert = 0; expert < sample.experts; ++expert)
                total[expert] += selected[expert];
            const auto* selected_tail = sample.recent.data() + request * sample.experts;
            for (std::size_t expert = 0; expert < sample.experts; ++expert)
                recent[expert] += selected_tail[expert];
        }
        history.accept_prefill_counts(bundle, total, rows, static_cast<int>(sample.width * sample.covered.size()),
                                      recent, seed_decode);
        if (!displacements_.bundles.empty())
            displacements_.bundles[bundle] = true;
        published = true;
    }
    return published;
}

bool PrefillRouteJournal::complete(const Sample& sample) const noexcept {
    return !sample.invalid && !sample.covered.empty() &&
           std::all_of(sample.covered.begin(), sample.covered.end(),
                       [this](int covered) { return covered == offsets_.back(); });
}

std::optional<ExpertRetentionIndex::ImageLocation> ExpertRetentionIndex::find(std::uint64_t image) const noexcept {
    const auto source = image >> 32;
    if (source >= ranges_.size())
        return std::nullopt;
    const auto& range = ranges_[source];
    const auto expert = std::uint32_t(image);
    return expert < range.count ? std::optional{ImageLocation{range.first + expert, range.role}} : std::nullopt;
}

bool ExpertRetentionIndex::contains(std::uint64_t image, std::span<const ExpertRetention> experts) const noexcept {
    const auto index = find(image);
    return index && experts[index->expert].retained;
}

void select_expert_retention(std::span<ExpertRetention> items, std::size_t budget, bool rebuild) {
    const auto hotter = [](const ExpertRetention* a, const ExpertRetention* b) {
        return a->heat != b->heat ? a->heat > b->heat : std::tie(a->key, a->device) < std::tie(b->key, b->device);
    };
    std::size_t used = 0, candidate_count = 0, victim_count = 0, minimum_bytes = SIZE_MAX;
    const ExpertRetention* hottest = nullptr;
    const ExpertRetention* coldest = nullptr;
    for (auto& item : items) {
        // A route may be observed while every role is fixed outside VRAM.
        if (!item.bytes) {
            item.retained = false;
            continue;
        }
        if (item.retained) {
            if (item.bytes > budget - used)
                rebuild = true;
            else
                used += item.bytes;
            ++victim_count;
            if (!coldest || item.heat < coldest->heat)
                coldest = &item;
        } else if (item.heat >= engine::expert_min_admission_heat) {
            ++candidate_count;
            minimum_bytes = std::min(minimum_bytes, item.bytes);
            if (!hottest || item.heat > hottest->heat)
                hottest = &item;
        }
    }

    // A stable placement needs no sorted candidate or victim storage. With
    // nonnegative heat, every larger eviction costs at least the coldest one.
    if (!rebuild &&
        (!hottest ||
         (budget - used < minimum_bytes &&
          (!coldest || (coldest->heat >= 0 && hottest->heat < coldest->heat + engine::expert_replacement_margin)))))
        return;

    std::vector<ExpertRetention*> candidates, victims;
    if (rebuild) {
        candidates.reserve(items.size());
        for (auto& item : items) {
            if (item.bytes && item.heat >= engine::expert_replacement_margin)
                candidates.push_back(&item);
            else
                item.retained = false;
        }
        std::stable_sort(candidates.begin(), candidates.end(), hotter);
        used = 0;
        for (auto* item : candidates) {
            item->retained = item->bytes <= budget - used;
            if (item->retained)
                used += item->bytes;
        }
        return;
    }

    candidates.reserve(candidate_count);
    victims.reserve(victim_count);
    for (auto& item : items) {
        if (!item.bytes)
            continue;
        if (item.retained)
            victims.push_back(&item);
        else if (item.heat >= engine::expert_min_admission_heat)
            candidates.push_back(&item);
    }

    // Extract candidates only as needed. Index order preserves stable ties.
    const auto cooler = [&](const auto* a, const auto* b) {
        if (hotter(a, b))
            return false;
        if (hotter(b, a))
            return true;
        return a > b;
    };
    std::make_heap(candidates.begin(), candidates.end(), cooler);
    const auto warmer = [&](const auto* a, const auto* b) {
        if (hotter(a, b))
            return true;
        if (hotter(b, a))
            return false;
        return a > b;
    };
    std::make_heap(victims.begin(), victims.end(), warmer);
    // Only rank victims needed to free room for the current candidates. Keep
    // the visited prefix so a rejected candidate leaves the same next victim.
    std::vector<ExpertRetention*> ordered;
    std::size_t first = 0, admitted = 0;
    while (!candidates.empty() && admitted < engine::expert_replacements_per_window) {
        const auto* coldest = first < ordered.size() ? ordered[first] : victims.empty() ? nullptr : victims.front();
        // If every remaining candidate needs a victim and cannot pay even
        // the coldest nonnegative heat, later candidates cannot be admitted.
        if (budget - used < minimum_bytes &&
            (!coldest ||
             (coldest->heat >= 0 && candidates.front()->heat < coldest->heat + engine::expert_replacement_margin)))
            break;
        std::pop_heap(candidates.begin(), candidates.end(), cooler);
        auto* candidate = candidates.back();
        candidates.pop_back();
        std::size_t available = budget - used, end = first;
        float heat = 0;
        while (available < candidate->bytes) {
            if (end == ordered.size()) {
                if (victims.empty())
                    break;
                std::pop_heap(victims.begin(), victims.end(), warmer);
                ordered.push_back(victims.back());
                victims.pop_back();
            }
            const auto* victim = ordered[end++];
            heat += victim->heat;
            available += victim->bytes;
        }
        if (available < candidate->bytes || candidate->heat < heat + engine::expert_replacement_margin)
            continue;
        while (first < end) {
            ordered[first]->retained = false;
            used -= ordered[first++]->bytes;
        }
        candidate->retained = true;
        used += candidate->bytes;
        assert(used <= budget);
        ++admitted;
    }
}

void RoutedDisplacements::finish_prefill(PrefillRouteJournal& journal) noexcept {
    auto next = journal.take_displacements();
    if (prompt_.devices.empty()) {
        prompt_ = std::move(next);
        return;
    }
    try {
        prompt_.devices.merge(next.devices);
        for (auto& [device, images] : next.devices)
            prompt_.devices.at(device).merge(images);
        if (prompt_.bundles.size() < next.bundles.size())
            prompt_.bundles.resize(next.bundles.size());
        for (std::size_t bundle = 0; bundle < next.bundles.size(); ++bundle)
            prompt_.bundles[bundle] |= next.bundles[bundle];
    } catch (const std::bad_alloc&) { /* Ordinary displacement tracking still applies. */
    }
}

const RoutedDisplacements::Images* RoutedDisplacements::prompt_images(int device) const {
    const auto found = prompt_.devices.find(device);
    return found == prompt_.devices.end() ? nullptr : &found->second;
}

void RoutedDisplacements::retire_prompt(int device) {
    prompt_.devices.erase(device);
    if (prompt_.devices.empty())
        prompt_.bundles.clear();
}

void RoutedDisplacements::consume(int device, std::span<const std::uint64_t> images) {
    const auto placement = devices_.find(device);
    if (placement == devices_.end())
        return;
    for (auto key : images)
        placement->second.displaced.erase(key);
}

void RoutedDisplacements::register_banks(int device, std::span<const std::uint64_t> banks) {
    if (banks.size() < 2)
        return;
    if (banks.size() > 3)
        throw std::invalid_argument("too many routed slot projections");
    auto& placement = devices_[device];
    for (const auto source : banks)
        if (source && placement.by_bank.contains(source))
            return;
    const auto group = placement.groups.size();
    auto& members = placement.groups.emplace_back();
    std::size_t count = 0;
    for (const auto source : banks) {
        if (!source || !placement.by_bank.try_emplace(source, group).second)
            continue;
        members[count++] = source;
    }
}

std::array<std::uint64_t, 3> RoutedDisplacements::members(int device, std::uint64_t image) const {
    if (const auto placement = devices_.find(device); placement != devices_.end()) {
        const auto group = placement->second.by_bank.find(image >> 32);
        if (group != placement->second.by_bank.end()) {
            auto keys = placement->second.groups[group->second];
            for (auto& source : keys)
                if (source)
                    source = (source << 32) | std::uint32_t(image);
            return keys;
        }
    }
    return {image, 0, 0};
}

void RoutedDisplacements::record(int device, std::uint64_t image) noexcept {
    try {
        devices_[device].displaced.insert(image);
    } catch (const std::bad_alloc&) { /* Retire storage even under host pressure. */
    }
}

} // namespace tyloi::weights
