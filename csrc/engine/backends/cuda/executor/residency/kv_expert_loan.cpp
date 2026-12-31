#include "engine/backends/cuda/executor/residency/kv_expert_loan.h"

namespace tyloi::cuda {
void KvExpertLoan::set_reuse_priority(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (reuse_priority_ == enabled)
        return;
    reuse_priority_ = enabled;
    reuse_pages_ = 0;
    reuse_heads_ = {};
    reuse_tails_ = {};
    for (auto* entries : {&lru_, &retired_})
        for (auto& entry : *entries) {
            entry.reused = false;
            entry.reuse_linked = false;
            entry.reuse_prev = entry.reuse_next = nullptr;
            if (entry.published)
                notify_projection(entry, true, true);
        }
    if (enabled)
        rebuild_reuse_queues();
}

KvExpertLoan::ReuseStats KvExpertLoan::reuse_stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto result = reuse_stats_;
    result.protected_pages = reuse_pages_;
    result.capacity_pages = reuse_capacity_pages_;
    result.protected_limit_pages = reuse_capacity_pages_ / 2;
    result.enabled = reuse_priority_;
    return result;
}

KvExpertLoan::ExchangeReadGuard KvExpertLoan::retain_exchange_reads(bool all, std::size_t reserve) {
    std::lock_guard<std::mutex> lock(mutex_);
    ExchangeReadGuard guard(this, all, reserve);
    ++exchange_readers_;
    exchange_freezes_ += all;
    return guard;
}

void KvExpertLoan::begin_speculative(int rows) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (speculative_rows_)
        throw std::logic_error("nested KV expert speculation");
    if (rows < 1 || rows > tyloi::weights::RouteHistory::max_speculative_rows)
        throw std::invalid_argument("invalid KV expert speculative rows");
    speculative_keys_.clear();
    packet_sources_ = {};
    packet_sources_valid_ = false;
    packet_masks_.clear();
    try {
        speculative_keys_.reserve(std::max(speculative_keys_.capacity(), lru_.size() + 64));
    } catch (const std::bad_alloc&) {
        ++speculative_stats_.disabled;
        return;
    }
    if (++speculative_epoch_ == 0) {
        for (auto* entries : {&lru_, &retired_})
            for (auto& entry : *entries)
                entry.epoch = 0;
        speculative_epoch_ = 1;
    }
    // Assign the current order once. Ordinary cache use needs no timestamp
    // maintenance; speculative execution keeps the original live LRU.
    access_order_ = 0;
    for (auto it = lru_.rbegin(); it != lru_.rend(); ++it)
        it->order = ++access_order_;
    speculative_rows_ = rows;
}

void KvExpertLoan::commit_speculative(std::span<const std::uint8_t> keep) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!speculative_rows_)
        return;
    finish_speculative(keep, false);
}

void KvExpertLoan::discard_speculative() noexcept {
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        if (speculative_rows_)
            finish_speculative({}, true);
    } catch (...) {
    }
}

std::size_t KvExpertLoan::add(tensor::DenseTensor owner, int64_t capacity, std::size_t row_bytes, bool prefix,
                              int64_t ratio, bool manual, bool external) {
    std::lock_guard<std::mutex> lock(mutex_);
    Region region;
    region.owner = std::move(owner);
    region.capacity = capacity;
    region.row_bytes = row_bytes;
    region.prefix = prefix;
    region.ratio = ratio;
    region.manual_live = manual ? 0 : -1;
    region.external = external;
    region.end = region.owner.nbytes() / page;
    region.largest_free = region.end;
    if (region.end)
        region.free[0] = region.end;
    std::size_t index = 0;
    while (index < regions_.size() && regions_[index].owner.defined())
        ++index;
    if (index == regions_.size())
        regions_.push_back(std::move(region));
    else
        regions_[index] = std::move(region);
    update_bounds();
    initialized_.record(current_stream().stream());
    initialization_waited_ = false;
    return index;
}

void KvExpertLoan::remove(std::size_t region) {
    std::unique_lock<std::mutex> lock(mutex_);
    exchange_finished_.wait(lock, [&] { return !exchange_readers_; });
    auto& r = regions_.at(region);
    for (auto* entries : {&lru_, &retired_})
        for (auto it = entries->begin(); it != entries->end();) {
            if (it->region == region) {
                auto old = it++;
                erase(old);
            } else
                ++it;
        }
    if (copy_stream_)
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(current_stream().stream()));
    r = Region{};
    update_bounds();
}

void KvExpertLoan::ensure(int64_t tokens) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (tokens <= high_water_)
        return;
    high_water_ = tokens;
    if (exchange_readers_ && std::any_of(regions_.begin(), regions_.end(), [&](const Region& r) {
            return r.owner.defined() && bounds(r, tokens) != std::pair{r.begin, r.end};
        }))
        exchange_finished_.wait(lock, [&] { return !exchange_readers_; });
    // Most token appends stay inside the same 64 KiB protection pages.
    // Only changed page boundaries can invalidate a cached expert.
    if (update_bounds())
        revoke();
}

void KvExpertLoan::protect(std::size_t region, int64_t rows) {
    std::unique_lock<std::mutex> lock(mutex_);
    auto& r = regions_.at(region);
    if (rows <= r.manual_live)
        return;
    if (exchange_readers_ && bounds(r, high_water_, rows) != std::pair{r.begin, r.end})
        exchange_finished_.wait(lock, [&] { return !exchange_readers_; });
    r.manual_live = rows;
    if (update_bounds())
        revoke();
}

void KvExpertLoan::next_packet() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (++packet_ == 0) {
        for (auto& e : lru_) {
            e.packet = 0;
            e.forecast_packet = 0;
            e.last_use_packet = 0;
        }
        packet_ = 1;
    }
    // The next route publication fences readers of the previous packet,
    // exactly as for ordinary LRU eviction. Retirement itself never frees
    // an address that an already submitted graph can still be reading.
    if (!exchange_freezes_)
        for (auto it = retired_.begin(); it != retired_.end();) {
            if (it->exchange_pins) {
                ++it;
                continue;
            }
            retired_bytes_ += it->bytes;
            auto old = it++;
            erase(old);
        }
    // The previous route's consumers have finished before this boundary.
    // Publish only now: an allocated projection may still have DMA pending
    // during its first use and must not enter the next prepare's hot set.
    for (const auto& key : pending_publications_)
        if (auto found = entries_.find(key); found != entries_.end()) {
            auto& entry = *found->second;
            if (!entry.retired && !entry.published) {
                entry.published = true;
                notify_projection(entry, true);
            }
        }
    pending_publications_.clear();
}

std::size_t KvExpertLoan::protect_packet_fields(const std::vector<Key>& keys, bool forecast) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::size_t protected_fields = 0;
    for (const auto& key : keys)
        if (auto found = entries_.find(key); found != entries_.end()) {
            found->second->packet = packet_;
            if (forecast)
                found->second->forecast_packet = packet_;
            ++protected_fields;
        }
    return protected_fields;
}

void KvExpertLoan::observe_projections(int64_t source, ProjectionObserver observer, std::shared_ptr<void> owner,
                                       bool reuse_only) {
    if (!observer)
        throw std::invalid_argument("empty KV projection observer");
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& entry : lru_)
        if (entry.key[0] == source && entry.projection && entry.published)
            observer(entry.key[1], !reuse_only || entry.reused ? pointer(entry) : nullptr, entry.projection->offsets);
    auto& observers = observers_[source];
    std::erase_if(observers, [](const auto& value) { return value.managed && value.owner.expired(); });
    observers.push_back({std::move(observer), owner, bool(owner), reuse_only});
}

const void* KvExpertLoan::pin_existing_projection(int64_t source, int64_t expert, const std::vector<int64_t>& sizes,
                                                  std::array<std::size_t, 8>& offsets, std::size_t& logical_bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = entries_.find({source, expert, -1});
    if (found == entries_.end())
        return nullptr;
    auto it = found->second;
    if (!it->projection || sizes.size() != std::size_t(it->projection->fields))
        throw std::logic_error("KV existing projection field count changed");
    for (std::size_t f = 0; f < sizes.size(); ++f)
        if (sizes[f] < 0 || std::size_t(sizes[f]) != it->projection->bytes[f])
            throw std::logic_error("KV existing projection field geometry changed");
    if (it->retired)
        pending_publications_.push_back(it->key);
    note_access(*it, it->retired);
    lru_.splice(lru_.begin(), it->retired ? retired_ : lru_, it);
    it->retired = false;
    it->packet = packet_;
    if (reuse_priority_)
        reuse_touch(*it);
    offsets = it->projection->offsets;
    logical_bytes = it->projection->logical_bytes;
    hits_ += logical_bytes;
    return pointer(*it);
}

const void* KvExpertLoan::pin_projection(int64_t source, int64_t expert, const std::vector<int64_t>& sizes,
                                         cudaStream_t stream, bool& hit, const ProjectionFill& populate) {
    if (sizes.empty() || sizes.size() > 8 || !populate)
        throw std::invalid_argument("invalid KV projection layout");
    ProjectionLayout layout;
    layout.fields = int(sizes.size());
    std::size_t total = 0;
    for (std::size_t f = 0; f < sizes.size(); ++f) {
        if (sizes[f] < 0 || total > std::numeric_limits<std::size_t>::max() - 15)
            throw std::overflow_error("KV projection field size overflow");
        total = (total + 15) & ~std::size_t(15);
        layout.offsets[f] = total;
        layout.bytes[f] = std::size_t(sizes[f]);
        if (layout.bytes[f] > std::numeric_limits<std::size_t>::max() - total)
            throw std::overflow_error("KV projection payload overflow");
        total += layout.bytes[f];
        layout.logical_bytes += layout.bytes[f];
    }
    std::lock_guard<std::mutex> lock(mutex_);
    return pin_locked({source, expert, -1}, nullptr, total, stream, hit, nullptr, {}, &layout, populate);
}

void KvExpertLoan::retire_expert(int64_t source, int64_t expert, int fields) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (int f = -1; f < fields; ++f)
        if (auto found = entries_.find({source, expert, f}); found != entries_.end()) {
            auto it = found->second;
            if (it->retired)
                continue;
            set_reused(*it, false);
            reuse_unlink(*it);
            if (it->published) {
                notify_projection(*it, false);
                it->published = false;
            }
            it->retired = true;
            retired_.splice(retired_.end(), lru_, it);
        }
}

bool KvExpertLoan::contains_projection(int64_t source, int64_t expert, const std::vector<int64_t>& sizes) const {
    std::lock_guard lock(mutex_);
    const auto found = entries_.find({source, expert, -1});
    if (found == entries_.end() || !found->second->projection)
        return false;
    const auto& layout = *found->second->projection;
    if (sizes.size() != std::size_t(layout.fields))
        return false;
    for (std::size_t f = 0; f < sizes.size(); ++f)
        if (sizes[f] < 0 || std::size_t(sizes[f]) != layout.bytes[f])
            return false;
    return true;
}

const void* KvExpertLoan::find_for_exchange(const Key& key, std::size_t bytes, ExchangeReadGuard* guard) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto retain = [&](Entry& entry) {
        if (!guard)
            return;
        if (guard->owner_ != this)
            throw std::logic_error("KV exchange guard belongs to another cache");
        if (guard->all_)
            return;
        // Complete projection fields are adjacent lookups. A repeated
        // nonadjacent lookup may hold another pin; release balances both.
        if (guard->pins_.empty() || guard->pins_.back() != &entry) {
            guard->pins_.push_back(&entry);
            ++entry.exchange_pins;
        }
    };
    const auto found = entries_.find(key);
    if (found != entries_.end()) {
        auto& entry = *found->second;
        if (entry.bytes != bytes)
            throw std::logic_error("KV exchange field geometry changed");
        retain(entry);
        return pointer(entry);
    }
    const auto projection = entries_.find({key[0], key[1], -1});
    if (projection == entries_.end())
        return nullptr;
    auto& entry = *projection->second;
    if (!entry.projection || key[2] < 0 || key[2] >= entry.projection->fields ||
        entry.projection->bytes[std::size_t(key[2])] != bytes)
        throw std::logic_error("KV exchange projection field geometry changed");
    retain(entry);
    return static_cast<const uint8_t*>(pointer(entry)) + entry.projection->offsets[std::size_t(key[2])];
}

bool KvExpertLoan::copy(const Key& key, const void* source, void* destination, std::size_t bytes, cudaStream_t stream,
                        bool& hit) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto* cache = pin_locked(key, source, bytes, stream, hit);
    if (cache)
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(destination, cache, bytes, cudaMemcpyDeviceToDevice, stream));
    return cache != nullptr;
}

std::size_t KvExpertLoan::external_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::size_t result = 0;
    for (const auto* entries : {&lru_, &retired_})
        for (const auto& entry : *entries)
            if (regions_[entry.region].external)
                result += entry.bytes;
    return result;
}

std::size_t KvExpertLoan::region_bytes(std::size_t region) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::size_t result = 0;
    for (const auto* entries : {&lru_, &retired_})
        for (const auto& e : *entries)
            if (e.region == region)
                result += e.bytes;
    return result;
}

void KvExpertLoan::validate_speculative_keep(std::span<const std::uint8_t> keep) const {
    if (keep.size() != std::size_t(speculative_rows_))
        throw std::invalid_argument("invalid KV expert speculative row mask");
    if (std::any_of(keep.begin(), keep.end(), [](std::uint8_t value) { return value > 1; }))
        throw std::invalid_argument("invalid KV expert speculative row mask");
}

void KvExpertLoan::speculative_packet_locked(const std::array<int64_t, 3>& sources, const int32_t* ids, int rows,
                                             int routes, int experts, int row_offset, int row_total) {
    if (!speculative_rows_)
        return;
    if (row_total == 0)
        row_total = speculative_rows_;
    if (!ids || rows <= 0 || routes <= 0 || experts <= 0 || row_total != speculative_rows_ || row_offset < 0 ||
        row_offset > row_total || rows > row_total - row_offset) {
        disable_speculative();
        return;
    }
    const bool reset_all =
        !packet_sources_valid_ || packet_sources_ != sources || packet_masks_.size() != std::size_t(experts);
    if (reset_all) {
        for (const auto& key : speculative_keys_)
            if (auto found = entries_.find(key); found != entries_.end()) {
                found->second->epoch = 0;
                found->second->used_rows = {};
            }
        speculative_keys_.clear();
    } else {
        for (const auto& key : speculative_keys_) {
            if (std::find(sources.begin(), sources.end(), key[0]) == sources.end())
                continue;
            if (auto found = entries_.find(key); found != entries_.end())
                for (int row = 0; row < rows; ++row)
                    found->second->used_rows.reset(std::size_t(row_offset + row));
        }
    }
    try {
        if (reset_all) {
            packet_masks_.assign(experts, SpeculativeMask{});
            packet_sources_ = sources;
            packet_sources_valid_ = true;
        } else {
            for (auto& mask : packet_masks_)
                for (int row = 0; row < rows; ++row)
                    mask.reset(std::size_t(row_offset + row));
        }
    } catch (const std::bad_alloc&) {
        disable_speculative();
        return;
    }
    for (int row = 0; row < rows; ++row)
        for (int route = 0; route < routes; ++route) {
            const auto expert = ids[row * routes + route];
            if (unsigned(expert) < unsigned(experts))
                packet_masks_[expert].set(std::size_t(row_offset + row));
        }
}

void KvExpertLoan::disable_speculative() {
    speculative_rows_ = 0;
    speculative_keys_.clear();
    packet_sources_ = {};
    packet_sources_valid_ = false;
    packet_masks_.clear();
    ++speculative_stats_.disabled;
}

void KvExpertLoan::note_access(Entry& entry, bool fresh) {
    if (!reuse_learning_)
        return;
    // Eviction protection is not a weight access. In particular, packet
    // preflight must not hide a later genuine hit from reuse learning.
    const bool reused = !fresh && entry.last_use_packet && entry.last_use_packet != packet_;
    if (reuse_priority_ && reused && entry.packet == packet_ && !reuse_stats_.protected_accesses++)
        std::fprintf(stderr, "moe_kv_real_reuse scope=first_protected_hit enabled=1\n");
    if (reuse_priority_ && entry.reused)
        ++reuse_stats_.protected_hits;
    if (!speculative_rows_) {
        entry.last_use_packet = packet_;
        if (reuse_priority_ && reused) {
            set_reused(entry, true);
            trim_reused(&entry);
        }
        return;
    }
    const auto expert = entry.key[1];
    const auto* mask =
        expert >= 0 && std::size_t(expert) < packet_masks_.size() &&
                std::find(packet_sources_.begin(), packet_sources_.end(), entry.key[0]) != packet_sources_.end()
            ? &packet_masks_[std::size_t(expert)]
            : nullptr;
    if (mask && mask->any()) {
        if (entry.epoch != speculative_epoch_) {
            try {
                speculative_keys_.push_back(entry.key);
            } catch (const std::bad_alloc&) {
                disable_speculative();
                return;
            }
            entry.epoch = speculative_epoch_;
            entry.prior_order = fresh ? 0 : entry.order;
            entry.used_rows = {};
            entry.prior_use_packet = fresh ? 0 : entry.last_use_packet;
            entry.reuse_eligible = reused;
        }
        entry.used_rows |= *mask;
    } else if (reuse_priority_ && reused) {
        set_reused(entry, true);
        trim_reused(&entry);
    }
    entry.last_use_packet = packet_;
    entry.order = ++access_order_;
}

void KvExpertLoan::finish_speculative(std::span<const std::uint8_t> keep, bool cancelled) {
    SpeculativeMask accepted{};
    if (!cancelled) {
        validate_speculative_keep(keep);
        for (std::size_t row = 0; row < keep.size(); ++row)
            if (keep[row])
                accepted.set(row);
    }
    const auto accepted_rows = accepted.count();
    const auto token_stride = access_order_ + 1;
    bool reordered = false, token_ordered = false;
    uint64_t hits = 0, insertions = 0;
    for (const auto& key : speculative_keys_)
        if (auto found = entries_.find(key); found != entries_.end()) {
            auto& entry = *found->second;
            if (entry.epoch != speculative_epoch_)
                continue;
            entry.epoch = 0;
            const auto used = entry.used_rows & accepted;
            if (used.any()) {
                const bool repeated_rows = used.count() > 1;
                if (reuse_priority_ && (entry.reuse_eligible || repeated_rows)) {
                    if (!entry.reused && !entry.reuse_eligible && repeated_rows &&
                        !reuse_stats_.accepted_row_promotions++)
                        std::fprintf(stderr, "moe_kv_accepted_row_reuse scope=first_promotion enabled=1\n");
                    set_reused(entry, true);
                }
                if (accepted_rows > 1) {
                    // Batched GPU consumption runs layer by layer. Match the
                    // accepted token chronology used by RAM learning instead
                    // of letting read completion order rank the next token's
                    // expert cache. Rejected later rows never affect this rank.
                    auto last_row = used.size() - 1;
                    while (!used[last_row])
                        --last_row;
                    entry.order = (last_row + 1) * token_stride + entry.order;
                    reordered = token_ordered = true;
                }
                ++speculative_stats_.kept;
                continue;
            }
            entry.order = entry.prior_order;
            entry.last_use_packet = entry.prior_use_packet;
            reordered = true;
            if (entry.prior_order)
                ++hits;
            else
                ++insertions;
        }
    // Rejected hits recover their pre-window recency. New rejected entries
    // become cold. Do not free, unpublish or move any payload here: a later
    // ordinary packet boundary remains the sole eviction/read fence.
    if (reordered)
        lru_.sort([](const Entry& a, const Entry& b) { return a.order > b.order; });
    if (reuse_priority_) {
        rebuild_reuse_queues();
        trim_reused();
    }
    if (token_ordered && !token_order_reported_) {
        token_order_reported_ = true;
        std::fprintf(stderr, "moe_kv_token_order scope=first_committed_window enabled=1 rows=%zu\n", accepted_rows);
    }
    ++speculative_stats_.windows;
    speculative_stats_.reverted_hits += hits;
    speculative_stats_.cold_insertions += insertions;
    speculative_stats_.cancels += cancelled;
    if (reordered && !speculative_reported_) {
        speculative_reported_ = true;
        std::fprintf(
            stderr,
            "moe_kv_mtp_lru_dispatch enabled=1 rows=%zu window_rows=%d reverted_hits=%llu cold_insertions=%llu\n",
            accepted_rows, speculative_rows_, static_cast<unsigned long long>(hits),
            static_cast<unsigned long long>(insertions));
    }
    speculative_rows_ = 0;
    speculative_keys_.clear();
    packet_sources_ = {};
    packet_sources_valid_ = false;
    packet_masks_.clear();
}

const void* KvExpertLoan::pin_locked(const Key& key, const void* source, std::size_t bytes, cudaStream_t stream,
                                     bool& hit, std::vector<DmaCopy>* batch,
                                     const std::function<const void*()>& stage_source,
                                     const ProjectionLayout* projection, const ProjectionFill& populate) {
    const auto started = std::chrono::steady_clock::now();
    struct Timer {
        double& total;
        std::chrono::steady_clock::time_point start;
        ~Timer() {
            total += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        }
    } timer{lookup_us_, started};
    hit = false;
    if (bytes < page)
        return nullptr;
    if (auto found = entries_.find(key); found != entries_.end()) {
        auto it = found->second;
        if (it->bytes != bytes)
            throw std::logic_error("KV expert loan field geometry changed");
        if (projection && (!it->projection || projection->fields != it->projection->fields ||
                           projection->bytes != it->projection->bytes))
            throw std::logic_error("KV expert projection geometry changed");
        if (it->retired && it->projection)
            pending_publications_.push_back(it->key);
        note_access(*it, it->retired);
        lru_.splice(lru_.begin(), it->retired ? retired_ : lru_, it);
        it->retired = false;
        if (reuse_priority_)
            reuse_touch(*it);
        it->packet = packet_;
        hit = true;
        hits_ += projection ? projection->logical_bytes : bytes;
        return pointer(*it);
    }
    const auto pages = (bytes + page - 1) / page;
    if (std::none_of(regions_.begin(), regions_.end(),
                     [&](const Region& r) { return r.end >= r.begin && r.end - r.begin >= pages; }))
        return nullptr;
    auto room = find(pages);
    if (room.first == regions_.size() && exchange_freezes_)
        return nullptr;
    const auto replaceable = [&](Entry& entry) {
        if (entry.exchange_pins)
            return false;
        if (entry.packet != packet_)
            return true;
        if (entry.forecast_packet == packet_)
            ++reuse_stats_.forecast_eviction_skips;
        return false;
    };
    while (room.first == regions_.size()) {
        auto candidate = lru_.end();
        if (reuse_priority_) {
            for (int queue = 0; queue < 2 && candidate == lru_.end(); ++queue)
                for (auto* entry = reuse_tails_[queue]; entry; entry = entry->reuse_prev)
                    if (replaceable(*entry)) {
                        candidate = entries_.at(entry->key);
                        break;
                    }
        } else
            for (auto it = lru_.end(); it != lru_.begin();) {
                --it;
                if (replaceable(*it)) {
                    candidate = it;
                    break;
                }
            }
        if (candidate == lru_.end())
            break;
        if (reuse_priority_ && !candidate->reused)
            ++reuse_stats_.probation_evictions;
        erase(candidate);
        room = find(pages);
    }
    if (room.first == regions_.size())
        return nullptr;
    // Pageable experts need a pinned upload only on a cache miss. Hits
    // must not copy their weights through CPU staging again.
    if (stage_source)
        source = stage_source();
    Entry entry{key, room.first, room.second, pages, bytes, packet_};
    if (projection)
        entry.projection = std::make_unique<ProjectionLayout>(*projection);
    auto* cache = pointer(entry);
    if (!initialization_waited_ || copy_stream_ != stream) {
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream, initialized_.get(), 0));
        initialization_waited_ = true;
    }
    if (projection)
        populate(cache, projection->offsets);
    else if (batch)
        batch->push_back({cache, source, bytes});
    else
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(cache, source, bytes, cudaMemcpyHostToDevice, stream));
    auto& r = regions_[room.first];
    const auto previous = r.free.at(entry.first), remaining = previous - pages;
    r.free.erase(entry.first);
    if (remaining)
        r.free.emplace(entry.first + pages, remaining);
    if (previous == r.largest_free) {
        r.largest_free = 0;
        for (const auto& [begin, size] : r.free)
            r.largest_free = std::max(r.largest_free, size);
    }
    note_access(entry, true);
    lru_.push_front(std::move(entry));
    entries_[key] = lru_.begin();
    bytes_ += bytes;
    copy_stream_ = stream;
    if (reuse_priority_)
        reuse_touch(lru_.front());
    if (projection)
        pending_publications_.push_back(key);
    return cache;
}

std::pair<std::size_t, std::size_t> KvExpertLoan::bounds(const Region& r, int64_t high_water, int64_t manual) {
    const auto protected_rows = manual == -2 ? r.manual_live : manual;
    const auto live = std::min(r.capacity, protected_rows >= 0 ? protected_rows : (high_water + r.ratio - 1) / r.ratio);
    return {r.prefix ? 0 : (std::size_t(live) * r.row_bytes + page - 1) / page,
            r.prefix ? std::size_t(r.capacity - live) * r.row_bytes / page : r.owner.nbytes() / page};
}

void KvExpertLoan::release_exchange_reads(const ExchangeReadGuard& guard) noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto* entry : guard.pins_)
            --entry->exchange_pins;
        --exchange_readers_;
        exchange_freezes_ -= guard.all_;
    }
    exchange_finished_.notify_all();
}

bool KvExpertLoan::update_bounds() {
    bool changed = false;
    for (auto& r : regions_) {
        if (!r.owner.defined())
            continue;
        const auto [begin, end] = bounds(r, high_water_);
        if (begin == r.begin && end == r.end)
            continue;
        r.begin = begin;
        r.end = end;
        changed = true;
        for (auto it = r.free.begin(); it != r.free.end();) {
            const auto begin = std::max(it->first, r.begin), end = std::min(it->first + it->second, r.end);
            if (begin == it->first && end == it->first + it->second) {
                ++it;
                continue;
            }
            it = r.free.erase(it);
            if (end > begin)
                r.free.emplace(begin, end - begin);
        }
        r.largest_free = 0;
        for (const auto& [begin, size] : r.free)
            r.largest_free = std::max(r.largest_free, size);
    }
    reuse_capacity_pages_ = 0;
    for (const auto& r : regions_)
        if (r.end > r.begin)
            reuse_capacity_pages_ += r.end - r.begin;
    if (reuse_priority_)
        trim_reused();
    return changed;
}

void KvExpertLoan::set_reused(Entry& entry, bool value) {
    if (entry.reused == value)
        return;
    reuse_unlink(entry);
    entry.reused = value;
    if (entry.published)
        notify_projection(entry, true, true);
    if (value) {
        reuse_pages_ += entry.pages;
        ++reuse_stats_.promotions;
    } else
        reuse_pages_ -= entry.pages;
    if (reuse_priority_ && !entry.retired)
        reuse_touch(entry);
}

void KvExpertLoan::reuse_unlink(Entry& entry) {
    if (!entry.reuse_linked)
        return;
    const int queue = entry.reused ? 1 : 0;
    if (entry.reuse_prev)
        entry.reuse_prev->reuse_next = entry.reuse_next;
    else
        reuse_heads_[queue] = entry.reuse_next;
    if (entry.reuse_next)
        entry.reuse_next->reuse_prev = entry.reuse_prev;
    else
        reuse_tails_[queue] = entry.reuse_prev;
    entry.reuse_prev = entry.reuse_next = nullptr;
    entry.reuse_linked = false;
}

void KvExpertLoan::reuse_touch(Entry& entry) {
    reuse_unlink(entry);
    const int queue = entry.reused ? 1 : 0;
    entry.reuse_next = reuse_heads_[queue];
    if (entry.reuse_next)
        entry.reuse_next->reuse_prev = &entry;
    else
        reuse_tails_[queue] = &entry;
    reuse_heads_[queue] = &entry;
    entry.reuse_linked = true;
}

void KvExpertLoan::rebuild_reuse_queues() {
    reuse_heads_ = {};
    reuse_tails_ = {};
    for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
        it->reuse_linked = false;
        it->reuse_prev = it->reuse_next = nullptr;
        reuse_touch(*it);
    }
}

void KvExpertLoan::trim_reused(Entry* recent) {
    // A quarter can be smaller than one token's streamed working set.
    // Reserve half for new routes so they can survive until their next
    // use; the other half still protects recurring experts from scans.
    const auto limit = reuse_capacity_pages_ / 2;
    const auto demote = [&](Entry& entry) {
        set_reused(entry, false);
        if (!reuse_stats_.protected_trims++)
            std::fprintf(stderr,
                         "moe_kv_reuse_budget scope=first_trim enabled=1 protected_fraction=0.5 capacity_pages=%zu\n",
                         reuse_capacity_pages_);
    };
    while (reuse_pages_ > limit) {
        auto* entry = reuse_tails_[1];
        if (entry && entry == recent)
            entry = entry->reuse_prev;
        if (!entry)
            break;
        demote(*entry);
    }
    if (reuse_pages_ > limit && recent)
        demote(*recent);
}

void KvExpertLoan::revoke() {
    bool revoked = false;
    for (auto* entries : {&lru_, &retired_})
        for (auto it = entries->begin(); it != entries->end();) {
            const auto& r = regions_[it->region];
            if (it->first < r.begin || it->first + it->pages > r.end) {
                auto old = it++;
                erase(old);
                revoked = true;
            } else
                ++it;
        }
    if (revoked && copy_stream_) {
        released_.record(copy_stream_);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(current_stream().stream(), released_.get(), 0));
    }
}

std::pair<std::size_t, std::size_t> KvExpertLoan::find(std::size_t pages) {
    // Keep large holes available for large projections. Choosing the first
    // fitting address can evict live entries even when an exact fit exists
    // in another borrowed region. All addresses remain fixed after pinning.
    std::pair<std::size_t, std::size_t> best{regions_.size(), 0};
    std::size_t first_size = 0, best_size = std::numeric_limits<std::size_t>::max();
    for (std::size_t i = 0; i < regions_.size(); ++i) {
        if (regions_[i].largest_free < pages)
            continue;
        for (const auto& [begin, size] : regions_[i].free) {
            if (size < pages || size >= best_size)
                continue;
            if (!first_size)
                first_size = size;
            best = {i, begin};
            best_size = size;
            if (size == pages)
                break;
        }
        if (best_size == pages)
            break;
    }
    if (best_size < first_size && !best_fit_reported_) {
        best_fit_reported_ = true;
        std::fprintf(stderr,
                     "moe_kv_best_fit scope=first_tighter_fit enabled=1 requested_pages=%zu first_fit_pages=%zu "
                     "selected_pages=%zu\n",
                     pages, first_size, best_size);
    }
    return best;
}

void KvExpertLoan::notify_projection(const Entry& entry, bool valid, bool reuse_change) {
    if (!entry.projection)
        return;
    if (auto found = observers_.find(entry.key[0]); found != observers_.end()) {
        std::erase_if(found->second, [](const auto& value) { return value.managed && value.owner.expired(); });
        for (const auto& observer : found->second)
            if (!reuse_change || observer.reuse_only)
                observer.callback(entry.key[1],
                                  valid && (!observer.reuse_only || entry.reused) ? pointer(entry) : nullptr,
                                  entry.projection->offsets);
    }
}

void KvExpertLoan::erase(std::list<Entry>::iterator it) {
    if (it->exchange_pins)
        throw std::logic_error("reclaiming a pinned KV exchange source");
    if (it->published)
        notify_projection(*it, false);
    set_reused(*it, false);
    reuse_unlink(*it);
    auto& r = regions_[it->region];
    auto begin = std::max(it->first, r.begin), end = std::min(it->first + it->pages, r.end);
    if (begin < end) {
        auto next = r.free.lower_bound(begin);
        if (next != r.free.begin()) {
            auto prior = std::prev(next);
            if (prior->first + prior->second == begin) {
                begin = prior->first;
                r.free.erase(prior);
            }
        }
        if (next != r.free.end() && next->first == end) {
            end = next->first + next->second;
            r.free.erase(next);
        }
        r.free.emplace(begin, end - begin);
        r.largest_free = std::max(r.largest_free, end - begin);
    }
    bytes_ -= it->bytes;
    entries_.erase(it->key);
    (it->retired ? retired_ : lru_).erase(it);
}

} // namespace tyloi::cuda
