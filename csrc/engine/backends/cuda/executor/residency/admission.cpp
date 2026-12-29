#include "engine/backends/cuda/executor/residency/admission.h"
#include "engine/backends/cuda/executor/residency/admission_support.h"
#include "engine/backends/cuda/executor/residency/admission_exchange.h"
#include "engine/backends/cuda/executor/residency/admission_plan.h"

namespace tyloi::weights {
std::optional<std::array<std::size_t, 3>> RoutedAdmission::role_slot_mapping(const Candidate& incoming,
                                                                             const Candidate& outgoing) noexcept {
    const auto count = incoming.images.size();
    if (!count || count != outgoing.images.size())
        return std::nullopt;
    std::array<std::size_t, 3> roles{0, 1, 2};
    do {
        bool fits = true;
        for (std::size_t role = 0; role < count; ++role)
            fits &= incoming.images[role].capacity <= outgoing.images[roles[role]].capacity;
        if (fits)
            return roles;
    } while (std::next_permutation(roles.begin(), roles.begin() + count));
    return std::nullopt;
}

bool RoutedAdmission::fits_new_slots(const Candidate& candidate, std::size_t available) {
    if (!candidate.retained && !candidate.displaced)
        return false;
    const auto original = available;
    for (const auto& image : candidate.images) {
        if (!image.ready)
            return false;
        if (image.resident)
            continue;
        if (!image.source || image.capacity > available)
            return false;
        available -= image.capacity;
    }
    return available < original;
}

RoutedAdmission::CandidateScope RoutedAdmission::candidates() {
    candidate_started_ = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false)
                             ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
    return CandidateScope(candidates_);
}

float RoutedAdmission::hottest_missing(std::span<const ExpertRetention> experts,
                                       std::span<const ResidentRoles> occupied, int device) {
    auto heat = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < experts.size(); ++i)
        if (experts[i].device == device && !occupied[i].count && experts[i].heat >= engine::expert_min_admission_heat)
            heat = std::max(heat, experts[i].heat);
    return heat;
}

bool RoutedAdmission::live_candidate(const ExpertRetention& expert, std::size_t resident, std::size_t roles,
                                     float hottest_missing) {
    // A complete resident only participates as an exchange victim.
    if (resident == roles)
        return hottest_missing - expert.heat >= engine::expert_replacement_margin;
    return expert.retained || (!resident && expert.heat >= engine::expert_min_admission_heat);
}

std::shared_ptr<const void>
RoutedAdmission::backup_source(std::uint64_t key,
                               std::vector<std::shared_ptr<const RoutedLayerUpload>>* dependencies) const {
    if (auto image = completed_backup(key))
        return image;
    for (const auto& image : backups_)
        if (image.key == key) {
            if (image.host_ready)
                return image.owner;
            if (image.host_copy || image.staging.defined()) {
                image.publish_staged();
            } else if (dependencies) {
                if (std::ranges::find(*dependencies, image.ready) == dependencies->end())
                    dependencies->push_back(image.ready);
            } else if (!image.ready->landed()) {
                image.ready->wait();
            }
            return image.owner;
        }
    return {};
}

std::shared_ptr<const void> RoutedAdmission::completed_backup(std::uint64_t key) const {
    if (const auto found = completed_backups_.find(key); found != completed_backups_.end())
        return found->second;
    return {};
}

void RoutedAdmission::retain_host_source(Backup source) {
    if (has_backup(source.key))
        return;
    source.host_ready = true;
    backups_.push_back(std::move(source));
}

void RoutedAdmission::finish_host_source(std::uint64_t key, const void* owner, bool retain) {
    for (auto it = backups_.begin(); it != backups_.end(); ++it)
        if (it->key == key && it->host_ready && it->owner.get() == owner) {
            if (retain)
                it->ready.reset();
            else
                backups_.erase(it);
            break;
        }
    if (const auto it = completed_backups_.find(key); it != completed_backups_.end() && it->second.get() == owner)
        completed_backups_.erase(it);
}

std::size_t RoutedAdmission::backup_bytes() const noexcept {
    std::size_t bytes = 0;
    for (const auto& image : backups_)
        bytes += image.target.nbytes();
    return bytes;
}

std::shared_ptr<const RoutedLayerUpload> RoutedAdmission::graph_upload(int device,
                                                                       std::span<const std::uint64_t> sources) const {
    // All groups on a device share the transfer stream. Waiting for the
    // newest matching group also orders the earlier matching groups.
    const Slot* latest = nullptr;
    std::size_t group = 0;
    for (const auto& slot : slots_) {
        if (slot.device != device || !slot.ready || (latest && slot.submission < latest->submission))
            continue;
        for (const auto source : sources) {
            auto next = std::upper_bound(slot.sources.begin(), slot.sources.end(), source,
                                         [](auto key, const auto& entry) { return key < entry.first; });
            if (next == slot.sources.begin() || (--next)->first != source)
                continue;
            if (&slot != latest || next->second > group) {
                latest = &slot;
                group = next->second;
            }
        }
    }
    if (!latest || latest->groups[group]->landed())
        return {};
    return latest->groups[group];
}

RoutedAdmission::~RoutedAdmission() {
    for (const auto& slot : slots_) {
        if (slot.host_copy)
            try {
                slot.host_copy->finish();
            } catch (...) {
            }
        if (slot.ready)
            try {
                slot.ready->wait_recorded().synchronize();
            } catch (...) {
            }
    }
}

bool RoutedAdmission::reuse_upload_packet(DenseTensor& packet) {
    if (!packet.defined())
        return false;
    for (auto& slot : slots_) {
        if (slot.host_copy && !slot.host_copy->reusable())
            continue;
        if (slot.ready && !slot.ready->ready())
            continue;
        if (slot.packet.defined() && slot.packet.storage().use_count() != 1)
            continue;
        if (slot.packet.defined() && slot.packet.nbytes() >= packet.nbytes())
            return false;
        std::swap(slot.packet, packet);
        if (cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false))
            std::fprintf(stderr, "runtime_routed_admission_reused_packet bytes=%zu\n", slot.packet.nbytes());
        return true;
    }
    return false;
}

std::size_t RoutedAdmission::reclaim_idle_packets(std::size_t bytes) {
    if (!bytes)
        return 0;
    {
        // Pick completed uploads only between Graph windows, including
        // mapped uploads that never needed an intermediate packet.
        decltype(slots_) retired;
        auto registration = cuda::try_host_registration();
        if (!registration.owns_lock())
            return 0;
        auto next = retired.begin();
        routed_admission_detail::retire_completed_uploads(slots_, backups_, [&](Slot& slot) {
            auto& previous = *next++;
            previous.ready = std::move(slot.ready);
            previous.owners = std::move(slot.owners);
            previous.sources = std::move(slot.sources);
            previous.groups = std::move(slot.groups);
            previous.host_copy = std::move(slot.host_copy);
        });
        // Destroy owners after unlocking. This can retire graph resources
        // or drop a backup view that still shares the packet below.
    }
    auto registration = cuda::try_host_registration();
    if (!registration.owns_lock())
        return 0;
    std::size_t released = 0;
    for (auto& slot : slots_) {
        if (slot.host_copy && !slot.host_copy->reusable())
            continue;
        if (slot.ready && !slot.ready->ready())
            continue;
        if (!slot.packet.defined() || slot.packet.storage().use_count() != 1)
            continue;
        released += slot.packet.nbytes();
        slot.packet = {};
        if (released >= bytes)
            break;
    }
    return released;
}

void RoutedAdmission::retire_upload(const std::shared_ptr<const RoutedLayerUpload>& upload) {
    if (!upload)
        return;
    for (auto& slot : slots_)
        if (slot.ready && slot.ready->batch == upload->batch) {
            if (slot.host_copy)
                slot.host_copy->finish();
            slot.ready.reset();
            slot.owners.clear();
            slot.sources.clear();
            slot.groups.clear();
            slot.packet = {};
            if (!slot.host_copy || slot.host_copy->reusable())
                slot.host_copy.reset();
        }
}

bool RoutedAdmission::refill_donor(const Candidate& candidate) {
    return !candidate.displaced && candidate.refill_margin > 0 && !candidate.images.empty() &&
           std::ranges::all_of(candidate.images, [](const Image& image) {
               return !image.resident && image.ready && image.source && !image.recovery_bytes;
           });
}

void RoutedAdmission::order_refill_slots(std::span<const Candidate> candidates, std::vector<std::size_t>& order,
                                         std::size_t available) {
    order.clear();
    for (std::size_t i = 0; i < candidates.size(); ++i)
        if (fits_new_slots(candidates[i], available))
            order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        if (candidates[a].displaced != candidates[b].displaced)
            return candidates[a].displaced;
        return candidates[a].heat > candidates[b].heat;
    });
}

RoutedAdmission::RefillOrder RoutedAdmission::refill_order(std::span<const Candidate> candidates) {
    RefillOrder order;
    order_refill_slots(candidates, order.slots);
    if (std::ranges::none_of(candidates, &Candidate::refill_slot))
        return order;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const auto& candidate = candidates[i];
        if (refill_donor(candidate))
            order.donors[candidate.bundle].push_back(i);
    }
    for (auto& [_, group] : order.donors)
        std::stable_sort(group.begin(), group.end(),
                         [&](auto a, auto b) { return candidates[a].heat > candidates[b].heat; });
    return order;
}

void RoutedAdmission::replace_refill_jobs(std::span<Candidate> candidates, const RefillOrder& order) {
    for (auto& job : jobs_) {
        const auto& prior = candidates[job.incoming];
        if (!prior.refill_slot ||
            !std::ranges::all_of(prior.images, [](const Image& image) { return !image.resident && image.ready; }))
            continue;
        const auto group = order.donors.find(prior.bundle);
        if (group == order.donors.end())
            continue;
        for (const auto index : group->second) {
            const auto& candidate = candidates[index];
            if (candidate.heat <= prior.heat + prior.refill_margin)
                break;
            if (selected_[index] || !refill_donor(candidate) ||
                !std::ranges::equal(prior.images, candidate.images, [](const Image& before, const Image& after) {
                    return before.capacity >= after.capacity && before.bytes >= after.bytes &&
                           (!before.mapped || after.mapped);
                }))
                continue;
            job.replaced = job.incoming;
            job.incoming = index;
            selected_[index] = true;
            break;
        }
    }
}

double RoutedAdmission::exchange_margin(const Candidate& incoming, const Candidate& outgoing) {
    double upload = 0, overhead = 0;
    for (const auto& image : incoming.images) {
        upload += double(image.bytes);
        if (!image.mapped)
            overhead += double(image.bytes);
    }
    for (const auto& image : outgoing.images)
        if (!image.source)
            overhead += double(image.bytes);
    return engine::expert_replacement_margin + (upload ? overhead / upload : 0.);
}

std::size_t RoutedAdmission::admit(std::span<Candidate> candidates, Device device, std::size_t logical_free,
                                   std::size_t physical_free, std::size_t backup_free, std::size_t host_free,
                                   Retain retain, VictimSlot victim_slot, AllocateBackup allocate_backup,
                                   Publish publish, Rollback rollback, std::size_t group_limit, bool allow_exchange,
                                   std::size_t reusable_backup, std::size_t host_capacity, ReserveBackup reserve_backup,
                                   InspectVictim inspect_victim, std::vector<std::size_t>* replaced,
                                   const RefillOrder* refill, std::span<const Job> explicit_jobs, bool deferred) {
    if (candidates.empty())
        return 0;
    if (deferred && (allow_exchange || !explicit_jobs.empty()))
        throw std::invalid_argument("deferred admission only fills unused device capacity");
    DecisionProfile decisions;
    decisions.enabled = allow_exchange && replay_diagnostic_;
    auto* diagnostic = decisions.enabled ? &decisions : nullptr;
    const cuda::DeviceGuard guard(device.index);
    const auto producer = cuda::current_stream(device.index);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(producer.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone)
        return 0;
    Slot* slot = nullptr;
    for (auto& entry : slots_) {
        if (entry.host_copy && !entry.host_copy->reusable())
            continue;
        if (deferred && entry.packet.defined() && entry.packet.storage().use_count() != 1)
            continue;
        if (!entry.ready || entry.ready->ready()) {
            slot = &entry;
            break;
        }
    }
    const bool reuse_in_flight = !slot && !deferred && !allow_exchange && group_limit == SIZE_MAX;
    if (reuse_in_flight) {
        // A cooperatively completed CPU tail can still have its task shell
        // queued. Preserve that bounded ticket until the worker retires it.
        for (auto& entry : slots_)
            if (!entry.host_copy || entry.host_copy->reusable()) {
                slot = &entry;
                break;
            }
    }
    if (!slot) {
        if (diagnostic)
            ++diagnostic->no_slot;
        return 0;
    }

    // Keep paid donor capacity available through planning and callbacks,
    // without letting a small upload occupy the larger packet first.
    auto idle_packet =
        reuse_in_flight ? RoutedIdlePacket<Slot>{} : lease_routed_idle_packet(*slot, std::span{slots_}, device.index);

    const auto device_free = std::min(logical_free, physical_free);
    const auto packet_capacity = std::max(slot->packet.defined() ? slot->packet.nbytes() : 0,
                                          idle_packet.owner.defined() ? idle_packet.owner.nbytes() : 0);
    const auto potential_backup = allow_exchange ? host_capacity : backup_free;
    // Select potential swaps before reclaiming RAM. Enforce the measured
    // scratch and process headroom again before allocating any backup.
    const bool profile = allow_exchange && candidate_started_ != std::chrono::steady_clock::time_point{};
    const auto before_plan = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (!explicit_jobs.empty())
        jobs_.assign(explicit_jobs.begin(), explicit_jobs.end());
    const auto& jobs =
        explicit_jobs.empty()
            ? plan(candidates, device_free, potential_backup, host_free, packet_capacity, group_limit, allow_exchange,
                   allow_exchange ? potential_backup : reusable_backup, inspect_victim, refill, diagnostic)
            : jobs_;
    const auto plan_ms =
        profile ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before_plan).count()
                : 0.;
    const auto costs = [&](const Job& job) {
        std::size_t backup = 0, packet = 0;
        if (job.outgoing)
            for (const auto& victim : candidates[*job.outgoing].images)
                if (!victim.source)
                    backup += victim.bytes;
        for (const auto& source : candidates[job.incoming].images)
            if (!source.mapped && (job.outgoing || !source.resident))
                packet += source.bytes;
        return std::pair{backup, packet};
    };
    const auto extra = [](std::size_t bytes, std::size_t reusable) { return bytes - std::min(bytes, reusable); };
    const auto fits = [&](std::size_t backup, std::size_t packet, std::size_t host, std::size_t reuse) {
        const auto new_packet = extra(packet, packet_capacity);
        return new_packet <= host && extra(backup, reuse) <= host - new_packet;
    };
    std::size_t requested_backup = 0, requested_packet = 0;
    const auto proposed = jobs.size();
    if (diagnostic)
        diagnostic->proposed = proposed;
    for (const auto& job : jobs) {
        const auto [backup, packet] = costs(job);
        requested_backup += backup;
        requested_packet += packet;
    }
    if (requested_backup > backup_free || !fits(requested_backup, requested_packet, host_free, reusable_backup)) {
        std::unordered_set<std::uint64_t> protected_keys;
        for (const auto& job : jobs) {
            for (const auto& source : candidates[job.incoming].images)
                protected_keys.insert(source.key);
            if (job.outgoing)
                for (const auto& victim : candidates[*job.outgoing].images)
                    protected_keys.insert(victim.key);
        }
        const auto upload_room = host_free - std::min(host_free, extra(requested_packet, packet_capacity));
        const auto shortage = std::max(extra(requested_backup, backup_free),
                                       extra(extra(requested_backup, reusable_backup), upload_room));
        const auto [reserved, room, reusable] = reserve_backup(shortage, protected_keys);
        backup_free = reserved;
        host_free = room;
        reusable_backup = reusable;
        // Retain the inspected jobs and their protected sources when only
        // part of the requested scratch could be made available.
        std::size_t backed = 0, packed = 0;
        std::erase_if(jobs_, [&](const Job& job) {
            const auto [backup, packet] = costs(job);
            if (backup > reserved - backed || !fits(backed + backup, packed + packet, room, reusable)) {
                if (diagnostic)
                    ++diagnostic->reserve_pruned;
                return true;
            }
            backed += backup;
            packed += packet;
            return false;
        });
        requested_backup = backed;
        requested_packet = packed;
    }
    if (profile) {
        const auto exchanges = std::ranges::count_if(jobs, [](const Job& job) { return job.outgoing.has_value(); });
        std::fprintf(stderr,
                     "runtime_routed_admission proposed=%zu planned=%zu planned_exchanges=%zu free_device_bytes=%zu "
                     "backup_bytes=%zu reusable_backup_bytes=%zu host_free_bytes=%zu requested_backup_bytes=%zu "
                     "candidates=%zu snapshot_ms=%.3f plan_ms=%.3f\n",
                     proposed, jobs.size(), static_cast<std::size_t>(exchanges), device_free, backup_free,
                     reusable_backup, host_free, requested_backup, candidates.size(),
                     std::chrono::duration<double, std::milli>(before_plan - candidate_started_).count(), plan_ms);
    }
    if (diagnostic)
        diagnostic->planned = jobs.size();
    if (jobs.empty())
        return 0;
    const auto host_charge_before_prepare = cuda::tensor_host_bytes.load(std::memory_order_relaxed);
    const auto before_prepare = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    HostAllocationProfile backup_allocation_profile;
    double backup_allocate_ms = 0;
    std::size_t backup_allocate_calls = 0, backup_allocate_bytes = 0;
    if (reuse_in_flight && slot->host_copy)
        slot->host_copy->finish();
    if (reuse_in_flight)
        slot->ready->wait();
    if (slot->packet.defined() && slot->packet.storage().use_count() != 1)
        for (const auto& pending : backups_)
            if (pending.staging.defined() && pending.staging.storage() == slot->packet.storage())
                pending.publish_staged();
    const auto fresh_bytes = [](const Candidate& candidate) {
        std::size_t bytes = 0;
        for (const auto& image : candidate.images)
            if (!image.resident)
                bytes += image.capacity;
        return bytes;
    };
    const auto planned_slot = [&](const Job& job) -> const Candidate& {
        return candidates[job.replaced.value_or(job.incoming)];
    };
    constexpr auto segment_bytes = RoutedAllocationBatch::segment_bytes;
    std::size_t refill_bytes = 0;
    for (const auto& job : jobs)
        if (!job.outgoing)
            refill_bytes += fresh_bytes(planned_slot(job));
    RoutedAllocationBatch refill_backing;
    std::size_t refill_room = device_free;
    // Idle async-pool pages can back ordinary images, but a new VMM
    // segment needs physical pages outside that pool.
    if (refill_bytes >= segment_bytes && refill_room >= segment_bytes) {
        const auto idle = cuda::default_context(device.index)->available_routed_weight_memory(SIZE_MAX);
        refill_room -= std::min(refill_room, idle);
    }
    std::vector<Change> changes;
    std::vector<RoutedResidentCopy> copies;
    std::vector<std::size_t> ends;
    std::vector<RoutedResidentBackupCopy> backup_copies;
    std::vector<Backup> backups;
    std::vector<std::shared_ptr<const void>> owners;
    std::size_t pageable = 0, bytes = 0, submitted = 0, exchanges = 0;
    std::size_t backup_misses = 0, allocation_misses = 0, source_misses = 0;
    std::optional<std::size_t> previous;
    std::vector<std::size_t> groups;
    std::vector<std::size_t> replaced_slots;
    if (replaced) {
        replaced_slots.reserve(jobs.size());
        replaced->reserve(jobs.size());
    }
    const cuda::RoutedWeightAllocationScope resident(true, !deferred);
    for (const auto& job : jobs) {
        const auto& incoming = candidates[job.incoming];
        const auto* outgoing = job.outgoing ? &candidates[*job.outgoing] : nullptr;
        const auto mapping =
            outgoing ? role_slot_mapping(incoming, *outgoing) : std::optional{std::array<std::size_t, 3>{0, 1, 2}};
        if (!mapping)
            continue;
        const auto& slot_plan = planned_slot(job);
        std::array<DenseTensor, 3> targets;
        std::array<Backup, 3> prepared_backups;
        std::array<Source, 3> payloads{};
        bool prepared = true;
        bool loading_sources = false;
        try {
            DenseTensor slot_image;
            std::size_t offset = 0;
            if (!outgoing) {
                const auto bytes = fresh_bytes(slot_plan);
                // Refilled experts can lend contiguous prefill workspace again
                // when their backing uses the same segments as startup.
                if (bytes <= refill_backing.remaining()) {
                    slot_image = refill_backing.allocate(device, bytes, 0);
                } else if (bytes <= segment_bytes && refill_bytes >= segment_bytes && refill_room >= segment_bytes) {
                    try {
                        slot_image = refill_backing.allocate(device, bytes, segment_bytes);
                        refill_room -= segment_bytes;
                    } catch (const ResourceExhausted&) {
                    }
                }
                refill_bytes -= bytes;
                if (!slot_image.defined()) {
                    slot_image =
                        cuda::empty({static_cast<std::int64_t>(bytes)}, TensorOptions{}.device(device).dtype(kUInt8));
                    refill_room -= std::min(refill_room, bytes);
                }
            }
            for (std::size_t i = 0; i < incoming.images.size(); ++i) {
                const auto& source = incoming.images[i];
                if (outgoing) {
                    const auto& victim = outgoing->images[(*mapping)[i]];
                    targets[i] = victim_slot(victim);
                    if (victim.source)
                        continue;
                    auto& backup = prepared_backups[i];
                    if (profile) {
                        const auto started = std::chrono::steady_clock::now();
                        ++backup_allocate_calls;
                        backup_allocate_bytes += victim.bytes;
                        try {
                            const HostAllocationProbe probe(backup_allocation_profile);
                            backup = allocate_backup(victim);
                        } catch (...) {
                            backup_allocate_ms +=
                                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
                                    .count();
                            throw;
                        }
                        backup_allocate_ms +=
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
                                .count();
                    } else
                        backup = allocate_backup(victim);
                    if (!backup.target.defined()) {
                        ++backup_misses;
                        prepared = false;
                        break;
                    }
                    backup.key = victim.key;
                } else if (!source.resident) {
                    // Keep the displaced expert's planned role boundaries
                    // when a smaller, hotter image fills its slot.
                    const auto capacity = slot_plan.images[i].capacity;
                    targets[i] =
                        slot_image.narrow(0, static_cast<std::int64_t>(offset), static_cast<std::int64_t>(capacity));
                    offset += capacity;
                }
            }
            if (prepared) {
                loading_sources = true;
                for (std::size_t i = 0; i < incoming.images.size(); ++i)
                    if (targets[i].defined()) {
                        payloads[i] = retain(incoming.images[i]);
                        if (!explicit_jobs.empty() &&
                            (!payloads[i].mapped || !payloads[i].data || !payloads[i].owner)) {
                            ++source_misses;
                            prepared = false;
                            break;
                        }
                    }
            }
        } catch (const ResourceExhausted&) {
            if (loading_sources)
                ++source_misses;
            else
                ++allocation_misses;
            prepared = false;
        }
        // An expert owns all of its projections. A failed allocation
        // releases this expert's provisional storage and leaves other
        // same-layer swaps eligible for the same submission.
        if (!prepared)
            continue;
        if (diagnostic && outgoing && *mapping != std::array<std::size_t, 3>{0, 1, 2})
            ++diagnostic->role_permutations;
        if (job.replaced)
            replaced_slots.push_back(*job.replaced);
        if (previous && *previous != incoming.bundle)
            ends.push_back(copies.size());
        previous = incoming.bundle;
        const auto group = ends.size();
        ++submitted;
        exchanges += outgoing != nullptr;
        for (std::size_t i = 0; i < incoming.images.size(); ++i) {
            const auto& source = incoming.images[i];
            auto& target = targets[i];
            if (!target.defined())
                continue;
            const auto* victim = outgoing ? &outgoing->images[(*mapping)[i]] : nullptr;
            auto& backup = prepared_backups[i];
            if (backup.target.defined()) {
                backup_copies.push_back({target.narrow(0, 0, victim->bytes), backup.target});
                backups.push_back(std::move(backup));
                groups.push_back(group);
            }
            auto& payload = payloads[i];
            if (!payload.mapped) {
                if (source.bytes > SIZE_MAX - pageable)
                    throw std::overflow_error("resident packet size overflows");
                pageable += source.bytes;
            }
            bytes += source.bytes;
            const auto capacity = outgoing ? source.capacity : slot_plan.images[i].capacity;
            changes.push_back({source.key,
                               victim ? victim->key : 0,
                               target,
                               capacity,
                               payload.owner,
                               {},
                               incoming.bundle,
                               incoming.expert,
                               victim ? (victim->charge ? victim->charge : victim->capacity) : capacity});
            copies.push_back({target.narrow(0, 0, source.bytes), payload.data, payload.mapped});
            owners.push_back(std::move(payload.owner));
        }
    }
    ends.push_back(copies.size());
    if (allow_exchange && cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false))
        std::fprintf(stderr,
                     "runtime_routed_admission_prepared groups=%zu exchanges=%zu bytes=%zu "
                     "backup_misses=%zu allocation_misses=%zu source_misses=%zu\n",
                     submitted, exchanges, bytes, backup_misses, allocation_misses, source_misses);
    if (copies.empty())
        return 0;
    // Every pageable backup needs a pinned DMA destination before any
    // resident mapping is published or its old payload is overwritten.
    std::size_t prepared_backup_bytes = 0, staged_backup_bytes = 0, direct_pinned_backup_bytes = 0;
    for (const auto& backup : backups) {
        const auto size = backup.target.nbytes();
        if (size > SIZE_MAX - prepared_backup_bytes)
            throw std::overflow_error("resident backup size overflows");
        prepared_backup_bytes += size;
        if (backup.pinned)
            direct_pinned_backup_bytes += size;
        else
            staged_backup_bytes += size;
    }
    if (staged_backup_bytes > SIZE_MAX - pageable)
        throw std::overflow_error("resident upload and backup packet size overflows");
    const auto required_packet = pageable + staged_backup_bytes;
    const auto host_charge_after_prepare = cuda::tensor_host_bytes.load(std::memory_order_relaxed);
    const auto net_host_growth =
        host_charge_after_prepare - std::min(host_charge_after_prepare, host_charge_before_prepare);
    // Payload is the minimum debit even when an idle allocator block was
    // reused. Net charge also covers padding and recovered source storage.
    const auto physical_debit = std::max(staged_backup_bytes, net_host_growth);
    if (physical_debit > host_free) {
        if (diagnostic)
            ++diagnostic->final_headroom_rejections;
        return 0;
    }
    auto spare = host_free - physical_debit;
    if (allow_exchange && explicit_jobs.empty() && (physical_debit || required_packet > packet_capacity)) {
        // Zero shortage refreshes headroom without evicting sources.
        const std::unordered_set<std::uint64_t> protected_keys;
        const auto refreshed = reserve_backup(0, protected_keys);
        // This snapshot already sees committed pages; do not debit twice.
        spare = std::min(spare, refreshed[1]);
    }
    const auto before_packet = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    reuse_routed_idle_packet(*slot, idle_packet, required_packet, device.index);
    idle_packet.owner = {};
    const auto actual_packet_capacity = slot->packet.defined() ? slot->packet.nbytes() : 0;
    if (required_packet > actual_packet_capacity) {
        if (allow_exchange && explicit_jobs.empty() && !physical_debit && required_packet <= packet_capacity) {
            // A callback may have replaced the leased slot. Fall back to
            // the ordinary growth check with a fresh physical snapshot.
            const std::unordered_set<std::uint64_t> protected_keys;
            spare = std::min(spare, reserve_backup(0, protected_keys)[1]);
        }
        constexpr auto limit = static_cast<std::size_t>(INT64_MAX);
        if (required_packet > limit)
            throw std::overflow_error("resident upload packet is too large");
        // Credit only an old packet whose final owner this reset releases.
        // A retained view must keep its physical charge and original bytes.
        const auto released_packet =
            slot->packet.defined() && slot->packet.storage().use_count() == 1 ? slot->packet.nbytes() : 0;
        const auto room = spare + std::min(released_packet, SIZE_MAX - spare);
        if (required_packet > room) {
            if (diagnostic)
                ++diagnostic->final_headroom_rejections;
            return 0;
        }
        const auto rounded = std::bit_ceil(required_packet);
        const auto capacity = std::max(required_packet, std::min({rounded, room, limit}));
        const cuda::PinnedReclaimPause optional_packet;
        const auto options = TensorOptions{}.device(kCPU).dtype(kUInt8).pinned_memory(true);
        // The slot's former upload has finished. Release its packet before
        // growing it so idle staging does not compete with the new allocation.
        slot->packet = {};
        try {
            slot->packet = cuda::empty({static_cast<std::int64_t>(capacity)}, options);
        } catch (const ResourceExhausted&) {
            if (capacity == required_packet) {
                if (diagnostic)
                    ++diagnostic->packet_allocation_rejections;
                return 0;
            }
            try {
                slot->packet = cuda::empty({static_cast<std::int64_t>(required_packet)}, options);
            } catch (const ResourceExhausted&) {
                if (diagnostic)
                    ++diagnostic->packet_allocation_rejections;
                return 0;
            }
        }
    }
    const auto before_pack = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto packed_bytes = deferred ? 0 : pack_routed_resident_copies(copies, slot->packet);
    auto backup_offset = packed_bytes;
    if (slot->packet.defined()) {
        for (std::size_t i = 0; i < backups.size(); ++i) {
            auto& backup = backups[i];
            const auto bytes = backup.target.nbytes();
            if (backup.pinned)
                continue;
            if (bytes > slot->packet.nbytes() - backup_offset)
                throw std::logic_error("resident pageable backup exceeds its pinned packet");
            backup.staging =
                slot->packet.narrow(0, static_cast<std::int64_t>(backup_offset), static_cast<std::int64_t>(bytes));
            backup_copies[i].target = backup.staging;
            backup_offset += bytes;
        }
    }
    const auto unstaged_pageable_bytes = staged_backup_bytes - (backup_offset - packed_bytes);
    if (unstaged_pageable_bytes)
        throw std::logic_error("resident pageable backup has no pinned DMA destination");
    const auto packed_at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (explicit_jobs.empty() && (!slot->signals || !slot->signals->fits(device, ends.size()))) {
        int mapped = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device.index));
        slot->signals.reset();
        if (mapped) {
            try {
                slot->signals = cuda::make_graph_resource<RoutedResidentSignals>(device, ends.size());
            } catch (const ResourceExhausted&) {
            }
        }
    }
    const auto signals = explicit_jobs.empty() ? slot->signals : nullptr;
    if (signals)
        signals->reset(ends.size());
    const auto before_events = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto progress = cuda::make_graph_resource<RoutedResidentUpload>(ends.size(), signals);
    const auto events_at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::shared_ptr<const RoutedLayerUpload> last;
    std::vector<std::size_t> backup_ends;
    backup_ends.reserve(ends.size());
    std::size_t backup = 0;
    const auto before_slot_clear = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    slot->sources.clear();
    slot->groups.clear();
    const auto slot_cleared_at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    for (std::size_t group = 0, begin = 0; group < ends.size(); ++group) {
        auto ready = std::make_shared<RoutedLayerUpload>(RoutedLayerUpload{progress, group});
        last = ready;
        slot->groups.push_back(ready);
        for (; begin < ends[group]; ++begin) {
            auto& change = changes[begin];
            change.ready = ready;
            slot->sources.emplace_back(change.incoming >> 32, group);
            if (change.outgoing)
                slot->sources.emplace_back(change.outgoing >> 32, group);
        }
        while (backup < backups.size() && groups[backup] == group)
            backups[backup++].ready = ready;
        backup_ends.push_back(backup);
    }
    std::vector<RoutedBackupHostCopy::Copy> host_copies;
    for (const auto& image : backups)
        if (image.staging.defined())
            host_copies.push_back({image.staging, image.target, image.owner});
    auto host_copy =
        host_copies.empty() ? nullptr : std::make_shared<RoutedBackupHostCopy>(last, std::move(host_copies), profile);
    for (auto& image : backups)
        if (image.staging.defined())
            image.host_copy = host_copy;
    std::ranges::sort(slot->sources);
    const auto duplicates = std::ranges::unique(slot->sources);
    slot->sources.erase(duplicates.begin(), duplicates.end());
    slot->device = device.index;
    slot->submission = ++submissions_;
    auto& transfer = streams_[device.index];
    if (!transfer)
        transfer = std::make_shared<cuda::Stream>(device.index);
    const auto before_readers = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto readers = deferred ? nullptr : cuda::make_graph_resource<cuda::Event>();
    if (readers)
        readers->record(producer.stream());
    const auto readers_at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto old_backups = backups_.size();
    slot->owners = owners;
    slot->ready = std::move(last);
    slot->host_copy = host_copy;
    const auto before_publish = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    try {
        backups_.insert(backups_.end(), backups.begin(), backups.end());
        publish(changes);
    } catch (...) {
        const auto error = std::current_exception();
        rollback(changes);
        backups_.resize(old_backups);
        progress->fail(error);
        if (host_copy)
            host_copy->fail(error);
        slot->ready.reset();
        slot->owners.clear();
        slot->host_copy.reset();
        throw;
    }
    const auto published_at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (deferred) {
        try {
            // The existing upload owns the source images. The worker owns
            // target views, packet, stream and progress, never caller locals.
            submit_routed_resident_upload(progress, std::move(copies), std::move(ends), slot->packet, producer,
                                          transfer);
        } catch (...) {
            const auto error = std::current_exception();
            rollback(changes);
            progress->fail(error);
            slot->ready.reset();
            slot->owners.clear();
            slot->sources.clear();
            slot->groups.clear();
            throw;
        }
        return bytes;
    }
    // The admission worker must submit every device operation before
    // the next graph can wait on host service. Transfers still complete
    // asynchronously and publish readiness per layer.
    try {
        transfer->wait(*readers);
        // Complete the layer's backups before replacing any of its weights.
        // An idle tail in the upload packet can receive pageable backups.
        RoutedResidentSubmitProfile submit_profile;
        const auto before_submit = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        queue_routed_resident_copies(
            copies, ends, slot->packet, cuda::StreamHandle(transfer->device(), transfer->get(), transfer), *progress,
            backup_copies, backup_ends, allow_exchange ? 0 : routed_dma_mode(), profile ? &submit_profile : nullptr);
        if (profile)
            std::fprintf(
                stderr,
                "runtime_routed_admission_transfer groups=%zu packed_bytes=%zu staged_backup_bytes=%zu "
                "prepare_ms=%.3f pack_ms=%.3f submit_ms=%.3f packet_ms=%.3f "
                "ready_publish_ms=%.3f signals_setup_ms=%.3f event_create_ms=%.3f reader_event_ms=%.3f "
                "slot_release_ms=%.3f publish_ms=%.3f new_events=%zu published_images=%zu backup_images=%zu "
                "backup_allocate_ms=%.3f backup_allocate_calls=%zu backup_allocate_bytes=%zu "
                "submit_d2h_ms=%.3f submit_d2h_calls=%zu submit_d2h_bytes=%zu "
                "submit_h2d_ms=%.3f submit_h2d_batches=%zu submit_h2d_ranges=%zu submit_h2d_bytes=%zu "
                "submit_record_stream_ms=%.3f submit_record_stream_calls=%zu "
                "submit_landing_ms=%.3f submit_landing_calls=%zu submit_event_ms=%.3f submit_event_calls=%zu "
                "submit_stream_query_ms=%.3f submit_stream_query_calls=%zu "
                "direct_pinned_backup_bytes=%zu unstaged_pageable_bytes=%zu "
                "backup_alloc_pin_ms=%.3f backup_alloc_pin_calls=%zu "
                "backup_alloc_pool_ms=%.3f backup_alloc_pool_wait_ms=%.3f backup_alloc_pool_locked_ms=%.3f "
                "backup_alloc_pool_hits=%zu backup_alloc_pool_misses=%zu "
                "backup_alloc_new_ms=%.3f backup_alloc_new_calls=%zu backup_alloc_new_bytes=%zu "
                "backup_alloc_owner_ms=%.3f backup_alloc_owner_calls=%zu\n",
                ends.size(), packed_bytes, backup_offset - packed_bytes,
                std::chrono::duration<double, std::milli>(before_pack - before_prepare).count(),
                std::chrono::duration<double, std::milli>(packed_at - before_pack).count(),
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before_submit).count(),
                std::chrono::duration<double, std::milli>(before_pack - before_packet).count(),
                std::chrono::duration<double, std::milli>(before_submit - packed_at).count(),
                std::chrono::duration<double, std::milli>(before_events - packed_at).count(),
                std::chrono::duration<double, std::milli>(events_at - before_events).count(),
                std::chrono::duration<double, std::milli>(readers_at - before_readers).count(),
                std::chrono::duration<double, std::milli>((slot_cleared_at - before_slot_clear) +
                                                          (before_publish - readers_at))
                    .count(),
                std::chrono::duration<double, std::milli>(published_at - before_publish).count(),
                ends.size() + std::size_t(readers != nullptr), changes.size(), backups.size(), backup_allocate_ms,
                backup_allocate_calls, backup_allocate_bytes, submit_profile.d2h_ms, submit_profile.d2h_calls,
                submit_profile.d2h_bytes, submit_profile.h2d_ms, submit_profile.h2d_batches, submit_profile.h2d_ranges,
                submit_profile.h2d_bytes, submit_profile.record_stream_ms, submit_profile.record_stream_calls,
                submit_profile.landing_ms, submit_profile.landing_calls, submit_profile.event_ms,
                submit_profile.event_calls, submit_profile.stream_query_ms, submit_profile.stream_query_calls,
                direct_pinned_backup_bytes, unstaged_pageable_bytes, backup_allocation_profile.pinned_ms,
                backup_allocation_profile.pinned_calls, backup_allocation_profile.pool_ms,
                backup_allocation_profile.pool_wait_ms, backup_allocation_profile.pool_locked_ms,
                backup_allocation_profile.pool_hits, backup_allocation_profile.pool_misses,
                backup_allocation_profile.new_ms, backup_allocation_profile.new_calls,
                backup_allocation_profile.new_bytes, backup_allocation_profile.owner_ms,
                backup_allocation_profile.owner_calls);
        // Every GPU fence is now recorded. Keep the CPU-tail dispatch out
        // of the existing GPU submission timing range.
        submit_routed_backup_host_copy(host_copy);
        // Fixed slots can be read by prefill as soon as they are published.
        if (!explicit_jobs.empty())
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(producer.stream(), slot->ready->wait_recorded().get(), 0));
    } catch (...) {
        const auto error = std::current_exception();
        try {
            transfer->synchronize();
        } catch (...) {
            std::terminate();
        }
        progress->fail(error);
        if (host_copy)
            host_copy->fail(error);
        std::rethrow_exception(error);
    }
    if (replaced)
        replaced->assign(replaced_slots.begin(), replaced_slots.end());
    return bytes;
}


} // namespace tyloi::weights
