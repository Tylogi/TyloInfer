#include "engine/weights/rows/packet.h"
#include "engine/weights/rows/cache.h"
#include "engine/weights/encoding/rows.h"
#include "engine/weights/prefetch.h"
#include "engine/weights/source/mapped.h"
#include "engine/backends/cpu/native/host_parallel.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace tyloi::weights {
struct RowPacketRead::Source {
    std::vector<Shard> shards;
    std::int64_t rows;
    std::size_t stride;
    bool parallel;
};
namespace {
using RowClock = std::chrono::steady_clock;
struct RowReadProfile {
    std::uint64_t reader, request;
    std::size_t rows, bytes;
    RowClock::time_point prepare = RowClock::now(), issued{}, started{}, finished{};
    std::atomic<unsigned> state{0}; // queued, reading, completed
    bool failed = false;

    RowReadProfile(std::uint64_t reader, std::uint64_t request, std::size_t rows, std::size_t bytes)
        : reader(reader), request(request), rows(rows), bytes(bytes) {}
    void report(const char* action, RowClock::time_point wait_start, unsigned entered,
                bool future_failed = false) const {
        const auto elapsed = std::chrono::duration<double, std::milli>(RowClock::now() - wait_start).count();
        const auto complete = state.load(std::memory_order_acquire) == 2;
        const auto read_ms = complete ? std::chrono::duration<double, std::milli>(finished - started).count() : 0.;
        const auto prepare_ms =
            issued == RowClock::time_point{} ? 0. : std::chrono::duration<double, std::milli>(issued - prepare).count();
        if (elapsed < 1. && read_ms < 1. && prepare_ms < 1. && !future_failed && !failed)
            return;
        const auto queued_ms = complete ? std::chrono::duration<double, std::milli>(started - issued).count() : 0.;
        // issue_to_start includes assembly of the public prefetch group, and
        // read_ms overlaps foreground work. Neither is additive to wait_ms.
        const bool direct = action[0] == 'd';
        std::fprintf(stderr,
                     "runtime_row_packet_wait action=%s reader=%llu request=%llu rows=%zu bytes=%zu "
                     "wait_ms=%.6f sync_ms=%.6f prepare_ms=%.6f issue_to_start_ms=%.6f read_ms=%.6f "
                     "entered_state=%u completed=%u failed=%u\n",
                     action, static_cast<unsigned long long>(reader), static_cast<unsigned long long>(request), rows,
                     bytes, direct ? 0. : elapsed, direct ? elapsed : 0., prepare_ms, queued_ms, read_ms, entered,
                     unsigned(complete), unsigned(future_failed || failed));
    }
};

struct Job {
    std::shared_ptr<const RowPacketRead::Source> source;
    std::vector<std::int64_t> ids;
    DenseTensor packet;
};
void read(Job& job) {
    const auto& source = *job.source;
    auto* data = static_cast<std::byte*>(job.packet.data_ptr());
    if (job.packet.nbytes())
        std::memset(data, 0, job.packet.nbytes());
    std::vector<std::vector<RowPacketRead::Row>> requests(source.shards.size());
    for (std::size_t i = 0; i < job.ids.size(); ++i)
        requests[std::size_t(job.ids[i] / source.rows)].emplace_back(job.ids[i] % source.rows,
                                                                     data + i * source.stride);
    std::vector<std::size_t> active;
    for (std::size_t i = 0; i < requests.size(); ++i)
        if (!requests[i].empty())
            active.push_back(i);
    const auto run = [&](std::int64_t begin, std::int64_t end) {
        for (auto i = begin; i < end; ++i) {
            const auto index = active[std::size_t(i)];
            const auto& shard = source.shards[index];
            if (!shard.cache) {
                shard.read(requests[index]);
                continue;
            }
            std::vector<RowPacketRead::Row> missing;
            std::vector<std::pair<std::byte*, const std::byte*>> aliases;
            std::unordered_map<std::int64_t, std::byte*> selected;
            for (const auto& [row, target] : requests[index]) {
                if (shard.cache->copy(row, target, shard.row_bytes))
                    continue;
                const auto [found, fresh] = selected.emplace(row, target);
                if (fresh)
                    missing.emplace_back(row, target);
                else
                    aliases.emplace_back(target, found->second);
            }
            if (!missing.empty()) {
                const MappedPrefetchScope copied(missing.size() > 128, true);
                shard.read(missing);
            }
            for (const auto& [row, target] : missing)
                shard.cache->insert(row, target, shard.row_bytes);
            for (const auto& [target, original] : aliases)
                std::memcpy(target, original, shard.row_bytes);
        }
    };
    if (source.parallel && active.size() > 1)
        host_parallel_for(0, static_cast<std::int64_t>(active.size()), 1,
                          static_cast<int>(std::min<std::size_t>(active.size(), 8)), run);
    else
        run(0, static_cast<std::int64_t>(active.size()));
}
void read_profiled(Job& job, const std::shared_ptr<RowReadProfile>& profile) {
    if (!profile) {
        read(job);
        return;
    }
    profile->started = RowClock::now();
    profile->state.store(1, std::memory_order_release);
    try {
        read(job);
    } catch (...) {
        profile->failed = true;
        profile->finished = RowClock::now();
        profile->state.store(2, std::memory_order_release);
        throw;
    }
    profile->finished = RowClock::now();
    profile->state.store(2, std::memory_order_release);
}
} // namespace

struct RowPacketRead::Impl {
    std::shared_ptr<const Source> source;
    std::vector<std::int64_t> ids, shape;
    std::future<DenseTensor> pending;
    std::shared_ptr<RowReadProfile> pending_profile;
    std::uint64_t profile_reader = 0, profile_sequence = 0;
    std::shared_ptr<RowReadProfile> profile(std::size_t rows) {
        if (!profile_reader)
            return {};
        return std::make_shared<RowReadProfile>(profile_reader, ++profile_sequence, rows, rows * source->stride);
    }
    void validate(const std::vector<std::int64_t>& selected, const std::vector<std::int64_t>& dimensions) const {
        std::int64_t count = 1;
        for (const auto size : dimensions) {
            if (size < 0 || (size && count > std::numeric_limits<std::int64_t>::max() / size))
                throw std::overflow_error("row packet shape overflows");
            count *= size;
        }
        if (static_cast<std::uint64_t>(count) != selected.size())
            throw std::invalid_argument("row packet shape differs");
        if (count && std::uint64_t(count) > std::uint64_t(INT64_MAX) / source->stride)
            throw std::overflow_error("row packet byte count overflows");
        for (const auto id : selected)
            if (id < 0 || std::uint64_t(id / source->rows) >= source->shards.size() ||
                id % source->rows >= source->shards[std::size_t(id / source->rows)].rows)
                throw std::out_of_range("row packet ID exceeds source");
    }
    std::shared_ptr<Job> make_job(const std::vector<std::int64_t>& selected) const {
        auto job = std::make_shared<Job>();
        job->source = source;
        job->ids = selected;
        job->packet =
            cuda::empty({static_cast<std::int64_t>(selected.size()), static_cast<std::int64_t>(source->stride)},
                        TensorOptions().dtype(kUInt8).device(kCPU));
        return job;
    }
};

std::shared_ptr<const RowPacketRead::Source> RowPacketRead::source(std::vector<Shard> shards, std::int64_t rows,
                                                                   std::size_t stride) {
    if (shards.empty() || rows <= 0 || !stride || stride > std::size_t(INT64_MAX))
        throw std::invalid_argument("invalid fixed row packet source");
    bool parallel = true;
    for (std::size_t i = 0; i < shards.size(); ++i) {
        const auto& shard = shards[i];
        if (shard.rows <= 0 || shard.rows > rows || (i + 1 < shards.size() && shard.rows != rows) || !shard.row_bytes ||
            shard.row_bytes > stride || !shard.read)
            throw std::invalid_argument("invalid row packet shard");
        parallel &= shard.parallel;
    }
    return std::make_shared<Source>(Source{std::move(shards), rows, stride, parallel});
}
RowPacketRead::RowPacketRead(std::shared_ptr<const Source> source) : impl_(std::make_unique<Impl>()) {
    if (!source)
        throw std::invalid_argument("missing row packet source");
    impl_->source = std::move(source);
    const auto* trace = cuda::env_lookup("TYLOINFER_TRACE_MOE_SERVE");
    if (trace && (trace[0] == '2' || trace[0] == '3')) {
        static std::atomic<std::uint64_t> readers{0};
        impl_->profile_reader = readers.fetch_add(1, std::memory_order_relaxed) + 1;
    }
}
RowPacketRead::~RowPacketRead() { clear(); }
bool RowPacketRead::issue(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape,
                          RowPrefetchGroup* group) {
    impl_->validate(ids, shape);
    if (!impl_->source->parallel)
        return false;
    if (impl_->pending.valid() && impl_->ids == ids && impl_->shape == shape)
        return true;
    if (group)
        group->require_new_reader(this);
    clear();
    auto profile = impl_->profile(ids.size());
    auto job = impl_->make_job(ids);
    if (profile)
        profile->issued = RowClock::now();
    std::packaged_task<DenseTensor()> task([job, profile] {
        read_profiled(*job, profile);
        return std::move(job->packet);
    });
    auto pending = task.get_future();
    submit_row_prefetch(this, std::packaged_task<void()>([task = std::move(task)]() mutable { task(); }), group);
    impl_->ids = ids;
    impl_->shape = shape;
    impl_->pending = std::move(pending);
    impl_->pending_profile = std::move(profile);
    return true;
}
DenseTensor RowPacketRead::collect(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) {
    impl_->validate(ids, shape);
    if (impl_->pending.valid() && impl_->ids == ids && impl_->shape == shape) {
        auto pending = std::move(impl_->pending);
        auto profile = std::move(impl_->pending_profile);
        impl_->ids.clear();
        impl_->shape.clear();
        if (!profile)
            return pending.get();
        const auto entered = profile->state.load(std::memory_order_acquire);
        const auto started = RowClock::now();
        try {
            auto result = pending.get();
            profile->report("collect", started, entered);
            return result;
        } catch (...) {
            profile->report("collect", started, entered, true);
            throw;
        }
    }
    clear();
    auto profile = impl_->profile(ids.size());
    auto job = impl_->make_job(ids);
    if (profile)
        profile->issued = RowClock::now();
    try {
        read_profiled(*job, profile);
    } catch (...) {
        if (profile)
            profile->report("direct", profile->prepare, 0, true);
        throw;
    }
    if (profile)
        profile->report("direct", profile->prepare, 0);
    return std::move(job->packet);
}
void RowPacketRead::clear() {
    if (impl_->pending.valid()) {
        if (const auto& profile = impl_->pending_profile) {
            const auto entered = profile->state.load(std::memory_order_acquire);
            const auto started = RowClock::now();
            impl_->pending.wait();
            profile->report("clear", started, entered);
        } else
            impl_->pending.wait();
    }
    impl_->pending_profile.reset();
    impl_->pending = {};
    impl_->ids.clear();
    impl_->shape.clear();
}

std::shared_ptr<const RowPacketRead::Source> dense_row_packet_source(const std::vector<Tensor>& tables,
                                                                     std::int64_t rows) {
    if (tables.empty())
        throw std::invalid_argument("missing dense row tables");
    const auto width = tables.front().size(1);
    const auto dtype = tables.front().scalar_type();
    const auto bytes = std::size_t(width) * scalar_size(dtype);
    std::vector<RowPacketRead::Shard> shards;
    for (const auto& table : tables) {
        const auto reader = table.representation<Rows>();
        if (!reader || !reader->dense_source() || table.size(1) != width || table.scalar_type() != dtype)
            throw std::invalid_argument("dense row packet sources differ");
        shards.push_back({table.size(0), bytes, reader->parallel_reads(),
                          [table](const auto& selected) { table.representation<Rows>()->read_rows(selected); },
                          make_row_cache()});
    }
    return RowPacketRead::source(std::move(shards), rows, bytes);
}
} // namespace tyloi::weights
