#include "engine/backends/cuda/executor/qsa/ram_cache.h"
#include "components/error.h"
#include "engine/backends/cuda/kernels/attention/qsa/ram.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/dma_batch.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/generation/prefill/budget.h"
#include "engine/memory/host.h"
#include "engine/memory/budget.h"
#include "engine/backends/cpu/native/host_parallel.h"
#include "engine/tensor/encoding/qsa/tq_cpu.h"
#include <algorithm>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
#include <tuple>
#include <utility>

namespace tyloi::cuda {

bool qsa_host_metadata_enabled(int device, bool preferred) {
    const auto* override = env_lookup("TYLOINFER_QSA_HOST_METADATA");
    if (override && *override)
        preferred = std::strcmp(override, "1") == 0;
    if (!preferred)
        return false;
    int mapped = 0, unified = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device));
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&unified, cudaDevAttrUnifiedAddressing, device));
    return mapped && unified;
}

DenseTensor qsa_descriptor_table(std::int64_t rows, std::int64_t stride, const TensorOptions& options, bool mapped) {
    const auto bytes = options.dtype(kUInt8);
    if (!mapped)
        return cuda::zeros({rows, stride}, bytes);
    auto host = cuda::zeros({rows, stride}, bytes.device(kCPU).pinned_memory(true));
    void* address = nullptr;
    TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&address, host.data_ptr(), 0));
    auto view = make_contiguous_view(address, std::array{rows, stride}, kUInt8, bytes.target_device());
    auto storage = std::make_shared<TensorStorage>();
    storage->base = address;
    storage->bytes = view.nbytes();
    storage->device = host.device();
    storage->pinned = true;
    storage->owner = std::make_shared<DenseTensor>(std::move(host));
    return DenseTensor(std::move(storage), view);
}

namespace qsa = ::tyloinfer::qsa;
namespace {
void check(int code) { TYLOINFER_CUDA_CHECK(cudaError_t(code)); }
std::size_t setting(const char* name, std::size_t fallback = 0) {
    const auto* value = tyloi::cuda::env_lookup(name);
    if (!value || !*value)
        return fallback;
    std::size_t used = 0;
    const auto result = std::stoull(value, &used);
    if (value[0] == '-' || used != std::strlen(value))
        throw std::invalid_argument(std::string("Invalid ") + name);
    return std::size_t(result);
}
std::size_t tq4_bytes(int rows) { return qsa::ram_tq4_image_bytes(std::size_t(rows)); }
qsa::MicroblockImage copy(const qsa::RamKvImage& image) {
    qsa::MicroblockImage result;
    result.key.assign(image.key, image.key + image.key_bytes);
    result.value.assign(image.value, image.value + image.value_bytes);
    result.key_bits = image.key_bits;
    result.value_bits = image.value_bits;
    result.key_state_bits = image.key_state_bits;
    result.value_state_bits = image.value_state_bits;
    return result;
}
struct RamAccount {
    std::atomic<std::size_t> physical{0}, logical{0}, target{0}, restore_target{0}, restore_shared{0},
        shared_prefix_ram{0}, reserved{0};
    std::size_t charged_ram() const {
        const auto bytes = logical.load();
        return std::max(reserved.load(), bytes - std::min(bytes, shared_prefix_ram.load()));
    }
    std::size_t wanted_ram() const {
        const auto bytes = std::max(target.load(), restore_target.load());
        return std::max(reserved.load(),
                        bytes - std::min(bytes, std::max(shared_prefix_ram.load(), restore_shared.load())));
    }
    std::mutex owner_mutex;
    QsaRamCache* owner = nullptr;
    bool can_spill = false;
};
struct DescriptorCharge {
    std::shared_ptr<void> owner;
    std::shared_ptr<RamAccount> account;
    std::size_t bytes;

    DescriptorCharge(std::shared_ptr<void> backing, const std::shared_ptr<RamAccount>& pool, std::size_t charge)
        : owner(std::move(backing)), account(pool), bytes(charge) {
        account->physical.fetch_add(bytes);
    }
    ~DescriptorCharge() {
        owner.reset();
        account->physical.fetch_sub(bytes);
    }
};

void charge_descriptor(const DenseTensor& table, const std::shared_ptr<RamAccount>& pool) {
    if (table.is_pinned()) {
        auto& owner = table.storage()->owner;
        owner = std::make_shared<DescriptorCharge>(owner, pool, table.nbytes());
    }
}

struct PrefillTransfer {
    std::shared_ptr<RamAccount> account;
    std::size_t charge = 0, packet_bytes = 0;
    std::array<::tyloi::DenseTensor, 2> packets, records;
    std::array<std::vector<qsa::RamKvImagePtr>, 2> readers;
    std::array<cudaEvent_t, 2> done{};
    ~PrefillTransfer() {
        for (auto event : done)
            if (event) {
                (void)cudaEventSynchronize(event);
                (void)cudaEventDestroy(event);
            }
        if (charge)
            account->physical.fetch_sub(charge);
    }
};
struct RamForegroundCodec {
    std::atomic<bool>& flag;
    bool previous;
    explicit RamForegroundCodec(std::atomic<bool>& value) : flag(value), previous(value.exchange(true)) {}
    ~RamForegroundCodec() { flag.store(previous); }
};
struct RamPinnedPool;
void trim_pinned_pool(const std::shared_ptr<RamPinnedPool>& pool);
std::size_t release_idle_pinned_pool(const std::shared_ptr<RamPinnedPool>& pool);
struct RamClaims {
    std::vector<std::uint8_t>& marks;
    std::vector<std::size_t> ids;
    bool active = true;
    RamClaims(std::vector<std::uint8_t>& storage, std::size_t capacity, std::size_t count) : marks(storage) {
        if (marks.size() < capacity)
            marks.resize(capacity);
        ids.reserve(count);
    }
    void add(std::size_t id) {
        if (!marks.at(id)) {
            ids.push_back(id);
            marks[id] = 1;
        }
    }
    void clear() noexcept {
        if (active) {
            for (auto id : ids)
                marks[id] = 0;
            active = false;
        }
    }
    ~RamClaims() { clear(); }
};
struct RamRetirement {
    cudaEvent_t done = nullptr;
    std::vector<qsa::RamKvChange> owners;
    ::tyloi::DenseTensor descriptors, ids, host_descriptors, host_ids;
    const qsa::RamBlockView* mapped_descriptors = nullptr;
    const std::int32_t* mapped_ids = nullptr;
    std::shared_ptr<void> temporary;
};
struct RamWorker {
    int device;
    cudaStream_t stream;
    std::weak_ptr<const Executor::BudgetLink> binding;
    std::optional<std::size_t> ram_limit;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::pair<std::uint64_t, std::packaged_task<void()>>> jobs;
    std::vector<std::weak_ptr<RamAccount>> accounts;
    qsa::RamKvPrefixImages prefix_images;
    std::shared_ptr<RamAccount> pool_account = std::make_shared<RamAccount>();
    std::atomic<std::size_t> workspace_bytes{0};
    std::shared_ptr<RamPinnedPool> pinned_pool;
    std::shared_ptr<PrefillTransfer> prefill_transfer;
    tyloi::HostParallelPool cpu_codecs;
    // Cache calls are serialized on their owning model thread. Collect all
    // layers' finished publications instead of retaining a previous layer's
    // obsolete pinned images until that layer runs again.
    std::mutex retired_mutex;
    std::vector<RamRetirement> retired;
    std::vector<RamRetirement> publications;
    unsigned publication_depth = 0;
    int publication_count = 0;
    cudaStream_t publication_stream = nullptr;
    std::array<qsa::RamPublication, qsa::ram_inline_publication_capacity> publication_updates{};
    RamRetirement publication_owners;
    void flush_publications() {
        if (!publication_count)
            return;
        const MfqCudaGuard guard(device);
        check(qsa::tq_publish_ram_batch(publication_updates.data(), publication_count, publication_stream));
        if (!publication_owners.done)
            check(cudaEventCreateWithFlags(&publication_owners.done, cudaEventDisableTiming));
        check(cudaEventRecord(publication_owners.done, publication_stream));
        retire(std::move(publication_owners));
        publication_owners = {};
        publication_count = 0;
    }
    void defer_publication(qsa::RamBlockView* sources, qsa::TqBlockView* live, int count, RamRetirement pending) {
        const auto current = mfq_current_cuda_stream();
        if (publication_count &&
            (publication_stream != current || publication_count + count > qsa::ram_inline_publication_capacity))
            flush_publications();
        publication_stream = current;
        const auto* ids = pending.host_ids.data_ptr<std::int32_t>();
        const auto* records = pending.host_descriptors.data_ptr<qsa::RamBlockView>();
        for (int i = 0; i < count; ++i) {
            auto* destination = sources + ids[i];
            int slot = 0;
            // Several updates to one block must retain their serial ordering.
            while (slot < publication_count && publication_updates[slot].destination != destination)
                ++slot;
            if (slot == publication_count)
                ++publication_count;
            publication_updates[slot] = {destination, live ? live + ids[i] : nullptr, records[i]};
        }
        if (!publication_owners.host_ids.defined())
            publication_owners = std::move(pending);
        else {
            auto& owners = publication_owners.owners;
            owners.insert(owners.end(), std::make_move_iterator(pending.owners.begin()),
                          std::make_move_iterator(pending.owners.end()));
            pending.owners.clear();
            publications.push_back(std::move(pending));
        }
    }
    // Model-thread scratch shared by its layers. Clear only selected IDs,
    // keeping union construction independent of the total context length.
    std::vector<std::uint8_t> claims;
    std::uint64_t next_job = 0;
    std::atomic<std::uint64_t> running_job{0}, urgent_through{0};
    bool stop = false;
    std::thread worker;
    RamWorker(int device, cudaStream_t stream, std::weak_ptr<const Executor::BudgetLink> binding,
              std::optional<std::size_t> ram_limit)
        : device(device), stream(stream), binding(std::move(binding)), ram_limit(ram_limit),
          cpu_codecs([device](std::size_t) { check(cudaSetDevice(device)); }), worker([this] {
              for (;;) {
                  std::pair<std::uint64_t, std::packaged_task<void()>> task;
                  {
                      std::unique_lock<std::mutex> lock(mutex);
                      changed.wait(lock, [&] { return stop || !jobs.empty(); });
                      if (jobs.empty())
                          return;
                      task = std::move(jobs.front());
                      jobs.pop_front();
                  }
                  running_job.store(task.first);
                  task.second();
                  running_job.store(0);
              }
          }) {}
    ~RamWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
            changed.notify_all();
        }
        worker.join();
        if (publication_count) {
            try {
                flush_publications();
            } catch (...) {
                (void)cudaStreamSynchronize(publication_stream);
            }
        }
        for (auto& p : retired)
            if (p.done) {
                (void)cudaEventSynchronize(p.done);
                (void)cudaEventDestroy(p.done);
            }
        for (auto& p : publications)
            if (p.done)
                (void)cudaEventDestroy(p.done);
        try {
            if (auto* budget = host_budget())
                budget->share_ram(this, 0);
        } catch (...) {
        }
    }
    engine::Budget* host_budget() const noexcept {
        if (const auto link = binding.lock())
            return link->value;
        return nullptr;
    }
    void reserve_host_pinning(std::size_t bytes) const {
        if (auto* budget = host_budget())
            budget->reserve_host_pinning(Device(kCUDA, device), bytes);
    }
    std::size_t collect() {
        std::vector<RamRetirement> ready;
        {
            std::lock_guard<std::mutex> lock(retired_mutex);
            for (auto it = retired.begin(); it != retired.end();) {
                const auto status = cudaEventQuery(it->done);
                if (status == cudaSuccess) {
                    ready.push_back(std::move(*it));
                    it = retired.erase(it);
                } else {
                    if (status != cudaErrorNotReady)
                        check(status);
                    ++it;
                }
            }
        }
        // Releasing a slab can enter an allocator. Keep this outside the
        // retirement lock so model publication and codec work can proceed.
        const auto completed = ready.size();
        for (auto& p : ready) {
            if (p.host_ids.defined()) {
                // Its event has completed. Re-record it only after this whole
                // publication is acquired again, together with its buffers.
                p.owners.clear();
                publications.push_back(std::move(p));
            } else {
                check(cudaEventDestroy(p.done));
                p.done = nullptr;
            }
        }
        ready.clear();
        if (prefill_transfer)
            for (std::size_t slot = 0; slot < prefill_transfer->readers.size(); ++slot) {
                auto& readers = prefill_transfer->readers[slot];
                if (readers.empty())
                    continue;
                const auto status = cudaEventQuery(prefill_transfer->done[slot]);
                if (status == cudaSuccess)
                    readers.clear();
                else if (status != cudaErrorNotReady)
                    check(status);
            }
        trim_pinned_pool(pinned_pool);
        return completed;
    }
    RamRetirement publication(std::size_t count, const ::tyloi::TensorOptions& options, bool mapped) {
        auto best = publications.end();
        for (auto it = publications.begin(); it != publications.end(); ++it)
            if (std::size_t(it->host_ids.numel()) >= count &&
                (best == publications.end() || it->host_ids.numel() < best->host_ids.numel()))
                best = it;
        if (best != publications.end()) {
            auto result = std::move(*best);
            *best = std::move(publications.back());
            publications.pop_back();
            return result;
        }
        std::size_t capacity = 1;
        while (capacity < count)
            capacity *= 2;
        ResidentAllocationScope resident;
        RamRetirement result;
        result.host_ids = ::tyloi::cuda::empty(
            {int64_t(capacity)}, options.device(::tyloi::kCPU).dtype(::tyloi::kInt32).pinned_memory(true));
        result.host_descriptors =
            ::tyloi::cuda::empty({int64_t(capacity * sizeof(qsa::RamBlockView))},
                                 options.device(::tyloi::kCPU).dtype(::tyloi::kUInt8).pinned_memory(true));
        if (mapped) {
            void* pointer = nullptr;
            check(cudaHostGetDevicePointer(&pointer, result.host_ids.data_ptr(), 0));
            result.mapped_ids = static_cast<const std::int32_t*>(pointer);
            check(cudaHostGetDevicePointer(&pointer, result.host_descriptors.data_ptr(), 0));
            result.mapped_descriptors = static_cast<const qsa::RamBlockView*>(pointer);
        } else {
            result.ids = ::tyloi::cuda::empty({int64_t(capacity)}, options.dtype(::tyloi::kInt32));
            result.descriptors =
                ::tyloi::cuda::empty({int64_t(capacity * sizeof(qsa::RamBlockView))}, options.dtype(::tyloi::kUInt8));
        }
        pool_account->physical.fetch_add(result.host_ids.nbytes() + result.host_descriptors.nbytes());
        return result;
    }
    std::size_t release_readers() {
        std::vector<std::vector<qsa::RamKvChange>> ready;
        {
            std::lock_guard<std::mutex> lock(retired_mutex);
            for (auto& p : retired) {
                if (p.owners.empty())
                    continue;
                const auto status = cudaEventQuery(p.done);
                if (status == cudaSuccess)
                    ready.push_back(std::move(p.owners));
                else if (status != cudaErrorNotReady)
                    check(status);
            }
        }
        // Background work may return image slots, but must not cudaFreeHost
        // transfer descriptors or release model-stream GPU allocations. Such
        // frees can wait for a host-served graph that the model is submitting.
        // Keep the empty retirement records for the model thread's collect().
        return ready.size();
    }
    void retire(RamRetirement pending) {
        std::lock_guard<std::mutex> lock(retired_mutex);
        retired.push_back(std::move(pending));
    }
    std::future<void> submit(std::function<void()> work, std::uint64_t& sequence) {
        std::packaged_task<void()> task(std::move(work));
        auto result = task.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (next_job == std::numeric_limits<std::uint64_t>::max())
                throw std::overflow_error("QSA RAM worker sequence exhausted");
            sequence = ++next_job;
            jobs.emplace_back(sequence, std::move(task));
            changed.notify_one();
        }
        return result;
    }
    void prioritize(std::uint64_t through) {
        auto previous = urgent_through.load();
        while (previous < through && !urgent_through.compare_exchange_weak(previous, through)) {
        }
    }
    std::optional<std::size_t> capacity_limit() const {
        if (ram_limit)
            return ram_limit;
        const auto* cap = tyloi::cuda::env_lookup("TYLOINFER_KV_RAM_LIMIT_BYTES");
        return cap && *cap ? std::optional<std::size_t>(setting("TYLOINFER_KV_RAM_LIMIT_BYTES")) : std::nullopt;
    }
    std::size_t reclaim_capacity(std::size_t per_cache) {
        const auto physical = pool_account->physical.load();
        std::size_t logical = 0, count = 0;
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (const auto& weak : accounts)
                if (auto a = weak.lock()) {
                    const auto bytes = a->charged_ram();
                    logical += bytes;
                    count += bytes || a->wanted_ram();
                }
        }
        const auto free = tyloi::sample_host_memory().headroom();
        const auto workspace = workspace_bytes.load();
        const auto shortage =
            qsa::ram_kv_shared_reclaim_bytes(free, physical, logical, count, workspace, per_cache, capacity_limit());
        auto* budget = host_budget();
        const auto released = budget && shortage && *shortage ? budget->reclaim_ram_capacity_to(free + *shortage) : 0;
        if (tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ"))
            std::fprintf(stderr,
                         "native_qsa_ram_reclaim free=%zu physical=%zu logical=%zu layers=%zu workspace=%zu "
                         "per_layer=%zu feasible=%d requested=%zu released=%zu\n",
                         free, physical, logical, count, workspace, per_cache, int(bool(shortage)),
                         shortage.value_or(0), released);
        return released;
    }
    std::size_t last_reservation = 0, last_reservation_free = 0;
    std::size_t budget() {
        std::size_t physical = pool_account->physical.load(), logical = 0, target = 0, count = 0;
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (auto it = accounts.begin(); it != accounts.end();)
                if (auto a = it->lock()) {
                    const auto bytes = a->charged_ram(), wanted = a->wanted_ram();
                    logical += bytes;
                    // SSD-backed KV competes for spare RAM, not for expert RAM.
                    // Its complete-context target still counts it as an active
                    // layer, but may not reserve space by evicting experts.
                    if (!a->can_spill)
                        target += wanted;
                    // An unused MTP head or empty session owns no KV share. Its
                    // small staging allocation remains in the physical overhead.
                    count += bytes || wanted;
                    ++it;
                } else
                    it = accounts.erase(it);
        }
        auto free = tyloi::sample_host_memory().headroom();
        const auto workspace = workspace_bytes.load();
        const auto limit = capacity_limit();
        // Discard idle allocator pages before shrinking a live layer's budget
        // or reclaiming useful prefix/weight storage under host pressure.
        const auto payload_share = count ? logical / count + (logical % count != 0) : 0;
        if ((free < workspace || qsa::ram_kv_reclaim_bytes(free - std::min(free, workspace), physical, logical) ||
             qsa::ram_kv_shared_budget(free, physical, logical, count, workspace, limit) < payload_share) &&
            release_idle_pinned_pool(pinned_pool)) {
            free = tyloi::sample_host_memory().headroom();
            physical = pool_account->physical.load();
        }
        const auto kv_free = qsa::ram_kv_reclaim_bytes(0, physical, logical);
        const auto required_free = workspace > std::numeric_limits<std::size_t>::max() - kv_free
                                       ? std::numeric_limits<std::size_t>::max()
                                       : workspace + kv_free;
        const auto shortage = required_free > free ? required_free - free : 0;
        // Called on the model thread, outside store/pool locks and graph
        // capture. Release disposable prefix RAM before quantizing live KV.
        auto* budget = host_budget();
        if (shortage && budget) {
            budget->reclaim_ram_to(required_free);
            free = tyloi::sample_host_memory().headroom();
            physical = pool_account->physical.load();
        }
        const auto overhead = physical > logical ? physical - logical : 0;
        const auto maximum = std::numeric_limits<std::size_t>::max();
        const auto ceiling = limit.value_or(maximum);
        const auto wanted = target ? overhead + std::min(target, maximum - overhead) : 0;
        const auto physical_target = std::min(ceiling, wanted);
        // Only RAM-only layers require expert reclamation. Existing spillable
        // images may exceed that target and must not inflate its reservation.
        const auto required =
            physical_target ? qsa::ram_kv_reclaim_bytes(0, std::min(physical, physical_target), physical_target) : 0;
        constexpr std::size_t granule = 4ULL << 20;
        const auto rounded =
            required > maximum - (granule - 1) ? maximum : (required + granule - 1) / granule * granule;
        if (budget && (rounded != last_reservation ||
                       (free < rounded && last_reservation_free > free && last_reservation_free - free >= granule))) {
            budget->share_ram(this, rounded);
            last_reservation = rounded;
            free = tyloi::sample_host_memory().headroom();
            physical = pool_account->physical.load();
            last_reservation_free = free;
        }
        // Pending prefill outputs and descriptor growth must remain possible
        // throughout the chunk, after every background KV maintenance pass.
        return qsa::ram_kv_shared_budget(free, physical, logical, count, workspace, limit);
    }
};
// One background encoder per serialized model execution stream. Different
// streams never share staging memory or contend through a single codec job.
std::shared_ptr<RamWorker> worker_for(int device, cudaStream_t stream) {
    static thread_local std::map<std::pair<int, cudaStream_t>, std::weak_ptr<RamWorker>> workers;
    auto& weak = workers[{device, stream}];
    auto worker = weak.lock();
    if (!worker) {
        const auto* executor = Executor::active();
        std::optional<std::size_t> limit;
        const auto manager = executor ? executor->kv_memory() : nullptr;
        if (manager && manager->policy().ram_limit_set)
            limit = manager->policy().ram_limit;
        worker = std::make_shared<RamWorker>(
            device, stream, executor ? executor->budget_link() : std::weak_ptr<const Executor::BudgetLink>{}, limit);
        weak = worker;
    }
    return worker;
}
struct RamSlab {
    ::tyloi::DenseTensor host;
    std::uint8_t* mapped = nullptr;
    std::size_t stride = 0;
    std::vector<unsigned> free;
    unsigned occupied = 0, reservations = 0;
};
struct RamPinDemand {
    qsa::RamKvImage layout;
    std::size_t count = 0;
};
struct RamPinnedPool : tyloi::HostCache, std::enable_shared_from_this<RamPinnedPool> {
    const std::thread::id owner_thread = std::this_thread::get_id();
    std::size_t retain_bytes = 128ULL << 20;
    std::mutex mutex;
    // Only slabs with free slots are indexed. Full slabs remain owned by
    // their images, so allocation does not scan the entire context.
    std::map<std::size_t, std::vector<std::shared_ptr<RamSlab>>> available;
    std::map<std::size_t, std::size_t> cached_empty_slots;
    std::atomic<std::size_t> cached_empty_bytes{0};
    std::map<std::size_t, std::size_t> total_slabs;
    ::tyloi::TensorOptions options;
    std::shared_ptr<RamAccount> account;
    struct Reservation {
        std::shared_ptr<RamPinnedPool> pool;
        std::vector<std::shared_ptr<RamSlab>> slabs;
        ~Reservation() {
            std::lock_guard lock(pool->mutex);
            for (const auto& slab : slabs)
                --slab->reservations;
        }
    };
    std::shared_ptr<RamSlab> create_slab(std::size_t stride, std::size_t slots) {
        auto& list = available[stride];
        auto& total = total_slabs[stride];
        auto& cached = cached_empty_slots[stride];
        if (list.capacity() <= total)
            list.reserve(std::max(total + 1, list.capacity() * 2));
        auto slab = std::make_shared<RamSlab>();
        slab->stride = stride;
        slab->host = ::tyloi::cuda::empty({int64_t(slots * stride)},
                                          options.device(::tyloi::kCPU).dtype(::tyloi::kUInt8).pinned_memory(true));
        void* mapped = nullptr;
        check(cudaHostGetDevicePointer(&mapped, slab->host.data_ptr(), 0));
        slab->mapped = static_cast<std::uint8_t*>(mapped);
        slab->free.reserve(slots);
        for (unsigned i = 0; i < slots; ++i)
            slab->free.push_back(unsigned(slots - 1 - i));
        list.push_back(slab);
        ++total;
        cached += slots;
        cached_empty_bytes.fetch_add(slots * stride, std::memory_order_relaxed);
        account->physical.fetch_add(slots * stride);
        return slab;
    }
    std::shared_ptr<void> preallocate(std::size_t stride, std::size_t slots, const RamWorker& admission) {
        if (!slots || stride > std::numeric_limits<std::size_t>::max() / slots)
            throw std::invalid_argument("invalid QSA RAM reservation size");
        const auto bytes = stride * slots;
        const auto physical = account->physical.load();
        if (const auto limit = admission.capacity_limit(); limit && bytes > *limit - std::min(*limit, physical))
            throw std::runtime_error("insufficient RAM for the requested KV preallocation");
        admission.reserve_host_pinning(bytes);
        if (bytes > tyloi::sample_host_memory().headroom())
            throw std::runtime_error("insufficient available RAM for the requested KV preallocation");
        auto reservation = std::make_shared<Reservation>();
        reservation->pool = shared_from_this();
        const auto granule = std::max<std::size_t>(1, (8ULL << 20) / stride);
        reservation->slabs.reserve((slots + granule - 1) / granule);
        std::lock_guard lock(mutex);
        while (slots) {
            const auto count = std::min(slots, granule);
            auto slab = create_slab(stride, count);
            ++slab->reservations;
            reservation->slabs.push_back(std::move(slab));
            slots -= count;
        }
        return reservation;
    }
    struct Allocation {
        std::shared_ptr<RamPinnedPool> pool;
        std::shared_ptr<RamSlab> slab;
        unsigned slot = 0;
        ~Allocation() {
            if (!slab)
                return;
            std::lock_guard<std::mutex> lock(pool->mutex);
            auto& list = pool->available[slab->stride];
            if (slab->free.empty())
                list.push_back(slab);
            slab->free.push_back(slot);
            --slab->occupied;
            if (!slab->occupied) {
                auto& cached = pool->cached_empty_slots[slab->stride];
                // Slot returns also run on codec threads. Leave physical
                // pinned-page release to trim() on the model thread.
                cached += slab->free.size();
                pool->cached_empty_bytes.fetch_add(slab->stride * slab->free.size(), std::memory_order_relaxed);
            }
            // Drop this allocation's last slab reference before making an
            // empty slab visible to the model thread's physical trimming.
            slab.reset();
        }
    };
    static std::size_t image_stride(std::size_t key, std::size_t value) {
        constexpr auto maximum = std::numeric_limits<std::size_t>::max();
        if (!key || !value || key > maximum - 15)
            throw std::invalid_argument("Invalid QSA RAM image extent");
        const auto aligned = (key + 15) & ~std::size_t(15);
        if (value > maximum - aligned || aligned + value > maximum - 15)
            throw std::invalid_argument("QSA RAM image extent overflow");
        return (aligned + value + 15) & ~std::size_t(15);
    }
    static std::size_t image_stride(const qsa::MicroblockImage& image) {
        return image_stride(image.key.size(), image.value.size());
    }
    qsa::RamKvImagePtr reserve_image(const qsa::RamKvImage& image, bool grow, std::size_t* remaining = nullptr,
                                     const RamWorker* admission = nullptr) {
        std::optional<PinnedReclaimPause> optional_storage;
        if (!admission)
            optional_storage.emplace();
        const auto stride = image_stride(image.key_bytes, image.value_bytes);
        const auto key_extent = (image.key_bytes + 15) & ~std::size_t(15);
        std::shared_ptr<Allocation> owner;
        std::shared_ptr<qsa::RamKvImage> result;
        const auto prepare = [&] {
            owner = std::make_shared<Allocation>();
            owner->pool = shared_from_this();
            result = std::make_shared<qsa::RamKvImage>();
            result->owner = owner;
        };
        if (grow)
            prepare();
        std::shared_ptr<RamSlab> slab;
        unsigned slot = 0;
        {
            std::unique_lock lock(mutex);
            const auto found = available.find(stride);
            if (!grow && (found == available.end() || found->second.empty()))
                return {};
            if (!grow)
                prepare();
            // A known same-layout batch shares this counter under the pool
            // lock, including parallel CPU codec calls. Allocate only for
            // actual remaining images, not the model's maximum context.
            std::size_t pending = 1;
            if (remaining) {
                if (!*remaining)
                    throw std::logic_error("QSA RAM allocation batch exhausted");
                pending = (*remaining)--;
            }
            auto& list = available[stride];
            cached_empty_slots.try_emplace(stride, 0);
            std::size_t slots = 0;
            if (list.empty()) {
                const auto ordinary = std::max<std::size_t>(1, (1ULL << 20) / stride);
                slots =
                    std::max(ordinary, std::min<std::size_t>(pending, qsa::RamPressureConfig{}.quantize_tokens / 4));
                if (admission) {
                    lock.unlock();
                    admission->reserve_host_pinning(slots * stride);
                    // A codec can return or create a slab while admission runs.
                    lock.lock();
                }
            }
            if (list.empty()) {
                if (!grow)
                    return {};
                create_slab(stride, slots);
            }
            slab = list.back();
            if (!slab->occupied) {
                cached_empty_slots[stride] -= slab->free.size();
                cached_empty_bytes.fetch_sub(stride * slab->free.size(), std::memory_order_relaxed);
            }
            slot = slab->free.back();
            slab->free.pop_back();
            ++slab->occupied;
            if (slab->free.empty())
                list.pop_back();
        }
        owner->slab = slab;
        owner->slot = slot;
        auto* key = slab->host.data_ptr<std::uint8_t>() + slot * stride;
        result->key = key;
        result->value = key + key_extent;
        result->key_bytes = image.key_bytes;
        result->value_bytes = image.value_bytes;
        result->key_bits = image.key_bits;
        result->value_bits = image.value_bits;
        result->key_state_bits = image.key_state_bits;
        result->value_state_bits = image.value_state_bits;
        return result;
    }
    qsa::RamKvImagePtr allocate(const qsa::MicroblockImage& image, std::size_t* remaining = nullptr,
                                const RamWorker* admission = nullptr) {
        qsa::RamKvImage layout;
        layout.key = image.key.data();
        layout.value = image.value.data();
        layout.key_bytes = image.key.size();
        layout.value_bytes = image.value.size();
        layout.key_bits = image.key_bits;
        layout.value_bits = image.value_bits;
        layout.key_state_bits = image.key_state_bits;
        layout.value_state_bits = image.value_state_bits;
        return allocate_view(layout, remaining, admission);
    }
    qsa::RamKvImagePtr allocate_view(const qsa::RamKvImage& image, std::size_t* remaining = nullptr,
                                     const RamWorker* admission = nullptr, bool grow = true) {
        auto result = reserve_image(image, grow, remaining, admission);
        if (!result)
            return {};
        std::memcpy(const_cast<std::uint8_t*>(result->key), image.key, image.key_bytes);
        std::memcpy(const_cast<std::uint8_t*>(result->value), image.value, image.value_bytes);
        return result;
    }
    std::vector<qsa::RamKvImagePtr> codec_slots(const RamPinDemand& demand, const RamWorker* admission) {
        std::vector<qsa::RamKvImagePtr> result;
        result.reserve(demand.count);
        auto remaining = demand.count;
        while (remaining) {
            auto slot = reserve_image(demand.layout, admission != nullptr, &remaining, admission);
            if (!slot)
                throw demand;
            result.push_back(std::move(slot));
        }
        return result;
    }
    qsa::RamKvImagePtr try_reserve(const qsa::RamKvSnapshotBlock& source) {
        if (source.image)
            return source.image;
        if (!source.backing)
            throw std::runtime_error("QSA SSD source has no retained backing");
        const auto& backing = *source.backing;
        qsa::RamKvImage layout;
        layout.key_bytes = backing.key_bytes;
        layout.value_bytes = backing.value_bytes;
        layout.key_bits = backing.key_bits;
        layout.value_bits = backing.value_bits;
        layout.key_state_bits = backing.key_state_bits;
        layout.value_state_bits = backing.value_state_bits;
        // A graph may wait for this CPU task: consume only existing locked
        // slots, never call a CUDA allocator or trim pinned slabs here.
        return reserve_image(layout, false);
    }
    std::vector<qsa::RamKvImagePtr> allocate_batch(const std::vector<qsa::MicroblockImage>& images,
                                                   const RamWorker* admission = nullptr) {
        std::map<std::size_t, std::size_t> remaining;
        for (const auto& image : images)
            ++remaining[image_stride(image)];
        std::vector<qsa::RamKvImagePtr> result;
        result.reserve(images.size());
        for (const auto& image : images)
            result.push_back(allocate(image, &remaining.at(image_stride(image)), admission));
        return result;
    }
    std::vector<qsa::RamKvImagePtr> allocate_views(std::span<const qsa::RamKvImage> images,
                                                   const RamWorker* admission) {
        std::map<std::size_t, std::size_t> remaining;
        for (const auto& image : images)
            ++remaining[image_stride(image.key_bytes, image.value_bytes)];
        std::vector<qsa::RamKvImagePtr> result;
        result.reserve(images.size());
        for (const auto& image : images)
            result.push_back(
                allocate_view(image, &remaining.at(image_stride(image.key_bytes, image.value_bytes)), admission));
        return result;
    }
    std::vector<qsa::RamKvRelocation> compact(const std::vector<qsa::RamKvImagePtr>& images, std::size_t goal) {
        struct Group {
            std::shared_ptr<RamSlab> slab;
            std::vector<std::size_t> indices;
            bool exclusive = true;
        };
        std::map<RamSlab*, Group> grouped;
        for (std::size_t i = 0; i < images.size(); ++i) {
            const auto owner = std::static_pointer_cast<const Allocation>(images[i]->owner);
            if (owner->pool.get() != this)
                continue;
            auto& group = grouped[owner->slab.get()];
            group.slab = owner->slab;
            group.indices.push_back(i);
            group.exclusive &= images[i].use_count() == 2;
        }
        std::vector<Group*> order;
        order.reserve(grouped.size());
        for (auto& [key, group] : grouped)
            if (group.exclusive)
                order.push_back(&group);
        std::sort(order.begin(), order.end(), [](const auto* a, const auto* b) {
            return a->indices.size() * b->slab->host.numel() < b->indices.size() * a->slab->host.numel();
        });
        struct Excluded {
            RamPinnedPool& pool;
            std::vector<std::shared_ptr<RamSlab>> slabs;
            ~Excluded() {
                std::lock_guard<std::mutex> lock(pool.mutex);
                for (auto& slab : slabs)
                    pool.available.at(slab->stride).push_back(std::move(slab));
            }
        } excluded{*this, {}};
        {
            std::lock_guard<std::mutex> lock(mutex);
            std::size_t available_slabs = 0;
            for (const auto& [stride, list] : available)
                available_slabs += list.size();
            excluded.slabs.reserve(available_slabs);
            // Keep compaction within this store. Mixing different layers in
            // destination slabs would prevent later whole-slab evacuation.
            for (auto& [stride, list] : available)
                for (auto it = list.begin(); it != list.end();) {
                    const auto found = grouped.find(it->get());
                    const bool owned = found != grouped.end() && found->second.exclusive &&
                                       found->second.indices.size() == (*it)->occupied;
                    if ((*it)->occupied && !owned) {
                        excluded.slabs.push_back(std::move(*it));
                        *it = std::move(list.back());
                        list.pop_back();
                    } else
                        ++it;
                }
        }
        std::vector<qsa::RamKvRelocation> result;
        result.reserve(images.size());
        std::size_t evacuated = 0;
        for (const auto* group : order) {
            const auto& slab = group->slab;
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (slab->occupied != group->indices.size() || slab->free.empty())
                    continue;
                auto& list = available.at(slab->stride);
                std::size_t slots = 0;
                for (const auto& candidate : list)
                    if (candidate != slab)
                        slots += candidate->free.size();
                if (slots < slab->occupied)
                    continue;
                const auto found = std::find(list.begin(), list.end(), slab);
                if (found == list.end())
                    continue;
                // Source images remain alive until descriptor publication.
                // Keep every evacuated slab out of subsequent allocations.
                *found = std::move(list.back());
                list.pop_back();
                excluded.slabs.push_back(slab);
            }
            const auto first = result.size();
            for (const auto index : group->indices) {
                const auto& old = *images[index];
                auto replacement = reserve_image(old, false);
                if (!replacement) {
                    result.resize(first);
                    break;
                }
                std::memcpy(const_cast<std::uint8_t*>(replacement->key), old.key, old.key_bytes);
                std::memcpy(const_cast<std::uint8_t*>(replacement->value), old.value, old.value_bytes);
                result.push_back({index, std::move(replacement)});
            }
            if (result.size() - first == group->indices.size())
                evacuated += slab->host.nbytes();
            if (evacuated >= goal)
                break;
        }
        return result;
    }
    std::size_t trim(std::optional<std::size_t> retain = {}, bool opportunistic = false) {
        std::vector<std::shared_ptr<RamSlab>> unused;
        std::size_t released = 0;
        {
            std::unique_lock lock(mutex, std::defer_lock);
            // Allocation recovery can revisit the pool on the same thread.
            // Never wait for a pool lock held by the allocator being recovered.
            if (opportunistic) {
                if (!lock.try_lock())
                    return 0;
            } else
                lock.lock();
            std::size_t cached_bytes = 0;
            for (const auto& [stride, cached] : cached_empty_slots)
                cached_bytes += stride * cached;
            const auto ceiling = retain.value_or(retain_bytes);
            for (auto& [stride, cached] : cached_empty_slots) {
                if (cached_bytes <= ceiling)
                    break;
                auto& list = available.at(stride);
                for (auto it = list.begin(); it != list.end() && cached_bytes > ceiling;) {
                    const auto& slab = *it;
                    if (slab->occupied || slab->reservations) {
                        ++it;
                        continue;
                    }
                    auto& total = total_slabs.at(stride);
                    unused.push_back(slab);
                    const auto bytes = std::size_t(slab->host.numel());
                    cached -= slab->free.size();
                    cached_bytes -= bytes;
                    --total;
                    cached_empty_bytes.fetch_sub(bytes, std::memory_order_relaxed);
                    account->physical.fetch_sub(bytes);
                    released += bytes;
                    it = list.erase(it);
                }
            }
        }
        // Only empty slabs are released, after the lock and all image/DMA
        // leases. Reuse changes neither canonical bytes nor live accounting.
        unused.clear();
        return released;
    }
    std::size_t reclaim_unused(std::size_t) override {
        // CUDA allocations cannot be freed by a stream callback or codec.
        if (std::this_thread::get_id() != owner_thread)
            return 0;
        int current = 0;
        if (cudaGetDevice(&current) != cudaSuccess || current != options.target_device().index)
            return 0;
        cudaStreamCaptureStatus capture;
        if (cudaStreamIsCapturing(mfq_current_cuda_stream(), &capture) != cudaSuccess ||
            capture != cudaStreamCaptureStatusNone)
            return 0;
        return trim(0, true);
    }
    std::size_t reclaim(std::size_t bytes) override { return reclaim_unused(bytes); }
};
std::size_t release_idle_pinned_pool(const std::shared_ptr<RamPinnedPool>& pool) {
    return pool ? pool->reclaim_unused(0) : 0;
}
void trim_pinned_pool(const std::shared_ptr<RamPinnedPool>& pool) {
    // Slot returns update this counter before publishing an empty slab.
    // Pressure reclamation still bypasses the retention allowance.
    if (!pool || pool->cached_empty_bytes.load(std::memory_order_relaxed) <= pool->retain_bytes)
        return;
    cudaStreamCaptureStatus capture;
    check(cudaStreamIsCapturing(mfq_current_cuda_stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone)
        return;
    const auto status = cudaStreamQuery(mfq_current_cuda_stream());
    if (status == cudaSuccess)
        pool->trim();
    else if (status != cudaErrorNotReady)
        check(status);
}
struct SsdGraphArena {
    ::tyloi::DenseTensor payload, ids, images, backup, saved;
    std::uint8_t* mapped_payload = nullptr;
    std::int32_t* mapped_ids = nullptr;
    qsa::RamBlockView* mapped_images = nullptr;
    std::shared_ptr<RamAccount> account;
    std::size_t bytes = 0, stride = 0;
    ~SsdGraphArena() {
        if (bytes)
            account->physical.fetch_sub(bytes);
    }
};
struct StageArena {
    StageArena() = default;
    StageArena(const StageArena&) = delete;
    StageArena& operator=(const StageArena&) = delete;
    ::tyloi::DenseTensor payload, first, views, missing, host_missing, host_selected;
    std::int32_t* mapped_missing = nullptr;
    qsa::SelectedBlock* mapped_selected = nullptr;
    // CPU tasks run in stream order. Preserve their small selection list
    // before releasing the GPU to overwrite the shared mapped export.
    std::vector<qsa::SelectedBlock> served_selected;
    std::shared_ptr<SsdGraphArena> ssd;
    std::shared_ptr<RamAccount> pinned_account;
    std::size_t stride = 0, host_bytes = 0;
    int queries = 0;
    ~StageArena() {
        if (host_bytes)
            pinned_account->physical.fetch_sub(host_bytes);
    }
};
constexpr int max_stage_queries = 8;
constexpr bool fixed_stage_window(int queries, int count) { return queries > 1 && queries <= 32 && count <= 1024; }
// Two multi-query lanes can share a reserved window without sharing the
// per-block owner indices used to deduplicate their selected rows.
constexpr int64_t owner_entries(int capacity, int queries) { return int64_t(capacity) * (queries >= 4 ? 2 : 1); }
std::shared_ptr<StageArena> allocate_stage_arena(int capacity, int count, int queries, std::size_t stride,
                                                 const ::tyloi::TensorOptions& options,
                                                 const std::shared_ptr<RamAccount>& pinned_account, bool decode) {
    const ResidentAllocationScope resident(decode);
    auto arena = std::make_shared<StageArena>();
    arena->stride = stride;
    arena->pinned_account = pinned_account;
    arena->queries = queries;
    const auto slots = int64_t(queries) * count;
    arena->payload = ::tyloi::cuda::empty({slots * int64_t(stride)}, options.dtype(::tyloi::kUInt8));
    arena->first =
        ::tyloi::cuda::empty({decode ? owner_entries(capacity, queries) : capacity}, options.dtype(::tyloi::kInt32));
    arena->missing = ::tyloi::cuda::empty({1 + slots}, options.dtype(::tyloi::kInt32));
    arena->views = ::tyloi::cuda::empty({slots * int64_t(sizeof(qsa::TqBlockView))}, options.dtype(::tyloi::kUInt8));
    arena->host_missing =
        ::tyloi::cuda::empty({1 + slots}, options.device(::tyloi::kCPU).dtype(::tyloi::kInt32).pinned_memory(true));
    arena->host_selected =
        ::tyloi::cuda::empty({slots * int64_t(sizeof(qsa::SelectedBlock))},
                             options.device(::tyloi::kCPU).dtype(::tyloi::kUInt8).pinned_memory(true));
    if (decode) {
        const auto mapped = [](const ::tyloi::DenseTensor& tensor) {
            void* pointer = nullptr;
            const auto status = cudaHostGetDevicePointer(&pointer, tensor.data_ptr(), 0);
            if (status == cudaSuccess)
                return pointer;
            if (status != cudaErrorInvalidValue && status != cudaErrorNotSupported &&
                status != cudaErrorMemoryAllocation)
                check(status);
            (void)cudaGetLastError();
            return static_cast<void*>(nullptr);
        };
        arena->mapped_missing = static_cast<std::int32_t*>(mapped(arena->host_missing));
        arena->mapped_selected = static_cast<qsa::SelectedBlock*>(mapped(arena->host_selected));
        arena->served_selected.resize(std::size_t(slots));
    }
    arena->host_bytes = arena->host_missing.nbytes() + arena->host_selected.nbytes() +
                        arena->served_selected.capacity() * sizeof(qsa::SelectedBlock);
    pinned_account->physical.fetch_add(arena->host_bytes);
    return arena;
}
using StageGeometry = std::tuple<int, cudaStream_t, int, int, std::size_t>;
using StageKey = std::pair<StageGeometry, int>;
auto& stage_arenas() {
    static thread_local std::map<StageKey, std::weak_ptr<StageArena>> arenas;
    return arenas;
}
std::shared_ptr<StageArena> existing_stage_arena(const StageGeometry& geometry, int queries) {
    const auto& arenas = stage_arenas();
    for (auto it = arenas.lower_bound({geometry, queries}); it != arenas.end() && it->first.first == geometry; ++it)
        if (auto arena = it->second.lock())
            return arena;
    return {};
}
std::shared_ptr<StageArena> arena_for(int device, cudaStream_t stream, int capacity, int count, std::size_t stride,
                                      int queries, const ::tyloi::TensorOptions& options,
                                      const std::shared_ptr<RamAccount>& pinned_account) {
    const StageGeometry geometry{device, stream, capacity, count, stride};
    if (auto arena = existing_stage_arena(geometry, queries))
        return arena;
    auto arena = allocate_stage_arena(capacity, count, queries, stride, options, pinned_account, true);
    stage_arenas()[{geometry, queries}] = arena;
    return arena;
}
} // namespace
struct QsaSharedRamStageCache {
    static std::size_t set_count(std::size_t bytes, std::size_t stride) {
        const auto unit = qsa::ram_cache_ways * (stride + sizeof(qsa::RamCacheSlot)) + sizeof(std::uint32_t);
        return std::min<std::size_t>(INT_MAX / qsa::ram_cache_ways, bytes > 8 ? (bytes - 8) / unit : 0);
    }

    QsaSharedRamStageCache(int sets, std::size_t stride, cudaStream_t stream, const TensorOptions& options, bool fixed)
        : stream(stream), fixed(fixed) {
        const ResidentAllocationScope resident;
        const auto ways = int64_t(sets) * qsa::ram_cache_ways;
        slots = ::tyloi::cuda::empty({ways * int64_t(sizeof(qsa::RamCacheSlot))}, options.dtype(::tyloi::kUInt8));
        locks = ::tyloi::cuda::empty({sets}, options.dtype(::tyloi::kInt32));
        frame = ::tyloi::cuda::empty({8}, options.dtype(::tyloi::kUInt8));
        payload = ::tyloi::cuda::empty({ways * int64_t(stride)}, options.dtype(::tyloi::kUInt8));
        layout = {slots.data_ptr<qsa::RamCacheSlot>(),
                  locks.data_ptr<std::uint32_t>(),
                  frame.data_ptr<std::uint64_t>(),
                  payload.data_ptr<std::uint8_t>(),
                  payload.nbytes(),
                  stride,
                  sets};
        check(qsa::tq_reset_ram_stage_cache(layout, stream));
    }

    cudaStream_t stream;
    DenseTensor slots, locks, frame, payload;
    qsa::RamStageCache layout;
    std::uint64_t next_owner = 0;
    bool fixed = false;
};

static std::shared_ptr<void> hold_worker_workspace(std::shared_ptr<RamWorker> owner, std::size_t bytes) {
    if (!bytes)
        return {};
    struct Reservation {
        std::shared_ptr<RamWorker> worker;
        std::size_t bytes;
        Reservation(std::shared_ptr<RamWorker> owner, std::size_t size) : worker(std::move(owner)), bytes(size) {
            auto previous = worker->workspace_bytes.load();
            do {
                if (bytes > std::numeric_limits<std::size_t>::max() - previous)
                    throw std::overflow_error("QSA host workspace overflow");
            } while (!worker->workspace_bytes.compare_exchange_weak(previous, previous + bytes));
        }
        ~Reservation() { worker->workspace_bytes.fetch_sub(bytes); }
    };
    return std::make_shared<Reservation>(std::move(owner), bytes);
}
struct QsaRamCache::Impl {
    int capacity, rows, count, bits, device = 0;
    std::size_t fp16_bytes, affine_bytes, cache_stride, spill_stride;
    bool ssd_enabled = false, mapped_capability = false;
    bool adaptive_precision = true;
    bool reported_ssd_fetch = false;
    std::size_t sampled_budget = 0;
    bool budget_sampled = false;
    std::atomic<bool> foreground_codec{false};
    // CPU transfer/flag builders must not change subsequent GPU allocations.
    const ::tyloi::TensorOptions options;
    Encode encode;
    std::shared_ptr<RamWorker> worker;
    std::shared_ptr<RamAccount> account = std::make_shared<RamAccount>();
    std::shared_ptr<RamPinnedPool> pool;
    std::shared_ptr<qsa::RamKvStore> store;
    std::future<void> maintenance;
    std::uint64_t maintenance_sequence = 0;
    struct CodecSlots {
        RamPinDemand demand;
        std::vector<qsa::RamKvImagePtr> images;
    };
    struct MaintenanceTarget {
        std::size_t target, physical;
        bool pressure;
    };
    bool maintenance_needs_slots = false;
    std::atomic<std::size_t> required_capacity{0};
    std::shared_ptr<void> context_reservation;
    ::tyloi::DenseTensor sources, live, cache_slots, cache_locks, cache_frame, cache_payload;
    qsa::RamStageCache gpu_cache;
    std::shared_ptr<QsaSharedRamStageCache> shared_cache;
    std::optional<cudaStream_t> shared_cache_stream;
    std::size_t shared_cache_bytes = 0;
    bool shared_cache_attempted = false;
    ::tyloi::DenseTensor cache_parameters, cache_directory;
    std::uint64_t publication_revision = 0, prepared_revision = 0;
    std::shared_ptr<StageArena> arena;
    int declined_decode_queries = 0;
    std::shared_ptr<StageArena> prefill_arena;
    cudaStream_t prefill_arena_stream = nullptr;
    std::uint64_t graph_epoch = 0;
    struct PrefillProgress {
        std::weak_ptr<void> payload, views;
        cudaStream_t stream = nullptr;
        std::size_t blocks = 0, used_bytes = 0, valid_blocks = 0;
    } prefill;
    std::vector<qsa::RamBlockView> host_sources;
    std::mutex queue_mutex;
    std::vector<qsa::RamKvChange> queued;
    void queue(const std::vector<qsa::RamKvChange>& changes) {
        std::lock_guard<std::mutex> lock(queue_mutex);
        const auto needed = queued.size() + changes.size();
        if (needed > queued.capacity())
            queued.reserve(std::max(needed, queued.capacity() + queued.capacity() / 2));
        queued.insert(queued.end(), changes.begin(), changes.end());
    }
    using Pending = RamRetirement;
    Impl(int c, int r, int n, int b, const ::tyloi::TensorOptions& o, const ::tyloi::DenseTensor& logical, bool ssd,
         const std::string& directory, Encode e, bool adaptive)
        : capacity(c), rows(r), count(n), bits(b), fp16_bytes(std::size_t(rows) * 512),
          affine_bytes(((3 * rows + 3) & ~3) + std::size_t(rows) * 256), options(o), encode(std::move(e)),
          live(logical) {
        if (c <= 0 || r <= 0 || n <= 0 || (b != 16 && b != 8 && b != 4))
            throw std::invalid_argument("Invalid QSA RAM cache geometry");
        ssd_enabled = ssd;
        account->can_spill = ssd;
        adaptive_precision = adaptive;
        check(cudaGetDevice(&device));
        mapped_capability = MappedHostExchange::supported(device);
        worker = worker_for(device, mfq_current_cuda_stream());
        if (!worker->pinned_pool) {
            worker->pinned_pool = std::make_shared<RamPinnedPool>();
            worker->pinned_pool->options = options;
            worker->pinned_pool->account = worker->pool_account;
            // Bound reuse across every layout and layer, charging retained
            // pages to the existing shared budget. Explicit caps stay intact.
            if (const auto cap = worker->capacity_limit())
                worker->pinned_pool->retain_bytes = std::min(worker->pinned_pool->retain_bytes, *cap / 8);
            tyloi::register_host_cache(worker->pinned_pool);
        }
        pool = worker->pinned_pool;
        {
            std::lock_guard<std::mutex> lock(worker->mutex);
            worker->accounts.push_back(account);
        }
        qsa::RamKvStoreConfig config;
        config.pressure.canonical_tier = b == 16  ? qsa::RamKvTier::Fp16
                                         : b == 8 ? qsa::RamKvTier::Affine8
                                                  : qsa::RamKvTier::Tq4;
        config.pressure.ssd_enabled = ssd;
        config.pressure.adaptive_precision = adaptive;
        if (ssd) {
            tyloi::cache::QsaKvStoreConfig disk;
            disk.directory = directory;
            disk.buffer_bytes = disk.budget_bytes = 1ULL << 20;
            config.session_ssd = std::make_shared<tyloi::cache::QsaKvStore>(disk);
        }
        store = std::make_shared<qsa::RamKvStore>(
            config, [this](const auto& image) { return pool->allocate(image); },
            [this](const auto& images, auto tier) { return convert(images, tier); },
            [this](const auto& changes) { queue(changes); },
            [this](const auto& image) {
                // Optional promotion can run while a window still protects
                // host registration. An SSD hit needs no new resident slab.
                auto result = pool->allocate_view(image, nullptr, nullptr, false);
                if (!result)
                    return result;
                static thread_local bool reported = false;
                if (!reported && tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ")) {
                    reported = true;
                    std::fprintf(stderr, "native_qsa_ram_admit_view actual_match=1 temporary_kv_vectors=0\n");
                }
                return result;
            });
        sources = qsa_descriptor_table(capacity, sizeof(qsa::RamBlockView), options, live.is_pinned());
        const auto tq4 = tq4_bytes(rows);
        cache_stride = ((b == 16 ? 2 * fp16_bytes : b == 8 ? 2 * affine_bytes : 2 * tq4) + 31) & ~std::size_t(15);
        // Fixed precision never creates smaller canonical images. Using a
        // TQ4 slot here fragments each FP16 block across four cache ways and
        // defeats associativity even when the complete working set fits.
        spill_stride = adaptive_precision ? ((2 * tq4 + 31) & ~std::size_t(15)) : cache_stride;
        const auto cache_bytes = setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES");
        const auto* private_cache = tyloi::cuda::env_lookup("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES");
        if (!ssd && (!private_cache || !*private_cache))
            shared_cache_bytes = setting("TYLOINFER_QSA_RAM_SHARED_VRAM_CACHE_BYTES", 100ULL << 20);
        const auto sets =
            std::min<std::size_t>(INT_MAX / qsa::ram_cache_ways, cache_bytes / cache_stride / qsa::ram_cache_ways);
        if ((shared_cache_bytes || sets) && !ssd && !adaptive_precision && count <= 1024 &&
            std::size_t(capacity) * sizeof(std::int32_t) <= (1u << 20) &&
            tyloi::cuda::env_flag("TYLOINFER_QSA_FIXED_CACHE", true)) {
            cache_directory = ::tyloi::cuda::empty({capacity}, options.dtype(::tyloi::kInt32));
            check(
                cudaMemsetAsync(cache_directory.data_ptr(), 0xff, cache_directory.nbytes(), mfq_current_cuda_stream()));
        }
        if (sets) {
            const auto payload_bytes = sets * qsa::ram_cache_ways * cache_stride;
            // RAM-only caches also acquire compressed tiers under pressure.
            // Reserve their metadata capacity without enlarging the payload.
            const auto max_sets =
                std::min<std::size_t>(INT_MAX / qsa::ram_cache_ways,
                                      payload_bytes / std::min(cache_stride, spill_stride) / qsa::ram_cache_ways);
            cache_slots = ::tyloi::cuda::empty({int64_t(max_sets * qsa::ram_cache_ways * sizeof(qsa::RamCacheSlot))},
                                               options.dtype(::tyloi::kUInt8));
            cache_locks = ::tyloi::cuda::empty({int64_t(max_sets)}, options.dtype(::tyloi::kInt32));
            cache_frame = ::tyloi::cuda::empty({8}, options.dtype(::tyloi::kUInt8));
            cache_payload = ::tyloi::cuda::empty({int64_t(payload_bytes)}, options.dtype(::tyloi::kUInt8));
            gpu_cache = {cache_slots.data_ptr<qsa::RamCacheSlot>(),
                         cache_locks.data_ptr<std::uint32_t>(),
                         cache_frame.data_ptr<std::uint64_t>(),
                         cache_payload.data_ptr<std::uint8_t>(),
                         std::size_t(cache_payload.numel()),
                         cache_stride,
                         int(sets)};
            check(qsa::tq_reset_ram_stage_cache(gpu_cache, mfq_current_cuda_stream()));
        }
        const auto parameter_options = options;
        cache_parameters =
            ::tyloi::cuda::empty({int64_t(sizeof(qsa::RamStageCache))}, parameter_options.dtype(::tyloi::kUInt8));
        upload_cache_parameters(gpu_cache);
        charge_descriptor(sources, worker->pool_account);
        charge_descriptor(live, worker->pool_account);
    }
    void upload_cache_parameters(const qsa::RamStageCache& layout) {
        check(qsa::tq_publish_ram_stage_cache(cache_parameters.data_ptr<qsa::RamStageCache>(), layout,
                                              mfq_current_cuda_stream()));
    }
    void configure_cache(bool has_ssd) {
        if (!gpu_cache.sets)
            return;
        // All tiers share the payload byte budget. Use the smallest present
        // tier as a base slot; larger images own aligned groups of slots.
        // Ordinary RAM graphs read this layout through the device descriptor.
        const auto usage = store->stats();
        auto stride = cache_stride;
        if (has_ssd || usage.tokens[2] || usage.tokens[3])
            stride = std::min(stride, spill_stride);
        else if (usage.tokens[1])
            stride = std::min(stride, (2 * affine_bytes + 31) & ~std::size_t(15));
        if (gpu_cache.slot_bytes == stride)
            return;
        gpu_cache.slot_bytes = stride;
        gpu_cache.sets =
            int(std::min<std::size_t>(cache_locks.numel(), gpu_cache.payload_bytes / stride / qsa::ram_cache_ways));
        check(qsa::tq_reset_ram_stage_cache(gpu_cache, mfq_current_cuda_stream()));
        upload_cache_parameters(gpu_cache);
        ++publication_revision;
        if (tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ"))
            std::fprintf(stderr,
                         "native_qsa_ram_cache_layout actual_match=1 ssd_priority=%d slot_bytes=%zu slots=%d "
                         "payload_bytes=%zu\n",
                         int(has_ssd), stride, gpu_cache.sets * qsa::ram_cache_ways, gpu_cache.payload_bytes);
    }
    qsa::RamStageCache cache_envelope() const {
        auto result = gpu_cache;
        result.slot_bytes = std::min(cache_stride, spill_stride);
        result.sets = int(cache_locks.numel());
        return result;
    }
    ~Impl() {
        try {
            collect_maintenance(true);
        } catch (...) {
        }
        (void)cudaStreamSynchronize(mfq_current_cuda_stream());
        if (shared_cache && *shared_cache_stream != mfq_current_cuda_stream())
            (void)cudaStreamSynchronize(*shared_cache_stream);
        try {
            worker->collect();
        } catch (...) {
        }
    }
    RamPinDemand codec_demand(std::size_t count, qsa::RamKvTier tier) const {
        RamPinDemand demand{{}, count};
        demand.layout.key_bytes = demand.layout.value_bytes =
            tier == qsa::RamKvTier::Affine8 ? affine_bytes : tq4_bytes(rows);
        return demand;
    }
    std::vector<qsa::RamKvImagePtr> convert(const std::vector<qsa::RamKvImagePtr>& input, qsa::RamKvTier tier,
                                            const RamWorker* admission = nullptr, CodecSlots* prepared = nullptr) {
        check(cudaSetDevice(device));
        const auto demand = codec_demand(input.size(), tier);
        std::vector<qsa::RamKvImagePtr> result;
        if (prepared) {
            if (prepared->images.size() == input.size() && prepared->demand.layout.key_bytes == demand.layout.key_bytes)
                result = std::move(prepared->images);
            else
                prepared->images.clear();
        }
        if (result.empty())
            result = pool->codec_slots(demand, admission);
        const auto copy_into = [](const qsa::RamKvImagePtr& destination, const qsa::MicroblockImage& image) {
            auto output = std::const_pointer_cast<qsa::RamKvImage>(destination);
            if (image.key.size() > output->key_bytes || image.value.size() > output->value_bytes)
                throw std::logic_error("QSA codec output exceeded its prepared slot");
            std::memcpy(const_cast<std::uint8_t*>(output->key), image.key.data(), image.key.size());
            std::memcpy(const_cast<std::uint8_t*>(output->value), image.value.data(), image.value.size());
            output->key_bytes = image.key.size();
            output->value_bytes = image.value.size();
            output->key_bits = image.key_bits;
            output->value_bits = image.value_bits;
            output->key_state_bits = image.key_state_bits;
            output->value_state_bits = image.value_state_bits;
        };
        if (tier == qsa::RamKvTier::Affine8) {
            const auto running = worker->running_job.load();
            const bool urgent = foreground_codec.load() || (running && running <= worker->urgent_through.load());
            const auto cpus = std::max(1u, std::thread::hardware_concurrency());
            const int threads = int(std::min<std::size_t>(input.size(), urgent ? cpus : std::max(1u, cpus / 2)));
            if (tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ")) {
                static thread_local unsigned reported = 0;
                const unsigned kind = urgent ? 1u : 2u;
                if (!(reported & kind)) {
                    reported |= kind;
                    std::fprintf(stderr,
                                 "native_qsa_ram_affine actual_match=1 threads=%d urgent=%d shared_pinned_pool=1\n",
                                 threads, int(urgent));
                }
            }
            worker->cpu_codecs.run(0, std::int64_t(input.size()), 1, threads, [&](auto first, auto last) {
                check(cudaSetDevice(device));
                for (auto i = first; i < last; ++i) {
                    qsa::CpuTqBlockFitter fitter(copy(*input[i]), rows, 1);
                    const auto encoded = fitter.image({8, 8});
                    copy_into(result[i], encoded);
                }
            });
        } else {
            std::vector<qsa::MicroblockImage> source;
            source.reserve(input.size());
            for (const auto& image : input)
                source.push_back(copy(*image));
            const auto images = encode(source, std::vector<qsa::Precision>(input.size(), {4, 4}));
            if (images.size() != input.size())
                throw std::runtime_error("QSA RAM GPU codec changed block count");
            for (std::size_t i = 0; i < images.size(); ++i)
                copy_into(result[i], images[i]);
        }
        return result;
    }
    qsa::RamKvImagePtr shared_prefix_image(const qsa::RamKvSnapshotBlock& block) const {
        if (!block.backing || (ssd_enabled && block.tier == qsa::RamKvTier::Ssd))
            return {};
        const auto canonical = bits == 16  ? qsa::RamKvTier::Fp16
                               : bits == 8 ? qsa::RamKvTier::Affine8
                                           : qsa::RamKvTier::Tq4;
        const auto tier = block.tier == qsa::RamKvTier::Ssd
                              ? qsa::RamKvTier(std::max(unsigned(block.backing->tier), unsigned(canonical)))
                              : block.tier;
        if (tier != block.backing->tier)
            return {};
        return worker->prefix_images.find(block);
    }
    std::size_t target(std::size_t bytes) const {
        const auto cap = setting("TYLOINFER_QSA_RAM_BUDGET_BYTES");
        return cap ? std::min(bytes, cap) : bytes;
    }
    std::size_t budget() const {
        const auto available = worker->budget(), cap = setting("TYLOINFER_QSA_RAM_BUDGET_BYTES");
        const auto shared = account->shared_prefix_ram.load();
        const auto total = available + std::min(shared, SIZE_MAX - available);
        return cap ? std::min(cap, total) : total;
    }
    std::size_t maintenance_budget(std::size_t limit) const {
        if (!ssd_enabled)
            return limit;
        // Leave one encoding batch for appends and hot recalls. Bound the
        // margin for small caches so pressure does not retrigger per token.
        const auto blocks = std::size_t(qsa::RamPressureConfig{}.quantize_tokens / 4);
        const auto margin = std::min(limit / 32, 2 * fp16_bytes * blocks);
        return limit - margin;
    }
    std::size_t restore_append_blocks(std::size_t incoming) const {
        return incoming && incoming < std::size_t(capacity)
                   ? std::min(std::size_t(capacity) - incoming,
                              std::size_t(qsa::RamPressureConfig{}.quantize_tokens / 4))
                   : 0;
    }
    struct GraphRead {
        std::size_t id;
        std::uint64_t generation;
        qsa::RamKvImage image;
        qsa::RamKvImagePtr resident;
    };
    struct GraphTask {
        Impl* owner;
        std::shared_ptr<StageArena> arena;
        std::shared_ptr<RamAccount> account;
        MappedHostExchange exchange;
        int queries, count;
        std::vector<GraphRead> reads;
        std::vector<qsa::RamKvChange> leases;
        std::vector<qsa::RamKvSnapshotBlock> incoming;
        std::vector<qsa::RamKvImagePtr> locked;
        std::vector<qsa::RamKvReadInto> load_requests;
        std::future<void> lease_job;
        std::uint64_t lease_sequence = 0;
        std::shared_ptr<std::vector<std::uint8_t>> fallback = std::make_shared<std::vector<std::uint8_t>>();
        std::size_t fallback_charge = 0;
        GraphTask(Impl& value, int q, int n)
            : owner(&value), arena(value.arena), account(value.worker->pool_account), exchange(value.options),
              queries(q), count(n) {
            static_assert(qsa::RamGraphRequest == MappedHostExchange::request_word &&
                          qsa::RamGraphReady == MappedHostExchange::ready_word);
            account->physical.fetch_add(exchange.bytes());
        }
        ~GraphTask() {
            clear();
            account->physical.fetch_sub(exchange.bytes() + fallback_charge);
        }
        void settle_leases() {
            if (lease_job.valid())
                lease_job.get();
        }
        void clear() noexcept {
            try {
                settle_leases();
            } catch (...) {
            }
            reads.clear();
            leases.clear();
            load_requests.clear();
            incoming.clear();
            locked.clear();
        }
        void reset() {
            clear();
            exchange.reset();
        }
        void serve() {
            exchange.wait_request(mfq_current_cuda_stream());
            auto& s = *owner;
            auto& a = *arena;
            auto& disk = *a.ssd;
            const auto* missing = a.host_missing.data_ptr<std::int32_t>();
            if (missing[0] < 0 || missing[0] > queries * count)
                throw std::runtime_error("Invalid graph QSA SSD miss count");
            const auto stored = s.store->stats().blocks;
            std::memcpy(a.served_selected.data(), a.host_selected.data_ptr(),
                        std::size_t(queries) * count * sizeof(qsa::SelectedBlock));
            auto* records = disk.images.data_ptr<qsa::RamBlockView>();
            auto* fetched = disk.ids.data_ptr<std::int32_t>();
            reads.reserve(missing[0]);
            load_requests.reserve(missing[0]);
            incoming.reserve(missing[0]);
            locked.reserve(missing[0]);
            std::size_t required = 0;
            for (int at = 0; at < missing[0]; ++at) {
                const auto id = std::size_t(missing[at + 1]);
                if (id >= stored)
                    throw std::runtime_error("Graph QSA SSD selection has no archived source");
                auto source = s.store->source(id);
                const auto kb = source.image ? source.image->key_bytes : source.backing->key_bytes;
                const auto vb = source.image ? source.image->value_bytes : source.backing->value_bytes;
                const auto extent = (kb + 15) & ~std::size_t(15);
                if (extent > disk.stride || vb > disk.stride - extent || required > SIZE_MAX - extent - vb)
                    throw std::runtime_error("Graph QSA SSD image exceeds its prepared slot");
                auto resident = s.pool->try_reserve(source);
                if (!resident)
                    required += extent + vb;
                locked.push_back(std::move(resident));
                incoming.push_back(std::move(source));
            }
            // The mapped GPU stage is shared between layers. Its bytes may
            // be overwritten before deferred RAM admission runs. One compact
            // task-owned buffer preserves fallback images through that join.
            if (fallback->size() < required) {
                fallback->resize(required);
                const auto extra = fallback->capacity() - fallback_charge;
                account->physical.fetch_add(extra);
                fallback_charge += extra;
            }
            std::size_t fallback_at = 0;
            for (int at = 0; at < missing[0]; ++at) {
                const auto id = std::size_t(missing[at + 1]);
                if (id >= stored)
                    throw std::runtime_error("Graph QSA SSD selection has no archived source");
                const auto& source = incoming[at];
                const auto& resident = locked[at];
                qsa::RamKvImage image;
                const auto index = reads.size(), offset = index * disk.stride;
                if (resident) {
                    const auto extent = std::size_t(resident->value - resident->key);
                    if (extent > disk.stride || resident->value_bytes > disk.stride - extent)
                        throw std::runtime_error("Graph QSA SSD image exceeds its prepared slot");
                    if (!source.image)
                        load_requests.push_back(
                            {&source, const_cast<std::uint8_t*>(resident->key), extent + resident->value_bytes});
                    image = *resident;
                    records[index] = s.record(
                        {id, source.generation, resident, {}, source.image ? source.tier : source.backing->tier});
                } else {
                    const auto kb = source.image ? source.image->key_bytes : source.backing->key_bytes;
                    const auto vb = source.image ? source.image->value_bytes : source.backing->value_bytes;
                    const auto key_extent = (kb + 15) & ~std::size_t(15);
                    if (key_extent > disk.stride || vb > disk.stride - key_extent)
                        throw std::runtime_error("Graph QSA SSD image exceeds its prepared slot");
                    auto* retained = fallback->data() + fallback_at;
                    fallback_at += key_extent + vb;
                    load_requests.push_back({&source, retained, key_extent + vb});
                    image.owner = fallback;
                    image.key = retained;
                    image.value = retained + key_extent;
                    image.key_bytes = kb;
                    image.value_bytes = vb;
                    image.key_bits = source.image ? source.image->key_bits : source.backing->key_bits;
                    image.value_bits = source.image ? source.image->value_bits : source.backing->value_bits;
                    image.key_state_bits = source.image ? source.image->key_state_bits : source.backing->key_state_bits;
                    image.value_state_bits =
                        source.image ? source.image->value_state_bits : source.backing->value_state_bits;
                    records[index] = {{disk.mapped_payload + offset, disk.mapped_payload + offset + key_extent,
                                       qsa::tq_precision_flags(image.key_bits, image.key_state_bits),
                                       qsa::tq_precision_flags(image.value_bits, image.value_state_bits)},
                                      std::uint32_t(image.key_bytes),
                                      std::uint32_t(image.value_bytes),
                                      source.generation};
                }
                fetched[index] = std::int32_t(id);
                reads.push_back({id, source.generation, std::move(image), std::move(resident)});
            }
            s.store->read_cpu_into_batch(load_requests, false);
            for (std::size_t at = 0; at < reads.size(); ++at)
                if (!reads[at].resident) {
                    const auto& image = reads[at].image;
                    auto* payload = disk.payload.data_ptr<std::uint8_t>() + at * disk.stride;
                    const auto extent = std::size_t(image.value - image.key);
                    std::memcpy(payload, image.key, image.key_bytes);
                    std::memcpy(payload + extent, image.value, image.value_bytes);
                }
            exchange.host()[qsa::RamGraphImages] = std::uint32_t(reads.size());
            exchange.publish();
            if (!reads.empty() && tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ")) {
                const auto direct =
                    std::count_if(reads.begin(), reads.end(), [](const auto& read) { return bool(read.resident); });
                const unsigned kinds = (direct ? 1u : 0u) | (std::size_t(direct) < reads.size() ? 2u : 0u);
                static thread_local unsigned reported[9]{};
                if (kinds & ~reported[queries]) {
                    reported[queries] |= kinds;
                    std::fprintf(stderr,
                                 "native_qsa_ram_read_into actual_match=1 queries=%d direct_slots=%zu "
                                 "fallback_views=%zu no_pinned_growth=1\n",
                                 queries, std::size_t(direct), reads.size() - std::size_t(direct));
                }
            }
            // Publication queues retain replaced RAM owners until their GPU
            // readers finish. Admission runs only after the whole graph has
            // joined, so touching and leasing need not stall this copy.
            RamClaims ids(s.worker->claims, s.capacity, std::size_t(queries) * count);
            const auto* selected = a.served_selected.data();
            for (int at = 0; at < queries * count; ++at)
                if (selected[at].id >= 0 && std::size_t(selected[at].id) < stored && selected[at].token_mask)
                    ids.add(std::size_t(selected[at].id));
            ids.clear();
            const auto epoch = s.graph_epoch;
            // The ready flag releases the GPU before LRU work. Keep that work
            // off the host data-service thread and join it before admission.
            // Pending descriptor publications retain replaced RAM images.
            lease_job = s.worker->submit([this, store = s.store, selected = std::move(ids.ids),
                                          epoch] { leases = store->lease(selected, epoch); },
                                         lease_sequence);
        }
        void finish() {
            settle_leases();
            if (exchange.host()[qsa::RamGraphError])
                throw std::runtime_error("Graph QSA SSD source changed during its read");
            // DecodeWindow joins every GPU reader before calling finish.
            // External prefix/snapshot readers keep their independent leases.
            leases.clear();
            if (reads.empty())
                return;
            auto& s = *owner;
            const auto limit = s.budget();
            for (const auto& read : reads) {
                if (read.resident)
                    s.store->admit_read(read.id, read.generation, read.resident, limit);
                else
                    s.store->admit_read(read.id, read.generation, read.image, limit);
            }
            if (!reads.empty() && !s.reported_ssd_fetch && tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ")) {
                s.reported_ssd_fetch = true;
                const auto stats = s.store->stats();
                std::fprintf(stderr,
                             "qsa_ram_ssd_fetch actual_match=1 misses=%zu read_bytes=%llu promotions=%llu graph_task=1 "
                             "packed_hits_skip_ssd=1\n",
                             reads.size(), static_cast<unsigned long long>(stats.ssd_read_bytes),
                             static_cast<unsigned long long>(stats.promoted_blocks));
            }
            s.update_account();
            clear();
        }
    };
    void update_account() {
        const auto stats = store->stats();
        account->logical.store(stats.ram_bytes);
        account->shared_prefix_ram.store(stats.shared_prefix_ram_bytes);
        account->target.store(target(stats.resident_target_bytes));
    }
    bool can_admit_codec_pinning() const {
        if (DecodeWindow::recording())
            return false;
        cudaStreamCaptureStatus capture;
        check(cudaStreamIsCapturing(mfq_current_cuda_stream(), &capture));
        return capture == cudaStreamCaptureStatusNone;
    }
    CodecSlots prepare_codec_slots(const RamPinDemand& demand) {
        std::optional<PinnedAllocationScope> required_pinned;
        if (auto* budget = worker->host_budget())
            required_pinned.emplace(worker->device,
                                    [budget](std::size_t bytes) { return budget->reclaim_host_pinning(bytes); });
        return {demand, pool->codec_slots(demand, worker.get())};
    }
    std::optional<CodecSlots> prepare_observed_slots(const RamPinDemand& demand, const MaintenanceTarget& current) {
        try {
            return prepare_codec_slots(demand);
        } catch (const ResourceExhausted&) {
            if (store->stats().ram_bytes > current.physical)
                throw;
            return std::nullopt;
        }
    }
    std::optional<MaintenanceTarget> observed_target() {
        const auto physical = budget();
        sampled_budget = physical;
        budget_sampled = true;
        auto target = physical;
        const auto usage = store->stats();
        const bool pressure = usage.ram_bytes > physical;
        if (pressure)
            target = maintenance_budget(physical);
        if (!pressure && adaptive_precision && bits == 4 && usage.tokens[1] >= 2048) {
            // Keep a partial batch of fresh Affine8 images off the serial decode
            // path. Fit only complete 2048-token batches in optional maintenance.
            const auto saving = 512 * (2 * affine_bytes - 2 * tq4_bytes(rows));
            target = usage.ram_bytes - saving;
        }
        if (usage.ram_bytes <= target)
            return std::nullopt;
        return MaintenanceTarget{target, physical, pressure};
    }
    qsa::RamPressurePlan maintain(std::size_t budget, bool allow_ssd, CodecSlots& slots) {
        return store->maintain(budget, allow_ssd, [&](const auto& input, qsa::RamKvTier tier) {
            return convert(input, tier, nullptr, &slots);
        });
    }
    qsa::RamPressurePlan maintain_foreground(std::size_t budget, bool allow_ssd) {
        CodecSlots slots;
        for (;;) {
            try {
                return maintain(budget, allow_ssd, slots);
            } catch (const RamPinDemand& demand) {
                slots = prepare_codec_slots(demand);
            }
        }
    }
    void collect_maintenance(bool wait_for_work) {
        if (!maintenance.valid())
            return;
        if (maintenance.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            if (!wait_for_work)
                return;
            worker->prioritize(maintenance_sequence);
        }
        try {
            maintenance.get();
        } catch (const RamPinDemand&) {
            maintenance_needs_slots = true;
        }
    }
    void maintain_observed(std::size_t target, std::size_t physical, bool pressure, CodecSlots& slots) {
        worker->release_readers();
        if (pressure && ssd_enabled) {
            const auto result = store->evict_backed(target);
            if (result.fits()) {
                update_account();
                return;
            }
        }
        auto result = maintain(target, false, slots);
        // Retry only after releasing completed GPU readers. External readers
        // keep their independent leases and their old K/V images.
        while (result.needs_readers && worker->release_readers())
            result = maintain(target, false, slots);
        if (!pressure && store->stats().ram_bytes > physical)
            result = maintain(physical, false, slots);
        const auto stats = store->stats();
        update_account();
        if (tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ")) {
            std::fprintf(
                stderr,
                "qsa_ram_pressure actual_match=1 budget_bytes=%zu ram_bytes=%zu pooled_pinned_bytes=%zu "
                "fp16_tokens=%llu affine8_tokens=%llu tq4_tokens=%llu ssd_tokens=%llu quantized=%llu spilled=%llu "
                "maintenance_budget=%zu\n",
                physical, stats.ram_bytes, pool->account->physical.load(),
                static_cast<unsigned long long>(stats.tokens[0]), static_cast<unsigned long long>(stats.tokens[1]),
                static_cast<unsigned long long>(stats.tokens[2]), static_cast<unsigned long long>(stats.tokens[3]),
                static_cast<unsigned long long>(stats.quantized_blocks),
                static_cast<unsigned long long>(stats.spilled_blocks), target);
        }
        if (stats.ram_bytes > physical)
            required_capacity.store(stats.ram_bytes);
    }
    std::size_t compacted_physical = 0, compacted_logical = 0;
    void resolve_capacity() {
        auto needed = required_capacity.load();
        if (!needed)
            return;
        const auto before = budget();
        auto after = before;
        std::size_t released = 0;
        required_capacity.store(0);
        if (needed > after) {
            // Finish already-submitted finite work before treating leases as
            // unavailable capacity. No graph can wait for this foreground path.
            const auto retire_and_refresh = [&] {
                drain();
                check(cudaStreamSynchronize(mfq_current_cuda_stream()));
                drain();
                pool->trim(0);
                needed = store->stats().ram_bytes;
                after = budget();
            };
            retire_and_refresh();
            if (needed > after && ssd_enabled && store->evict_backed(maintenance_budget(after)).ram_bytes < needed) {
                update_account();
                retire_and_refresh();
            }
            if (needed <= after) {
                sampled_budget = after;
                budget_sampled = true;
                return;
            }
            RamForegroundCodec foreground(foreground_codec);
            // Quantizing images cannot release pages stranded in partial
            // pinned slabs. Pack exact images into existing holes first.
            const auto compact = [&](bool after_spill) {
                const auto physical = worker->pool_account->physical.load();
                std::size_t logical = 0;
                {
                    std::lock_guard<std::mutex> lock(worker->mutex);
                    for (const auto& weak : worker->accounts)
                        if (const auto account = weak.lock())
                            logical += account->charged_ram();
                }
                const auto quantum = std::max<std::size_t>(4ULL << 20, physical / 64);
                const auto changed = [](auto a, auto b) { return a > b ? a - b : b - a; };
                if (after_spill || !compacted_physical || changed(physical, compacted_physical) >= quantum ||
                    changed(logical, compacted_logical) >= quantum) {
                    // Foreground compaction must not race another layer's codec
                    // allocating from the same set of pinned destination holes.
                    std::uint64_t sequence = 0;
                    auto idle = worker->submit([] {}, sequence);
                    worker->prioritize(sequence);
                    idle.get();
                    retire_and_refresh();
                    if (needed <= after)
                        return;
                    const auto compact_before = worker->pool_account->physical.load();
                    const auto free = tyloi::sample_host_memory().available_host_bytes();
                    const auto shortage =
                        std::max(needed - after, qsa::ram_kv_reclaim_bytes(free, compact_before, compact_before));
                    const auto moved =
                        store->relocate([&](const auto& images) { return pool->compact(images, shortage); });
                    if (moved) {
                        retire_and_refresh();
                        if (tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ"))
                            std::fprintf(stderr,
                                         "native_qsa_ram_compact actual_match=1 images=%zu physical_before=%zu "
                                         "physical_after=%zu\n",
                                         moved, compact_before, worker->pool_account->physical.load());
                    }
                    compacted_physical = worker->pool_account->physical.load();
                    compacted_logical = logical;
                }
            };
            compact(false);
            if (needed <= after) {
                sampled_budget = after;
                budget_sampled = true;
                return;
            }
            const auto before_quantization = needed;
            maintain_foreground(maintenance_budget(after), false);
            update_account();
            retire_and_refresh();
            if (needed < before_quantization && needed > after)
                compact(true);
            // Explicit per-layer caps cannot borrow optional expert RAM.
            const auto cap = setting("TYLOINFER_QSA_RAM_BUDGET_BYTES");
            if (needed > after && !ssd_enabled && (!cap || needed <= cap)) {
                released =
                    worker->reclaim_capacity(target(needed - std::min(needed, account->shared_prefix_ram.load())));
                after = budget();
            }
            if (needed > after) {
                // Spill cold KV before displacing RAM experts. RAM-only
                // configurations instead reclaim capacity or report exhaustion.
                auto result = maintain_foreground(maintenance_budget(after), ssd_enabled);
                if (ssd_enabled && !result.fits())
                    result = store->spill_preserving_precision(maintenance_budget(after));
                update_account();
                if (ssd_enabled && result.ram_bytes < needed) {
                    // A spill can create enough holes to evacuate the first slab
                    // even when the logical change is below the retry threshold.
                    // Release publication leases and pack before another eviction
                    // charges those same holes as pinned overhead again.
                    retire_and_refresh();
                    if (needed > after)
                        compact(true);
                }
                if (needed > after && !result.fits() && !result.needs_readers) {
                    if (tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ"))
                        std::fprintf(stderr,
                                     "native_qsa_ram_capacity_failure needed=%zu budget=%zu physical=%zu workspace=%zu "
                                     "released=%zu free=%zu\n",
                                     needed, after, worker->pool_account->physical.load(),
                                     worker->workspace_bytes.load(), released, tyloi::sample_host_memory().headroom());
                    throw std::runtime_error(
                        ssd_enabled ? "QSA RAM cannot hold the protected high-precision KV tiers; reduce the context"
                                    : "QSA RAM KV exhausted; enable session SSD KV or reduce the context");
                }
            }
        }
        sampled_budget = after;
        budget_sampled = true;
        if (released && tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ"))
            std::fprintf(stderr,
                         "native_qsa_ram_capacity_reclaim actual_match=1 required=%zu before=%zu after=%zu "
                         "released=%zu foreground=1\n",
                         needed, before, after, released);
    }
    void wait() {
        collect_maintenance(true);
        if (maintenance_needs_slots && can_admit_codec_pinning()) {
            maintenance_needs_slots = false;
            if (const auto current = observed_target()) {
                CodecSlots slots;
                RamForegroundCodec foreground(foreground_codec);
                for (;;) {
                    try {
                        maintain_observed(current->target, current->physical, current->pressure, slots);
                        break;
                    } catch (const RamPinDemand& demand) {
                        update_account();
                        auto prepared = prepare_observed_slots(demand, *current);
                        if (!prepared)
                            break;
                        slots = std::move(*prepared);
                    }
                }
            }
        }
        resolve_capacity();
    }
    qsa::RamBlockView record(const qsa::RamKvChange& change) {
        auto result = host_sources.at(change.id);
        result.generation = change.generation;
        const auto& image = change.image;
        if (!image) {
            result.image.key = result.image.value = nullptr;
            if (const auto& source = change.backing) {
                result.image.key_bits = qsa::tq_precision_flags(source->key_bits, source->key_state_bits);
                result.image.value_bits = qsa::tq_precision_flags(source->value_bits, source->value_state_bits);
                result.key_bytes = std::uint32_t(source->key_bytes);
                result.value_bytes = std::uint32_t(source->value_bytes);
            }
            return result;
        }
        const auto allocation = std::static_pointer_cast<const RamPinnedPool::Allocation>(image->owner);
        const auto offset = std::uintptr_t(image->key) - std::uintptr_t(allocation->slab->host.data_ptr());
        result.image = {allocation->slab->mapped + offset,
                        allocation->slab->mapped + offset + (image->value - image->key),
                        qsa::tq_precision_flags(image->key_bits, image->key_state_bits),
                        qsa::tq_precision_flags(image->value_bits, image->value_state_bits)};
        result.key_bytes = std::uint32_t(image->key_bytes);
        result.value_bytes = std::uint32_t(image->value_bytes);
        return result;
    }
    void drain() {
        collect_maintenance(false);
        worker->collect();
        Pending p;
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            p.owners.swap(queued);
        }
        if (p.owners.empty())
            return;
        const auto last = std::max_element(p.owners.begin(), p.owners.end(), [](const auto& a, const auto& b) {
                              return a.id < b.id;
                          })->id;
        if (last >= std::size_t(capacity))
            throw std::out_of_range("QSA RAM publication exceeds capacity");
        if (host_sources.size() <= last)
            host_sources.resize(last + 1);
        // Several precision transitions can replace an ID. Retain only its
        // final descriptor, without allocating a tree node for every block.
        RamClaims latest(worker->claims, capacity, p.owners.size());
        for (const auto& change : p.owners) {
            auto rec = record(change);
            if (change.id < prefill.valid_blocks && host_sources[change.id].generation != rec.generation)
                prefill.valid_blocks = change.id;
            host_sources[change.id] = rec;
            latest.add(change.id);
        }
        latest.clear();
        const auto n = latest.ids.size();
        auto publication = worker->publication(n, options, mapped_capability);
        publication.owners = std::move(p.owners);
        p = std::move(publication);
        auto* ids = p.host_ids.data_ptr<std::int32_t>();
        auto* descriptors = p.host_descriptors.data_ptr<qsa::RamBlockView>();
        std::size_t at = 0;
        for (auto id : latest.ids) {
            ids[at] = std::int32_t(id);
            descriptors[at++] = host_sources[id];
        }
        const bool inline_publication = n <= std::size_t(qsa::ram_inline_publication_capacity);
        if (inline_publication && worker->publication_depth) {
            worker->defer_publication(sources.data_ptr<qsa::RamBlockView>(), live.data_ptr<qsa::TqBlockView>(), int(n),
                                      std::move(p));
            ++publication_revision;
            update_account();
            return;
        }
        worker->flush_publications();
        if (inline_publication) {
            check(qsa::tq_publish_ram_sources_inline(sources.data_ptr<qsa::RamBlockView>(), capacity, ids, descriptors,
                                                     int(n), mfq_current_cuda_stream(),
                                                     live.data_ptr<qsa::TqBlockView>()));
        } else {
            const auto* ids_source = p.mapped_ids;
            const auto* descriptors_source = p.mapped_descriptors;
            if (!ids_source) {
                check(cudaMemcpyAsync(p.ids.data_ptr(), p.host_ids.data_ptr(), n * sizeof(std::int32_t),
                                      cudaMemcpyHostToDevice, mfq_current_cuda_stream()));
                check(cudaMemcpyAsync(p.descriptors.data_ptr(), p.host_descriptors.data_ptr(),
                                      n * sizeof(qsa::RamBlockView), cudaMemcpyHostToDevice,
                                      mfq_current_cuda_stream()));
                ids_source = p.ids.data_ptr<std::int32_t>();
                descriptors_source = p.descriptors.data_ptr<qsa::RamBlockView>();
            }
            // Consume these small immutable records directly on devices that can
            // map pinned host memory. The retirement owns both the records and
            // replaced images until the stream has passed their publication.
            check(qsa::tq_publish_ram_sources(sources.data_ptr<qsa::RamBlockView>(), capacity, ids_source,
                                              descriptors_source, int(n), mfq_current_cuda_stream(),
                                              live.data_ptr<qsa::TqBlockView>()));
        }
        ++publication_revision;
        const bool reused = p.done != nullptr;
        if (!p.done)
            check(cudaEventCreateWithFlags(&p.done, cudaEventDisableTiming));
        check(cudaEventRecord(p.done, mfq_current_cuda_stream()));
        worker->retire(std::move(p));
        if (tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ")) {
            static thread_local unsigned reported = 0;
            const unsigned mask = (inline_publication ? 16u : (mapped_capability ? 1u : 2u)) | (reused ? 4u : 8u);
            if ((reported & mask) != mask) {
                reported |= mask;
                std::fprintf(stderr,
                             "native_qsa_ram_publish actual_match=1 mapped_descriptors=%d inline_descriptors=%d "
                             "h2d_copies=%d event_reused=%d\n",
                             int(!inline_publication && mapped_capability), int(inline_publication),
                             inline_publication || mapped_capability ? 0 : 2, int(reused));
            }
        }
        update_account();
    }
};
QsaRamCache::QsaRamCache(int c, int r, int n, int bits, const ::tyloi::TensorOptions& options, const Tensor& live,
                         bool ssd, const std::string& directory, Encode encode, bool adaptive)
    : impl_(std::make_unique<Impl>(c, r, n, bits, options, live, ssd, directory, std::move(encode), adaptive)) {
    std::lock_guard lock(impl_->account->owner_mutex);
    impl_->account->owner = this;
}
QsaRamCache::~QsaRamCache() {
    const auto account = impl_->account;
    std::lock_guard lock(account->owner_mutex);
    account->owner = nullptr;
    impl_.reset();
    account->logical.store(0);
    account->target.store(0);
    account->restore_target.store(0);
    account->reserved.store(0);
}
void QsaRamCache::preallocate_context() {
    auto& s = *impl_;
    if (s.context_reservation)
        return;
    const auto bytes = s.bits == 16 ? s.fp16_bytes : s.bits == 8 ? s.affine_bytes : tq4_bytes(s.rows);
    const auto stride = RamPinnedPool::image_stride(bytes, bytes);
    s.context_reservation = s.pool->preallocate(stride, std::size_t(s.capacity), *s.worker);
    s.account->reserved.store(stride * std::size_t(s.capacity));
}
std::shared_ptr<void> QsaRamCache::hold_workspace(std::size_t bytes) {
    return hold_worker_workspace(impl_->worker, bytes);
}
void QsaRamCache::reserve_prefill_pinning(std::size_t bytes) const { impl_->worker->reserve_host_pinning(bytes); }
const void* QsaRamCache::workspace_pool() const noexcept { return impl_->worker.get(); }
QsaRamCache::WorkspaceProgress QsaRamCache::reclaim_shared_workspace() {
    const auto worker = impl_->worker;
    MfqCudaGuard device(worker->device);
    const MfqCudaStreamGuard stream(StreamHandle(worker->device, worker->stream));
    std::vector<std::shared_ptr<RamAccount>> accounts;
    {
        std::lock_guard lock(worker->mutex);
        for (const auto& weak : worker->accounts)
            if (auto account = weak.lock())
                accounts.push_back(std::move(account));
    }
    // The predictor can share this pool without appearing in the target's
    // layer list. Refresh and maintain every live participant of the budget.
    std::size_t accounted_before = 0, actual_before = 0;
    for (const auto& account : accounts) {
        std::lock_guard lock(account->owner_mutex);
        if (account->owner) {
            accounted_before += account->charged_ram();
            account->owner->impl_->update_account();
            actual_before += account->charged_ram();
        }
    }
    for (const auto& account : accounts) {
        std::lock_guard lock(account->owner_mutex);
        if (account->owner)
            account->owner->wait();
    }
    check(cudaStreamSynchronize(mfq_current_cuda_stream()));
    WorkspaceProgress progress;
    for (const auto& account : accounts) {
        std::lock_guard lock(account->owner_mutex);
        if (!account->owner)
            continue;
        account->owner->drain();
        account->owner->impl_->update_account();
        progress.logical += account->charged_ram();
    }
    progress.physical = worker->pool_account->physical.load();
    if (tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ"))
        std::fprintf(stderr,
                     "native_qsa_shared_workspace actual_match=1 participants=%zu workspace_bytes=%zu "
                     "accounted_before=%zu actual_before=%zu logical_bytes=%zu physical_bytes=%zu free_bytes=%llu\n",
                     accounts.size(), worker->workspace_bytes.load(), accounted_before, actual_before, progress.logical,
                     progress.physical,
                     static_cast<unsigned long long>(tyloi::sample_host_memory().available_host_bytes()));
    return progress;
}
void QsaRamCache::prepare_workspace(std::span<QsaRamCache* const> pools, std::size_t bytes) {
    const auto reclaim = [&] {
        WorkspaceProgress total;
        for (auto* pool : pools) {
            const auto progress = pool->reclaim_shared_workspace();
            total.logical += progress.logical;
            total.physical += progress.physical;
        }
        return total;
    };
    auto previous = reclaim();
    bool retried = false;
    while (tyloi::sample_host_memory().available_host_bytes() < bytes) {
        const auto current = reclaim();
        if (tyloi::sample_host_memory().available_host_bytes() >= bytes)
            return;
        const bool progress = current.logical < previous.logical || current.physical < previous.physical;
        if (!progress && retried)
            throw ResourceExhausted(
                "Insufficient host memory for prefill workspace: required=" + std::to_string(bytes) +
                " available=" + std::to_string(tyloi::sample_host_memory().available_host_bytes()) +
                " logical_kv=" + std::to_string(current.logical) + " pinned_kv=" + std::to_string(current.physical));
        retried = !progress;
        previous = current;
    }
}
int QsaRamCache::maximum_decode_queries() noexcept { return max_stage_queries; }
int QsaRamCache::decode_stage_capacity() const noexcept { return impl_->arena ? impl_->arena->queries : 0; }
bool QsaRamCache::independent_stage(int queries) const noexcept {
    const auto& s = *impl_;
    return fixed_stage_window(queries, s.count) && queries <= decode_stage_capacity() / 2 && !s.ssd_enabled &&
           s.gpu_cache.sets && !s.shared_cache_bytes && s.cache_directory.defined();
}
bool QsaRamCache::can_reserve_decode_stage(int queries) const noexcept {
    return queries > std::max(decode_stage_capacity(), impl_->declined_decode_queries);
}
void QsaRamCache::decline_decode_stage_reservation(int queries) noexcept {
    impl_->declined_decode_queries = std::max(impl_->declined_decode_queries, queries);
}
void QsaRamCache::prepare_decode_stage(int queries, bool require_mapped_selection) {
    if (queries < 1 || queries > max_stage_queries)
        throw std::invalid_argument("Invalid QSA decode staging query count");
    auto& s = *impl_;
    // A dependent graph (for example the draft head) may record before
    // the main graph creates its cache. Join on the next preparation so
    // captured kernels can see the shared descriptor without a recapture.
    if (s.shared_cache_stream && !s.shared_cache && !s.shared_cache_attempted && !DecodeWindow::recording()) {
        const auto* executor = Executor::active();
        if (executor && executor->kv_memory()) {
            const MfqCudaGuard guard(s.device);
            bind_graph_cache(executor->kv_memory(), 0, 0, false);
        }
    }
    const auto check_selection = [&](const StageArena& arena) {
        if (require_mapped_selection && (!arena.mapped_missing || !arena.mapped_selected))
            throw ResourceExhausted("QSA SSD graph could not map its selection buffers");
    };
    if (s.arena && s.arena->queries >= queries) {
        check_selection(*s.arena);
        return;
    }
    const MfqCudaGuard guard(s.device);
    auto candidate = arena_for(s.device, mfq_current_cuda_stream(), s.capacity, s.count, 2 * s.fp16_bytes, queries,
                               s.options, s.worker->pool_account);
    // A failed mapping must leave the previously prepared graph arena intact.
    check_selection(*candidate);
    s.arena = std::move(candidate);
}
void QsaRamCache::prepare(int queries) {
    prepare_decode_stage(queries);
    auto& s = *impl_;
    s.drain();
    s.configure_cache(false);
    s.prepared_revision = s.publication_revision;
}
void QsaRamCache::prepare_prefill_stage(int queries) {
    if (queries < 1 || queries > max_stage_queries)
        throw std::invalid_argument("Invalid QSA prefill staging query count");
    auto& s = *impl_;
    const MfqCudaGuard device(s.device);
    const auto stream = mfq_current_cuda_stream();
    cudaStreamCaptureStatus capture;
    check(cudaStreamIsCapturing(stream, &capture));
    if (DecodeWindow::recording() || capture != cudaStreamCaptureStatusNone)
        throw std::logic_error("QSA prefill recall staging requires uncaptured execution");
    s.drain();
    s.configure_cache(false);
    if (s.prefill_arena && s.prefill_arena->queries == queries && s.prefill_arena_stream == stream)
        return;
    release_prefill_stage();
    s.prefill_arena =
        allocate_stage_arena(s.capacity, s.count, queries, 2 * s.fp16_bytes, s.options, s.worker->pool_account, false);
    s.prefill_arena_stream = stream;
}
void QsaRamCache::release_prefill_stage() noexcept {
    impl_->prefill_arena.reset();
    impl_->prefill_arena_stream = nullptr;
}
std::pair<int, std::size_t> QsaRamCache::graph_cache_metadata() const {
    const auto& s = *impl_;
    return {s.device, s.cache_directory.defined() ? s.cache_directory.nbytes() : 0};
}
void QsaRamCache::activate_graph_cache(const std::shared_ptr<KvMemoryManager>& manager, std::size_t replay_growth,
                                       std::size_t directory_reserve) {
    bind_graph_cache(manager, replay_growth, directory_reserve, true);
}
void QsaRamCache::bind_graph_cache(const std::shared_ptr<KvMemoryManager>& manager, std::size_t replay_growth,
                                   std::size_t directory_reserve, bool allow_creation) {
    auto& s = *impl_;
    if (!s.shared_cache_stream || *s.shared_cache_stream != mfq_current_cuda_stream() || s.shared_cache)
        return;
    const auto stride = std::min(s.cache_stride, s.spill_stride);
    std::lock_guard lock(manager->qsa_stage_mutex_);
    auto& entry = manager->qsa_stage_caches_[s.device];
    auto cache = entry.lock();
    if (!cache) {
        if (!allow_creation || s.shared_cache_attempted)
            return;
        s.shared_cache_attempted = true;
        const auto context = default_context(s.device);
        auto available = context->available_memory();
        available -= std::min(available, replay_growth);
        // Deduct live directories when sizing the pool. Later sessions already
        // own their directories, so binding another owner needs no allocation.
        const auto reserved = s.cache_directory.defined() ? directory_reserve : 0;
        const auto cache_budget = s.shared_cache_bytes - std::min(s.shared_cache_bytes, reserved);
        const auto sets = QsaSharedRamStageCache::set_count(std::min(available, cache_budget), stride);
        if (!sets)
            return;
        if (tyloi::cuda::env_flag("TYLOINFER_TRACE_MOE_SERVE", false))
            std::fprintf(stderr, "native_qsa_shared_vram_cache allocation=begin sets=%zu available_bytes=%zu\n", sets,
                         available);
        try {
            auto candidate = std::make_shared<QsaSharedRamStageCache>(int(sets), stride, *s.shared_cache_stream,
                                                                      s.options, s.cache_directory.defined());
            // Publish the optional cache only after its pool pages have been charged.
            check(cudaStreamSynchronize(*s.shared_cache_stream));
            context->check_memory_limit(replay_growth);
            if (context->available_memory() < replay_growth)
                throw ResourceExhausted("QSA shared cache would consume replay workspace");
            cache = std::move(candidate);
        } catch (const ResourceExhausted&) {
            (void)cudaGetLastError();
            context->reclaim_idle_memory();
            return;
        }
        entry = cache;
        if (tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"))
            std::fprintf(stderr, "native_qsa_shared_vram_cache payload_bytes=%zu sets=%d\n",
                         cache->layout.payload_bytes, cache->layout.sets);
    }
    if (cache->stream != *s.shared_cache_stream || cache->layout.slot_bytes != stride ||
        cache->fixed != s.cache_directory.defined() || cache->next_owner == UINT64_MAX)
        return;
    auto layout = cache->layout;
    layout.owner = ++cache->next_owner;
    s.shared_cache = std::move(cache);
    s.upload_cache_parameters(layout);
    if (tyloi::cuda::env_flag("TYLOINFER_TRACE_MOE_SERVE", false))
        std::fprintf(stderr, "native_qsa_shared_vram_cache bind=complete owner=%llu\n",
                     static_cast<unsigned long long>(layout.owner));
}
std::pair<std::size_t, std::size_t> QsaRamCache::graph_growth(std::span<QsaRamCache* const> caches,
                                                              std::span<QsaRamCache* const> host_tasks, int queries,
                                                              std::vector<std::shared_ptr<void>>* reused_stages,
                                                              std::size_t* pinned_bytes) {
    if (queries < 1 || queries > max_stage_queries)
        throw std::invalid_argument("Invalid QSA graph staging query count");
    std::set<StageKey> pending, pending_ssd;
    std::set<const StageArena*> bound_ssd;
    std::size_t gpu = 0, host = 0, pinned = 0;
    for (auto* cache : caches) {
        const auto& s = *cache->impl_;
        const StageGeometry geometry{s.device, current_stream(s.device).stream(), s.capacity, s.count,
                                     2 * s.fp16_bytes};
        const StageKey key{geometry, queries};
        const bool prepared = s.arena && s.arena->queries >= queries;
        const auto arena = prepared ? s.arena : existing_stage_arena(geometry, queries);
        // Admission may retire the request or graph that currently owns this
        // shared arena. Keep the reused allocation charged across that boundary.
        if (arena && !prepared && reused_stages &&
            std::ranges::none_of(*reused_stages, [&](const auto& stage) { return stage.get() == arena.get(); }))
            reused_stages->push_back(arena);
        const auto selected = std::size_t(arena ? arena->queries : queries) * s.count;
        if (!arena && pending.insert(key).second) {
            const auto missing = (1 + selected) * sizeof(std::int32_t);
            gpu += selected * 2 * s.fp16_bytes + owner_entries(s.capacity, queries) * sizeof(std::int32_t) + missing +
                   selected * sizeof(qsa::TqBlockView);
            const auto export_bytes = missing + selected * sizeof(qsa::SelectedBlock);
            pinned += export_bytes;
            host += export_bytes + selected * sizeof(qsa::SelectedBlock);
        }
        if (std::ranges::find(host_tasks, cache) != host_tasks.end() &&
            (arena ? !arena->ssd && bound_ssd.insert(arena.get()).second : pending_ssd.insert(key).second)) {
            const auto stride = arena ? arena->stride : 2 * s.fp16_bytes;
            const auto descriptors = selected * sizeof(qsa::RamBlockView);
            const auto bytes = selected * (stride + sizeof(std::int32_t)) + descriptors;
            pinned += bytes;
            host += bytes;
            gpu += descriptors + sizeof(std::int32_t);
        }
    }
    if (pinned_bytes)
        *pinned_bytes = pinned;
    return {gpu, host};
}
void QsaRamCache::append_graph_tensors(std::vector<const Tensor*>& tensors) const {
    const auto& s = *impl_;
    const auto add = [&](const Tensor& t) {
        if (t.defined())
            tensors.push_back(&t);
    };
    for (const auto* t : {&s.sources, &s.cache_slots, &s.cache_locks, &s.cache_frame, &s.cache_payload,
                          &s.cache_parameters, &s.cache_directory})
        add(*t);
    if (s.arena)
        for (const auto* t : {&s.arena->payload, &s.arena->first, &s.arena->views})
            add(*t);
    if (s.arena && s.arena->ssd) {
        const auto& disk = *s.arena->ssd;
        for (const auto* t : {&disk.payload, &disk.ids, &disk.images, &disk.backup, &disk.saved})
            add(*t);
    }
}
QsaRamCache::Tensor QsaRamCache::prepared_views() const {
    if (!impl_->arena)
        throw std::logic_error("QSA RAM staging arena was not prepared");
    return impl_->arena->views;
}
std::shared_ptr<void> QsaRamCache::prepared_stage_owner() const {
    if (!impl_->arena)
        throw std::logic_error("QSA RAM staging arena was not prepared");
    return impl_->arena;
}
std::optional<QsaRamPrefillStage> QsaRamCache::stage_prefill(std::size_t blocks, std::size_t reserve_blocks,
                                                             const QsaRamPrefillStage* previous,
                                                             std::size_t next_resident_bytes,
                                                             std::span<const std::int32_t> selected) {
    auto& s = *impl_;
    if (!blocks)
        return {};
    const bool sparse = !selected.empty();
    const auto records = sparse ? selected.size() : blocks;
    const auto capacity = std::size_t(s.capacity);
    if (blocks > capacity)
        throw std::out_of_range("QSA prefill staging exceeds cache capacity");
    if (sparse && (previous || reserve_blocks || selected.front() < 0 || std::size_t(selected.back()) >= blocks ||
                   !std::is_sorted(selected.begin(), selected.end()) ||
                   std::adjacent_find(selected.begin(), selected.end()) != selected.end()))
        throw std::invalid_argument("Invalid QSA prefill block union");
    reserve_blocks = std::min(reserve_blocks, capacity);
    const MfqCudaGuard device(s.device);
    const auto current = current_stream(s.device);
    const auto stream = current.stream();
    cudaStreamCaptureStatus capture;
    check(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone)
        throw std::logic_error("Layer KV staging requires uncaptured prefill");
    const auto first_block = previous ? previous->blocks : 0;
    if (first_block > blocks)
        return {};
    const auto previous_bytes = previous ? previous->used_bytes : 0;
    constexpr std::size_t io_records = (1ULL << 20) / sizeof(qsa::RamKvReadInto);
    constexpr auto record_capacity = io_records * sizeof(qsa::TqBlockView);
    const auto maximum_records = sparse ? record_capacity / sizeof(qsa::IndexedTqBlockView) : io_records;
    const auto io_bytes =
        first_block < records
            ? qsa::RamKvStore::sequential_read_workspace(std::min(records - first_block, std::size_t(maximum_records)))
            : 0;
    const auto io_reservation = hold_worker_workspace(s.worker, io_bytes);
    if (tyloi::sample_host_memory().available_host_bytes() < io_bytes) {
        const std::array<QsaRamCache*, 1> pools{this};
        prepare_workspace(pools, io_bytes);
    }
    // Re-evaluate physical pressure before taking leases that prevent KV
    // reclamation. Waiting only for an earlier codec plan uses a stale budget.
    wait();
    const auto live_rows = std::min(blocks + 1, capacity);
    std::vector<qsa::RamKvSnapshotBlock> added;
    const std::vector<qsa::RamKvSnapshotBlock>* sources = nullptr;
    std::shared_ptr<qsa::RamKvSnapshot> snapshot;
    if (sparse) {
        added.reserve(records);
        for (auto id : selected)
            added.push_back(s.store->source(std::size_t(id)));
        sources = &added;
    } else if (previous) {
        const auto prior_payload = previous->payload.weak_storage_owner().lock();
        const auto prior_views = previous->views.weak_storage_owner().lock();
        const auto& progress = s.prefill;
        if (progress.stream != stream || progress.blocks != first_block || progress.valid_blocks < first_block ||
            progress.used_bytes != previous_bytes || !prior_payload || !prior_views ||
            prior_payload != progress.payload.lock() || prior_views != progress.views.lock() ||
            live_rows > std::size_t(previous->views.size(0)))
            return {};
        added.reserve(blocks - first_block);
        for (std::size_t id = first_block; id < blocks; ++id)
            added.push_back(s.store->source(id));
        sources = &added;
    } else {
        snapshot = s.store->snapshot(blocks);
        sources = &snapshot->blocks;
    }
    std::size_t bytes = previous_bytes, largest = 0;
    const auto image_bytes = [](const qsa::RamKvSnapshotBlock& source) {
        const auto kb = source.image ? source.image->key_bytes : source.backing->key_bytes;
        const auto vb = source.image ? source.image->value_bytes : source.backing->value_bytes;
        if (kb > SIZE_MAX - 15)
            throw std::overflow_error("Prefill KV image overflows");
        const auto extent = (kb + 15) & ~std::size_t(15);
        if (extent > SIZE_MAX - 15 || vb > SIZE_MAX - 15 - extent)
            throw std::overflow_error("Prefill KV image overflows");
        return (extent + vb + 15) & ~std::size_t(15);
    };
    for (const auto& source : *sources) {
        if (!source.image && !source.backing)
            throw std::runtime_error("Prefill KV source is absent");
        const auto count = image_bytes(source);
        if (count > std::size_t(INT64_MAX) - bytes)
            throw std::overflow_error("Prefill KV layer overflows");
        bytes += count;
        largest = std::max(largest, count);
    }
    const auto context = default_context(s.device);
    const auto headroom = [&] {
        return engine::prefill_budget_add(context->available_memory(), context->reusable_workspace_bytes());
    };
    QsaRamPrefillStage result;
    Tensor indexed_records;
    const auto indexed_bytes =
        sparse ? std::min(records, std::size_t(maximum_records)) * sizeof(qsa::IndexedTqBlockView) : 0;
    if (previous) {
        if (bytes > previous->payload.nbytes())
            return {};
        if (headroom() < next_resident_bytes)
            return {};
        result = *previous;
    } else {
        const auto available = headroom();
        if (available < next_resident_bytes)
            return {};
        const auto ordinary = available - next_resident_bytes;
        const auto base_rows = reserve_blocks || sparse ? live_rows : capacity;
        const auto fits = [&](std::size_t payload, std::size_t rows, std::size_t ordinary) {
            return context->workspace_allocations_fit({payload, rows * sizeof(qsa::TqBlockView), indexed_bytes},
                                                      ordinary, stream);
        };
        if (!fits(bytes, base_rows, ordinary))
            return {};
        const auto canonical = s.bits == 16                           ? s.fp16_bytes
                               : s.bits == 4 && !s.adaptive_precision ? tq4_bytes(s.rows)
                                                                      : s.affine_bytes;
        const auto extent = std::max(largest, RamPinnedPool::image_stride(canonical, canonical));
        std::size_t extra = 0;
        if (reserve_blocks > blocks) {
            auto upper = std::min(reserve_blocks - blocks, (std::size_t(INT64_MAX) - bytes) / extent);
            while (extra < upper) {
                const auto candidate = extra + (upper - extra + 1) / 2;
                if (fits(bytes + candidate * extent, std::min(live_rows + candidate, capacity), ordinary))
                    extra = candidate;
                else
                    upper = candidate - 1;
            }
        }
        const auto storage = s.options.dtype(::tyloi::kUInt8);
        for (;;) {
            try {
                // Create descriptors before the larger allocation consumes new pool pages.
                const auto table_rows = std::min(base_rows + extra, capacity);
                result.views = ::tyloi::cuda::empty({int64_t(table_rows), s.live.size(1)}, storage);
                if (indexed_bytes)
                    indexed_records = ::tyloi::cuda::empty({int64_t(indexed_bytes)}, storage);
                result.payload = ::tyloi::cuda::empty({int64_t(bytes + extra * extent)}, storage);
                const auto limit = context->memory_stats().limit;
                if ((!limit || context->resident_memory_usage() <= limit) && headroom() >= next_resident_bytes)
                    break;
            } catch (const ResourceExhausted&) {
                (void)cudaGetLastError();
            }
            // Discard only unsubmitted optional allocations. Pool rounding
            // can make a logically fitting extension exceed the process limit.
            result = {};
            if (!extra)
                return {};
            extra /= 2;
            context->reclaim_idle_memory();
        }
    }
    const auto packet_bytes = std::max(largest, std::size_t(8ULL << 20));
    auto& retained = s.worker->prefill_transfer;
    if (first_block < records && (!retained || retained->packet_bytes < packet_bytes)) {
        constexpr int slots = 2;
        const auto slot_bytes = engine::prefill_budget_add(packet_bytes, record_capacity);
        reserve_prefill_pinning(engine::prefill_budget_add(slot_bytes, slot_bytes));
        if (retained)
            for (auto event : retained->done)
                if (event)
                    check(cudaEventSynchronize(event));
        auto next = std::make_shared<PrefillTransfer>();
        next->account = s.worker->pool_account;
        next->packet_bytes = packet_bytes;
        const auto cpu = s.options.device(::tyloi::kCPU).dtype(::tyloi::kUInt8).pinned_memory(true);
        for (int slot = 0; slot < slots; ++slot) {
            next->packets[slot] = ::tyloi::cuda::empty({int64_t(packet_bytes)}, cpu);
            next->records[slot] = ::tyloi::cuda::empty({int64_t(record_capacity)}, cpu);
        }
        for (int slot = 0; slot < slots; ++slot)
            next->charge += next->packets[slot].nbytes() + next->records[slot].nbytes();
        next->account->physical.fetch_add(next->charge);
        retained = std::move(next);
    }
    // All layers on this model stream share the ring. Each slot's event
    // protects both its encoded packet and its bounded descriptor packet.
    const auto host = retained;
    result.payload.record_stream(reinterpret_cast<std::uintptr_t>(stream), current.lifetime());
    result.views.record_stream(reinterpret_cast<std::uintptr_t>(stream), current.lifetime());
    if (indexed_records.defined())
        indexed_records.record_stream(reinterpret_cast<std::uintptr_t>(stream), current.lifetime());
    constexpr int ring = 2;
    const bool native_batch = sparse && stream && NativeDmaBatch::available();
    std::size_t first = first_block, offset = previous_bytes, turn = 0, direct_bytes = 0, native_ranges = 0;
    bool submitted = false;
    try {
        if (!previous && !reserve_blocks && !sparse) {
            check(cudaMemcpyAsync(result.views.data_ptr(), s.live.data_ptr(), s.live.nbytes(), cudaMemcpyDefault,
                                  stream));
            submitted = true;
        } else if (live_rows > blocks) {
            check(cudaMemcpyAsync(result.views.data_ptr<qsa::TqBlockView>() + blocks,
                                  s.live.data_ptr<qsa::TqBlockView>() + blocks, sizeof(qsa::TqBlockView),
                                  cudaMemcpyDefault, stream));
            submitted = true;
        }
        while (first < records) {
            const auto slot = turn++ % ring;
            if (host->done[slot])
                check(cudaEventSynchronize(host->done[slot]));
            auto& readers = host->readers[slot];
            readers.clear();
            const auto& initial = (*sources)[first - first_block];
            std::size_t direct_count = 0;
            if (initial.image) {
                // Resident images use the CUDA RAM pool's aligned slot layout.
                const auto* allocation = static_cast<const RamPinnedPool::Allocation*>(initial.image->owner.get());
                const auto& slab = *allocation->slab;
                const auto limit = std::min({records - first, std::size_t(maximum_records), packet_bytes / slab.stride,
                                             slab.host.nbytes() / slab.stride - allocation->slot});
                while (direct_count < limit) {
                    const auto& next = (*sources)[first - first_block + direct_count].image;
                    if (!next || next->key != initial.image->key + direct_count * slab.stride)
                        break;
                    ++direct_count;
                }
                // Small runs are cheaper to pack together than to submit separately.
                if (direct_count * slab.stride < (64ULL << 10))
                    direct_count = 0;
                readers.reserve(direct_count);
            }
            auto* descriptors = host->records[slot].data_ptr<qsa::TqBlockView>();
            auto* indexed = host->records[slot].data_ptr<qsa::IndexedTqBlockView>();
            std::vector<qsa::RamKvReadInto> reads;
            auto* packet = host->packets[slot].data_ptr<std::uint8_t>();
            const auto packet_end = direct_count ? first + direct_count : records;
            std::size_t used = 0, end = first;
            // Bound the CPU request descriptors independently of KV image
            // sizes; this packet limit never limits the GPU attention tile.
            while (end < packet_end && end - first < maximum_records) {
                const auto& source = (*sources)[end - first_block];
                const auto count = image_bytes(source);
                if (count > packet_bytes - used)
                    break;
                const auto kb = source.image ? source.image->key_bytes : source.backing->key_bytes;
                const auto vb = source.image ? source.image->value_bytes : source.backing->value_bytes;
                const auto key_bits = source.image ? source.image->key_bits : source.backing->key_bits;
                const auto value_bits = source.image ? source.image->value_bits : source.backing->value_bits;
                const auto key_states = source.image ? source.image->key_state_bits : source.backing->key_state_bits;
                const auto value_states =
                    source.image ? source.image->value_state_bits : source.backing->value_state_bits;
                auto* device = result.payload.data_ptr<std::uint8_t>() + offset + used;
                const qsa::TqBlockView descriptor{device, device + ((kb + 15) & ~std::size_t(15)),
                                                  qsa::tq_precision_flags(key_bits, key_states),
                                                  qsa::tq_precision_flags(value_bits, value_states)};
                if (sparse)
                    indexed[end - first] = {descriptor, selected[end]};
                else
                    descriptors[end - first] = descriptor;
                if (direct_count)
                    readers.push_back(source.image);
                else
                    reads.push_back({&source, packet + used, count});
                used += count;
                ++end;
            }
            bool batched = false;
            if (!direct_count && native_batch) {
                std::vector<DmaCopy> copies;
                std::vector<CUdeviceptr> aliases;
                const RamSlab* previous_slab = nullptr;
                bool mapped = true;
                for (std::size_t i = 0; i < reads.size(); ++i) {
                    const auto& image = reads[i].source->image;
                    if (!image) {
                        mapped = false;
                        break;
                    }
                    const auto& allocation = *static_cast<const RamPinnedPool::Allocation*>(image->owner.get());
                    const auto& slab = *allocation.slab;
                    if (!slab.mapped) {
                        mapped = false;
                        break;
                    }
                    const auto alias = reinterpret_cast<CUdeviceptr>(slab.mapped + allocation.slot * slab.stride);
                    const auto bytes = reads[i].capacity;
                    if (previous_slab == &slab && aliases.back() + copies.back().bytes == alias) {
                        copies.back().bytes += bytes;
                    } else {
                        copies.push_back({const_cast<std::uint8_t*>(indexed[i].view.key), image->key, bytes});
                        aliases.push_back(alias);
                    }
                    previous_slab = &slab;
                }
                if (mapped) {
                    // Retain versions until both DMA and descriptor publication retire.
                    for (const auto& read : reads)
                        readers.push_back(read.source->image);
                    std::size_t alias = 0;
                    submitted = true;
                    batched = NativeDmaBatch::submit(copies, stream, 1,
                                                     [&](const void*, std::size_t) { return aliases[alias++]; });
                    if (batched)
                        native_ranges += copies.size();
                    else
                        readers.clear();
                }
            }
            if (!batched) {
                if (!direct_count)
                    s.store->read_cpu_into_batch(reads);
                check(cudaMemcpyAsync(result.payload.data_ptr<std::uint8_t>() + offset,
                                      direct_count ? initial.image->key : packet, used, cudaMemcpyHostToDevice,
                                      stream));
                submitted = true;
            }
            if (direct_count || batched)
                direct_bytes += used;
            if (sparse) {
                check(cudaMemcpyAsync(indexed_records.data_ptr(), indexed, (end - first) * sizeof(*indexed),
                                      cudaMemcpyHostToDevice, stream));
                check(qsa::tq_publish_prefill_blocks(result.views.data_ptr<qsa::TqBlockView>(),
                                                     indexed_records.data_ptr<qsa::IndexedTqBlockView>(),
                                                     int(end - first), stream));
            } else
                check(cudaMemcpyAsync(result.views.data_ptr<qsa::TqBlockView>() + first, descriptors,
                                      (end - first) * sizeof(*descriptors), cudaMemcpyHostToDevice, stream));
            if (!host->done[slot])
                check(cudaEventCreateWithFlags(&host->done[slot], cudaEventDisableTiming));
            check(cudaEventRecord(host->done[slot], stream));
            offset += used;
            first = end;
        }
    } catch (...) {
        if (submitted) {
            (void)cudaStreamSynchronize(stream);
            if (previous)
                s.prefill = {};
        }
        if (host)
            for (std::size_t slot = 0; slot < host->readers.size(); ++slot) {
                if (!host->readers[slot].empty() && host->done[slot])
                    (void)cudaEventSynchronize(host->done[slot]);
                host->readers[slot].clear();
            }
        throw;
    }
    result.blocks = records;
    result.used_bytes = bytes;
    if (!sparse)
        s.prefill = {
            result.payload.weak_storage_owner(), result.views.weak_storage_owner(), stream, blocks, bytes, blocks};
    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ"); trace && trace[0] == '1')
        std::fprintf(stderr,
                     "native_qsa_prefill_layer_stage actual_match=1 blocks=%zu encoded_bytes=%zu original_precision=1 "
                     "packet_bytes=%zu payload_cuda=%d descriptors_cuda=%d pinned_ring_bytes=%zu shared_host_ring=1 "
                     "reused_blocks=%zu direct_bytes=%zu selected_union=%d complete_blocks=%zu native_ranges=%zu\n",
                     records, bytes - previous_bytes, packet_bytes, int(result.payload.is_cuda()),
                     int(result.views.is_cuda()), host ? host->charge : 0, first_block, direct_bytes, int(sparse),
                     blocks, native_ranges);
    return result;
}
bool QsaRamCache::collect_graph_selection(const Tensor& selected, int queries, int count) {
    auto& s = *impl_;
    if (!s.arena || queries < 1 || queries > s.arena->queries || count != s.count)
        throw std::logic_error("QSA graph selection was not prepared");
    auto& a = *s.arena;
    const auto stream = mfq_current_cuda_stream();
    if (!a.mapped_missing || !a.mapped_selected)
        return false;
    check(qsa::tq_collect_ram_missing(
        s.sources.data_ptr<qsa::RamBlockView>(), s.capacity, selected.data_ptr<qsa::SelectedBlock>(), queries, count,
        a.first.data_ptr<std::uint32_t>(), a.missing.data_ptr<std::int32_t>() + 1, a.missing.data_ptr<int>(),
        static_cast<const qsa::RamStageCache*>(s.cache_parameters.data_ptr()), stream));
    check(qsa::tq_export_ram_selection(a.missing.data_ptr<std::int32_t>(), selected.data_ptr<qsa::SelectedBlock>(),
                                       a.mapped_missing, a.mapped_selected, queries, count, stream));
    return true;
}
bool QsaRamCache::graph_task_supported() const {
    const auto& s = *impl_;
    return s.mapped_capability && (!s.arena || (s.arena->mapped_missing && s.arena->mapped_selected)) &&
           s.store->graph_reads_supported();
}
void QsaRamCache::prepare_graph_task(std::uint64_t epoch, int queries) {
    auto& s = *impl_;
    const bool initialize = !s.arena || s.arena->queries < queries;
    prepare_decode_stage(queries, true);
    if (initialize)
        prepare(queries);
    wait();
    if (!graph_task_supported())
        throw std::logic_error("QSA SSD graph task requires mapped control memory");
    // The task graph keeps one compact geometry across RAM/SSD changes.
    // Larger images own slot groups; only images exceeding a set bypass it.
    s.configure_cache(true);
    s.graph_epoch = epoch;
    if (!s.arena->ssd) {
        // Payloads are opaque and may retain alignment padding from a prefix.
        // Match the existing bounded transient slot instead of assuming an
        // exact codec byte count for every externally retained backing.
        auto disk = std::make_shared<SsdGraphArena>();
        disk->account = s.worker->pool_account;
        disk->stride = s.arena->stride;
        const auto n = int64_t(s.arena->queries) * s.count;
        const auto host = s.options.device(::tyloi::kCPU).pinned_memory(true);
        disk->payload = ::tyloi::cuda::empty({n * int64_t(disk->stride)}, host.dtype(::tyloi::kUInt8));
        disk->ids = ::tyloi::cuda::empty({n}, host.dtype(::tyloi::kInt32));
        disk->images = ::tyloi::cuda::empty({n * int64_t(sizeof(qsa::RamBlockView))}, host.dtype(::tyloi::kUInt8));
        disk->backup = ::tyloi::cuda::empty({n * int64_t(sizeof(qsa::RamBlockView))}, s.options.dtype(::tyloi::kUInt8));
        disk->saved = ::tyloi::cuda::empty({1}, s.options.dtype(::tyloi::kInt32));
        void* pointer = nullptr;
        check(cudaHostGetDevicePointer(&pointer, disk->payload.data_ptr(), 0));
        disk->mapped_payload = static_cast<std::uint8_t*>(pointer);
        check(cudaHostGetDevicePointer(&pointer, disk->ids.data_ptr(), 0));
        disk->mapped_ids = static_cast<std::int32_t*>(pointer);
        check(cudaHostGetDevicePointer(&pointer, disk->images.data_ptr(), 0));
        disk->mapped_images = static_cast<qsa::RamBlockView*>(pointer);
        disk->bytes = disk->payload.nbytes() + disk->ids.nbytes() + disk->images.nbytes();
        disk->account->physical.fetch_add(disk->bytes);
        s.arena->ssd = std::move(disk);
    }
}
QsaRamCache::Tensor QsaRamCache::stage_graph_task(const Tensor& selected, int queries, int count, const Tensor& live,
                                                  const Tensor& position, int appended) {
    auto& s = *impl_;
    auto* window = DecodeWindow::recording();
    if (!window || !s.arena || !s.arena->ssd || queries < 1 || queries > s.arena->queries || count != s.count)
        throw std::logic_error("QSA SSD graph task was not prepared");
    auto state =
        window->workspace<Impl::GraphTask>(&s, [&] { return std::make_shared<Impl::GraphTask>(s, queries, count); });
    if (state->queries != queries || state->count != count || state->arena != s.arena)
        throw std::logic_error("QSA SSD graph task query geometry changed");
    const auto stream = mfq_current_cuda_stream();
    cudaStreamCaptureStatus capture;
    check(cudaStreamIsCapturing(stream, &capture));
    const bool warm = capture == cudaStreamCaptureStatusNone;
    if (warm)
        state->reset();
    window->enroll({state.get(), [state] { state->reset(); }, [state] { state->serve(); }, [state] { state->finish(); },
                    [state] { state->exchange.cancel(); }, [state]() noexcept { state->clear(); },
                    [state]() noexcept { state->clear(); }});
    auto& a = *s.arena;
    auto& disk = *a.ssd;
    if (appended > 0)
        check(qsa::tq_publish_ram_append(
            s.sources.data_ptr<qsa::RamBlockView>(), s.capacity, live.data_ptr<qsa::TqBlockView>(),
            position.defined() ? position.data_ptr<int64_t>() : nullptr, int64_t(s.graph_epoch), appended,
            unsigned(s.fp16_bytes), unsigned(s.affine_bytes), stream));
    if (!collect_graph_selection(selected, queries, count))
        throw std::logic_error("QSA graph task lost mapped selection memory");
    state->exchange.request(stream);
    const auto stage = [&](qsa::RamStageStep step) {
        check(qsa::tq_stage_ram_selected_step(
            s.sources.data_ptr<qsa::RamBlockView>(), s.capacity, selected.data_ptr<qsa::SelectedBlock>(), queries,
            count, a.first.data_ptr<std::uint32_t>(), a.views.data_ptr<qsa::TqBlockView>(), a.payload.data_ptr(),
            a.payload.numel(), a.stride, s.gpu_cache, step, nullptr, nullptr, stream));
    };
    stage(qsa::RamStageStep::Available);
    if (warm)
        state->serve();
    wait_mapped_flag(state->exchange.ready(), stream);
    check(qsa::tq_publish_ram_graph(s.sources.data_ptr<qsa::RamBlockView>(), s.capacity, disk.mapped_ids,
                                    disk.mapped_images, state->exchange.mapped(),
                                    disk.backup.data_ptr<qsa::RamBlockView>(), disk.saved.data_ptr<std::uint32_t>(),
                                    queries * count, stream));
    check(qsa::tq_cancel_ram_graph_selection(selected.data_ptr<qsa::SelectedBlock>(), queries * count,
                                             disk.saved.data_ptr<std::uint32_t>(), stream));
    stage(qsa::RamStageStep::Hydrated);
    check(qsa::tq_restore_ram_graph(s.sources.data_ptr<qsa::RamBlockView>(), disk.mapped_ids,
                                    disk.backup.data_ptr<qsa::RamBlockView>(), disk.saved.data_ptr<std::uint32_t>(),
                                    queries * count, stream));
    if (tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH")) {
        static thread_local unsigned reported = 0;
        const unsigned mask = 1u << (queries - 1);
        if (!(reported & mask)) {
            reported |= mask;
            std::fprintf(stderr,
                         "native_qsa_ssd_graph_task actual_match=1 queries=%d single_submission=1 bounded_cpu_reads=1 "
                         "deferred_lease=1\n",
                         queries);
        }
    }
    return a.views;
}
void QsaRamCache::append(std::vector<qsa::MicroblockImage> images, std::uint64_t epoch, bool fresh) {
    auto& s = *impl_;
    fresh = fresh && s.adaptive_precision;
    if (s.bits == 4 && !fresh) {
        RamForegroundCodec foreground(s.foreground_codec);
        images = s.encode(images, std::vector<qsa::Precision>(images.size(), {4, 4}));
    }
    const auto tq4 = tq4_bytes(s.rows);
    const auto tier = s.bits == 16           ? qsa::RamKvTier::Fp16
                      : s.bits == 8 || fresh ? qsa::RamKvTier::Affine8
                                             : qsa::RamKvTier::Tq4;
    // Both the eager archive and the joined decode window finish their GPU
    // copy before handing the images to this foreground publication.
    for (const auto& image : s.pool->allocate_batch(images, s.worker.get()))
        s.store->append_at_tier(image, {2 * s.fp16_bytes, 2 * s.affine_bytes, 2 * tq4}, tier, epoch);
    s.update_account();
    s.drain();
    const auto usage = s.store->stats();
    if (!s.budget_sampled || usage.ram_bytes > s.sampled_budget || (s.bits == 4 && usage.tokens[1] >= 2048))
        observe({}, epoch);
}
void QsaRamCache::publish_together(std::span<QsaRamCache* const> caches, const std::function<void()>& append) {
    std::vector<std::shared_ptr<RamWorker>> workers;
    for (auto* cache : caches) {
        auto worker = cache->impl_->worker;
        if (std::find(workers.begin(), workers.end(), worker) == workers.end())
            workers.push_back(std::move(worker));
    }
    for (const auto& worker : workers)
        ++worker->publication_depth;
    std::exception_ptr failure;
    try {
        append();
    } catch (...) {
        failure = std::current_exception();
    }
    for (const auto& worker : workers)
        if (!--worker->publication_depth) {
            try {
                worker->flush_publications();
            } catch (...) {
                if (!failure)
                    failure = std::current_exception();
            }
        }
    if (failure)
        std::rethrow_exception(failure);
}
void QsaRamCache::drain() { impl_->drain(); }
void QsaRamCache::append_canonical_views(std::span<const qsa::RamKvImage> images, std::uint64_t epoch) {
    auto& s = *impl_;
    if (s.bits != 16 && s.bits != 8)
        throw std::invalid_argument("QSA canonical views require FP16 or Affine8 storage");
    const auto bytes = s.bits == 16 ? s.fp16_bytes : s.affine_bytes;
    const auto tag = s.bits == 16 ? 0 : qsa::affine8_tag;
    for (const auto& image : images)
        if (!image.key || !image.value || image.key_bytes != bytes || image.value_bytes != bytes ||
            image.key_bits != tag || image.value_bits != tag)
            throw std::invalid_argument("QSA canonical view layout mismatch");
    const auto tq4 = tq4_bytes(s.rows);
    const auto tier = s.bits == 16 ? qsa::RamKvTier::Fp16 : qsa::RamKvTier::Affine8;
    if (images.size() == 1) {
        auto image = s.pool->allocate_view(images.front(), nullptr, s.worker.get());
        s.store->append_at_tier(image, {2 * s.fp16_bytes, 2 * s.affine_bytes, 2 * tq4}, tier, epoch);
    } else {
        // Acquire the complete batch before modifying the store.
        for (const auto& image : s.pool->allocate_views(images, s.worker.get()))
            s.store->append_at_tier(image, {2 * s.fp16_bytes, 2 * s.affine_bytes, 2 * tq4}, tier, epoch);
    }
    s.update_account();
    s.drain();
    const auto usage = s.store->stats();
    if (!s.budget_sampled || usage.ram_bytes > s.sampled_budget)
        observe({}, epoch);
}
void QsaRamCache::release_idle() {
    auto& s = *impl_;
    const auto& worker = s.worker;
    {
        std::lock_guard<std::mutex> lock(worker->mutex);
        for (const auto& weak : worker->accounts)
            if (auto account = weak.lock())
                if (account->logical.load() || account->restore_target.load())
                    return;
    }
    bool pending = false;
    {
        std::lock_guard<std::mutex> lock(worker->retired_mutex);
        pending = !worker->retired.empty();
    }
    const auto before = worker->pool_account->physical.load();
    MfqCudaGuard device(s.device);
    // The last reset publishes null descriptors asynchronously. Join only its
    // finite stream work, then release the retired images across all layers.
    if (pending)
        check(cudaStreamSynchronize(worker->stream));
    worker->collect();
    worker->prefill_transfer.reset();
    // All sessions are idle and completed readers have returned their leases.
    // Explicit cleanup can run on a different executor thread from allocation.
    if (worker->pinned_pool)
        worker->pinned_pool->trim(0);
    auto metadata = s.store->release_idle_metadata() + s.host_sources.capacity() * sizeof(qsa::RamBlockView);
    std::vector<qsa::RamBlockView>().swap(s.host_sources);
    {
        std::lock_guard<std::mutex> lock(s.queue_mutex);
        if (s.queued.empty()) {
            metadata += s.queued.capacity() * sizeof(qsa::RamKvChange);
            std::vector<qsa::RamKvChange>().swap(s.queued);
        }
    }
    for (auto& publication : worker->publications) {
        metadata += publication.owners.capacity() * sizeof(qsa::RamKvChange);
        if (publication.done) {
            check(cudaEventDestroy(publication.done));
            publication.done = nullptr;
        }
        worker->pool_account->physical.fetch_sub(publication.host_ids.nbytes() + publication.host_descriptors.nbytes());
    }
    // Only completed publications reach this pool. Explicit idle cleanup can
    // release their scratch buffers without touching reserved KV payload pages.
    std::vector<RamRetirement>().swap(worker->publications);
    worker->budget();
    const auto after = worker->pool_account->physical.load();
    if (before > after && tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ"))
        std::fprintf(stderr,
                     "native_qsa_ram_idle_release actual_match=1 before_bytes=%zu after_bytes=%zu released_bytes=%zu\n",
                     before, after, before - after);
    if (metadata && tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ"))
        std::fprintf(stderr, "native_qsa_ram_idle_metadata actual_match=1 released_bytes=%zu\n", metadata);
}
QsaRamCache::Tensor QsaRamCache::stage(const Tensor& selected, int queries, int count, const Tensor& live,
                                       const Tensor& position, std::int64_t host_position, int appended,
                                       bool selection_ready, bool unique_selection, bool prefill_stage,
                                       std::shared_ptr<void> stage_owner) {
    auto& s = *impl_;
    if (queries < 1 || queries > max_stage_queries || count != s.count)
        throw std::invalid_argument("QSA RAM staging requires its prepared query window");
    const auto stream = mfq_current_cuda_stream();
    std::shared_ptr<StageArena> arena;
    if (prefill_stage) {
        if (selection_ready || DecodeWindow::recording() || !s.prefill_arena || s.prefill_arena->queries < queries ||
            s.prefill_arena_stream != stream)
            throw std::logic_error("QSA prefill staging was not prepared for this stream and query window");
        arena = s.prefill_arena;
    } else if (stage_owner) {
        arena = std::static_pointer_cast<StageArena>(std::move(stage_owner));
    } else if (auto* window = DecodeWindow::recording()) {
        if (!s.arena || s.arena->queries < queries)
            throw std::logic_error("QSA decode staging was not prepared");
        arena = window->workspace<StageArena>(&s.arena, [&] { return s.arena; });
    } else {
        if (!s.arena || s.arena->queries < queries)
            prepare(queries);
        arena = s.arena;
    }
    if (arena->queries < queries)
        throw std::logic_error("QSA recall arena is smaller than the query window");
    auto& a = *arena;
    std::vector<qsa::RamKvChange> leased, temporary;
    struct CopyGuard {
        cudaStream_t stream;
        bool pending = false;
        // SSD errors can unwind after the first copy was submitted. Its RAM
        // leases must outlive that finite copy even when no attention runs.
        ~CopyGuard() {
            if (pending)
                (void)cudaStreamSynchronize(stream);
        }
    } copy_guard{stream};
    bool split_copy = false, hydrate_missing = false;
    const auto publish_append = [&] {
        if (appended > 0)
            check(qsa::tq_publish_ram_append(
                s.sources.data_ptr<qsa::RamBlockView>(), s.capacity, live.data_ptr<qsa::TqBlockView>(),
                position.defined() ? position.data_ptr<int64_t>() : nullptr, host_position, appended,
                unsigned(s.fp16_bytes), unsigned(s.affine_bytes), mfq_current_cuda_stream()));
    };
    const auto stage_step = [&](qsa::RamStageStep step) {
        check(qsa::tq_stage_ram_selected_step(
            s.sources.data_ptr<qsa::RamBlockView>(), s.capacity, selected.data_ptr<qsa::SelectedBlock>(), queries,
            count, a.first.data_ptr<std::uint32_t>(), a.views.data_ptr<qsa::TqBlockView>(), a.payload.data_ptr(),
            a.payload.numel(), a.stride, s.gpu_cache, step, nullptr, nullptr, mfq_current_cuda_stream()));
    };
    const bool has_ssd = s.store->stats().tokens[3] != 0;
    if (!DecodeWindow::recording())
        s.configure_cache(has_ssd);
    if (has_ssd) {
        cudaStreamCaptureStatus status;
        check(cudaStreamIsCapturing(mfq_current_cuda_stream(), &status));
        if (status != cudaStreamCaptureStatusNone)
            throw std::logic_error("SSD KV fetch requires an eager graph boundary");
        // Finish this layer's outstanding replacements before collecting its
        // actual SSD misses. The new selected-hit protection keeps packed
        // hits readable even while incoming misses exceed cache capacity.
        s.wait();
        s.drain();
        // The preceding graph segment has already joined these pinned copies.
        // Background precision/placement changes invalidate that snapshot;
        // repeat only the small collector when a publication raced it.
        s.configure_cache(false);
        const bool reuse_selection = selection_ready && s.prepared_revision == s.publication_revision;
        if (!reuse_selection) {
            check(qsa::tq_collect_ram_missing(s.sources.data_ptr<qsa::RamBlockView>(), s.capacity,
                                              selected.data_ptr<qsa::SelectedBlock>(), queries, count,
                                              a.first.data_ptr<std::uint32_t>(), a.missing.data_ptr<std::int32_t>() + 1,
                                              a.missing.data_ptr<int>(), s.gpu_cache, mfq_current_cuda_stream()));
            check(cudaMemcpyAsync(a.host_missing.data_ptr(), a.missing.data_ptr(),
                                  std::size_t(1 + queries * count) * sizeof(int), cudaMemcpyDeviceToHost,
                                  mfq_current_cuda_stream()));
            copy_guard.pending = true;
            check(cudaMemcpyAsync(a.host_selected.data_ptr(), selected.data_ptr(),
                                  std::size_t(queries) * count * sizeof(qsa::SelectedBlock), cudaMemcpyDeviceToHost,
                                  mfq_current_cuda_stream()));
            check(cudaStreamSynchronize(mfq_current_cuda_stream()));
            copy_guard.pending = false;
        }
        if (selection_ready && tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ")) {
            static thread_local unsigned reported = 0;
            const unsigned mask = reuse_selection ? 1u : 2u;
            if (!(reported & mask)) {
                reported |= mask;
                std::fprintf(stderr, "native_qsa_graph_selection actual_match=1 reused=%d revision_check=1\n",
                             int(reuse_selection));
            }
        }
        const auto* blocks = a.host_selected.data_ptr<qsa::SelectedBlock>();
        // The copy above also retires the descriptor upload. Its publication
        // owner is no longer a reader lease and must not prevent admission.
        s.drain();
        const auto stored = s.store->stats().blocks;
        const auto* missing = a.host_missing.data_ptr<std::int32_t>();
        if (missing[0] < 0 || missing[0] > queries * count)
            throw std::runtime_error("Invalid QSA RAM miss count");
        for (int at = 0; at < missing[0]; ++at)
            if (std::size_t(missing[at + 1]) < stored) {
                hydrate_missing = true;
                break;
            }
        {
            // This layer's producer was joined above. Its store retains the
            // immutable sources while the selected leases are assembled;
            // admission cannot start until all those leases are acquired.
            publish_append();
            copy_guard.pending = true;
            stage_step(qsa::RamStageStep::Available);
            split_copy = true;
            check_stream_progress(mfq_current_cuda_stream());
        }
        RamClaims ids(s.worker->claims, s.capacity, std::size_t(queries) * count);
        for (int i = 0; i < queries * count; ++i)
            if (blocks[i].id >= 0 && std::size_t(blocks[i].id) < stored && blocks[i].token_mask)
                ids.add(std::size_t(blocks[i].id));
        ids.clear();
        // Pin all current RAM selections before admitting any SSD miss, so
        // admission cannot evict another block used by this same window.
        leased = s.store->lease(ids.ids, std::uint64_t(host_position));
        const auto admission_budget = s.budget();
        RamForegroundCodec foreground(s.foreground_codec);
        for (int at = 0; at < missing[0]; ++at) {
            const auto id = std::size_t(missing[at + 1]);
            if (id >= stored || s.store->resident(id))
                continue;
            const auto source = s.store->source(id);
            const auto view = s.store->read_cpu_view(source);
            auto image = s.pool->allocate_view(view, nullptr, s.worker.get());
            s.store->admit_read(id, source.generation, image, admission_budget);
            qsa::RamKvChange change{id, source.generation, image, {}, qsa::RamKvTier::Tq4};
            leased.push_back(change);
            if (!s.store->resident(id))
                temporary.push_back(change);
        }
        if (missing[0] && !s.reported_ssd_fetch && tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ")) {
            s.reported_ssd_fetch = true;
            const auto stats = s.store->stats();
            std::fprintf(
                stderr,
                "qsa_ram_ssd_fetch actual_match=1 misses=%d read_bytes=%llu promotions=%llu packed_hits_skip_ssd=1\n",
                missing[0], static_cast<unsigned long long>(stats.ssd_read_bytes),
                static_cast<unsigned long long>(stats.promoted_blocks));
        }
        if (!temporary.empty()) {
            s.queue(temporary);
        }
        s.drain();
        if (split_copy && tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ")) {
            static thread_local unsigned reported = 0;
            const unsigned mask = 1u << (queries - 1);
            if (!(reported & mask)) {
                reported |= mask;
                std::fprintf(stderr,
                             "native_qsa_ram_ssd_overlap actual_match=1 queries=%d misses=%d cache_bytes=%zu "
                             "resident_copy_before_read=1 copy_before_lease=1 pinned_selection=1\n",
                             queries, missing[0], s.gpu_cache.payload_bytes);
            }
        }
    }
    // New GPU appends are not immutable RAM records yet. They bypass the
    // persistent LRU until their archive has completed and been published.
    const bool unique = !prefill_stage && unique_selection && queries == 1 && !has_ssd && !selection_ready;
    const bool window = !prefill_stage && !has_ssd && !selection_ready && fixed_stage_window(queries, count) &&
                        s.cache_directory.defined();
    const auto shared_sets =
        (unique || window)
            ? QsaSharedRamStageCache::set_count(s.shared_cache_bytes, std::min(s.cache_stride, s.spill_stride))
            : 0;
    if (shared_sets && !s.shared_cache_stream) {
        const auto* executor = Executor::active();
        if (executor && executor->kv_memory())
            s.shared_cache_stream = stream;
    }
    const bool use_shared = shared_sets && s.shared_cache_stream && *s.shared_cache_stream == stream;
    // The descriptor and generation checks are identical for per-layer and
    // shared fixed-width slots. Non-unique windows supply an ownership table.
    const bool fixed = (unique || window) && s.cache_directory.defined() && (s.gpu_cache.sets || use_shared);
    Tensor side_views;
    if (!split_copy && !fixed)
        publish_append();
    if (split_copy) {
        if (hydrate_missing)
            stage_step(qsa::RamStageStep::Hydrated);
    } else if (fixed) {
        const bool side = window && DecodeWindow::recording() && SideBranch::Scope::on_side_stream(stream) &&
                          independent_stage(queries);
        if (side && queries > a.queries / 2)
            throw std::logic_error("Parallel QSA staging requires a second query window");
        const auto start = side ? int64_t(a.queries / 2) * count : 0;
        const auto offset = start * a.stride;
        auto views = side ? a.views.narrow(0, start * sizeof(qsa::TqBlockView),
                                           int64_t(queries) * count * sizeof(qsa::TqBlockView))
                          : a.views;
        check(qsa::tq_stage_ram_selected_fixed(
            s.sources.data_ptr<qsa::RamBlockView>(), s.capacity, selected.data_ptr<qsa::SelectedBlock>(),
            queries * count, views.data_ptr<qsa::TqBlockView>(), a.payload.data_ptr<std::uint8_t>() + offset,
            a.payload.numel() - offset, a.stride, s.cache_parameters.data_ptr<qsa::RamStageCache>(),
            s.cache_directory.data_ptr<std::int32_t>(), nullptr, nullptr, stream,
            appended > 0
                ? qsa::RamStageAppend{live.data_ptr<qsa::TqBlockView>(),
                                      position.defined() ? position.data_ptr<int64_t>() : nullptr, host_position,
                                      appended, unsigned(s.fp16_bytes), unsigned(s.affine_bytes)}
                : qsa::RamStageAppend{},
            window ? a.first.data_ptr<std::uint32_t>() + (side ? s.capacity : 0) : nullptr));
        if (side)
            side_views = std::move(views);
    } else if (s.gpu_cache.sets || use_shared) {
        qsa::RamStageCache envelope{};
        if (s.gpu_cache.sets)
            envelope = s.cache_envelope();
        else
            envelope.sets = int(shared_sets);
        check(qsa::tq_stage_ram_selected_cached(
            s.sources.data_ptr<qsa::RamBlockView>(), s.capacity, selected.data_ptr<qsa::SelectedBlock>(), queries,
            count, unique ? nullptr : a.first.data_ptr<std::uint32_t>(), a.views.data_ptr<qsa::TqBlockView>(),
            a.payload.data_ptr(), a.payload.numel(), a.stride, envelope, nullptr, nullptr, stream,
            s.cache_parameters.data_ptr<qsa::RamStageCache>()));
    } else {
        // Single-query graph top-k emits each complete block and the tail once.
        auto* first = unique ? nullptr : a.first.data_ptr<std::uint32_t>();
        check(qsa::tq_stage_ram_selected(s.sources.data_ptr<qsa::RamBlockView>(), s.capacity,
                                         selected.data_ptr<qsa::SelectedBlock>(), queries, count, first,
                                         a.views.data_ptr<qsa::TqBlockView>(), a.payload.data_ptr(), a.payload.numel(),
                                         a.stride, nullptr, mfq_current_cuda_stream()));
    }
    if (!temporary.empty()) {
        for (auto& change : temporary) {
            change.previous = std::move(change.image);
            change.tier = qsa::RamKvTier::Ssd;
        }
        s.queue(temporary);
        s.drain();
    }
    if (!leased.empty()) {
        Impl::Pending pending;
        pending.owners = std::move(leased);
        check(cudaEventCreateWithFlags(&pending.done, cudaEventDisableTiming));
        check(cudaEventRecord(pending.done, mfq_current_cuda_stream()));
        s.worker->retire(std::move(pending));
    }
    copy_guard.pending = false;
    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1') {
        static thread_local unsigned reported = 0;
        const unsigned mask = 1u << (queries - 1);
        if (!(reported & mask)) {
            reported |= mask;
            std::fprintf(stderr,
                         "native_qsa_ram_stage actual_match=1 queries=%d bits=%d union_copy=1 cache_bytes=%zu "
                         "shared_stream_arena=1 fixed_stage=%d\n",
                         queries, s.bits, s.gpu_cache.payload_bytes, int(fixed));
        }
    }
    return side_views.defined() ? side_views : a.views;
}
void QsaRamCache::observe(const std::vector<double>& hits, std::uint64_t epoch) {
    auto& s = *impl_;
    s.drain();
    std::vector<std::size_t> touched;
    const auto blocks = s.store->stats().blocks;
    for (std::size_t id = 0; id < std::min(blocks, hits.size()); ++id)
        if (hits[id] > 0)
            touched.push_back(id);
    s.store->touch(touched, epoch);
    s.collect_maintenance(false);
    if (s.maintenance.valid())
        return;
    s.resolve_capacity();
    const auto current = s.observed_target();
    if (!current) {
        s.maintenance_needs_slots = false;
        return;
    }
    Impl::CodecSlots slots;
    if (s.maintenance_needs_slots) {
        if (!s.can_admit_codec_pinning())
            return;
        s.maintenance_needs_slots = false;
        try {
            // Reuse the planner but stop before the first codec. Destination
            // slots now match the live policy and fitting stays on the worker.
            s.store->maintain(current->target, false,
                              [&](const auto& input, qsa::RamKvTier tier) -> std::vector<qsa::RamKvImagePtr> {
                                  throw s.codec_demand(input.size(), tier);
                              });
        } catch (const RamPinDemand& demand) {
            auto prepared = s.prepare_observed_slots(demand, *current);
            if (!prepared)
                return;
            slots = std::move(*prepared);
        }
    }
    s.maintenance = s.worker->submit(
        [&s, work = *current, slots = std::move(slots)]() mutable {
            check(cudaSetDevice(s.device));
            try {
                s.maintain_observed(work.target, work.physical, work.pressure, slots);
            } catch (const RamPinDemand&) {
                s.update_account();
                throw;
            }
        },
        s.maintenance_sequence);
}
void QsaRamCache::wait() {
    auto& s = *impl_;
    s.wait();
    s.drain();
    bool retried_readers = false;
    while (s.store->stats().ram_bytes > s.budget()) {
        const auto logical = s.store->stats().ram_bytes;
        const auto physical = s.worker->pool_account->physical.load();
        s.required_capacity.store(logical);
        s.resolve_capacity();
        // Recompute pressure after publication releases its original images.
        // Logical eviction alone can leave the next pinned transfer without
        // physical pages; the resulting overhead changes the shared budget.
        check(cudaStreamSynchronize(mfq_current_cuda_stream()));
        s.drain();
        const bool progress =
            s.store->stats().ram_bytes < logical || s.worker->pool_account->physical.load() < physical;
        if (!progress && retried_readers)
            break;
        // A completed publication can release a lease without releasing any
        // pages. Retry once, while external long-lived readers stay bounded.
        retried_readers = !progress;
    }
}
void QsaRamCache::truncate(std::size_t blocks) { truncate(blocks, false); }
void QsaRamCache::truncate(std::size_t blocks, bool undo_append) {
    if (!blocks)
        impl_->declined_decode_queries = 0;
    impl_->prefill.valid_blocks = std::min(impl_->prefill.valid_blocks, blocks);
    impl_->wait();
    impl_->store->truncate(blocks);
    impl_->update_account();
    impl_->drain();
    // Undoing a speculative append can only shrink the working set. Use
    // the same sampling interval and pressure trigger as canonical append.
    if (!undo_append || !blocks || !impl_->budget_sampled || impl_->account->logical.load() > impl_->sampled_budget)
        impl_->worker->budget();
}
bool QsaRamCache::graph_safe() const {
    return (!impl_->ssd_enabled || !impl_->maintenance.valid()) && !impl_->store->has_spilled_blocks();
}
bool QsaRamCache::encoding_urgent() const {
    if (impl_->foreground_codec.load())
        return true;
    const auto& worker = *impl_->worker;
    const auto job = worker.running_job.load();
    return job && job <= worker.urgent_through.load();
}
std::shared_ptr<qsa::RamKvSnapshot> QsaRamCache::snapshot(std::size_t blocks) {
    wait();
    return impl_->store->snapshot(blocks);
}
std::shared_ptr<void> QsaRamCache::reserve_restore(const qsa::RamKvSnapshot& state, bool borrow_prefix) {
    auto& s = *impl_;
    std::array<long double, 3> precision{};
    if (state.blocks.size() > std::size_t(s.capacity))
        throw std::invalid_argument("QSA restore metadata exceeds cache capacity");
    // All layers reserve before any payload is hydrated. Include descriptor
    // pages and one policy batch of appends in the physical RAM sample. Exact
    // prefix capacity would force every layer to grow at its first new block.
    const auto incoming = state.blocks.size();
    const auto append = s.restore_append_blocks(incoming);
    const auto metadata_blocks = incoming + append;
    s.store->reserve_metadata(metadata_blocks);
    if (metadata_blocks > s.host_sources.capacity()) {
        const auto live = s.host_sources.size();
        s.host_sources.resize(metadata_blocks);
        s.host_sources.resize(live);
    }
    std::size_t shared = 0;
    for (const auto& block : state.blocks) {
        for (unsigned tier = 0; tier < 3; ++tier)
            precision[tier] += block.image && unsigned(block.tier) == tier ? block.image->bytes() : block.bytes[tier];
        if (borrow_prefix)
            if (const auto image = s.shared_prefix_image(block))
                shared += image->bytes();
    }
    const auto canonical = s.bits == 16  ? qsa::RamKvTier::Fp16
                           : s.bits == 8 ? qsa::RamKvTier::Affine8
                                         : qsa::RamKvTier::Tq4;
    const auto target = s.target(qsa::ram_precision_target(
        state.blocks.size(), precision, canonical, qsa::RamPressureConfig{}.quantize_tokens, s.adaptive_precision));
    struct Reservation {
        std::shared_ptr<RamAccount> account;
        std::shared_ptr<RamWorker> worker;
        std::size_t previous, previous_shared;
        Reservation(std::shared_ptr<RamAccount> a, std::shared_ptr<RamWorker> w, std::size_t bytes, std::size_t shared)
            : account(std::move(a)), worker(std::move(w)), previous(account->restore_target.exchange(bytes)),
              previous_shared(account->restore_shared.exchange(shared)) {}
        ~Reservation() {
            account->restore_shared.store(previous_shared);
            account->restore_target.store(previous);
            try {
                worker->budget();
            } catch (...) {
            }
        }
    };
    return std::make_shared<Reservation>(s.account, s.worker, target, shared);
}
void QsaRamCache::restore(const qsa::RamKvSnapshot& state, bool borrow_prefix) { restore(state, borrow_prefix, {}); }
void QsaRamCache::restore(const qsa::RamKvSnapshot& state, bool borrow_prefix,
                          const std::function<void(std::size_t)>& block_read) {
    auto& s = *impl_;
    std::optional<PinnedAllocationScope> required_pinned;
    if (auto* budget = s.worker->host_budget())
        required_pinned.emplace(s.worker->device,
                                [budget](std::size_t bytes) { return budget->reclaim_host_pinning(bytes); });
    s.wait();
    check(cudaStreamSynchronize(mfq_current_cuda_stream()));
    s.drain();
    s.prefill = {};
    if (s.gpu_cache.sets)
        check(qsa::tq_reset_ram_stage_cache(s.gpu_cache, mfq_current_cuda_stream()));
    RamForegroundCodec foreground(s.foreground_codec);
    const auto written = s.store->stats().ssd_written_bytes;
    const auto reservation = reserve_restore(state, borrow_prefix);
    std::vector<qsa::RamKvImagePtr> shared_images(state.blocks.size());
    if (borrow_prefix)
        for (std::size_t id = 0; id < state.blocks.size(); ++id)
            shared_images[id] = s.shared_prefix_image(state.blocks[id]);
    const auto physical_budget = s.budget();
    // Leave a bounded append transaction when cold blocks can remain on SSD.
    // Filling the last byte with restored payload otherwise forces a complete
    // codec batch as soon as the first new microblock arrives. This reservation
    // uses spare KV RAM and never requests expert-cache reclamation.
    const auto append = s.restore_append_blocks(state.blocks.size());
    const auto fresh_bytes = 2 * (s.bits == 16                           ? s.fp16_bytes
                                  : s.bits == 4 && !s.adaptive_precision ? tq4_bytes(s.rows)
                                                                         : s.affine_bytes);
    const auto growth = append && fresh_bytes > SIZE_MAX / append ? SIZE_MAX : append * fresh_bytes;
    const auto append_bytes = s.ssd_enabled ? growth : 0;
    const auto budget = physical_budget;
    try {
        s.store->restore_foreground(
            state, budget, borrow_prefix, block_read,
            [&](const auto& image, std::size_t remaining) {
                return s.pool->allocate(image, &remaining, s.worker.get());
            },
            [&](const auto& images, qsa::RamKvTier tier) { return s.convert(images, tier, s.worker.get()); },
            append_bytes,
            [&](const auto& image, std::size_t remaining) {
                return s.pool->reserve_image(image, true, &remaining, s.worker.get());
            },
            &shared_images);
    } catch (...) {
        s.update_account();
        throw;
    }
    s.update_account();
    s.drain();
    if (borrow_prefix)
        s.worker->prefix_images.remember(state, *s.store->snapshot(state.blocks.size()));
    if (tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ")) {
        const auto stats = s.store->stats();
        std::fprintf(
            stderr,
            "qsa_ram_restore actual_match=1 borrow_prefix=%d ram_bytes=%zu budget_bytes=%zu target_bytes=%zu "
            "fp16_tokens=%llu affine8_tokens=%llu tq4_tokens=%llu ssd_tokens=%llu session_ssd_written_bytes=%llu\n",
            int(borrow_prefix), stats.ram_bytes, budget, s.account->restore_target.load(),
            static_cast<unsigned long long>(stats.tokens[0]), static_cast<unsigned long long>(stats.tokens[1]),
            static_cast<unsigned long long>(stats.tokens[2]), static_cast<unsigned long long>(stats.tokens[3]),
            static_cast<unsigned long long>(stats.ssd_written_bytes - written));
    }
}
qsa::MicroblockImage QsaRamCache::reconstruction_image(std::size_t id) {
    auto& store = *impl_->store;
    return store.read_cpu(store.source(id));
}
QsaRamMemory QsaRamCache::memory() const {
    const auto& s = *impl_;
    const auto stats = s.store->stats();
    const auto descriptors = s.sources.nbytes() + s.live.nbytes();
    const auto mapped = s.sources.is_pinned() ? descriptors : 0;
    return {s.worker->pool_account.get(),
            stats.ram_bytes,
            s.worker->pool_account->physical.load(),
            stats.resident_target_bytes,
            stats.session_disk_bytes,
            0,
            stats.tokens,
            s.ssd_enabled,
            stats.ssd_read_bytes,
            stats.ssd_written_bytes,
            mapped,
            descriptors - mapped};
}
void QsaRamCache::charge_host_storage(std::span<const Tensor> storage) {
    for (const auto& tensor : storage)
        charge_descriptor(tensor, impl_->worker->pool_account);
}
std::vector<QsaRamCache::Tensor> QsaRamCache::resident_tensors() const {
    const auto& s = *impl_;
    return {s.sources.is_pinned() ? Tensor{} : s.sources,
            s.cache_slots,
            s.cache_locks,
            s.cache_frame,
            s.cache_payload,
            s.cache_parameters,
            s.cache_directory};
}
qsa::AdaptiveCacheStats QsaRamCache::stats() const {
    const auto a = impl_->store->stats();
    qsa::AdaptiveCacheStats result;
    result.blocks = a.blocks;
    result.resident_bytes = a.ram_bytes;
    result.blocks_per_tier[5] = std::size_t(a.tokens[0] + a.tokens[1]) / 4;
    result.blocks_per_tier[0] = std::size_t(a.tokens[2]) / 4;
    result.demotions = a.quantized_blocks;
    result.promotions = a.promoted_blocks;
    result.canonical_read_bytes = a.ssd_read_bytes;
    return result;
}
} // namespace tyloi::cuda
