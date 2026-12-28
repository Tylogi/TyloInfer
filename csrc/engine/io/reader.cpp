#include "reader.h"
#include "file_read_retry.h"
#include "engine/io/path.h"
#include "engine/memory/parallel.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <map>
#include <optional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <malloc.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#endif
#endif

namespace tyloi {
namespace file_read_detail {
bool is_quota_error(const std::error_code& error) noexcept {
#if defined(_WIN32)
    if (error.category() != std::system_category())
        return false;
    return error.value() == ERROR_WORKING_SET_QUOTA || error.value() == ERROR_PAGEFILE_QUOTA ||
           error.value() == ERROR_NOT_ENOUGH_QUOTA;
#else
    (void)error;
    return false;
#endif
}
#if defined(_WIN32)
CachedQuotaRead::~CachedQuotaRead() {
    if (handle_)
        CloseHandle(static_cast<HANDLE>(handle_));
}
std::size_t CachedQuotaRead::read(void* original, std::uint64_t offset, void* destination, std::size_t bytes) {
    if (!bytes)
        return 0;
    if (!original || original == INVALID_HANDLE_VALUE || !destination)
        throw std::invalid_argument("invalid cached file-read recovery handle or destination");
    if (offset > std::uint64_t(std::numeric_limits<std::int64_t>::max()) ||
        bytes > std::uint64_t(std::numeric_limits<std::int64_t>::max()) - offset)
        throw std::overflow_error("cached file-read recovery range overflow");
    std::lock_guard lock(mutex_);
    if (handle_ && original_ != original)
        throw std::invalid_argument("cached file-read recovery changed its original handle");
    if (!handle_) {
        // Reopen the retained object rather than its possibly replaced path.
        // Cached synchronous reads avoid locking the caller's DMA target.
        const auto opened = ReOpenFile(static_cast<HANDLE>(original), GENERIC_READ,
                                       FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_RANDOM_ACCESS);
        if (opened == INVALID_HANDLE_VALUE)
            throw std::system_error(GetLastError(), std::system_category(),
                                    "reopen model file for cached quota recovery");
        handle_ = opened;
        original_ = original;
    }
    LARGE_INTEGER position{};
    position.QuadPart = static_cast<LONGLONG>(offset);
    if (!SetFilePointerEx(static_cast<HANDLE>(handle_), position, nullptr, FILE_BEGIN))
        throw std::system_error(GetLastError(), std::system_category(), "seek cached model-file recovery");
    std::array<std::byte, 65536> bounce;
    std::size_t done = 0;
    while (done < bytes) {
        const auto count = static_cast<DWORD>(std::min(bytes - done, bounce.size()));
        DWORD actual = 0;
        if (!ReadFile(static_cast<HANDLE>(handle_), bounce.data(), count, &actual, nullptr))
            throw std::system_error(GetLastError(), std::system_category(), "read cached model-file recovery");
        if (actual > count)
            throw std::runtime_error("cached model-file recovery exceeded its requested size");
        std::memcpy(static_cast<std::byte*>(destination) + done, bounce.data(), actual);
        done += actual;
        if (actual < count)
            break;
    }
    return done;
}
#endif
} // namespace file_read_detail
namespace {
std::size_t direct_chunk_limit(std::size_t alignment) {
    return std::max<std::size_t>(1, (1u << 20) / alignment) * alignment;
}
std::size_t direct_wave_limit(std::size_t alignment) { return std::max<std::size_t>(8u << 20, alignment); }
void report_direct_chunking(std::size_t bytes, std::size_t limit) {
    if (bytes <= limit)
        return;
    static std::atomic<bool> reported{false};
    if (!reported.load(std::memory_order_relaxed) && !reported.exchange(true, std::memory_order_relaxed))
        std::fprintf(
            stderr,
            "model_direct_read_chunks scope=first_large_range enabled=1 max_request_bytes=%zu logical_bytes=%zu\n",
            limit, bytes);
}
void copy_read_buffer(void* destination, const void* source, std::size_t bytes) {
    // Large packed fields are normally consumed by a later DMA. Avoid
    // write-allocating medium fields while preserving independent I/O workers.
    copy_host_range({destination, source, bytes});
    static std::atomic<bool> reported{false};
    if (bytes >= (256u << 10) && bytes < (2u << 20) && !reported.load(std::memory_order_relaxed) &&
        !reported.exchange(true, std::memory_order_relaxed))
        std::fprintf(stderr, "model_read_copy scope=first_medium_bounce enabled=1 strategy=host_copy bytes=%zu\n",
                     bytes);
}
} // namespace

FileReadMode model_file_read_mode() {
    const char* value = std::getenv("TYLOINFER_MODEL_FILE_IO");
    if (!value || !*value || std::strcmp(value, "buffered") == 0)
        return FileReadMode::Buffered;
    if (std::strcmp(value, "direct") == 0)
        return FileReadMode::Direct;
    throw std::invalid_argument("TYLOINFER_MODEL_FILE_IO must be buffered or direct");
}

const char* file_read_mode_name(FileReadMode mode) noexcept {
    return mode == FileReadMode::Direct ? "direct" : "buffered";
}

struct FileRangeReader::Impl {
    FileReadMode mode;
    std::size_t alignment = 1;
    std::uint64_t size = 0;
    mutable std::atomic<std::uint64_t> calls{0}, logical{0}, physical{0}, errors{0}, staging{0}, peak{0}, nanos{0};
    std::shared_ptr<std::atomic<std::uint64_t>> cached_staging = std::make_shared<std::atomic<std::uint64_t>>(0);
    mutable std::atomic<std::uint64_t> staging_allocations{0};
    mutable std::atomic<std::uint64_t> quota_recovery_calls{0}, quota_recovery_bytes{0};
#if defined(_WIN32)
    HANDLE handle = INVALID_HANDLE_VALUE;
    mutable file_read_detail::CachedQuotaRead quota_recovery;
#else
    int handle = -1;
#endif
    struct Slab {
        void* data = nullptr;
        std::size_t bytes = 0;
        std::uint64_t order = 0;
        std::shared_ptr<std::atomic<std::uint64_t>> charge;
    };
    static void free_staging(void* data) noexcept {
#if defined(_WIN32)
        _aligned_free(data);
#else
        std::free(data);
#endif
    }
    struct StagingPool {
        static constexpr std::size_t budget = 128u << 20, maximum_slab = 8u << 20;
        std::mutex mutex;
        std::array<Slab, 32> slabs{};
        std::size_t idle = 0;
        std::uint64_t order = 0;
        void erase(Slab& slab) noexcept {
            if (!slab.data)
                return;
            idle -= slab.bytes;
            slab.charge->fetch_sub(slab.bytes, std::memory_order_relaxed);
            free_staging(slab.data);
            slab = {};
        }
        ~StagingPool() {
            for (auto& slab : slabs)
                erase(slab);
        }
    };
    static StagingPool& staging_pool() {
        // All shard readers use the same bounded idle storage. Active reads
        // own their slabs exclusively, and never retain a file handle here.
        static StagingPool pool;
        return pool;
    }
    ~Impl() {
#if defined(_WIN32)
        if (handle != INVALID_HANDLE_VALUE)
            CloseHandle(handle);
#else
        if (handle >= 0)
            ::close(handle);
#endif
    }
    Slab borrow_staging(std::size_t bytes) const {
        Slab result;
        auto& pool = staging_pool();
        {
            std::lock_guard lock(pool.mutex);
            auto best = pool.slabs.end();
            for (auto it = pool.slabs.begin(); it != pool.slabs.end(); ++it)
                if (it->data && it->bytes >= bytes && it->bytes - bytes <= std::max<std::size_t>(bytes, 65536) &&
                    reinterpret_cast<std::uintptr_t>(it->data) % alignment == 0 &&
                    (best == pool.slabs.end() || it->bytes < best->bytes))
                    best = it;
            if (best != pool.slabs.end()) {
                result = std::move(*best);
                *best = {};
                pool.idle -= result.bytes;
                result.charge->fetch_sub(result.bytes, std::memory_order_relaxed);
                result.charge.reset();
            }
        }
        if (result.data) {
            static std::atomic<bool> reported{false};
            if (!reported.load(std::memory_order_relaxed) && !reported.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr,
                             "model_direct_staging_pool scope=first_reuse shared=1 max_idle_bytes=%zu bytes=%zu\n",
                             StagingPool::budget, result.bytes);
        }
        if (!result.data) {
            // Sector-aligned size classes reuse ordinary expert images across
            // nearby formats, without rounding small metadata up to 64 KiB.
            const auto granule = std::max<std::size_t>(alignment, 65536);
            if (bytes >= granule && bytes <= StagingPool::maximum_slab)
                bytes = (bytes + granule - 1) / granule * granule;
            void* data = nullptr;
#if defined(_WIN32)
            data = _aligned_malloc(bytes, std::max(alignment, sizeof(void*)));
#else
            if (::posix_memalign(&data, std::max(alignment, sizeof(void*)), bytes))
                data = nullptr;
#endif
            result = {data, bytes};
            if (!result.data)
                throw std::bad_alloc();
            staging_allocations.fetch_add(1, std::memory_order_relaxed);
        }
        acquire(result.bytes);
        return result;
    }
    void return_staging(Slab slab) const noexcept {
        bool retained = false;
        if (slab.bytes <= StagingPool::maximum_slab) {
            auto& pool = staging_pool();
            std::lock_guard lock(pool.mutex);
            for (;;) {
                auto free = pool.slabs.end(), oldest = pool.slabs.end();
                for (auto it = pool.slabs.begin(); it != pool.slabs.end(); ++it) {
                    if (!it->data)
                        free = it;
                    else if (oldest == pool.slabs.end() || it->order < oldest->order)
                        oldest = it;
                }
                if (free != pool.slabs.end() && slab.bytes <= StagingPool::budget - pool.idle) {
                    slab.order = ++pool.order;
                    slab.charge = cached_staging;
                    *free = slab;
                    pool.idle += slab.bytes;
                    cached_staging->fetch_add(slab.bytes, std::memory_order_relaxed);
                    retained = true;
                    break;
                }
                if (oldest == pool.slabs.end())
                    break;
                pool.erase(*oldest);
            }
        }
        staging.fetch_sub(slab.bytes, std::memory_order_relaxed);
        if (!retained)
            free_staging(slab.data);
    }
    explicit Impl(FileReadMode value) : mode(value) {}
    void acquire(std::size_t bytes) const {
        const auto current = staging.fetch_add(bytes, std::memory_order_relaxed) + bytes;
        auto previous = peak.load(std::memory_order_relaxed);
        while (previous < current && !peak.compare_exchange_weak(previous, current, std::memory_order_relaxed)) {
        }
    }
    std::size_t transfer(std::uint64_t offset, void* buffer, std::size_t bytes) const {
#if defined(_WIN32)
        struct Event {
            HANDLE value = nullptr;
            Event() {
                value = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                if (!value)
                    throw std::system_error(GetLastError(), std::system_category(), "create file-read event");
            }
            ~Event() {
                if (value)
                    CloseHandle(value);
            }
        };
        // Each positional operation joins before this worker reuses its event.
        // The event retains no file handle or caller-owned buffer.
        static thread_local Event event;
        static const auto page_bytes = [] {
            SYSTEM_INFO info{};
            GetSystemInfo(&info);
            return std::size_t(info.dwPageSize);
        }();
        return file_read_detail::read_with_quota_retry(
            bytes, alignment, page_bytes,
            [&](std::size_t done, std::size_t count) -> file_read_detail::ReadAttempt {
                OVERLAPPED request{};
                const auto position = offset + done;
                request.Offset = static_cast<DWORD>(position);
                request.OffsetHigh = static_cast<DWORD>(position >> 32);
                request.hEvent = event.value;
                const auto ok = ReadFile(handle, static_cast<std::byte*>(buffer) + done, static_cast<DWORD>(count),
                                         nullptr, &request);
                const auto error = ok ? ERROR_SUCCESS : GetLastError();
                if (!ok && error != ERROR_IO_PENDING)
                    return {0, {static_cast<int>(error), std::system_category()}};
                DWORD actual = 0;
                if (!GetOverlappedResult(handle, &request, &actual, TRUE))
                    throw std::system_error(GetLastError(), std::system_category(), "complete model-file read");
                return {actual, {}};
            },
            file_read_detail::is_quota_error,
            [&](std::size_t done, std::size_t count, const std::error_code&) {
                quota_recovery_calls.fetch_add(1, std::memory_order_relaxed);
                const auto actual =
                    quota_recovery.read(handle, offset + done, static_cast<std::byte*>(buffer) + done, count);
                quota_recovery_bytes.fetch_add(actual, std::memory_order_relaxed);
                return actual;
            });
#else
        ssize_t actual;
        do {
            actual = ::pread(handle, buffer, std::min(bytes, std::size_t{1} << 30), static_cast<off_t>(offset));
        } while (actual < 0 && errno == EINTR);
        if (actual < 0)
            throw std::system_error(errno, std::generic_category(), "read model file");
        return static_cast<std::size_t>(actual);
#endif
    }
#if defined(_WIN32)
    struct BufferedRange {
        const Impl* owner;
        ReadSpan span;
    };
    static BOOL complete_buffered(HANDLE handle, OVERLAPPED* request, DWORD* actual, bool pending) noexcept {
        unsigned spins = 0;
        while (pending && !HasOverlappedIoCompleted(static_cast<const volatile OVERLAPPED*>(request))) {
            if (spins < 256) {
                ++spins;
                YieldProcessor();
            } else
                SwitchToThread();
        }
        return GetOverlappedResult(handle, request, actual, FALSE);
    }
    static void buffered_read_queue(const BufferedRange* ranges, std::size_t range_count) {
        // Each worker owns a bounded queue of exact caller spans.
        // Operation state and destinations survive every pending read;
        // independent ranges are submitted before completion is polled.
        using Clock = std::chrono::steady_clock;
        using Interval = std::pair<Clock::time_point, Clock::time_point>;
        struct Requests {
            std::array<Interval*, 64> intervals{};
            std::array<const Impl*, 64> owners{};
            std::array<std::byte*, 64> destinations{};
            std::array<OVERLAPPED, 64> native{};
            std::array<DWORD, 64> bytes{};
            std::array<bool, 64> submitted{}, finished{}, pending{};
            std::size_t count = 0;
            ~Requests() {
                // Even submission/short-read failures must drain every read
                // before caller-owned destinations and OVERLAPPEDs go away.
                for (std::size_t i = 0; i < count; ++i)
                    if (submitted[i] && !finished[i]) {
                        DWORD ignored = 0;
                        Impl::complete_buffered(owners[i]->handle, &native[i], &ignored, pending[i]);
                    }
            }
        };
        std::map<const Impl*, Interval> times;
        bool serial_quota = false;
        try {
            std::size_t span_index = 0, span_offset = 0;
            while (span_index < range_count) {
                Requests requests;
                while (requests.count < requests.native.size() && span_index < range_count) {
                    const auto& range = ranges[span_index];
                    const auto& span = range.span;
                    const auto* owner = range.owner;
                    if (span_offset == span.size) {
                        ++span_index;
                        span_offset = 0;
                        continue;
                    }
                    const auto i = requests.count++;
                    const auto offset = span.offset + span_offset;
                    auto& request = requests.native[i];
                    request.Offset = static_cast<DWORD>(offset);
                    request.OffsetHigh = static_cast<DWORD>(offset >> 32);
                    // Poll this operation's completion status; the shared file
                    // signal cannot identify one request among concurrent reads.
                    requests.bytes[i] = static_cast<DWORD>(
                        std::min<std::size_t>(span.size - span_offset, std::numeric_limits<DWORD>::max()));
                    requests.intervals[i] = &times[owner];
                    requests.owners[i] = owner;
                    requests.destinations[i] = span.destination + span_offset;
                    span_offset += requests.bytes[i];
                }
                const auto finish_request = [&](std::size_t i, std::size_t actual) {
                    requests.finished[i] = true;
                    const auto* owner = requests.owners[i];
                    requests.intervals[i]->second = Clock::now();
                    owner->physical.fetch_add(actual, std::memory_order_relaxed);
                    if (actual != requests.bytes[i])
                        throw std::runtime_error("model file truncated during buffered batch read");
                    owner->logical.fetch_add(actual, std::memory_order_relaxed);
                };
                file_read_detail::submit_file_read_wave(
                    requests.count, serial_quota,
                    [&](std::size_t i) -> std::error_code {
                        const auto* owner = requests.owners[i];
                        auto& interval = *requests.intervals[i];
                        if (interval.first == Clock::time_point{})
                            interval.first = Clock::now();
                        owner->calls.fetch_add(1, std::memory_order_relaxed);
                        const auto ok = ReadFile(owner->handle, requests.destinations[i], requests.bytes[i], nullptr,
                                                 &requests.native[i]);
                        const auto error = ok ? ERROR_SUCCESS : GetLastError();
                        if (!ok && error != ERROR_IO_PENDING)
                            return {static_cast<int>(error), std::system_category()};
                        requests.pending[i] = !ok;
                        requests.submitted[i] = true;
                        return {};
                    },
                    [&](std::size_t i) {
                        DWORD actual = 0;
                        const auto ok = complete_buffered(requests.owners[i]->handle, &requests.native[i], &actual,
                                                          requests.pending[i]);
                        requests.finished[i] = true;
                        if (!ok)
                            throw std::system_error(GetLastError(), std::system_category(),
                                                    "complete buffered batch read");
                        finish_request(i, actual);
                    },
                    [&](std::size_t i) {
                        const auto offset = std::uint64_t(requests.native[i].Offset) |
                                            (std::uint64_t(requests.native[i].OffsetHigh) << 32);
                        finish_request(
                            i, requests.owners[i]->transfer(offset, requests.destinations[i], requests.bytes[i]));
                    },
                    file_read_detail::is_quota_error);
            }
        } catch (...) {
            for (const auto& [owner, interval] : times)
                if (interval.first != Clock::time_point{})
                    owner->errors.fetch_add(1, std::memory_order_relaxed);
            throw;
        }
        for (const auto& [owner, interval] : times)
            owner->nanos.fetch_add(
                std::chrono::duration_cast<std::chrono::nanoseconds>(interval.second - interval.first).count(),
                std::memory_order_relaxed);
        if (times.size() > 1)
            if (const auto* option = std::getenv("TYLOINFER_TRACE_KERNEL_DISPATCH"); option && option[0] == '1') {
                static std::atomic<bool> reported{false};
                if (!reported.exchange(true, std::memory_order_relaxed))
                    std::fprintf(stderr,
                                 "native_file_read_many actual_match=1 files=%zu ranges=%zu bounded_queue=64 "
                                 "completion_poll=1\n",
                                 times.size(), range_count);
            }
    }
    static void buffered_reads(const std::vector<BufferedRange>& ranges) {
        // Native submission itself is serial CPU work. Keep small queues on
        // the caller; larger queues share persistent independent I/O workers.
        const auto threads =
            int(std::min<std::size_t>({8, std::max(1u, std::thread::hardware_concurrency()), ranges.size() / 12}));
        if (threads < 2) {
            buffered_read_queue(ranges.data(), ranges.size());
            return;
        }
        // Joining nested workers from Windows thread-local teardown can
        // deadlock while the thread is exiting. The queue owns this pool.
        static HostParallelPool submissions({}, false);
        const auto caller = std::this_thread::get_id();
        std::atomic<unsigned> assisted{0};
        submissions.run(0, static_cast<std::int64_t>(ranges.size()),
                        std::int64_t((ranges.size() + threads - 1) / threads), threads, [&](auto first, auto end) {
                            if (std::this_thread::get_id() != caller)
                                assisted.fetch_add(1, std::memory_order_relaxed);
                            buffered_read_queue(ranges.data() + first, static_cast<std::size_t>(end - first));
                        });
        if (assisted.load(std::memory_order_relaxed))
            if (const auto* option = std::getenv("TYLOINFER_TRACE_KERNEL_DISPATCH"); option && option[0] == '1') {
                static std::atomic<bool> reported{false};
                if (!reported.exchange(true, std::memory_order_relaxed))
                    std::fprintf(stderr, "native_file_read_submit_parallel actual_match=1 ranges=%zu threads=%d\n",
                                 ranges.size(), threads);
            }
    }

#endif
};

FileRangeReader::FileRangeReader(const std::filesystem::path& path, FileReadMode mode)
    : impl_(std::make_unique<Impl>(mode)) {
#if defined(_WIN32)
    const DWORD flags =
        FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS | (mode == FileReadMode::Direct ? FILE_FLAG_NO_BUFFERING : 0);
    const auto physical_path = native_path(path);
    // Match positional-read semantics on POSIX: an existing reader retains
    // its file object while a checkpoint is renamed, replaced or removed.
    impl_->handle =
        CreateFileW(physical_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    nullptr, OPEN_EXISTING, flags, nullptr);
    if (impl_->handle == INVALID_HANDLE_VALUE)
        throw std::system_error(GetLastError(), std::system_category(), "open model file");
    // Every operation owns an explicit OVERLAPPED event. The shared file-object
    // event is unused; suppress its redundant updates across PLE I/O workers.
    // Unsupported file systems retain their normal notification behavior.
    (void)SetFileCompletionNotificationModes(impl_->handle, FILE_SKIP_SET_EVENT_ON_HANDLE);
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(impl_->handle, &size) || size.QuadPart < 0)
        throw std::system_error(GetLastError(), std::system_category(), "size model file");
    impl_->size = static_cast<std::uint64_t>(size.QuadPart);
    if (mode == FileReadMode::Direct) {
        FILE_STORAGE_INFO storage{};
        if (!GetFileInformationByHandleEx(impl_->handle, FileStorageInfo, &storage, sizeof(storage)))
            throw std::system_error(GetLastError(), std::system_category(), "query model-file sector alignment");
        impl_->alignment = std::max(storage.LogicalBytesPerSector, storage.PhysicalBytesPerSectorForPerformance);
    }
#else
    int flags = O_RDONLY;
    if (mode == FileReadMode::Direct) {
#if defined(O_DIRECT)
        flags |= O_DIRECT;
#elif !defined(F_NOCACHE)
        throw std::runtime_error("direct model-file I/O is unsupported on this platform");
#endif
    }
    impl_->handle = ::open(path.c_str(), flags);
    if (impl_->handle < 0)
        throw std::system_error(errno, std::generic_category(), "open model file");
    struct stat info{};
    if (::fstat(impl_->handle, &info) || info.st_size < 0)
        throw std::system_error(errno, std::generic_category(), "size model file");
    impl_->size = static_cast<std::uint64_t>(info.st_size);
    if (mode == FileReadMode::Direct) {
        impl_->alignment = std::max<std::size_t>(sizeof(void*), info.st_blksize);
#if defined(F_NOCACHE)
        if (::fcntl(impl_->handle, F_NOCACHE, 1))
            throw std::system_error(errno, std::generic_category(), "disable model-file cache");
#endif
    }
#endif
    if (!impl_->alignment || (impl_->alignment & (impl_->alignment - 1)))
        throw std::runtime_error("model-file alignment must be a power of two");
}

FileRangeReader::~FileRangeReader() = default;
std::size_t FileRangeReader::alignment() const noexcept { return impl_->alignment; }

void FileRangeReader::read_contiguous(const std::vector<ReadSpan>& spans) const {
    if (spans.empty())
        return;
    const auto offset = spans.front().offset;
    if (offset > impl_->size)
        throw std::out_of_range("model-file range is out of bounds");
    std::uint64_t total = 0;
    bool aligned = offset % impl_->alignment == 0;
    for (const auto& span : spans) {
        if (span.size > impl_->size - offset - total)
            throw std::out_of_range("model-file range is out of bounds");
        if (span.offset != offset + total)
            throw std::invalid_argument("model-file scatter ranges are not adjacent");
        if (span.size && !span.destination)
            throw std::invalid_argument("model-file destination is null");
        total += span.size;
        aligned &= span.size % impl_->alignment == 0 &&
                   reinterpret_cast<std::uintptr_t>(span.destination) % impl_->alignment == 0;
    }
    if (!total)
        return;
#if defined(_WIN32)
    const bool scatter = false;
#elif defined(__APPLE__)
    const bool scatter = true;
#else
    const bool scatter = impl_->mode == FileReadMode::Buffered || aligned;
#endif
    if (!scatter) {
        read_batch(spans);
        return;
    }
#if !defined(_WIN32)
    const auto started = std::chrono::steady_clock::now();
    std::size_t index = 0, consumed = 0;
    std::uint64_t done = 0;
    std::vector<iovec> vectors;
    const auto system_limit = ::sysconf(_SC_IOV_MAX);
    const auto vector_limit = system_limit > 0 ? std::size_t(system_limit) : std::size_t(16);
    vectors.reserve(std::min(spans.size(), vector_limit));
    try {
        while (done < total) {
            vectors.clear();
            std::size_t bytes = 0;
            constexpr std::size_t maximum_read = std::size_t{32} << 20;
            for (auto next = index; next < spans.size() && vectors.size() < vector_limit && bytes < maximum_read;
                 ++next) {
                const auto start = next == index ? consumed : 0;
                const auto count = std::min(spans[next].size - start, maximum_read - bytes);
                if (!count)
                    continue;
                vectors.push_back({spans[next].destination + start, count});
                bytes += count;
            }
            impl_->calls.fetch_add(1, std::memory_order_relaxed);
            ssize_t actual;
            do {
                actual = ::preadv(impl_->handle, vectors.data(), int(vectors.size()), off_t(offset + done));
            } while (actual < 0 && errno == EINTR);
            if (actual < 0)
                throw std::system_error(errno, std::generic_category(), "read contiguous model-file range");
            if (!actual)
                throw std::runtime_error("model file was truncated during contiguous read");
            impl_->physical.fetch_add(actual, std::memory_order_relaxed);
            impl_->logical.fetch_add(actual, std::memory_order_relaxed);
            done += std::size_t(actual);
            auto remaining = std::size_t(actual);
            while (index < spans.size()) {
                const auto available = spans[index].size - consumed;
                if (remaining < available) {
                    consumed += remaining;
                    break;
                }
                remaining -= available;
                ++index;
                consumed = 0;
                if (!remaining && (index == spans.size() || spans[index].size))
                    break;
            }
        }
    } catch (...) {
        impl_->errors.fetch_add(1, std::memory_order_relaxed);
        throw;
    }
    impl_->nanos.fetch_add(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count(),
        std::memory_order_relaxed);
#endif
}

void FileRangeReader::read(std::uint64_t offset, std::byte* destination, std::size_t size) const {
    if (offset > impl_->size || size > impl_->size - offset)
        throw std::out_of_range("model-file range is out of bounds");
    if (!size)
        return;
    if (!destination)
        throw std::invalid_argument("model-file destination is null");
    const auto started = std::chrono::steady_clock::now();
    impl_->calls.fetch_add(1, std::memory_order_relaxed);
    try {
        const auto alignment = impl_->alignment;
#if defined(_WIN32)
        const auto limit = std::size_t(std::numeric_limits<DWORD>::max()) / alignment * alignment;
#else
        // Match the bounded POSIX transfer on every platform, including macOS.
        const auto limit = (std::size_t(1) << 30) / alignment * alignment;
#endif
        while (size) {
            const auto aligned_offset = offset / alignment * alignment;
            const auto prefix = static_cast<std::size_t>(offset - aligned_offset);
            const auto copy_bytes = std::min(size, limit - prefix);
            const auto span = prefix + copy_bytes;
            const auto transfer_bytes = span + (alignment - span % alignment) % alignment;
            const bool bounce =
                prefix || copy_bytes != transfer_bytes || reinterpret_cast<std::uintptr_t>(destination) % alignment;
            struct Buffer {
                const Impl& owner;
                void* data = nullptr;
                std::size_t bytes = 0;
                Buffer(const Impl& value, std::size_t count, bool allocate) : owner(value) {
                    if (!allocate)
                        return;
                    const auto slab = owner.borrow_staging(count);
                    data = slab.data;
                    bytes = slab.bytes;
                }
                ~Buffer() {
                    if (!data)
                        return;
                    owner.return_staging({data, bytes});
                }
            } buffer(*impl_, transfer_bytes, bounce);
            const auto actual = impl_->transfer(aligned_offset, bounce ? buffer.data : destination, transfer_bytes);
            impl_->physical.fetch_add(actual, std::memory_order_relaxed);
            if (actual < span)
                throw std::runtime_error("model file was truncated during range read");
            if (bounce)
                copy_read_buffer(destination, static_cast<std::byte*>(buffer.data) + prefix, copy_bytes);
            destination += copy_bytes;
            offset += copy_bytes;
            size -= copy_bytes;
            impl_->logical.fetch_add(copy_bytes, std::memory_order_relaxed);
        }
    } catch (...) {
        impl_->errors.fetch_add(1, std::memory_order_relaxed);
        throw;
    }
    impl_->nanos.fetch_add(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count(),
        std::memory_order_relaxed);
}

FileReadStats FileRangeReader::stats() const noexcept {
    const auto& p = *impl_;
    return {p.mode,
            1,
            p.calls.load(),
            p.logical.load(),
            p.physical.load(),
            p.errors.load(),
            p.staging.load(),
            p.peak.load(),
            p.nanos.load(),
            p.cached_staging->load(),
            p.staging_allocations.load(),
            p.quota_recovery_calls.load(),
            p.quota_recovery_bytes.load()};
}

#if defined(__linux__)
namespace {
// Each SSD worker owns its kernel queue. A shared userspace dispatch mutex
// would serialize independent experts, even with several outer read workers.
struct LinuxAioContext {
    aio_context_t context = 0;
    LinuxAioContext() {
        if (::syscall(SYS_io_setup, 64, &context) < 0)
            context = 0;
    }
    void reset() noexcept {
        if (context) {
            while (::syscall(SYS_io_destroy, context) < 0 && errno == EINTR) {
            }
            context = 0;
        }
    }
    ~LinuxAioContext() { reset(); }
    bool read(std::array<iocb*, 64>& requests, std::size_t count, std::array<std::int64_t, 64>& results) {
        if (!context)
            return false;
        std::size_t submitted = 0, completed = 0;
        int failure = 0;
        while (submitted < count) {
            const auto n = ::syscall(SYS_io_submit, context, count - submitted, requests.data() + submitted);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0) {
                failure = n < 0 ? errno : EIO;
                break;
            }
            submitted += std::size_t(n);
        }
        // Drain partial submissions, including a later submission failure,
        // before any destination or iocb can be released or reused.
        while (completed < submitted) {
            std::array<io_event, 64> events{};
            const auto n = ::syscall(SYS_io_getevents, context, 1, submitted - completed, events.data(), nullptr);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0) {
                const auto error = n < 0 ? errno : EIO;
                reset();
                throw std::system_error(error, std::generic_category(), "complete Linux model-file batch");
            }
            for (long i = 0; i < n; ++i)
                results.at(events[i].data) = events[i].res;
            completed += std::size_t(n);
        }
        // Filesystems without native AIO still use the same O_DIRECT fd.
        // They run on the caller's existing SSD worker, without a global pool.
        if (!submitted && (failure == EINVAL || failure == EOPNOTSUPP || failure == ENOSYS))
            return false;
        if (failure)
            throw std::system_error(failure, std::generic_category(), "submit Linux model-file batch");
        static std::atomic<bool> reported{false};
        if (!reported.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "model_linux_aio_batch enabled=1 max_requests=64\n");
        return true;
    }
};
} // namespace
#endif

void FileRangeReader::read_many(const std::vector<FileReadRange>& ranges) {
#if defined(_WIN32)
    bool buffered = true;
#endif
    for (const auto& range : ranges) {
        if (!range.reader)
            throw std::invalid_argument("Missing retained file reader");
        const auto& span = range.span;
        const auto& owner = *range.reader->impl_;
        if (span.offset > owner.size || span.size > owner.size - span.offset)
            throw std::out_of_range("Multi-file read range is out of bounds");
        if (span.size && !span.destination)
            throw std::invalid_argument("Multi-file read destination is null");
#if defined(_WIN32)
        buffered &= owner.mode == FileReadMode::Buffered;
#endif
    }
#if defined(_WIN32)
    if (buffered) {
        std::vector<Impl::BufferedRange> native;
        native.reserve(ranges.size());
        for (const auto& range : ranges)
            native.push_back({range.reader->impl_.get(), range.span});
        Impl::buffered_reads(native);
        return;
    }
#endif
    // Direct I/O keeps its alignment/staging rules; portable buffered readers
    // retain positional semantics without sharing a mutable file cursor.
    std::map<const FileRangeReader*, std::vector<ReadSpan>> groups;
    for (const auto& range : ranges)
        groups[range.reader.get()].push_back(range.span);
    for (const auto& [reader, spans] : groups)
        reader->read_batch(spans);
}

std::uint64_t FileRangeReader::size() const noexcept { return impl_->size; }
void FileRangeReader::read_batch(const std::vector<ReadSpan>& spans) const {
    for (const auto& span : spans) {
        if (span.offset > impl_->size || span.size > impl_->size - span.offset)
            throw std::out_of_range("batched model-file range is out of bounds");
        if (span.size && !span.destination)
            throw std::invalid_argument("batched model-file destination is null");
    }
#if defined(_WIN32)
    if (impl_->mode == FileReadMode::Buffered) {
        std::vector<Impl::BufferedRange> ranges;
        ranges.reserve(spans.size());
        for (const auto& span : spans)
            ranges.push_back({impl_.get(), span});
        Impl::buffered_reads(ranges);
        return;
    }

    struct DirectEvents {
        // Small random rows need enough outstanding I/O to hide device
        // latency. The existing byte-wave limit still bounds staging RAM.
        std::array<HANDLE, 256> handles{};
        ~DirectEvents() {
            for (auto handle : handles)
                if (handle)
                    CloseHandle(handle);
        }
        HANDLE at(std::size_t i) {
            if (!handles[i])
                handles[i] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (!handles[i])
                throw std::system_error(GetLastError(), std::system_category(), "create direct batch event");
            return handles[i];
        }
    };
    static thread_local DirectEvents events;
    struct BatchStorage {
        const Impl& owner;
        void* data = nullptr;
        std::size_t capacity = 0;
        explicit BatchStorage(const Impl& value) : owner(value) {}
        void release() {
            if (!data)
                return;
            owner.return_staging({data, capacity});
            data = nullptr;
            capacity = 0;
        }
        void ensure(std::size_t bytes) {
            if (bytes <= capacity)
                return;
            // Every preceding wave was drained before the arena can grow.
            release();
            const auto slab = owner.borrow_staging(bytes);
            data = slab.data;
            capacity = slab.bytes;
        }
        ~BatchStorage() { release(); }
    };
    struct Request {
        const Impl& owner;
        OVERLAPPED native{};
        void* storage = nullptr;
        std::byte* destination = nullptr;
        std::size_t prefix = 0, bytes = 0, allocation = 0, storage_offset = 0;
        bool submitted = false, finished = false;
        bool aligned_target = false;
        explicit Request(const Impl& value) : owner(value) {}
        ~Request() {
            if (submitted && !finished) {
                DWORD ignored = 0;
                GetOverlappedResult(owner.handle, &native, &ignored, TRUE);
            }
        }
    };
    const auto started = std::chrono::steady_clock::now();
    // Destruction drains requests before releasing their common I/O target.
    BatchStorage storage(*impl_);
    std::array<std::optional<Request>, 256> requests;
    std::size_t count = 0;
    bool serial_quota = false;
    try {
        const auto alignment = impl_->alignment;
        // Keep several native reads outstanding even when only one cold
        // projection is needed. Each bounded wave still owns one staging arena.
        const auto limit = std::min(std::size_t(std::numeric_limits<DWORD>::max()) / alignment * alignment,
                                    direct_chunk_limit(alignment));
        const auto wave_limit = direct_wave_limit(alignment);
        std::size_t span_index = 0, span_offset = 0;
        while (span_index < spans.size()) {
            std::size_t batch_bytes = 0, wave_bytes = 0;
            // Bound both staging bytes and outstanding IRPs. Large expert
            // batches reuse the 8 MiB arena instead of allocating a larger,
            // uncached payload on every read. Events follow drained batches.
            while (count < requests.size() && wave_bytes < wave_limit && span_index < spans.size()) {
                const auto& span = spans[span_index];
                if (span_offset == span.size) {
                    ++span_index;
                    span_offset = 0;
                    continue;
                }
                const auto offset = span.offset + span_offset;
                const auto base = offset / alignment * alignment;
                report_direct_chunking(span.size - span_offset, limit);
                auto* request = &requests[count].emplace(*impl_);
                request->prefix = static_cast<std::size_t>(offset - base);
                request->bytes = std::min(span.size - span_offset, limit - request->prefix);
                const auto required = request->prefix + request->bytes;
                request->allocation = required + (alignment - required % alignment) % alignment;
                if (count && request->allocation > wave_limit - wave_bytes) {
                    requests[count].reset();
                    break;
                }
                wave_bytes += request->allocation;
                request->destination = span.destination + span_offset;
                request->aligned_target = !request->prefix && request->bytes == request->allocation &&
                                          reinterpret_cast<std::uintptr_t>(request->destination) % alignment == 0;
                if (!request->aligned_target) {
                    if (request->allocation > SIZE_MAX - batch_bytes)
                        throw std::overflow_error("direct read staging size overflow");
                    request->storage_offset = batch_bytes;
                    batch_bytes += request->allocation;
                }
                request->native.Offset = static_cast<DWORD>(base);
                request->native.OffsetHigh = static_cast<DWORD>(base >> 32);
                request->native.hEvent = events.at(count);
                span_offset += request->bytes;
                ++count;
            }
            storage.ensure(batch_bytes);
            static std::atomic<bool> aligned_reported{false};
            if (!aligned_reported.load(std::memory_order_relaxed)) {
                std::size_t direct = 0;
                for (std::size_t i = 0; i < count; ++i)
                    direct += requests[i]->aligned_target;
                if (direct && !aligned_reported.exchange(true, std::memory_order_relaxed))
                    std::fprintf(
                        stderr,
                        "model_direct_batch_target enabled=1 requests=%zu direct_requests=%zu staging_bytes=%zu\n",
                        count, direct, batch_bytes);
            }
            static std::atomic<bool> reported{false};
            if (count > 1 && batch_bytes && !reported.load(std::memory_order_relaxed) &&
                !reported.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr,
                             "model_direct_staging_batch enabled=1 requests=%zu bytes=%zu arena_allocations=1\n", count,
                             batch_bytes);
            // Keep every IO request in this bounded batch outstanding before
            // waiting for completion. Ordinary expert field batches fit here.
            const auto finish_request = [&](std::size_t i, std::size_t actual) {
                auto& request = requests[i];
                request->finished = true;
                impl_->physical.fetch_add(actual, std::memory_order_relaxed);
                if (actual < request->prefix + request->bytes)
                    throw std::runtime_error("model file truncated during batch read");
            };
            file_read_detail::submit_file_read_wave(
                count, serial_quota,
                [&](std::size_t i) -> std::error_code {
                    auto& request = requests[i];
                    request->storage = request->aligned_target
                                           ? request->destination
                                           : static_cast<std::byte*>(storage.data) + request->storage_offset;
                    impl_->calls.fetch_add(1, std::memory_order_relaxed);
                    const auto ok = ReadFile(impl_->handle, request->storage, static_cast<DWORD>(request->allocation),
                                             nullptr, &request->native);
                    const auto error = ok ? ERROR_SUCCESS : GetLastError();
                    if (!ok && error != ERROR_IO_PENDING)
                        return {static_cast<int>(error), std::system_category()};
                    request->submitted = true;
                    return {};
                },
                [&](std::size_t i) {
                    auto& request = requests[i];
                    DWORD actual = 0;
                    const auto ok = GetOverlappedResult(impl_->handle, &request->native, &actual, TRUE);
                    request->finished = true;
                    if (!ok)
                        throw std::system_error(GetLastError(), std::system_category(), "complete batch read");
                    finish_request(i, actual);
                },
                [&](std::size_t i) {
                    auto& request = requests[i];
                    const auto offset =
                        std::uint64_t(request->native.Offset) | (std::uint64_t(request->native.OffsetHigh) << 32);
                    finish_request(i, impl_->transfer(offset, request->storage, request->allocation));
                },
                file_read_detail::is_quota_error);
            for (std::size_t i = 0; i < count; ++i) {
                auto& request = requests[i];
                if (!request->aligned_target)
                    copy_read_buffer(request->destination, static_cast<std::byte*>(request->storage) + request->prefix,
                                     request->bytes);
                impl_->logical.fetch_add(request->bytes, std::memory_order_relaxed);
            }
            for (std::size_t i = 0; i < count; ++i)
                requests[i].reset();
            count = 0;
        }
    } catch (...) {
        impl_->errors.fetch_add(1, std::memory_order_relaxed);
        throw;
    }
    impl_->nanos.fetch_add(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count(),
        std::memory_order_relaxed);
#elif defined(__linux__)
    if (impl_->mode == FileReadMode::Buffered) {
        for (const auto& span : spans)
            read(span.offset, span.destination, span.size);
        return;
    }
    static thread_local LinuxAioContext queue;
    const auto started = std::chrono::steady_clock::now();
    struct Storage {
        const Impl& owner;
        Impl::Slab slab{};
        explicit Storage(const Impl& value) : owner(value) {}
        ~Storage() {
            if (slab.data)
                owner.return_staging(slab);
        }
        void ensure(std::size_t bytes) {
            if (bytes <= slab.bytes)
                return;
            if (slab.data) {
                owner.return_staging(slab);
                slab = {};
            }
            slab = owner.borrow_staging(bytes);
        }
    } storage(*impl_);
    struct Part {
        std::uint64_t offset;
        std::size_t prefix, bytes, allocation, staging;
        std::byte* destination;
        bool aligned_target;
    };
    std::size_t index = 0, consumed = 0;
    try {
        while (index < spans.size()) {
            std::array<Part, 64> parts{};
            std::size_t count = 0, bytes = 0, staging_bytes = 0;
            const auto alignment = impl_->alignment;
            const auto wave_limit = direct_wave_limit(alignment);
            const auto request_limit = direct_chunk_limit(alignment);
            while (count < parts.size() && index < spans.size()) {
                const auto& span = spans[index];
                if (consumed == span.size) {
                    ++index;
                    consumed = 0;
                    continue;
                }
                const auto offset = span.offset + consumed, base = offset / alignment * alignment;
                const auto prefix = std::size_t(offset - base);
                report_direct_chunking(span.size - consumed, request_limit);
                const auto copy = std::min(span.size - consumed, request_limit - prefix);
                const auto allocation = (prefix + copy + alignment - 1) / alignment * alignment;
                if (count && allocation > wave_limit - bytes)
                    break;
                auto* destination = span.destination + consumed;
                const bool direct =
                    !prefix && copy == allocation && reinterpret_cast<std::uintptr_t>(destination) % alignment == 0;
                parts[count++] = {base, prefix, copy, allocation, staging_bytes, destination, direct};
                if (!direct)
                    staging_bytes += allocation;
                bytes += allocation;
                consumed += copy;
            }
            if (!count)
                continue;
            storage.ensure(staging_bytes);
            static std::atomic<bool> aligned_reported{false};
            if (!aligned_reported.load(std::memory_order_relaxed)) {
                std::size_t direct = 0;
                for (std::size_t i = 0; i < count; ++i)
                    direct += parts[i].aligned_target;
                if (direct && !aligned_reported.exchange(true, std::memory_order_relaxed))
                    std::fprintf(
                        stderr,
                        "model_direct_batch_target enabled=1 requests=%zu direct_requests=%zu staging_bytes=%zu\n",
                        count, direct, staging_bytes);
            }
            const auto target = [&](const Part& part) {
                return part.aligned_target ? part.destination
                                           : static_cast<std::byte*>(storage.slab.data) + part.staging;
            };
            std::array<iocb, 64> native{};
            std::array<iocb*, 64> requests{};
            std::array<std::int64_t, 64> results{};
            for (std::size_t i = 0; i < count; ++i) {
                const auto& part = parts[i];
                auto& request = native[i];
                requests[i] = &request;
                request.aio_data = i;
                request.aio_lio_opcode = IOCB_CMD_PREAD;
                request.aio_fildes = impl_->handle;
                request.aio_buf = reinterpret_cast<std::uintptr_t>(target(part));
                request.aio_nbytes = part.allocation;
                request.aio_offset = part.offset;
            }
            if (!queue.read(requests, count, results)) {
                for (std::size_t i = 0; i < count; ++i)
                    results[i] = impl_->transfer(parts[i].offset, target(parts[i]), parts[i].allocation);
            }
            impl_->calls.fetch_add(count, std::memory_order_relaxed);
            for (std::size_t i = 0; i < count; ++i) {
                if (results[i] < 0)
                    throw std::system_error(int(-results[i]), std::generic_category(), "Linux model-file range read");
                impl_->physical.fetch_add(results[i], std::memory_order_relaxed);
                if (std::size_t(results[i]) < parts[i].prefix + parts[i].bytes)
                    throw std::runtime_error("model file was truncated during Linux batch read");
            }
            for (std::size_t i = 0; i < count; ++i) {
                const auto& part = parts[i];
                if (!part.aligned_target)
                    copy_read_buffer(part.destination, target(part) + part.prefix, part.bytes);
                impl_->logical.fetch_add(part.bytes, std::memory_order_relaxed);
            }
        }
    } catch (...) {
        impl_->errors.fetch_add(1, std::memory_order_relaxed);
        throw;
    }
    impl_->nanos.fetch_add(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count(),
        std::memory_order_relaxed);
#else
    for (const auto& span : spans)
        read(span.offset, span.destination, span.size);
#endif
}

void FileRangeReader::read_coalesced(const std::vector<ReadSpan>& spans) const {
    struct Interval {
        std::uint64_t first, last;
    };
    const auto alignment = impl_->alignment;
    std::vector<Interval> intervals;
    intervals.reserve(spans.size());
    std::size_t logical_bytes = 0;
    for (const auto& span : spans) {
        if (span.offset > impl_->size || span.size > impl_->size - span.offset)
            throw std::out_of_range("batched range exceeds model shard");
        if (!span.size)
            continue;
        if (!span.destination)
            throw std::invalid_argument("batched range destination is null");
        if (span.size > SIZE_MAX - logical_bytes)
            throw std::overflow_error("batched logical byte count overflow");
        logical_bytes += span.size;
        const auto last = span.offset + span.size;
        const auto remainder = (alignment - last % alignment) % alignment;
        intervals.push_back(
            {span.offset / alignment * alignment, last + std::min<std::uint64_t>(remainder, impl_->size - last)});
    }
    if (intervals.empty())
        return;
    std::sort(intervals.begin(), intervals.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<Interval> merged;
    merged.reserve(intervals.size());
    for (const auto interval : intervals) {
        if (!merged.empty() && interval.first <= merged.back().last)
            merged.back().last = std::max(merged.back().last, interval.last);
        else
            merged.push_back(interval);
    }
    if (alignment > 1 && merged.size() > 64) {
        std::vector<Interval> coalesced;
        coalesced.reserve(merged.size());
        std::uint64_t useful = 0;
        for (const auto interval : merged) {
            const auto count = interval.last - interval.first;
            if (!coalesced.empty()) {
                auto& previous = coalesced.back();
                const auto cover = interval.last - previous.first;
                if (cover <= 65536 && cover <= 2 * (useful + count)) {
                    previous.last = interval.last;
                    useful += count;
                    continue;
                }
            }
            coalesced.push_back(interval);
            useful = count;
        }
        merged = std::move(coalesced);
    }
    if (merged.size() == intervals.size()) {
        if (alignment > 1 && spans.size() > 1) {
            auto ordered = spans;
            std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) { return a.offset < b.offset; });
            read_batch(ordered);
        } else
            read_batch(spans);
        return;
    }
    std::size_t bytes = 0, physical_bytes = 0;
    const auto allocated = [alignment](std::size_t count) {
        const auto padding = (alignment - count % alignment) % alignment;
        if (padding > SIZE_MAX - count)
            throw std::overflow_error("coalesced range alignment overflow");
        return count + padding;
    };
    for (const auto interval : merged) {
        const auto count = interval.last - interval.first;
        if (count > SIZE_MAX - physical_bytes)
            throw std::overflow_error("coalesced range size overflow");
        physical_bytes += std::size_t(count);
        const auto capacity = allocated(std::size_t(count));
        if (capacity > SIZE_MAX - bytes)
            throw std::overflow_error("coalesced storage size overflow");
        bytes += capacity;
    }
    struct Buffer {
        const Impl& owner;
        Impl::Slab slab;
        ~Buffer() { owner.return_staging(slab); }
    } storage{*impl_, impl_->borrow_staging(bytes)};
    std::vector<ReadSpan> reads;
    reads.reserve(merged.size());
    std::vector<ReadSpan> operations;
    operations.reserve(merged.size() + 1);
    std::size_t offset = 0;
    for (const auto interval : merged) {
        const auto count = std::size_t(interval.last - interval.first);
        auto* destination = static_cast<std::byte*>(storage.slab.data) + offset;
        reads.push_back({interval.first, destination, count});
        // A shard's unaligned EOF needs a bounce for its final sector only,
        // not another full coalesced payload. The prefix can be filled in place.
        const auto prefix = count / alignment * alignment;
        if (prefix)
            operations.push_back({interval.first, destination, prefix});
        if (prefix < count)
            operations.push_back({interval.first + prefix, destination + prefix, count - prefix});
        offset += allocated(count);
    }
    read_batch(operations);
    for (const auto& span : spans)
        if (span.size) {
            const auto found =
                std::upper_bound(merged.begin(), merged.end(), span.offset,
                                 [](std::uint64_t at, const Interval& interval) { return at < interval.first; });
            const auto index = std::size_t(found - merged.begin() - 1);
            copy_read_buffer(span.destination, reads[index].destination + span.offset - merged[index].first, span.size);
        }
    // read_batch counted the merged ranges; report the original requested
    // bytes, including repeated/overlapping reads, without resetting peers.
    if (logical_bytes >= physical_bytes)
        impl_->logical.fetch_add(logical_bytes - physical_bytes, std::memory_order_relaxed);
    else
        impl_->logical.fetch_sub(physical_bytes - logical_bytes, std::memory_order_relaxed);
    static std::atomic<bool> reported{false};
    if (bytes >= (1u << 20) && !reported.load(std::memory_order_relaxed) &&
        !reported.exchange(true, std::memory_order_relaxed))
        std::fprintf(
            stderr,
            "model_coalesced_read scope=first_large_read enabled=1 ranges=%zu groups=%zu aligned_storage_bytes=%zu\n",
            spans.size(), merged.size(), storage.slab.bytes);
}

struct AsyncRangeReader::Impl {
    FileRangeReader file;
    mutable std::atomic<std::uint64_t> logical{0};
    explicit Impl(const std::filesystem::path& path, FileReadMode mode) : file(path, mode) {}
};
AsyncRangeReader::AsyncRangeReader(const std::filesystem::path& path, FileReadMode mode)
    : impl_(std::make_unique<Impl>(path, mode)) {}
AsyncRangeReader::~AsyncRangeReader() = default;

void AsyncRangeReader::read(const std::vector<ReadSpan>& spans) const {
    // Coalescing uses the file reader's aligned pool. Its direct-I/O requests
    // can fill that storage in place, followed by one scatter to the fields.
    impl_->file.read_coalesced(spans);
    std::uint64_t bytes = 0;
    for (const auto& span : spans)
        bytes += span.size;
    impl_->logical.fetch_add(bytes, std::memory_order_relaxed);
}
FileReadStats AsyncRangeReader::stats() const noexcept {
    auto result = impl_->file.stats();
    result.logical_bytes = impl_->logical.load(std::memory_order_relaxed);
    return result;
}
} // namespace tyloi
