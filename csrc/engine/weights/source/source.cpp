#include "engine/io/reader.h"
#include "engine/io/path.h"
#include "engine/io/temporary_file.h"
#include "engine/memory/host.h"
#include "engine/tensor/encoding/fp8/channel.h"
#include "engine/tensor/encoding/ggml/quant.h"
#include "engine/weights/source/meta.h"
#include "engine/weights/source/source.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ios>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#endif

namespace tyloi::source {

ModelReadPolicy model_read_policy(const std::vector<std::filesystem::path>& files,
                                  std::optional<FileReadMode> requested) {
    if (requested)
        return {*requested};
    const auto mode = model_file_read_mode();
#ifdef _WIN32
    const auto* explicit_mode = std::getenv("TYLOINFER_MODEL_FILE_IO");
    if (!explicit_mode || !*explicit_mode) {
        try {
            auto room = sample_host_memory().available_host_bytes();
            for (const auto& path : files) {
                std::error_code error;
                const auto bytes = std::filesystem::file_size(path, error);
                if (error)
                    break;
                // Avoid populating a second copy in the file cache while
                // the model's own weight backing is being materialized.
                if (bytes > room)
                    return {FileReadMode::Direct, true};
                room -= bytes;
            }
        } catch (const std::runtime_error&) {
        }
    }
#else
    (void)files;
#endif
    return {mode};
}

Files::Files(std::vector<std::filesystem::path> paths, FileReadMode mode) : paths_(std::move(paths)), mode_(mode) {
    if (mode_ == FileReadMode::Direct) {
        for (const auto& path : paths_)
            direct_.emplace(path, std::make_shared<FileRangeReader>(path, mode));
    }
}

const std::vector<std::filesystem::path>& Files::paths() const noexcept { return paths_; }

FileReadMode Files::mode() const noexcept { return mode_; }

void Files::read(const std::filesystem::path& path, std::uint64_t absolute_offset, std::byte* destination,
                 std::size_t size) const {
    if (mode_ == FileReadMode::Direct)
        direct_.at(path)->read(absolute_offset, destination, size);
    else
        tyloi::read_buffered(path, absolute_offset, destination, size);
}

std::function<void(std::uint64_t, std::byte*, std::size_t)>
Files::reader(const std::filesystem::path& path, std::uint64_t offset, std::uint64_t bytes) const {
    if (mode_ == FileReadMode::Direct) {
        auto reader = direct_.at(path);
        const auto base = offset;
        return [reader, base, bytes](std::uint64_t offset, std::byte* destination, std::size_t size) {
            if (offset > bytes || size > bytes - offset)
                throw std::out_of_range("model tensor row range is out of bounds");
            reader->read(base + offset, destination, size);
        };
    }
    return tyloi::buffered_reader(path, offset, bytes);
}

std::function<void(const std::vector<ReadSpan>&)> Files::batch_reader(const std::filesystem::path& path,
                                                                      std::uint64_t offset, std::uint64_t bytes) const {
    std::shared_ptr<AsyncRangeReader> reader;
    {
        std::lock_guard lock(mutex_);
        auto& slot = batch_[path];
        if (!slot)
            slot = std::make_shared<AsyncRangeReader>(path, mode_);
        reader = slot;
    }
    const auto base = offset;
    return [reader, base, bytes](const std::vector<ReadSpan>& spans) {
        std::vector<ReadSpan> absolute;
        absolute.reserve(spans.size());
        for (auto span : spans) {
            if (span.offset > bytes || span.size > bytes - span.offset)
                throw std::out_of_range("batched tensor read exceeds canonical record");
            span.offset += base;
            absolute.push_back(span);
        }
        reader->read(absolute);
    };
}

FileReadStats Files::stats() const noexcept {
    FileReadStats result;
    result.mode = mode_;
    for (const auto& [path, reader] : direct_) {
        const auto value = reader->stats();
        result.files += value.files;
        result.calls += value.calls;
        result.logical_bytes += value.logical_bytes;
        result.physical_bytes += value.physical_bytes;
        result.errors += value.errors;
        result.staging_bytes += value.staging_bytes;
        result.staging_peak_bytes += value.staging_peak_bytes;
        result.read_nanoseconds += value.read_nanoseconds;
        result.staging_cached_bytes += value.staging_cached_bytes;
        result.staging_allocations += value.staging_allocations;
    }
    {
        std::lock_guard lock(mutex_);
        for (const auto& [path, reader] : batch_) {
            const auto value = reader->stats();
            result.calls += value.calls;
            result.logical_bytes += value.logical_bytes;
            result.physical_bytes += value.physical_bytes;
            result.errors += value.errors;
            result.staging_bytes += value.staging_bytes;
            result.staging_peak_bytes += value.staging_peak_bytes;
            result.read_nanoseconds += value.read_nanoseconds;
            result.staging_cached_bytes += value.staging_cached_bytes;
            result.staging_allocations += value.staging_allocations;
        }
    }
    return result;
}

void Files::drop_cache() const noexcept {
#if !defined(_WIN32) && defined(POSIX_FADV_DONTNEED)
    for (const auto& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0)
            continue;
        static_cast<void>(::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED));
        static_cast<void>(::close(fd));
    }
#endif
}

} // namespace tyloi::source

namespace tyloi {
namespace {

// MSVC's filebuf can split a large xsgetn into thousands of small reads.
// fread sends large contiguous records directly to the buffered file handle.
class BufferedRecordInput {
    std::FILE* file_ = nullptr;

  public:
    explicit BufferedRecordInput(const std::filesystem::path& path) {
#ifdef _WIN32
        const auto physical = native_path(path);
        file_ = _wfopen(physical.c_str(), L"rb");
#else
        file_ = std::fopen(path.c_str(), "rb");
#endif
        if (!file_)
            throw std::runtime_error("cannot open MFQ row source: " + path.string());
    }
    ~BufferedRecordInput() {
        if (file_)
            std::fclose(file_);
    }
    BufferedRecordInput(const BufferedRecordInput&) = delete;
    BufferedRecordInput& operator=(const BufferedRecordInput&) = delete;
    void read(std::uint64_t offset, std::byte* destination, std::size_t size) {
        if (offset > std::uint64_t(std::numeric_limits<std::int64_t>::max()) ||
            size > std::uint64_t(std::numeric_limits<std::int64_t>::max()))
            throw std::overflow_error("model tensor row range overflow");
        if (!size)
            return;
        std::clearerr(file_);
#ifdef _WIN32
        const auto seek = _fseeki64(file_, static_cast<std::int64_t>(offset), SEEK_SET);
#else
        const auto seek = fseeko(file_, static_cast<off_t>(offset), SEEK_SET);
#endif
        if (seek || std::fread(destination, 1, size, file_) != size)
            throw std::runtime_error("MFQ row source was truncated");
    }
};

} // namespace

void read_buffered(const std::filesystem::path& path, std::uint64_t offset, std::byte* destination, std::size_t size) {
    if (size == 0)
        return;
    if (offset > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
        size > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("model source byte range is too large");
    }
    BufferedRecordInput(path).read(offset, destination, size);
}

std::function<void(std::uint64_t, std::byte*, std::size_t)> buffered_reader(const std::filesystem::path& path,
                                                                            std::uint64_t offset, std::uint64_t bytes) {
    struct Range {
        std::uint64_t offset;
        std::uint64_t bytes;
        BufferedRecordInput input;
        std::mutex mutex;
        Range(const std::filesystem::path& path, std::uint64_t offset, std::uint64_t bytes)
            : offset(offset), bytes(bytes), input(path) {}
    };
    auto range = std::make_shared<Range>(path, offset, bytes);
    return [range](std::uint64_t offset, std::byte* destination, std::size_t size) {
        if (offset > range->bytes || size > range->bytes - offset)
            throw std::out_of_range("model tensor row range is out of bounds");
        if (offset > std::numeric_limits<std::uint64_t>::max() - range->offset ||
            range->offset + offset > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
            size > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
            throw std::overflow_error("model tensor row range overflow");
        if (!size)
            return;
        std::lock_guard<std::mutex> lock(range->mutex);
        range->input.read(range->offset + offset, destination, size);
    };
}

} // namespace tyloi

namespace tyloi {
namespace {

std::array<std::atomic<std::uint64_t>, 5> mapped_read_totals{};
using MappedClock = std::chrono::steady_clock;
thread_local bool mapped_prefetch_context = false;
thread_local bool mapped_release_context = false;

class MappedTensorRange {
    void* view_ = nullptr;
    std::size_t mapped_bytes_ = 0, prefix_ = 0, page_bytes_ = 0;
    std::uint64_t bytes_ = 0;
    bool profile_ = false;
    int prefetch_override_ = -1;
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE, mapping_ = nullptr;
#else
    int file_ = -1;
#endif
    void close() noexcept {
#ifdef _WIN32
        if (view_)
            UnmapViewOfFile(view_);
        if (mapping_)
            CloseHandle(mapping_);
        if (file_ != INVALID_HANDLE_VALUE)
            CloseHandle(file_);
#else
        if (view_)
            ::munmap(view_, mapped_bytes_);
        if (file_ >= 0)
            ::close(file_);
#endif
    }

  public:
    explicit MappedTensorRange(const std::filesystem::path& path, std::uint64_t offset, std::uint64_t bytes)
        : bytes_(bytes) {
        const auto* profile = std::getenv("TYLOINFER_PROFILE_SSD_EXPERTS");
        profile_ = profile && profile[0] == '1';
        const auto* prefetch = std::getenv("TYLOINFER_MAPPED_BATCH_PREFETCH");
        if (prefetch)
            prefetch_override_ = prefetch[0] != '0';
        if (!bytes_)
            return;
        try {
            std::uint64_t granularity = 0, file_bytes = 0;
#ifdef _WIN32
            const auto physical = native_path(path);
            file_ = CreateFileW(physical.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (file_ == INVALID_HANDLE_VALUE)
                throw std::system_error(GetLastError(), std::system_category(), "open mapped tensor");
            LARGE_INTEGER size{};
            if (!GetFileSizeEx(file_, &size) || size.QuadPart < 0)
                throw std::runtime_error("mapped tensor file size unavailable");
            file_bytes = static_cast<std::uint64_t>(size.QuadPart);
            SYSTEM_INFO info{};
            GetSystemInfo(&info);
            granularity = info.dwAllocationGranularity;
            page_bytes_ = info.dwPageSize;
#else
            file_ = ::open(path.c_str(), O_RDONLY);
            if (file_ < 0)
                throw std::system_error(errno, std::generic_category(), "open mapped tensor");
            struct stat size{};
            if (::fstat(file_, &size) || size.st_size < 0)
                throw std::runtime_error("mapped tensor file size unavailable");
            file_bytes = static_cast<std::uint64_t>(size.st_size);
            const auto page = ::sysconf(_SC_PAGESIZE);
            if (page <= 0)
                throw std::runtime_error("mapped tensor page size unavailable");
            page_bytes_ = static_cast<std::size_t>(page);
            granularity = static_cast<std::uint64_t>(page);
#endif
            if (offset > file_bytes || bytes_ > file_bytes - offset)
                throw std::out_of_range("mapped tensor exceeds file");
            const auto base = offset / granularity * granularity;
            prefix_ = static_cast<std::size_t>(offset - base);
            if (bytes_ > std::numeric_limits<std::size_t>::max() - prefix_)
                throw std::overflow_error("mapped tensor exceeds address space");
            mapped_bytes_ = prefix_ + static_cast<std::size_t>(bytes_);
#ifdef _WIN32
            mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (!mapping_)
                throw std::system_error(GetLastError(), std::system_category(), "create tensor mapping");
            view_ = MapViewOfFile(mapping_, FILE_MAP_READ, static_cast<DWORD>(base >> 32), static_cast<DWORD>(base),
                                  mapped_bytes_);
            if (!view_)
                throw std::system_error(GetLastError(), std::system_category(), "map tensor view");
#else
            if (base > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()))
                throw std::overflow_error("mapped tensor offset exceeds platform range");
            view_ = ::mmap(nullptr, mapped_bytes_, PROT_READ, MAP_SHARED, file_, static_cast<off_t>(base));
            if (view_ == MAP_FAILED) {
                view_ = nullptr;
                throw std::system_error(errno, std::generic_category(), "map tensor view");
            }
#endif
        } catch (...) {
            close();
            throw;
        }
    }
    ~MappedTensorRange() { close(); }
    MappedTensorRange(const MappedTensorRange&) = delete;
    MappedTensorRange& operator=(const MappedTensorRange&) = delete;
    const std::byte* data() const noexcept { return view_ ? static_cast<const std::byte*>(view_) + prefix_ : nullptr; }
    bool release_pages() const noexcept {
        if (!view_ || !mapped_bytes_)
            return false;
#ifdef _WIN32
        // Unlocked file pages become reclaimable even when the API reports
        // ERROR_NOT_LOCKED. The read-only view and its file stay open.
        (void)VirtualUnlock(view_, mapped_bytes_);
#else
        (void)::madvise(view_, mapped_bytes_, MADV_DONTNEED);
#endif
        return true;
    }
    std::pair<std::uintptr_t, std::uintptr_t> pages_for(std::uint64_t offset, std::size_t size) const {
        const auto address = reinterpret_cast<std::uintptr_t>(view_) + prefix_ + std::size_t(offset);
        return {address / page_bytes_ * page_bytes_, (address + size + page_bytes_ - 1) / page_bytes_ * page_bytes_};
    }
    static void release_pages(std::uintptr_t begin, std::uintptr_t end) noexcept {
#ifdef _WIN32
        (void)VirtualUnlock(reinterpret_cast<void*>(begin), end - begin);
#else
        (void)::madvise(reinterpret_cast<void*>(begin), end - begin, MADV_DONTNEED);
#endif
    }
    void release_read_pages(const std::vector<ReadSpan>& spans) const {
        if (spans.empty())
            return;
        // Large prefill batches benefit from one view-wide trim. For sparse
        // decode rows, walking a multi-GiB view costs more than the reads:
        // release just the touched pages, merging duplicate/adjacent ranges.
        if (spans.size() > 1024 || !page_bytes_) {
            release_pages();
            return;
        }
        std::vector<std::pair<std::uintptr_t, std::uintptr_t>> pages;
        pages.reserve(spans.size());
        for (const auto& span : spans)
            if (span.size)
                pages.push_back(pages_for(span.offset, span.size));
        if (pages.empty())
            return;
        std::sort(pages.begin(), pages.end());
        auto begin = pages.front().first, end = pages.front().second;
        for (std::size_t i = 1; i < pages.size(); ++i) {
            if (pages[i].first <= end)
                end = std::max(end, pages[i].second);
            else {
                release_pages(begin, end);
                begin = pages[i].first;
                end = pages[i].second;
            }
        }
        release_pages(begin, end);
    }
    void copy_range(std::uint64_t offset, std::byte* destination, std::size_t size) const {
        if (offset > bytes_ || size > bytes_ - offset)
            throw std::out_of_range("mapped tensor row range is out of bounds");
        if (!size)
            return;
        if (!destination)
            throw std::invalid_argument("mapped tensor destination is null");
        const auto started = profile_ ? MappedClock::now() : MappedClock::time_point{};
        std::memcpy(destination, static_cast<const std::byte*>(view_) + prefix_ + static_cast<std::size_t>(offset),
                    size);
        if (profile_) {
            mapped_read_totals[1].fetch_add(
                std::chrono::duration_cast<std::chrono::nanoseconds>(MappedClock::now() - started).count(),
                std::memory_order_relaxed);
            mapped_read_totals[2].fetch_add(size, std::memory_order_relaxed);
            mapped_read_totals[3].fetch_add(1, std::memory_order_relaxed);
        }
    }
    void read(std::uint64_t offset, std::byte* destination, std::size_t size) const {
        copy_range(offset, destination, size);
        if (!mapped_release_context || !size)
            return;
        if (!page_bytes_) {
            release_pages();
            return;
        }
        const auto [begin, end] = pages_for(offset, size);
        release_pages(begin, end);
    }
    void read_batch(const std::vector<ReadSpan>& spans) const {
        // Check the complete batch before touching any destination. A failed
        // hint is harmless: the following bounded read faults in that page.
        for (const auto& span : spans) {
            if (span.offset > bytes_ || span.size > bytes_ - span.offset)
                throw std::out_of_range("mapped tensor batch is out of bounds");
            if (span.size && !span.destination)
                throw std::invalid_argument("mapped tensor batch destination is null");
        }
        // Like Strata's PLE prefetch, submit the independent pages together.
        // NINT stores q, sub-scale/min and neuron anchors in separate streams;
        // sequential mapped reads otherwise fault those five streams in turn.
        const auto started = profile_ ? MappedClock::now() : MappedClock::time_point{};
        if (prefetch_override_ < 0 ? mapped_prefetch_context : prefetch_override_ != 0) {
#ifdef _WIN32
            std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
            ranges.reserve(std::min<std::size_t>(spans.size(), 4096));
            const auto prefetch = [&] {
                if (!ranges.empty())
                    (void)PrefetchVirtualMemory(GetCurrentProcess(), ranges.size(), ranges.data(), 0);
                ranges.clear();
            };
            for (const auto& span : spans)
                if (span.size) {
                    ranges.push_back(
                        {static_cast<std::byte*>(view_) + prefix_ + static_cast<std::size_t>(span.offset), span.size});
                    if (ranges.size() == 4096)
                        prefetch();
                }
            prefetch();
#else
            const auto page = std::size_t(::sysconf(_SC_PAGESIZE));
            if (page && page != std::size_t(-1))
                for (const auto& span : spans)
                    if (span.size) {
                        const auto address =
                            reinterpret_cast<std::uintptr_t>(view_) + prefix_ + std::size_t(span.offset);
                        const auto begin = address / page * page, end = (address + span.size + page - 1) / page * page;
                        (void)::madvise(reinterpret_cast<void*>(begin), end - begin, MADV_WILLNEED);
                    }
#endif
        }
        if (profile_) {
            mapped_read_totals[0].fetch_add(
                std::chrono::duration_cast<std::chrono::nanoseconds>(MappedClock::now() - started).count(),
                std::memory_order_relaxed);
            mapped_read_totals[4].fetch_add(1, std::memory_order_relaxed);
        }
        for (const auto& span : spans)
            if (span.size)
                copy_range(span.offset, span.destination, span.size);
        // Selected rows now belong to the bounded row cache/packet. Keeping
        // a second working-set copy of sparse pages across all Engram tables
        // can exhaust RAM despite a bounded expert cache.
        if (mapped_release_context)
            release_read_pages(spans);
    }
};

std::mutex mapped_ranges_mutex;
std::vector<std::weak_ptr<MappedTensorRange>> mapped_ranges;
std::shared_ptr<MappedTensorRange> map_tensor_range(const std::filesystem::path& path, std::uint64_t offset,
                                                    std::uint64_t bytes) {
    auto range = std::make_shared<MappedTensorRange>(path, offset, bytes);
    std::lock_guard lock(mapped_ranges_mutex);
    mapped_ranges.push_back(range);
    return range;
}

} // namespace

std::array<std::uint64_t, 5> mapped_tensor_read_profile() {
    std::array<std::uint64_t, 5> result{};
    for (std::size_t i = 0; i < result.size(); ++i)
        result[i] = mapped_read_totals[i].load(std::memory_order_relaxed);
    return result;
}

std::size_t release_mapped_tensor_pages() {
    std::lock_guard lock(mapped_ranges_mutex);
    std::size_t views = 0;
    for (auto item = mapped_ranges.begin(); item != mapped_ranges.end();) {
        if (const auto range = item->lock()) {
            views += range->release_pages();
            ++item;
        } else
            item = mapped_ranges.erase(item);
    }
    return views;
}

MappedPrefetchScope::MappedPrefetchScope(bool enabled, bool release_after_read)
    : previous_(mapped_prefetch_context), previous_release_(mapped_release_context) {
    mapped_prefetch_context = enabled;
    mapped_release_context = release_after_read;
}
MappedPrefetchScope::~MappedPrefetchScope() {
    mapped_prefetch_context = previous_;
    mapped_release_context = previous_release_;
}

std::shared_ptr<const std::byte> mapped_tensor_data(const std::filesystem::path& path, std::uint64_t offset,
                                                    std::uint64_t bytes) {
    auto range = map_tensor_range(path, offset, bytes);
    const auto* data = range->data();
    return {std::move(range), data};
}

std::function<void(std::uint64_t, std::byte*, std::size_t)> mapped_reader(const std::filesystem::path& path,
                                                                          std::uint64_t offset, std::uint64_t bytes) {
    auto range = map_tensor_range(path, offset, bytes);
    return [range](std::uint64_t offset, std::byte* destination, std::size_t size) {
        range->read(offset, destination, size);
    };
}

std::function<void(const std::vector<ReadSpan>&)> mapped_batch_reader(const std::filesystem::path& path,
                                                                      std::uint64_t offset, std::uint64_t bytes) {
    auto range = map_tensor_range(path, offset, bytes);
    return [range](const std::vector<ReadSpan>& spans) { range->read_batch(spans); };
}

} // namespace tyloi

namespace tyloi::source {

struct OwnedRanges::Impl {
    explicit Impl(const std::filesystem::path& directory) {
        if (directory.empty())
            throw std::invalid_argument("owned byte source requires an explicit directory");
        std::filesystem::create_directories(directory);
        file = std::make_unique<TemporaryFile>(directory);
    }
    std::unique_ptr<TemporaryFile> file;
    mutable std::mutex mutex;
    std::uint64_t bytes = 0, written = 0;
    std::atomic_uint64_t reads{0}, read_bytes{0};
    bool sealed = false, failed = false;

    void check_published() const {
        if (failed || !sealed || !file)
            throw std::logic_error("owned byte source is not published");
    }
    void validate(std::uint64_t offset, std::byte* destination, std::size_t size) const {
        if (offset > bytes || size > bytes - offset || (size && !destination))
            throw std::out_of_range("owned byte read exceeds its immutable source");
    }
    void read(std::uint64_t offset, std::byte* destination, std::size_t size) {
        validate(offset, destination, size);
        std::size_t done = 0;
        while (done < size) {
            const auto count = file->read_some(destination + done, size - done, std::int64_t(offset + done));
            if (count < 0 && errno == EINTR)
                continue;
            if (count <= 0)
                throw std::runtime_error("owned byte source read failed");
            done += std::size_t(count);
        }
        ++reads;
        read_bytes += size;
    }
};

OwnedRanges::OwnedRanges(const std::filesystem::path& directory) : impl_(std::make_shared<Impl>(directory)) {}
OwnedRanges::~OwnedRanges() = default;

OwnedRanges::Range OwnedRanges::append(const std::byte* data, std::size_t size) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->sealed || impl_->failed)
        throw std::logic_error("owned byte source no longer accepts writes");
    try {
        if ((size && !data) || size > std::uint64_t(INT64_MAX) - impl_->bytes)
            throw std::invalid_argument("owned byte source append extent is invalid");
        const Range range{impl_->bytes, size};
        std::size_t done = 0;
        while (done < size) {
            const auto count = impl_->file->write_some(data + done, size - done, std::int64_t(range.offset + done));
            if (count < 0 && errno == EINTR)
                continue;
            if (count <= 0)
                throw std::runtime_error("owned byte source write failed");
            done += std::size_t(count);
            impl_->written += std::size_t(count);
        }
        impl_->bytes += size;
        return range;
    } catch (...) {
        impl_->failed = true;
        impl_->bytes = 0;
        impl_->file.reset();
        throw;
    }
}

void OwnedRanges::seal() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->failed || !impl_->file)
        throw std::logic_error("cannot publish failed owned byte source");
    impl_->sealed = true;
}

void OwnedRanges::abort() noexcept {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->sealed && impl_.use_count() != 1)
        return;
    impl_->failed = true;
    impl_->sealed = false;
    impl_->bytes = 0;
    impl_->file.reset();
}

Source::TensorReader OwnedRanges::reader() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->check_published();
    return [owner = impl_](std::uint64_t offset, std::byte* destination, std::size_t bytes) {
        owner->read(offset, destination, bytes);
    };
}

Source::TensorBatchReader OwnedRanges::batch_reader() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->check_published();
    return [owner = impl_](const std::vector<ReadSpan>& spans) {
        for (const auto& span : spans)
            owner->validate(span.offset, span.destination, span.size);
        for (const auto& span : spans)
            owner->read(span.offset, span.destination, span.size);
    };
}

OwnedRanges::Stats OwnedRanges::stats() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return {impl_->bytes,  impl_->written, impl_->read_bytes.load(), impl_->reads.load(), 0,
            impl_->sealed, impl_->failed};
}

std::weak_ptr<const void> OwnedRanges::weak_owner() const noexcept { return impl_; }

} // namespace tyloi::source

bool is_quant_dtype(const std::string& dtype) {
    return dtype == "TQ" || dtype == tyloi::channel_fp8::dtype || dtype == "FP8-E4M3-BLOCK128" || dtype == "MXFP4" ||
           dtype == "MXFP8" || dtype == "MLX-AFFINE" || dtype.compare(0, 5, "GGUF_") == 0;
}

namespace tyloi {

const tyloi::TensorMetadata& require_tensor(const tyloi::source::Source& source, std::string_view name) {
    const auto* tensor = source.find_tensor(name);
    if (tensor == nullptr) {
        throw std::runtime_error("missing tensor: " + std::string(name));
    }
    return *tensor;
}

bool has_tensor(const tyloi::source::Source& source, std::string_view name) noexcept {
    return source.find_tensor(name) != nullptr;
}

bool has_tensor_prefix(const tyloi::source::Source& source, std::string_view prefix) {
    for (const auto& tensor : source.tensors()) {
        if (tensor.name == prefix ||
            (tensor.name.size() > prefix.size() && tensor.name.compare(0, prefix.size(), prefix) == 0 &&
             tensor.name[prefix.size()] == '.')) {
            return true;
        }
    }
    return false;
}

std::vector<std::uint8_t> read_tensor(const tyloi::source::Source& source, std::string_view name) {
    const auto& tensor = require_tensor(source, name);
    if (tensor.nbytes > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("model tensor is too large to read");
    }
    std::vector<std::uint8_t> result(static_cast<std::size_t>(tensor.nbytes));
    source.read_range_into(name, 0, reinterpret_cast<std::byte*>(result.data()), result.size());
    return result;
}

dense::Layout read_dense_layout(const source::Source& source, const TensorMetadata& record, std::size_t item_size,
                                std::optional<std::size_t> expected_rank) {
    if (record.nbytes > std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("dense tensor payload is too large: " + record.name);
    const auto bytes = static_cast<std::size_t>(record.nbytes);
    constexpr auto rank_bytes = sizeof(std::uint32_t);
    if (bytes < rank_bytes)
        throw std::runtime_error("truncated dense tensor header: " + record.name);

    const auto known_rank = record.shape ? std::optional{record.shape->size()} : expected_rank;
    std::uint32_t rank = 0;
    if (!known_rank)
        source.read_range_into(record.name, 0, reinterpret_cast<std::byte*>(&rank), rank_bytes);
    const auto header_rank = known_rank.value_or(rank);
    if (header_rank > (bytes - rank_bytes) / sizeof(std::int64_t))
        throw std::runtime_error("truncated dense tensor shape: " + record.name);
    std::vector<std::uint8_t> header(rank_bytes + header_rank * sizeof(std::int64_t));
    if (known_rank) {
        source.read_range_into(record.name, 0, reinterpret_cast<std::byte*>(header.data()), header.size());
    } else {
        std::memcpy(header.data(), &rank, rank_bytes);
        if (rank)
            source.read_range_into(record.name, rank_bytes, reinterpret_cast<std::byte*>(header.data() + rank_bytes),
                                   header.size() - rank_bytes);
    }
    try {
        auto layout = dense::parse(header, item_size, record.shape, bytes);
        if (expected_rank && layout.shape.size() != *expected_rank)
            throw std::runtime_error("unexpected dense tensor rank");
        return layout;
    } catch (const std::runtime_error& error) {
        throw std::runtime_error(std::string(error.what()) + ": " + record.name);
    }
}

std::vector<std::uint8_t> read_asset(const tyloi::source::Source& source, std::string_view name) {
    const auto bytes = source.read_asset(name);
    std::vector<std::uint8_t> result(bytes.size());
    if (!bytes.empty()) {
        std::memcpy(result.data(), bytes.data(), bytes.size());
    }
    return result;
}

std::string read_asset_text(const tyloi::source::Source& source, std::string_view name) {
    const auto bytes = source.read_asset(name);
    return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

} // namespace tyloi

namespace tyloi::source {

std::optional<HadamardTransform> hadamard(const Source& source, std::string_view key) {
    const std::string name(key);
    HadamardTransform result;
    if (const auto* cached = source.hadamard_transforms()) {
        const auto found = cached->find(name);
        if (found == cached->end())
            return std::nullopt;
        result = found->second;
    } else {
        const auto& metadata = source.metadata();
        const auto found = metadata.find("gguf_hadamard");
        if (found == metadata.end()) {
            const auto required = metadata.find("gguf_requires_hadamard");
            if (required != metadata.end() && required->second == "true")
                throw std::invalid_argument("GGUF Hadamard descriptors are missing");
            return std::nullopt;
        }
        const auto transforms = tyloi::Metadata::parse(found->second);
        if (!transforms.contains(name))
            return std::nullopt;
        result.block_size = transforms.at(name).at("block_size").get<std::int64_t>();
        for (const auto sign : transforms.at(name).at("signs").get<std::vector<int>>()) {
            if (sign != 1 && sign != -1)
                throw std::invalid_argument("GGUF Hadamard sign value differs");
            result.signs.push_back(static_cast<std::int8_t>(sign));
        }
    }
    if (result.block_size < 1 || result.block_size > INT_MAX || (result.block_size & (result.block_size - 1)))
        throw std::invalid_argument("invalid GGUF Hadamard block");
    if (std::any_of(result.signs.begin(), result.signs.end(), [](int sign) { return sign != 1 && sign != -1; }))
        throw std::invalid_argument("GGUF Hadamard sign value differs");
    return result;
}

} // namespace tyloi::source

namespace tyloi {
namespace {

std::uint64_t integer(const std::uint8_t* bytes, unsigned count) {
    std::uint64_t value = 0;
    for (unsigned index = 0; index < count; ++index)
        value |= std::uint64_t(bytes[index]) << (8 * index);
    return value;
}

} // namespace

RowResidualFile::RowResidualFile(const std::filesystem::path& path) {
    reader_ = std::make_shared<FileRangeReader>(path, FileReadMode::Buffered);
    const auto size = reader_->size();
    std::uint8_t header[48];
    reader_->read(0, reinterpret_cast<std::byte*>(header), sizeof(header));
    const auto count = integer(header + 16, 8);
    const auto padded = integer(header + 32, 8);
    columns_ = integer(header + 24, 8);
    payload_bytes_ = integer(header + 40, 8);
    if (std::memcmp(header, "TQRES001", 8) || integer(header + 8, 4) != 1 || integer(header + 12, 4) || !count ||
        !columns_ || columns_ > std::uint64_t(INT64_MAX) - 127 || padded != (columns_ + 127) / 128 * 128 ||
        size < sizeof(header) || count > (size - sizeof(header)) / 16) {
        throw std::invalid_argument("invalid row residual header");
    }
    payload_offset_ = sizeof(header) + count * 16;
    if (payload_bytes_ != size - payload_offset_ || count > std::uint64_t(SIZE_MAX) / sizeof(ResidualRow)) {
        throw std::invalid_argument("row residual extent differs");
    }
    rows_.reserve(static_cast<std::size_t>(count));
    std::uint64_t cursor = 0;
    for (std::uint64_t index = 0; index < count; ++index) {
        std::uint8_t descriptor[16];
        reader_->read(sizeof(header) + index * 16, reinterpret_cast<std::byte*>(descriptor), sizeof(descriptor));
        ResidualRow row{integer(descriptor, 8), static_cast<std::uint32_t>(integer(descriptor + 8, 4)),
                        static_cast<std::uint32_t>(integer(descriptor + 12, 4))};
        const bool valid = row.type >= 144 && row.type <= 151;
        const auto expected = row.type ? valid ? gguf::row_bytes(ggml_type(row.type), static_cast<std::int64_t>(padded))
                                               : std::numeric_limits<std::uint64_t>::max()
                                       : 0;
        if (row.offset != cursor || row.bytes != expected || cursor > payload_bytes_ ||
            row.bytes > payload_bytes_ - cursor) {
            throw std::invalid_argument("invalid row residual descriptor");
        }
        cursor += row.bytes;
        rows_.push_back(row);
    }
    if (cursor != payload_bytes_)
        throw std::invalid_argument("unreferenced residual data");
}

void RowResidualFile::read_payload(std::uint64_t offset, void* output, std::size_t bytes) const {
    if (offset > payload_bytes_ || bytes > payload_bytes_ - offset || (bytes && !output)) {
        throw std::out_of_range("residual payload read is out of bounds");
    }
    reader_->read(payload_offset_ + offset, reinterpret_cast<std::byte*>(output), bytes);
}

std::vector<std::uint8_t> RowResidualFile::read_row(std::uint64_t index) const {
    const auto& row = rows_.at(static_cast<std::size_t>(index));
    std::vector<std::uint8_t> data(row.bytes);
    read_payload(row.offset, data.data(), data.size());
    return data;
}

} // namespace tyloi
