#include "owned.h"
#include "engine/io/temporary_file.h"

#include <atomic>
#include <cerrno>
#include <limits>
#include <mutex>
#include <stdexcept>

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
