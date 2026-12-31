#include "temporary_file.h"
#include "path.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <share.h>
#include <sys/stat.h>
#else
#include <unistd.h>
#include <fcntl.h>
#endif

namespace tyloi::io {

struct TemporaryFile::Impl {
    int descriptor = -1;
    mutable std::mutex mutex;
#ifndef _WIN32
    std::string linked_path;
#endif
    ~Impl() {
        if (descriptor < 0)
            return;
#ifdef _WIN32
        ::_close(descriptor);
#else
        ::close(descriptor);
        if (!linked_path.empty())
            ::unlink(linked_path.c_str());
#endif
    }
};

TemporaryFile::TemporaryFile(const std::filesystem::path& directory, const std::string& prefix)
    : impl_(std::make_unique<Impl>()) {
    if (directory.empty() || prefix.empty() || prefix.find_first_of("/\\") != std::string::npos)
        throw std::invalid_argument("temporary byte file requires an explicit directory and filename prefix");
#ifdef _WIN32
    static std::atomic<std::uint64_t> counter{0};
    for (int attempt = 0; attempt < 32; ++attempt) {
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto path = native_path(directory / (prefix + std::to_string(nonce) + "-" + std::to_string(++counter)));
        const auto error = _wsopen_s(&impl_->descriptor, path.c_str(),
                                     _O_RDWR | _O_CREAT | _O_EXCL | _O_BINARY | _O_TEMPORARY | _O_NOINHERIT, _SH_DENYNO,
                                     _S_IREAD | _S_IWRITE);
        if (!error)
            return;
        if (error != EEXIST)
            break;
    }
    throw std::runtime_error("cannot create owned temporary byte file");
#else
    auto name = (directory / (prefix + "XXXXXX")).string();
    std::vector<char> path(name.begin(), name.end());
    path.push_back(0);
    impl_->descriptor = ::mkstemp(path.data());
    if (impl_->descriptor < 0)
        throw std::runtime_error("cannot create owned temporary byte file");
    impl_->linked_path = path.data();
    const auto flags = ::fcntl(impl_->descriptor, F_GETFD);
    if (flags >= 0)
        ::fcntl(impl_->descriptor, F_SETFD, flags | FD_CLOEXEC);
    if (::unlink(path.data()) != 0)
        throw std::runtime_error("cannot unlink owned temporary byte file");
    impl_->linked_path.clear();
#endif
}

TemporaryFile::~TemporaryFile() = default;

bool TemporaryFile::truncate(std::int64_t bytes) noexcept {
    if (bytes < 0) {
        errno = EINVAL;
        return false;
    }
#ifdef _WIN32
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return ::_chsize_s(impl_->descriptor, bytes) == 0;
#else
    return ::ftruncate(impl_->descriptor, static_cast<off_t>(bytes)) == 0;
#endif
}

std::int64_t TemporaryFile::write_some(const void* source, std::size_t bytes, std::int64_t offset) {
    if (offset < 0 || (bytes && !source)) {
        errno = EINVAL;
        return -1;
    }
#ifdef _WIN32
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (::_lseeki64(impl_->descriptor, offset, SEEK_SET) < 0)
        return -1;
    return ::_write(impl_->descriptor, source, static_cast<unsigned>(std::min(bytes, std::size_t{INT_MAX})));
#else
    return ::pwrite(impl_->descriptor, source, std::min(bytes, std::size_t{SSIZE_MAX}), static_cast<off_t>(offset));
#endif
}

std::int64_t TemporaryFile::read_some(void* destination, std::size_t bytes, std::int64_t offset) const {
    if (offset < 0 || (bytes && !destination)) {
        errno = EINVAL;
        return -1;
    }
#ifdef _WIN32
    std::lock_guard<std::mutex> lock(impl_->mutex);
    OVERLAPPED position{};
    position.Offset = DWORD(std::uint64_t(offset));
    position.OffsetHigh = DWORD(std::uint64_t(offset) >> 32);
    DWORD count = 0;
    if (!ReadFile(reinterpret_cast<HANDLE>(::_get_osfhandle(impl_->descriptor)), destination,
                  DWORD(std::min(bytes, std::size_t{INT_MAX})), &count, &position)) {
        if (GetLastError() == ERROR_HANDLE_EOF)
            return 0;
        errno = EIO;
        return -1;
    }
    return count;
#else
    return ::pread(impl_->descriptor, destination, std::min(bytes, std::size_t{SSIZE_MAX}), static_cast<off_t>(offset));
#endif
}

} // namespace tyloi::io
