#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>

namespace tyloi::file_read_detail {

bool is_quota_error(const std::error_code& error) noexcept;

#if defined(_WIN32)
// The retained file object, its independent position and its recovery reads
// share one lifetime. No fallback handle is opened on the normal path.
class CachedQuotaRead {
  public:
    CachedQuotaRead() = default;
    ~CachedQuotaRead();
    CachedQuotaRead(const CachedQuotaRead&) = delete;
    CachedQuotaRead& operator=(const CachedQuotaRead&) = delete;
    std::size_t read(void* original, std::uint64_t offset, void* destination, std::size_t bytes);

  private:
    std::mutex mutex_;
    void* original_ = nullptr;
    void* handle_ = nullptr;
};
#endif

struct ReadAttempt {
    std::size_t bytes = 0;
    // Only an immediately rejected submission may set this. Pending I/O must
    // finish before the callback returns, including exceptional completion.
    std::error_code submission_error;
};

// Quota pressure can reject an otherwise valid positional read because the
// kernel must lock its destination pages. Retry smaller aligned requests;
// completed bytes advance once, rejected requests never advance the offset.
template <class Read, class IsQuota, class Recover = std::nullptr_t>
std::size_t read_with_quota_retry(std::size_t bytes, std::size_t alignment, std::size_t minimum, Read read,
                                  IsQuota is_quota, Recover recover = nullptr) {
    if (!alignment)
        throw std::invalid_argument("file-read alignment is zero");
    minimum = std::min(bytes, std::max(alignment, minimum / alignment * alignment));
    std::size_t limit = bytes, done = 0;
    while (done < bytes) {
        auto count = std::min(limit, bytes - done);
        auto attempt = read(done, count);
        if (attempt.submission_error) {
            const auto message = "read model file code=" + std::to_string(attempt.submission_error.value()) +
                                 " chunk_bytes=" + std::to_string(count);
            if (!is_quota(attempt.submission_error))
                throw std::system_error(attempt.submission_error, message);
            if (count > minimum) {
                const auto half = count / 2;
                limit = std::max(minimum, half / alignment * alignment);
                continue;
            }
            if constexpr (std::is_same_v<Recover, std::nullptr_t>) {
                throw std::system_error(attempt.submission_error, message);
            } else {
                // No request was submitted. Recover the remaining logical
                // range once instead of rejecting every subsequent page.
                count = bytes - done;
                try {
                    attempt.bytes = recover(done, count, attempt.submission_error);
                    if (attempt.bytes > count)
                        throw std::runtime_error("file recovery exceeded its requested size");
                } catch (...) {
                    const auto failure = std::current_exception();
                    std::string detail;
                    try {
                        std::rethrow_exception(failure);
                    } catch (const std::exception& error) {
                        detail = error.what();
                    } catch (...) {
                        detail = "unknown error";
                    }
                    try {
                        std::rethrow_exception(failure);
                    } catch (...) {
                        std::throw_with_nested(std::system_error(attempt.submission_error,
                                                                 message + " cached recovery failed: " + detail));
                    }
                }
            }
        }
        if (attempt.bytes > count)
            throw std::runtime_error("file read exceeded its requested size");
        done += attempt.bytes;
        if (attempt.bytes < count)
            break;
    }
    return done;
}

// The caller retains all requests/buffers and also drains on unwinding.
// An immediate quota rejection first joins earlier submissions, then retries
// only the unsubmitted range. Later waves stay serial for this caller.
template <class Submit, class Complete, class Retry, class IsQuota>
void submit_file_read_wave(std::size_t count, bool& serial, Submit submit, Complete complete, Retry retry,
                           IsQuota is_quota) {
    std::size_t pending = 0;
    const auto drain = [&](std::size_t end) {
        std::exception_ptr first;
        while (pending < end) {
            const auto index = pending++;
            try {
                complete(index);
            } catch (...) {
                if (!first)
                    first = std::current_exception();
            }
        }
        if (first)
            std::rethrow_exception(first);
    };
    for (std::size_t index = 0; index < count; ++index) {
        const auto error = submit(index);
        if (error) {
            if (!is_quota(error)) {
                const std::system_error primary(error, "submit batch read code=" + std::to_string(error.value()));
                try {
                    drain(index);
                } catch (...) {
                    std::string cleanup =
                        "file-read wave cleanup failed after submission code=" + std::to_string(error.value());
                    try {
                        throw;
                    } catch (const std::exception& failure) {
                        cleanup += ": ";
                        cleanup += failure.what();
                    } catch (...) {
                        cleanup += ": unknown completion error";
                    }
                    // Keep submission as the first cause while exposing the
                    // cleanup failure after every pending request was joined.
                    try {
                        throw primary;
                    } catch (...) {
                        std::throw_with_nested(std::runtime_error(cleanup));
                    }
                }
                throw primary;
            }
            serial = true;
            drain(index);
            retry(index);
            pending = index + 1;
        } else if (serial)
            drain(index + 1);
    }
    drain(count);
}

} // namespace tyloi::file_read_detail
