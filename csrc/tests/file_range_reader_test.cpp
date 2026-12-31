#include "engine/io/reader.h"
#include "engine/io/file_read_retry.h"
#include "engine/io/path.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
void exercise_native_quota_classification() {
    using namespace tyloi::io;
#if defined(_WIN32)
    for (const auto code : std::array<int, 3>{ERROR_WORKING_SET_QUOTA, ERROR_PAGEFILE_QUOTA, ERROR_NOT_ENOUGH_QUOTA}) {
        const auto quota = std::error_code(code, std::system_category());
        require(tyloi::io::is_quota_error(quota), "native Windows file-read quota error was not classified");
        require(!tyloi::io::is_quota_error({code, std::generic_category()}),
                "generic error was classified as a Win32 quota");
        std::size_t attempts = 0;
        bool failed = false;
        try {
            tyloi::io::read_with_quota_retry(
                16384, 4096, 4096,
                [&](std::size_t offset, std::size_t) -> ReadAttempt {
                    require(offset == 0, "native quota failure advanced its file offset");
                    ++attempts;
                    return {0, quota};
                },
                is_quota_error);
        } catch (const std::system_error& error) {
            const auto message = std::string(error.what());
            failed = error.code() == quota && message.find("code=" + std::to_string(code)) != std::string::npos &&
                     message.find("chunk_bytes=4096") != std::string::npos;
        }
        require(failed && attempts == 3, "native quota retry lost its floor, numeric code, or failed chunk size");
        attempts = 0;
        require(tyloi::io::read_with_quota_retry(
                    16384, 4096, 4096,
                    [&](std::size_t, std::size_t count) -> ReadAttempt {
                        ++attempts;
                        return count > 4096 ? tyloi::io::ReadAttempt{0, quota} : ReadAttempt{count, {}};
                    },
                    is_quota_error) == 16384 &&
                    attempts == 6,
                "native Windows quota did not recover through aligned smaller reads");
    }
    for (const auto code : std::array<int, 5>{ERROR_SUCCESS, ERROR_ACCESS_DENIED, ERROR_IO_PENDING,
                                              ERROR_INVALID_PARAMETER, ERROR_OPERATION_ABORTED})
        require(!tyloi::io::is_quota_error({code, std::system_category()}),
                "non-quota Win32 error was classified for retry");
#else
    for (int code : {1453, 1454, 1816})
        require(!tyloi::io::is_quota_error({code, std::system_category()}),
                "Windows-only quota fallback enabled on another platform");
#endif
}
void exercise_quota_reads() {
    using tyloi::io::read_with_quota_retry;
    using tyloi::io::ReadAttempt;
    const auto quota = std::make_error_code(std::errc::resource_unavailable_try_again);
    const auto is_quota = [&](const auto& error) { return error == quota; };
    constexpr std::size_t alignment = 512, bytes = 12 * alignment;
    std::vector<std::byte> source(bytes), output(bytes + 2, std::byte{0x5a});
    for (std::size_t i = 0; i < bytes; ++i)
        source[i] = std::byte((i * 71 + i / 13) & 255);
    std::size_t completed = 0, rejected = 0;
    const auto actual = tyloi::io::read_with_quota_retry(
        bytes, alignment, alignment,
        [&](std::size_t offset, std::size_t count) -> ReadAttempt {
            require(offset == completed && offset % alignment == 0 && count % alignment == 0,
                    "quota retry advanced a rejected request or lost Direct alignment");
            // Pressure changes after one successful chunk. Neither the
            // completed prefix nor a rejected request may be submitted twice.
            const auto available = completed ? alignment : 3 * alignment;
            if (count > available) {
                ++rejected;
                return {0, quota};
            }
            std::copy_n(source.data() + offset, count, output.data() + 1 + offset);
            completed += count;
            return {count, {}};
        },
        is_quota);
    require(actual == bytes && completed == bytes && rejected == 3 &&
                std::equal(source.begin(), source.end(), output.begin() + 1) && output.front() == std::byte{0x5a} &&
                output.back() == std::byte{0x5a},
            "quota retries changed bytes, guards, or bounded aligned progress");

    std::size_t attempts = 0;
    bool failed = false;
    try {
        tyloi::io::read_with_quota_retry(
            4 * alignment, alignment, alignment,
            [&](std::size_t offset, std::size_t) -> ReadAttempt {
                require(offset == 0, "failed quota retry advanced its offset");
                ++attempts;
                return {0, quota};
            },
            is_quota);
    } catch (const std::system_error& error) {
        failed = error.code() == quota;
    }
    require(failed && attempts == 3, "minimum-size quota failure was lost or retried indefinitely");
    attempts = 0;
    failed = false;
    try {
        tyloi::io::read_with_quota_retry(
            17, 1, 4096,
            [&](auto, auto) -> ReadAttempt {
                ++attempts;
                return {0, quota};
            },
            is_quota);
    } catch (const std::system_error& error) {
        failed = error.code() == quota;
    }
    require(failed && attempts == 1, "subpage quota failure was retried below the physical-page floor");

    const auto denied = std::make_error_code(std::errc::permission_denied);
    attempts = 0;
    failed = false;
    try {
        tyloi::io::read_with_quota_retry(
            bytes, alignment, alignment,
            [&](auto, auto) -> ReadAttempt {
                ++attempts;
                return {0, denied};
            },
            is_quota);
    } catch (const std::system_error& error) {
        failed = error.code() == denied;
    }
    require(failed && attempts == 1, "non-quota submission error was retried");
    attempts = 0;
    failed = false;
    try {
        tyloi::io::read_with_quota_retry(
            bytes, alignment, alignment,
            [&](auto, auto) -> ReadAttempt {
                ++attempts;
                throw std::system_error(quota, "complete model-file read");
            },
            is_quota);
    } catch (const std::system_error& error) {
        failed = error.code() == quota;
    }
    require(failed && attempts == 1, "completion failure was treated as a rejected submission");

    std::fill(output.begin(), output.end(), std::byte{0x5a});
    constexpr std::size_t end = 2500;
    const auto short_read = tyloi::io::read_with_quota_retry(
        bytes, 1, alignment,
        [&](std::size_t offset, std::size_t count) -> ReadAttempt {
            if (count > 2048)
                return {0, quota};
            const auto available = std::min(count, end - offset);
            std::copy_n(source.data() + offset, available, output.data() + 1 + offset);
            return {available, {}};
        },
        is_quota);
    require(short_read == end && std::equal(source.begin(), source.begin() + end, output.begin() + 1) &&
                output[end + 1] == std::byte{0x5a},
            "quota fallback lost short-read/EOF semantics");
    attempts = 0;
    require(tyloi::io::read_with_quota_retry(
                0, 1, alignment,
                [&](auto, auto) -> ReadAttempt {
                    ++attempts;
                    return {};
                },
                is_quota) == 0 &&
                !attempts,
            "empty quota-aware read submitted I/O");
}
void exercise_quota_read_waves() {
    using namespace tyloi::io;
#if defined(_WIN32)
    const auto quota = std::error_code(ERROR_WORKING_SET_QUOTA, std::system_category());
    const auto is_quota = is_quota_error;
#else
    const auto quota = std::make_error_code(std::errc::resource_unavailable_try_again);
    const auto is_quota = [&](const auto& error) { return error == quota; };
#endif
    constexpr std::size_t requests = 6, bytes = 4096;
    std::array<bool, requests> pending{}, finished{};
    std::array<unsigned, requests> submissions{}, completions{};
    std::vector<std::byte> output(requests * (bytes + 2), std::byte{0x5a});
    std::size_t in_flight = 0, peak = 0, recoveries = 0;
    bool serial = false;
    const auto fill = [&](std::size_t index, std::size_t offset, std::size_t count) {
        for (std::size_t i = offset; i < offset + count; ++i)
            output[index * (bytes + 2) + 1 + i] = std::byte((index * 13 + i * 71) & 255);
    };
    const auto submit = [&](std::size_t index) -> std::error_code {
        ++submissions[index];
        require(!pending[index] && !finished[index], "wave resubmitted a pending/completed range");
        if (index == 2) {
            require(in_flight == 2 && !submissions[3],
                    "quota fixture lost its pending prefix or read the suffix early");
            return quota;
        }
        if (serial)
            require(!in_flight, "quota backoff admitted another concurrent request");
        pending[index] = true;
        peak = std::max(peak, ++in_flight);
        return {};
    };
    const auto complete = [&](std::size_t index) {
        require(pending[index] && completions[index]++ == 0, "wave completed a range twice");
        pending[index] = false;
        finished[index] = true;
        --in_flight;
        fill(index, 0, bytes);
    };
    const auto retry = [&](std::size_t index) {
        require(index == 2 && serial && !in_flight && finished[0] && finished[1] && !submissions[3],
                "quota recovery overlapped an earlier read or submitted the suffix early");
        ++recoveries;
        const std::uint64_t absolute = (1ULL << 32) + index * 8192;
        std::size_t progress = 0;
        const auto actual = tyloi::io::read_with_quota_retry(
            bytes, 512, 512,
            [&](std::size_t offset, std::size_t count) -> ReadAttempt {
                require(offset == progress && (absolute + offset) % 512 == 0,
                        "batch chunk fallback changed the failed range offset/alignment");
                if (count > 1024)
                    return {0, quota};
                fill(index, offset, count);
                progress += count;
                return {count, {}};
            },
            is_quota);
        require(actual == bytes, "batch chunk fallback did not finish the rejected range");
        finished[index] = true;
        ++completions[index];
    };
    tyloi::io::submit_file_read_wave(4, serial, submit, complete, retry, is_quota);
    // Reuse only after the earlier wave drained; the backoff applies to the
    // next native wave as well, without rereading its completed predecessor.
    tyloi::io::submit_file_read_wave(
        2, serial, [&](auto i) { return submit(i + 4); }, [&](auto i) { complete(i + 4); },
        [&](auto) { throw std::runtime_error("unexpected second-wave retry"); }, is_quota);
    require(serial && peak == 2 && !in_flight && recoveries == 1, "quota wave did not reduce in-flight requests");
    for (std::size_t index = 0; index < requests; ++index) {
        require(submissions[index] == 1 && completions[index] == 1 && finished[index] &&
                    output[index * (bytes + 2)] == std::byte{0x5a} &&
                    output[(index + 1) * (bytes + 2) - 1] == std::byte{0x5a},
                "batch recovery repeated a range or changed destination guards");
        for (std::size_t i = 0; i < bytes; ++i)
            require(output[index * (bytes + 2) + 1 + i] == std::byte((index * 13 + i * 71) & 255),
                    "batch recovery changed data or a physical range offset");
    }

    const auto io_error = std::make_error_code(std::errc::io_error);
    serial = false;
    std::size_t drained = 0, retried = 0, submitted = 0;
    bool failed = false;
    try {
        tyloi::io::submit_file_read_wave(
            4, serial,
            [&](auto i) {
                ++submitted;
                return i == 2 ? quota : std::error_code{};
            },
            [&](auto i) {
                ++drained;
                if (!i)
                    throw std::system_error(io_error, "complete batch read");
            },
            [&](auto) { ++retried; }, is_quota);
    } catch (const std::system_error& error) {
        failed = error.code() == io_error;
    }
    require(failed && submitted == 3 && drained == 2 && !retried,
            "quota backoff swallowed completion failure, skipped draining, or read the suffix");

    serial = false;
    drained = retried = submitted = 0;
    failed = false;
    try {
        tyloi::io::submit_file_read_wave(
            3, serial,
            [&](auto i) {
                ++submitted;
                return i == 1 ? quota : std::error_code{};
            },
            [&](auto i) {
                require(i == 0, "fallback failure reread a completed prefix");
                ++drained;
            },
            [&](auto) {
                tyloi::io::read_with_quota_retry(
                    4096, 512, 512,
                    [&](auto offset, auto) -> ReadAttempt {
                        require(offset == 0 && drained == 1 && submitted == 2,
                                "failed retry advanced or used an active buffer");
                        ++retried;
                        return {0, quota};
                    },
                    is_quota);
            },
            is_quota);
    } catch (const std::system_error& error) {
        failed = error.code() == quota;
    }
    require(failed && submitted == 2 && drained == 1 && retried == 4,
            "batch minimum-quota failure was not finite or submitted unread suffix data");

    serial = true;
    drained = retried = submitted = 0;
    tyloi::io::submit_file_read_wave(
        3, serial,
        [&](auto i) {
            ++submitted;
            if (i == 1)
                require(drained == 1, "serial wave did not finish its prefix before quota rejection");
            if (i == 2)
                require(retried == 1, "serial wave read the suffix before finishing quota fallback");
            return i == 1 ? quota : std::error_code{};
        },
        [&](auto i) {
            require(i != 1, "serial wave completed an unsubmitted request");
            ++drained;
        },
        [&](auto i) {
            require(i == 1 && drained == 1 && submitted == 2, "serial fallback reread a finished prefix");
            ++retried;
        },
        is_quota);
    require(submitted == 3 && drained == 2 && retried == 1,
            "quota retry changed an already completed prefix or skipped its suffix");

    serial = false;
    std::vector<int> order;
    tyloi::io::submit_file_read_wave(
        3, serial,
        [&](auto i) {
            order.push_back(int(i));
            return std::error_code{};
        },
        [&](auto i) { order.push_back(int(i + 10)); },
        [&](auto) { throw std::runtime_error("normal wave entered fallback"); }, is_quota);
    require(!serial && order == std::vector<int>{0, 1, 2, 10, 11, 12},
            "normal native wave stopped submitting before completion");

    serial = false;
    drained = submitted = 0;
    failed = false;
    const auto denied = std::make_error_code(std::errc::permission_denied);
    try {
        tyloi::io::submit_file_read_wave(
            3, serial,
            [&](auto i) {
                ++submitted;
                return i == 1 ? denied : std::error_code{};
            },
            [&](auto) {
                ++drained;
                throw std::system_error(io_error, "complete prefix");
            },
            [&](auto) { throw std::runtime_error("fatal submit was retried"); }, is_quota);
    } catch (const std::runtime_error& error) {
        try {
            std::rethrow_if_nested(error);
        } catch (const std::system_error& primary) {
            failed = primary.code() == denied;
        }
    }
    require(failed && submitted == 2 && drained == 1, "wave cleanup lost its original submission failure");
}
void exercise_cached_quota_recovery(const std::filesystem::path& base) {
#if defined(_WIN32)
    using namespace tyloi::io;
    const auto quota = std::error_code(ERROR_WORKING_SET_QUOTA, std::system_category());
    struct Handle {
        HANDLE value = INVALID_HANDLE_VALUE;
        ~Handle() {
            if (value && value != INVALID_HANDLE_VALUE)
                CloseHandle(value);
        }
    };
    struct Cleanup {
        std::filesystem::path path, old;
        ~Cleanup() {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
            std::filesystem::remove(old, ignored);
        }
    };
    std::vector<std::byte> expected(65543);
    for (std::size_t i = 0; i < expected.size(); ++i)
        expected[i] = std::byte((i * 31 + i / 127) & 255);
    for (auto mode : {tyloi::io::FileReadMode::Buffered, tyloi::io::FileReadMode::Direct}) {
        auto path = base;
        path += mode == tyloi::io::FileReadMode::Direct ? L"-quota-direct" : L"-quota-buffered";
        auto old = path;
        old += L"-old";
        Cleanup cleanup{path, old};
        {
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(expected.data()), expected.size());
            require(bool(file), "cannot write cached quota fixture");
        }
        tyloi::io::FileRangeReader primary(path, mode);
        Handle handle{CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  nullptr, OPEN_EXISTING,
                                  FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS |
                                      (mode == tyloi::io::FileReadMode::Direct ? FILE_FLAG_NO_BUFFERING : 0),
                                  nullptr)};
        require(handle.value != INVALID_HANDLE_VALUE, "cannot open retained quota fixture");
        tyloi::io::CachedQuotaRead recovery;
        // ReOpenFile must select this retained object even on its first use.
        std::filesystem::rename(path, old);
        {
            std::ofstream file(path, std::ios::binary);
            file << "replacement";
        }
        constexpr std::size_t bytes = 32768, start = 17;
        std::vector<std::byte> output(bytes + 2, std::byte{0x5a});
        std::size_t calls = 0, recovered = 0, prefix = 0;
        const auto actual = tyloi::io::read_with_quota_retry(
            bytes, 4096, 4096,
            [&](std::size_t done, std::size_t count) -> ReadAttempt {
                ++calls;
                require(done == prefix, "quota rejection reread a completed prefix");
                if (count > 16384 || done)
                    return {0, quota};
                primary.read(start, output.data() + 1, count);
                prefix += count;
                return {count, {}};
            },
            is_quota_error,
            [&](std::size_t done, std::size_t count, const std::error_code& error) {
                ++recovered;
                require(error == quota && done == 16384 && count == bytes - done,
                        "floor recovery changed its original failure or remaining range");
                return recovery.read(handle.value, start + done, output.data() + 1 + done, count);
            });
        require(actual == bytes && calls == 5 && recovered == 1 && prefix == 16384 &&
                    output.front() == std::byte{0x5a} && output.back() == std::byte{0x5a} &&
                    std::equal(output.begin() + 1, output.end() - 1, expected.begin() + start),
                "cached quota recovery changed file identity, prefix, guards, or bounded progress");

        std::array<std::byte, 33> tail;
        tail.fill(std::byte{0x5a});
        require(recovery.read(handle.value, expected.size() - 5, tail.data() + 1, 31) == 5 &&
                    std::equal(tail.begin() + 1, tail.begin() + 6, expected.end() - 5) &&
                    tail.front() == std::byte{0x5a} && tail[6] == std::byte{0x5a},
                "cached quota recovery changed short-read or destination boundaries");
        require(recovery.read(handle.value, (std::uint64_t(1) << 32) + 17, tail.data() + 1, 7) == 0,
                "cached quota recovery truncated a 64-bit offset");
        std::vector<std::future<void>> readers;
        for (std::size_t worker = 0; worker < 4; ++worker)
            readers.push_back(std::async(std::launch::async, [&, worker] {
                for (std::size_t row = 0; row < 24; ++row) {
                    const auto at = (worker * 7919 + row * 313) % (expected.size() - 511);
                    std::array<std::byte, 513> range;
                    range.fill(std::byte{0x5a});
                    require(recovery.read(handle.value, at, range.data() + 1, 511) == 511 &&
                                range.front() == std::byte{0x5a} && range.back() == std::byte{0x5a} &&
                                std::equal(range.begin() + 1, range.end() - 1, expected.begin() + at),
                            "cached quota recovery raced another positional read");
                }
            }));
        for (auto& reader : readers)
            reader.get();
    }

    std::size_t recoveries = 0;
    bool completion_failed = false;
    try {
        tyloi::io::read_with_quota_retry(
            4096, 4096, 4096, [&](auto, auto) -> ReadAttempt { throw std::system_error(quota, "completion failure"); },
            is_quota_error,
            [&](auto, auto, auto) {
                ++recoveries;
                return std::size_t{0};
            });
    } catch (const std::system_error& error) {
        completion_failed = error.code() == quota;
    }
    require(completion_failed && !recoveries, "completion quota failure entered submission recovery");
    Handle event{CreateEventW(nullptr, TRUE, FALSE, nullptr)};
    require(event.value && event.value != INVALID_HANDLE_VALUE, "cannot create recovery failure fixture");
    tyloi::io::CachedQuotaRead failed_recovery;
    bool retained_errors = false;
    std::array<std::byte, 4096> destination;
    try {
        tyloi::io::read_with_quota_retry(
            destination.size(), 4096, 4096, [&](auto, auto) -> ReadAttempt { return {0, quota}; }, is_quota_error,
            [&](auto done, auto count, auto) {
                ++recoveries;
                return failed_recovery.read(event.value, done, destination.data(), count);
            });
    } catch (const std::system_error& error) {
        require(error.code() == quota && std::string(error.what()).find("chunk_bytes=4096") != std::string::npos,
                "cached recovery lost the original quota code or failed chunk");
        try {
            std::rethrow_if_nested(error);
        } catch (const std::system_error& recovery_error) {
            retained_errors = bool(recovery_error.code()) && recovery_error.code() != quota;
        }
    }
    require(retained_errors && recoveries == 1, "cached recovery failed repeatedly or discarded its second error");
#else
    (void)base;
#endif
}
void exercise_retained_files(const std::filesystem::path& base) {
    struct Files {
        std::vector<std::filesystem::path> paths;
        ~Files() {
            for (const auto& path : paths) {
                std::error_code error;
                std::filesystem::remove(path, error);
            }
        }
    } files;
    std::vector<std::vector<std::byte>> expected(5, std::vector<std::byte>(32771));
    std::vector<std::shared_ptr<const tyloi::io::FileRangeReader>> readers;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        for (std::size_t j = 0; j < expected[i].size(); ++j)
            expected[i][j] = std::byte((i * 97 + j * 13 + j / 71) & 255);
        files.paths.push_back(base.string() + "-retained-" + std::to_string(i));
        {
            std::ofstream file(files.paths.back(), std::ios::binary);
            file.write(reinterpret_cast<const char*>(expected[i].data()), expected[i].size());
        }
        readers.push_back(
            std::make_shared<tyloi::io::FileRangeReader>(files.paths.back(), tyloi::io::FileReadMode::Buffered));
    }
    const auto check = [&](unsigned seed) {
        std::vector<std::vector<std::byte>> output(193, std::vector<std::byte>(133, std::byte{0x5a}));
        std::vector<tyloi::io::FileReadRange> ranges;
        for (std::size_t i = 0; i < output.size(); ++i) {
            const auto file = (i * 3 + seed) % readers.size(),
                       offset = (i * 167 + seed * 17) % (expected[file].size() - 131);
            ranges.push_back({readers[file], {offset, output[i].data() + 1, 131}});
        }
        tyloi::io::FileRangeReader::read_many(ranges);
        for (std::size_t i = 0; i < output.size(); ++i) {
            const auto file = (i * 3 + seed) % readers.size();
            require(output[i].front() == std::byte{0x5a} && output[i].back() == std::byte{0x5a} &&
                        std::equal(output[i].begin() + 1, output[i].end() - 1,
                                   expected[file].begin() + ranges[i].span.offset),
                    "retained multi-file queue changed bytes or destination guards");
        }
    };
    std::vector<std::future<void>> jobs;
    for (unsigned i = 0; i < 4; ++i)
        jobs.push_back(std::async(std::launch::async, [&, i] { check(i); }));
    for (auto& job : jobs)
        job.get();
    std::packaged_task<void()> exiting_reader([&] { check(8); });
    auto read_finished = exiting_reader.get_future();
    std::thread scheduler(std::move(exiting_reader));
    scheduler.join();
    read_finished.get();
    std::byte guard{0x5a};
    bool rejected = false;
    try {
        tyloi::io::FileRangeReader::read_many(
            {{readers[0], {0, &guard, 1}}, {readers[1], {readers[1]->size(), &guard, 1}}});
    } catch (const std::out_of_range&) {
        rejected = true;
    }
    require(rejected && guard == std::byte{0x5a}, "multi-file validation changed an earlier destination");
    rejected = false;
    try {
        tyloi::io::FileRangeReader::read_many({{nullptr, {0, &guard, 1}}});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "missing multi-file reader was accepted");
    // Retained file objects survive replacement of the visible cache entry.
    const auto renamed = files.paths[0].string() + "-old";
    files.paths.push_back(renamed);
    std::filesystem::rename(files.paths[0], renamed);
    {
        std::ofstream file(files.paths[0], std::ios::binary);
        file << "replacement";
    }
    check(9);
    // A failed wave drains every pending request before the caller retries.
    {
        std::ofstream file(files.paths[1], std::ios::binary | std::ios::trunc);
        file << "short";
    }
    rejected = false;
    try {
        check(11);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "truncated multi-file source was accepted");
    {
        std::ofstream file(files.paths[1], std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(expected[1].data()), expected[1].size());
    }
    check(12);
    auto direct = std::make_shared<tyloi::io::FileRangeReader>(files.paths[2], tyloi::io::FileReadMode::Direct);
    std::array<std::byte, 34> output{};
    tyloi::io::FileRangeReader::read_many(
        {{direct, {3, output.data(), 17}}, {readers[4], {7, output.data() + 17, 17}}});
    require(std::equal(output.begin(), output.begin() + 17, expected[2].begin() + 3) &&
                std::equal(output.begin() + 17, output.end(), expected[4].begin() + 7),
            "mixed direct/buffered sources changed bytes");
    tyloi::io::FileRangeReader::read_many({});
}
void exercise_scatter(const std::filesystem::path& path, const std::vector<std::byte>& expected,
                      tyloi::io::FileReadMode mode) {
    tyloi::io::FileRangeReader reader(path, mode);
    std::vector<std::vector<std::byte>> output(1100, std::vector<std::byte>(9, std::byte{0x5a}));
    std::vector<tyloi::encoding::ReadSpan> destinations;
    std::uint64_t next = 3;
    for (auto& field : output) {
        destinations.push_back({next, nullptr, 0});
        destinations.push_back({next, field.data() + 1, 7});
        next += 7;
    }
    reader.read_contiguous(destinations);
    for (std::size_t i = 0; i < output.size(); ++i) {
        require(output[i].front() == std::byte{0x5a} && output[i].back() == std::byte{0x5a},
                "scatter read overwrote destination guards");
        require(std::equal(output[i].begin() + 1, output[i].end() - 1, expected.begin() + 3 + i * 7),
                "scatter read changed adjacent bytes");
    }
    require(reader.stats().logical_bytes == 7700 && !reader.stats().staging_bytes && reader.stats().mode == mode,
            "scatter read changed byte/mode accounting");
    std::array<std::byte, 11> tail{};
    reader.read_contiguous({{expected.size() - 11, tail.data(), 3},
                            {expected.size() - 8, nullptr, 0},
                            {expected.size() - 8, tail.data() + 3, 8}});
    require(std::equal(tail.begin(), tail.end(), expected.end() - 11), "scatter EOF bytes differ");
    std::byte guard{0x5a};
    bool invalid = false;
    try {
        reader.read_contiguous({{expected.size() - 1, &guard, 1}, {expected.size(), &guard, 1}});
    } catch (const std::out_of_range&) {
        invalid = true;
    }
    require(invalid && guard == std::byte{0x5a}, "scatter bounds were checked after an earlier write");
    reader.read_contiguous({{expected.size(), nullptr, 0}});
}
void exercise_large_batches(const std::filesystem::path& base) {
    const auto path = std::filesystem::path(base.string() + "-large-batch");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    } cleanup{path};
    constexpr std::size_t mib = 1u << 20;
    std::vector<std::byte> expected(20 * mib + 4096);
    for (std::size_t i = 0; i < expected.size(); ++i)
        expected[i] = std::byte((i * 37 + i / 257) & 255);
    {
        std::ofstream stream(path, std::ios::binary);
        stream.write(reinterpret_cast<const char*>(expected.data()), expected.size());
        require(bool(stream), "cannot write large batch fixture");
    }
    tyloi::io::FileRangeReader reader(path, tyloi::io::FileReadMode::Direct);
    const std::array<std::size_t, 3> offsets{3, 37, 7 * mib + 5};
    const std::array<std::size_t, 3> sizes{17, 11 * mib + 17, 9 * mib + 33};
#if defined(_WIN32) || defined(__linux__)
    const auto staging_limit = std::max<std::size_t>(8 * mib, reader.alignment());
#else
    const auto staging_limit = *std::max_element(sizes.begin(), sizes.end()) + 2 * reader.alignment();
#endif
    std::array<std::vector<std::byte>, 3> output;
    std::vector<tyloi::encoding::ReadSpan> spans;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        output[i].resize(sizes[i] + 2);
        spans.push_back({offsets[i], output[i].data() + 1, sizes[i]});
    }
#if defined(_WIN32) || defined(__linux__)
    std::uint64_t allocations = 0;
#endif
    for (int round = 0; round < 2; ++round) {
        for (auto& field : output)
            std::fill(field.begin(), field.end(), std::byte{0x5a});
        reader.read_batch(spans);
        for (std::size_t i = 0; i < sizes.size(); ++i) {
            require(output[i].front() == std::byte{0x5a} && output[i].back() == std::byte{0x5a},
                    "large batch wave overwrote destination guards");
            require(std::equal(output[i].begin() + 1, output[i].end() - 1, expected.begin() + offsets[i]),
                    "large batch wave changed field bytes");
        }
        const auto stats = reader.stats();
        require(!stats.staging_bytes && stats.staging_peak_bytes <= staging_limit,
                "large batch exceeded reusable staging capacity");
#if defined(_WIN32) || defined(__linux__)
        if (!round)
            allocations = stats.staging_allocations;
        else
            require(stats.staging_allocations == allocations, "large batch discarded its staging arena between reads");
#else
        require(stats.staging_cached_bytes <= 8 * mib, "fallback batch retained oversized staging storage");
#endif
    }
}
void exercise_many_ranges(const std::filesystem::path& path, const std::vector<std::byte>& expected) {
    tyloi::io::FileRangeReader reader(path, tyloi::io::FileReadMode::Direct);
    std::vector<std::byte> output(769 * 33, std::byte{0x5a});
    std::vector<tyloi::encoding::ReadSpan> spans;
    for (std::size_t i = 0; i < 769; ++i)
        spans.push_back({(i * 9973) % (expected.size() - 31), output.data() + i * 33 + 1, 31});
    reader.read_batch(spans);
    for (std::size_t i = 0; i < spans.size(); ++i)
        require(output[i * 33] == std::byte{0x5a} && output[i * 33 + 32] == std::byte{0x5a} &&
                    std::equal(output.begin() + i * 33 + 1, output.begin() + i * 33 + 32,
                               expected.begin() + spans[i].offset),
                "direct queue reuse changed a row or destination guard");
    const auto stats = reader.stats();
    require(stats.logical_bytes == 769 * 31 && !stats.staging_bytes &&
                stats.staging_peak_bytes <= std::max<std::size_t>(8u << 20, reader.alignment()),
            "direct queue reuse exceeded its byte-wave bound");
}
void exercise_coalesced_staging(const std::filesystem::path& base) {
    const auto path = std::filesystem::path(base.string() + "-coalesced");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    } cleanup{path};
    constexpr std::size_t mib = 1u << 20;
    std::vector<std::byte> expected(3 * mib + 4096);
    for (std::size_t i = 0; i < expected.size(); ++i)
        expected[i] = std::byte((i * 19 + i / 137) & 255);
    {
        std::ofstream stream(path, std::ios::binary);
        stream.write(reinterpret_cast<const char*>(expected.data()), expected.size());
        require(bool(stream), "cannot write coalesced staging fixture");
    }
    tyloi::io::AsyncRangeReader reader(path, tyloi::io::FileReadMode::Direct);
    const std::array<std::size_t, 3> offsets{3, mib + 20, 2 * mib + 11};
    const std::array<std::size_t, 3> sizes{mib + 17, mib - 9, mib - 1};
    std::array<std::vector<std::byte>, 3> output;
    std::vector<tyloi::encoding::ReadSpan> spans;
    for (std::size_t i = 0; i < output.size(); ++i) {
        output[i].assign(sizes[i] + 2, std::byte{0x5a});
        spans.push_back({offsets[i], output[i].data() + 1, sizes[i]});
    }
    reader.read(spans);
    for (std::size_t i = 0; i < output.size(); ++i) {
        require(output[i].front() == std::byte{0x5a} && output[i].back() == std::byte{0x5a},
                "coalesced read overwrote a field guard");
        require(std::equal(output[i].begin() + 1, output[i].end() - 1, expected.begin() + offsets[i]),
                "coalesced read changed field bytes");
    }
    const auto stats = reader.stats();
    require(stats.logical_bytes == sizes[0] + sizes[1] + sizes[2] && !stats.staging_bytes,
            "coalesced read leaked staging or changed logical byte accounting");
    require(stats.staging_peak_bytes <= expected.size() + (64u << 10),
            "coalesced read retained two full-sized payload buffers");
    const auto tail_path = std::filesystem::path(base.string() + "-coalesced-tail");
    Cleanup tail_cleanup{tail_path};
    const auto tail_size = 3 * mib + 19;
    {
        std::ofstream stream(tail_path, std::ios::binary);
        stream.write(reinterpret_cast<const char*>(expected.data()), tail_size);
        require(bool(stream), "cannot write coalesced EOF fixture");
    }
    for (auto mode : {tyloi::io::FileReadMode::Buffered, tyloi::io::FileReadMode::Direct}) {
        tyloi::io::AsyncRangeReader tail(tail_path, mode);
        std::vector<std::byte> first(mib + 19, std::byte{0x5a});
        std::vector<std::byte> second(tail_size - mib - 18, std::byte{0x5a});
        tail.read({{3, first.data() + 1, mib + 17}, {mib + 20, second.data() + 1, tail_size - mib - 20}});
        require(first.front() == std::byte{0x5a} && first.back() == std::byte{0x5a} &&
                    second.front() == std::byte{0x5a} && second.back() == std::byte{0x5a},
                "coalesced EOF read overwrote field guards");
        require(std::equal(first.begin() + 1, first.end() - 1, expected.begin() + 3) &&
                    std::equal(second.begin() + 1, second.end() - 1, expected.begin() + mib + 20),
                "coalesced EOF read changed bytes");
        require(tail.stats().staging_peak_bytes <= tail_size + (128u << 10),
                "unaligned EOF retained another full coalesced payload");
        tyloi::io::FileRangeReader grouped(path, mode);
        std::vector<std::byte> actual(4002, std::byte{0x5a}), reference = actual;
        std::copy_n(expected.begin() + 100, 3000, reference.begin() + 1);
        std::copy_n(expected.begin() + 200, 3000, reference.begin() + 1001);
        grouped.read_coalesced({{100, actual.data() + 1, 3000}, {200, actual.data() + 1001, 3000}});
        require(actual == reference && grouped.stats().logical_bytes == 6000,
                "coalesced reads changed caller order or duplicate-byte accounting");
    }
    tyloi::io::FileRangeReader aligned(path, tyloi::io::FileReadMode::Direct);
    const auto alignment = aligned.alignment();
    struct AlignedOutput {
        std::size_t alignment;
        std::byte* data;
        ~AlignedOutput() { ::operator delete(data, std::align_val_t{alignment}); }
    } direct{alignment, static_cast<std::byte*>(::operator new(4 * alignment, std::align_val_t{alignment}))};
    std::fill_n(direct.data, 4 * alignment, std::byte{0x5a});
    aligned.read_batch(
        {{2 * alignment, direct.data + alignment, alignment}, {0, direct.data + 2 * alignment, alignment}});
    require(std::equal(direct.data + alignment, direct.data + 2 * alignment, expected.begin() + 2 * alignment) &&
                std::equal(direct.data + 2 * alignment, direct.data + 3 * alignment, expected.begin()),
            "aligned direct batch changed field bytes");
    require(std::all_of(direct.data, direct.data + alignment, [](auto value) { return value == std::byte{0x5a}; }) &&
                std::all_of(direct.data + 3 * alignment, direct.data + 4 * alignment,
                            [](auto value) { return value == std::byte{0x5a}; }) &&
                !aligned.stats().staging_peak_bytes,
            "aligned direct batch copied outside its target or allocated bounce storage");
}
void exercise_shared_staging(const std::filesystem::path& base) {
    struct Fixtures {
        std::array<std::filesystem::path, 2> paths;
        ~Fixtures() {
            for (const auto& path : paths) {
                std::error_code ignored;
                std::filesystem::remove(path, ignored);
            }
        }
    } fixtures{{base.string() + "-shard-a", base.string() + "-shard-b"}};
    const std::size_t bytes = (6u << 20) + 17;
    std::array<std::vector<std::byte>, 2> expected;
    for (std::size_t shard = 0; shard < 2; ++shard) {
        expected[shard].resize(bytes + 4096);
        for (std::size_t i = 0; i < expected[shard].size(); ++i)
            expected[shard][i] = std::byte((i * 37 + i / 113 + shard * 97) & 255);
        std::ofstream stream(fixtures.paths[shard], std::ios::binary);
        stream.write(reinterpret_cast<const char*>(expected[shard].data()), expected[shard].size());
        require(bool(stream), "cannot write shared staging fixture");
    }
    auto check = [&](tyloi::io::FileRangeReader& reader, std::size_t shard, std::size_t offset) {
        std::vector<std::byte> actual(bytes + 2, std::byte{0x5a});
        reader.read(offset, actual.data() + 1, bytes);
        require(actual.front() == std::byte{0x5a} && actual.back() == std::byte{0x5a},
                "shared staging overwrote destination guards");
        require(std::equal(actual.begin() + 1, actual.end() - 1, expected[shard].begin() + offset),
                "shared staging reused another shard's contents");
        require(!reader.stats().staging_bytes, "shared staging retained an active read");
    };
    auto first = std::make_unique<tyloi::io::FileRangeReader>(fixtures.paths[0], tyloi::io::FileReadMode::Direct);
    check(*first, 0, 3);
    require(first->stats().staging_cached_bytes >= bytes, "large expert staging was not cached");
    {
        tyloi::io::FileRangeReader second(fixtures.paths[1], tyloi::io::FileReadMode::Direct);
        check(second, 1, 5);
        require(!second.stats().staging_allocations && !first->stats().staging_cached_bytes &&
                    second.stats().staging_cached_bytes >= bytes,
                "large staging was not shared or its ownership accounting was duplicated");
    }
    const auto allocations = first->stats().staging_allocations;
    check(*first, 0, 7);
    require(first->stats().staging_allocations == allocations,
            "closing the previous reader discarded reusable shared staging");
    std::vector<std::unique_ptr<tyloi::io::FileRangeReader>> readers;
    for (int i = 0; i < 12; ++i)
        readers.push_back(
            std::make_unique<tyloi::io::FileRangeReader>(fixtures.paths[i % 2], tyloi::io::FileReadMode::Direct));
    std::vector<std::future<void>> jobs;
    for (int i = 0; i < 12; ++i)
        jobs.push_back(std::async(std::launch::async, [&, i] {
            for (int round = 0; round < 3; ++round)
                check(*readers[i], i % 2, 11 + i + round);
        }));
    for (auto& job : jobs)
        job.get();
    auto cached = first->stats().staging_cached_bytes;
    for (const auto& reader : readers)
        cached += reader->stats().staging_cached_bytes;
    require(cached > 0 && cached <= (128u << 20), "shared staging exceeded its process-wide idle budget");
}
void exercise(const std::filesystem::path& path, const std::vector<std::byte>& expected, tyloi::io::FileReadMode mode) {
    auto reader = std::make_shared<tyloi::io::FileRangeReader>(path, mode);
    const auto alignment = reader->alignment();
    if (mode == tyloi::io::FileReadMode::Direct)
        require(alignment > 1, "direct reader did not query sector alignment");
    const std::vector<std::size_t> offsets = {0, 1, 17, 511, 512, 4095, 4096, 4097, expected.size() - 7};
    for (auto offset : offsets) {
        for (auto count : {std::size_t(1), std::size_t(7), std::size_t(4097), expected.size() - offset}) {
            if (count > expected.size() - offset)
                continue;
            std::vector<std::byte> actual(count + 2, std::byte{0x5a});
            reader->read(offset, actual.data() + 1, count);
            require(actual.front() == std::byte{0x5a} && actual.back() == std::byte{0x5a},
                    "range read overwrote destination guards");
            require(std::equal(actual.begin() + 1, actual.end() - 1, expected.begin() + offset),
                    "sector/tail range bytes differ");
        }
    }
    reader->read(expected.size(), nullptr, 0);
    bool rejected = false;
    try {
        reader->read(expected.size() - 1, nullptr, 2);
    } catch (const std::out_of_range&) {
        rejected = true;
    }
    require(rejected, "file bounds were not checked before destination");
    rejected = false;
    try {
        reader->read(0, nullptr, 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "null destination was accepted");
    std::vector<std::future<void>> workers;
    for (int worker = 0; worker < 12; ++worker) {
        workers.push_back(std::async(std::launch::async, [reader, &expected, worker] {
            for (int repeat = 0; repeat < 32; ++repeat) {
                const auto offset = (std::size_t(worker) * 4919 + repeat * 271) % (expected.size() - 8193);
                std::vector<std::byte> actual(8193);
                reader->read(offset, actual.data(), actual.size());
                require(std::equal(actual.begin(), actual.end(), expected.begin() + offset),
                        "concurrent positional reads raced");
            }
        }));
    }
    for (auto& worker : workers)
        worker.get();
    const auto stats = reader->stats();
    require(stats.files == 1 && stats.mode == mode && stats.calls >= 384 && stats.errors == 0,
            "read accounting differs");
    require(stats.logical_bytes > 0 && stats.physical_bytes >= stats.logical_bytes, "read byte accounting differs");
    require(stats.staging_bytes == 0, "aligned staging leaked after read");
    if (mode == tyloi::io::FileReadMode::Direct)
        require(stats.staging_peak_bytes >= alignment, "aligned staging was not charged");
    else
        require(stats.staging_peak_bytes == 0, "buffered reader allocated unnecessary staging");
}
} // namespace

int main(int argc, char** argv) {
    const bool large_range = argc == 2 && std::string_view(argv[1]) == "--large-range";
    if (argc != 1 && !large_range)
        return 2;
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto name = "mfq-file-读取-" + std::to_string(nonce) + ".bin";
    const auto path = std::filesystem::temp_directory_path() / tyloi::io::path_from_utf8(name);
    try {
        const auto utf8 = path.filename().u8string();
        require(std::string(utf8.begin(), utf8.end()) == name, "UTF-8 filename changed");
        require(tyloi::io::path_from_utf8({}).empty(), "empty UTF-8 path changed");
        const std::string non_bmp = "\xf0\x90\x80\x80";
        require(tyloi::io::path_to_utf8(tyloi::io::path_from_utf8(non_bmp)) == non_bmp,
                "UTF-8 path lost a surrogate pair");
#ifdef _WIN32
        try {
            (void)tyloi::io::path_from_utf8("\xc0\x80");
            throw std::runtime_error("invalid UTF-8 path accepted");
        } catch (const std::system_error& error) {
            require(error.code().value() == ERROR_NO_UNICODE_TRANSLATION, "unexpected UTF-8 conversion error");
        }
#endif
        if (large_range) {
            constexpr std::size_t boundary = std::size_t(1) << 30;
            constexpr std::size_t bytes = boundary + 4099;
            {
                std::ofstream stream(path, std::ios::binary);
                for (const auto offset : {std::size_t(0), boundary - 1, boundary, bytes - 1}) {
                    stream.seekp(offset);
                    stream.put(char(0x5a));
                }
                require(bool(stream), "cannot write large sparse range fixture");
            }
            auto output = std::make_unique_for_overwrite<std::byte[]>(bytes + 2);
            for (const auto mode : {tyloi::io::FileReadMode::Buffered, tyloi::io::FileReadMode::Direct}) {
                output[0] = output[bytes + 1] = std::byte{0x73};
                tyloi::io::FileRangeReader reader(path, mode);
                reader.read(0, output.get() + 1, bytes);
                for (const auto offset : {std::size_t(0), boundary - 1, boundary, bytes - 1})
                    require(output[offset + 1] == std::byte{0x5a}, "large read lost a chunk boundary or its tail");
                for (const auto offset : {std::size_t(1), boundary - 2, boundary + 1, bytes - 2})
                    require(output[offset + 1] == std::byte{}, "large read changed a sparse byte");
                require(output[0] == std::byte{0x73} && output[bytes + 1] == std::byte{0x73},
                        "large read changed destination guards");
                require(reader.stats().logical_bytes == bytes && !reader.stats().errors,
                        "large read accounting differs");
            }
            std::filesystem::remove(path);
            std::cout << "large buffered/direct reads across 1 GiB PASS\n";
            return 0;
        }
        exercise_native_quota_classification();
        exercise_quota_reads();
        exercise_quota_read_waves();
        exercise_cached_quota_recovery(path);
        std::vector<std::byte> expected(65543);
        for (std::size_t i = 0; i < expected.size(); ++i)
            expected[i] = static_cast<std::byte>((i * 73 + i / 131) & 255);
        {
            std::ofstream stream(path, std::ios::binary);
            stream.write(reinterpret_cast<const char*>(expected.data()), expected.size());
            require(bool(stream), "cannot write fixture");
        }
        exercise_coalesced_staging(path);
        exercise_large_batches(path);
        {
            const auto sector = tyloi::io::FileRangeReader(path, tyloi::io::FileReadMode::Direct).alignment();
            std::vector<std::byte> large(256 * sector + 13);
            for (std::size_t i = 0; i < large.size(); ++i)
                large[i] = std::byte((i * 31 + i / 19) & 255);
            {
                std::ofstream stream(path, std::ios::binary | std::ios::trunc);
                stream.write(reinterpret_cast<const char*>(large.data()), large.size());
                require(bool(stream), "cannot write sparse row fixture");
            }
            {
                tyloi::io::AsyncRangeReader rows(path, tyloi::io::FileReadMode::Direct);
                std::vector<std::byte> output(96 * 9, std::byte{0x5a});
                std::vector<tyloi::encoding::ReadSpan> spans;
                for (std::size_t i = 0; i < 96; ++i)
                    spans.push_back({i * 2 * sector + 3, output.data() + i * 9 + 1, 7});
                rows.read(spans);
                for (std::size_t i = 0; i < 96; ++i) {
                    require(output[i * 9] == std::byte{0x5a} && output[i * 9 + 8] == std::byte{0x5a},
                            "sparse coalescing changed guards");
                    require(std::equal(output.begin() + i * 9 + 1, output.begin() + i * 9 + 8,
                                       large.begin() + i * 2 * sector + 3),
                            "sparse coalescing changed row bytes");
                }
                const auto stats = rows.stats();
                require((sector > 65536 / 3 || stats.calls < 96) && stats.physical_bytes <= 2 * 96 * sector &&
                            !stats.staging_bytes,
                        "sparse rows did not coalesce or exceeded their physical read bound");
            }
            {
                std::ofstream stream(path, std::ios::binary | std::ios::trunc);
                stream.write(reinterpret_cast<const char*>(expected.data()), expected.size());
                require(bool(stream), "cannot restore fixture");
            }
        }
        exercise(path, expected, tyloi::io::FileReadMode::Buffered);
        exercise(path, expected, tyloi::io::FileReadMode::Direct);
        for (auto mode : {tyloi::io::FileReadMode::Buffered, tyloi::io::FileReadMode::Direct}) {
            {
                tyloi::io::AsyncRangeReader disjoint(path, mode);
                std::vector<std::byte> output(8 * 9, std::byte{0x5a});
                std::vector<tyloi::encoding::ReadSpan> spans;
                for (std::size_t i = 0; i < 8; ++i)
                    spans.push_back({i * 8192 + 3, output.data() + i * 9 + 1, 7});
                disjoint.read(spans);
                for (std::size_t i = 0; i < 8; ++i) {
                    require(output[i * 9] == std::byte{0x5a} && output[i * 9 + 8] == std::byte{0x5a},
                            "disjoint read changed guards");
                    require(std::equal(output.begin() + i * 9 + 1, output.begin() + i * 9 + 8,
                                       expected.begin() + i * 8192 + 3),
                            "disjoint read changed bytes");
                }
                const auto stats = disjoint.stats();
                require(stats.logical_bytes == 56 && !stats.staging_bytes &&
                            stats.staging_peak_bytes <= stats.physical_bytes,
                        "disjoint direct ranges allocated a redundant staging copy");
            }
            {
                tyloi::io::FileRangeReader batched(path, mode);
                std::uint64_t first_allocations = 0;
                for (int round = 0; round < 4; ++round) {
                    std::vector<std::byte> output(384 * 33, std::byte{0x5a});
                    std::vector<tyloi::encoding::ReadSpan> spans;
                    for (std::size_t i = 0; i < 384; ++i)
                        spans.push_back({i * 167 + std::size_t(round), output.data() + i * 33 + 1, 31});
                    batched.read_batch(spans);
                    if (!round)
                        first_allocations = batched.stats().staging_allocations;
                    if (mode == tyloi::io::FileReadMode::Direct)
                        require(batched.stats().staging_allocations == first_allocations &&
                                    batched.stats().staging_cached_bytes <= (8u << 20),
                                "repeated Direct batches did not reuse bounded aligned arenas");
                    for (std::size_t i = 0; i < 384; ++i) {
                        require(output[i * 33] == std::byte{0x5a} && output[i * 33 + 32] == std::byte{0x5a},
                                "event reuse changed a destination guard");
                        require(std::equal(output.begin() + i * 33 + 1, output.begin() + i * 33 + 32,
                                           expected.begin() + i * 167 + round),
                                "event reuse or a batch beyond its event ring changed bytes");
                    }
                }
                require(!batched.stats().staging_bytes && !batched.stats().errors,
                        "event reuse leaked request staging");
                if (mode == tyloi::io::FileReadMode::Direct)
                    require(batched.stats().staging_peak_bytes <= std::max<std::size_t>(8u << 20, batched.alignment()),
                            "direct row batches allocated unbounded aligned staging");
            }
            {
                tyloi::io::FileRangeReader growing(path, mode);
                std::vector<std::vector<std::byte>> output;
                std::vector<tyloi::encoding::ReadSpan> spans;
                std::size_t logical = 0;
                for (std::size_t i = 0; i < 192; ++i) {
                    const std::size_t bytes = i < 64 ? 31 : (i < 128 ? 8193 : 7);
                    const auto offset = (i * 997) % (expected.size() - bytes + 1);
                    output.emplace_back(bytes + 2, std::byte{0x5a});
                    spans.push_back({offset, output.back().data() + 1, bytes});
                    logical += bytes;
                }
                growing.read_batch(spans);
                for (std::size_t i = 0; i < spans.size(); ++i) {
                    require(output[i].front() == std::byte{0x5a} && output[i].back() == std::byte{0x5a},
                            "growing batch arena overwrote guards");
                    require(std::equal(output[i].begin() + 1, output[i].end() - 1, expected.begin() + spans[i].offset),
                            "growing or reusing a batch arena changed bytes");
                }
                const auto stats = growing.stats();
                require(!stats.staging_bytes && !stats.errors && stats.logical_bytes == logical,
                        "growing batch staging accounting differs");
                if (mode == tyloi::io::FileReadMode::Direct)
                    require(stats.staging_peak_bytes <= std::max<std::size_t>(8u << 20, growing.alignment()),
                            "growing batch retained more than one wave");
            }
            auto reader = std::make_shared<tyloi::io::AsyncRangeReader>(path, mode);
            std::vector<std::future<void>> jobs;
            for (int client = 0; client < 4; ++client)
                jobs.push_back(std::async(std::launch::async, [&, reader, client] {
                    for (int round = 0; round < 8; ++round) {
                        const std::vector<std::size_t> offsets = {
                            1, 4095, 4096, 4097, expected.size() - 7, std::size_t(client * 73 + round * 111)};
                        std::vector<std::vector<std::byte>> buffers;
                        for (auto at : offsets)
                            buffers.emplace_back(std::min<std::size_t>(4177, expected.size() - at) + 2,
                                                 std::byte{0x5a});
                        std::vector<tyloi::encoding::ReadSpan> spans;
                        for (std::size_t i = 0; i < offsets.size(); ++i)
                            spans.push_back({offsets[i], buffers[i].data() + 1, buffers[i].size() - 2});
                        reader->read(spans);
                        for (std::size_t i = 0; i < offsets.size(); ++i) {
                            require(buffers[i].front() == std::byte{0x5a} && buffers[i].back() == std::byte{0x5a},
                                    "MFQ page scatter overwrote guards");
                            require(
                                std::equal(buffers[i].begin() + 1, buffers[i].end() - 1, expected.begin() + offsets[i]),
                                "MFQ page dedupe/ticket order/EOF differs");
                        }
                    }
                }));
            for (auto& job : jobs)
                job.get();
            const auto stats = reader->stats();
            require(stats.errors == 0 && stats.logical_bytes > stats.physical_bytes,
                    "MFQ did not deduplicate sector reads");
            bool invalid = false;
            try {
                reader->read({{expected.size(), expected.data(), 1}});
            } catch (const std::out_of_range&) {
                invalid = true;
            }
            require(invalid, "MFQ batch accepted a range outside the file");
            std::vector<std::byte> many(400 * 4, std::byte{0x5a});
            std::vector<tyloi::encoding::ReadSpan> spans;
            for (std::size_t i = 0; i < 400; ++i)
                spans.push_back({i * 127, many.data() + i * 4 + 1, 2});
            reader->read(spans);
            for (std::size_t i = 0; i < 400; ++i) {
                require(many[i * 4] == std::byte{0x5a} && many[i * 4 + 3] == std::byte{0x5a},
                        "batched ring overwrote guards");
                require(many[i * 4 + 1] == expected[i * 127] && many[i * 4 + 2] == expected[i * 127 + 1],
                        "batched ring wrap changed bytes");
            }
            require(reader->stats().staging_bytes == 0 && reader->stats().mode == mode,
                    "batched read mode/staging accounting differs");
            // All ranges are checked before any destination is modified.
            std::byte guard{0x5a};
            invalid = false;
            try {
                reader->read({{0, &guard, 1}, {expected.size(), &guard, 1}});
            } catch (const std::out_of_range&) {
                invalid = true;
            }
            require(invalid && guard == std::byte{0x5a}, "invalid batched range changed an earlier destination");
        }
#if defined(__linux__)
        {
            auto reader = std::make_shared<tyloi::io::FileRangeReader>(path, tyloi::io::FileReadMode::Direct);
            std::vector<std::future<void>> jobs;
            for (int client = 0; client < 8; ++client)
                jobs.push_back(std::async(std::launch::async, [&, client] {
                    for (int round = 0; round < 12; ++round) {
                        std::vector<std::byte> output(96 * 33, std::byte{0x5a});
                        std::vector<tyloi::encoding::ReadSpan> spans;
                        for (std::size_t i = 0; i < 96; ++i)
                            spans.push_back({i * 167 + std::size_t(round + client), output.data() + i * 33 + 1, 31});
                        reader->read_batch(spans);
                        for (std::size_t i = 0; i < 96; ++i)
                            require(output[i * 33] == std::byte{0x5a} && output[i * 33 + 32] == std::byte{0x5a} &&
                                        std::equal(output.begin() + i * 33 + 1, output.begin() + i * 33 + 32,
                                                   expected.begin() + spans[i].offset),
                                    "concurrent Linux batch completion changed bytes");
                    }
                }));
            for (auto& job : jobs)
                job.get();
            require(!reader->stats().staging_bytes && reader->stats().staging_cached_bytes <= (8u << 20),
                    "concurrent Linux queues exceeded their staging bound");
            {
                std::ofstream truncated(path, std::ios::binary | std::ios::trunc);
                truncated.write("short", 5);
            }
            std::vector<std::byte> output(64, std::byte{0x5a});
            bool failed = false;
            try {
                reader->read_batch({{0, output.data(), 3}, {4096, output.data() + 32, 31}});
            } catch (const std::runtime_error&) {
                failed = true;
            }
            require(failed && std::all_of(output.begin(), output.end(), [](auto b) { return b == std::byte{0x5a}; }) &&
                        !reader->stats().staging_bytes,
                    "failed Linux batch published partial data or leaked staging");
            {
                std::ofstream restored(path, std::ios::binary | std::ios::trunc);
                restored.write(reinterpret_cast<const char*>(expected.data()), expected.size());
            }
            reader->read_batch({{0, output.data(), 3}, {4096, output.data() + 32, 31}});
            require(std::equal(output.begin() + 32, output.begin() + 63, expected.begin() + 4096),
                    "Linux queue reused an incomplete failed request");
        }
#endif
        exercise_retained_files(path);
        exercise_shared_staging(path);
        exercise_many_ranges(path, expected);
        exercise_scatter(path, expected, tyloi::io::FileReadMode::Buffered);
        exercise_scatter(path, expected, tyloi::io::FileReadMode::Direct);
        std::filesystem::remove(path);
        bool rejected = false;
        try {
            tyloi::io::FileRangeReader missing(path, tyloi::io::FileReadMode::Direct);
        } catch (const std::system_error&) {
            rejected = true;
        }
        require(rejected, "missing model file was accepted");
        std::cout
            << "file range buffered/direct sector edges, unaligned destinations, EOF, unicode and 12-way reads PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
