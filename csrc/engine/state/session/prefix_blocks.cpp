#include "prefix_blocks.h"
#include "../disk_budget.h"
#include "engine/weights/encoding/readers/window.h"
#include "engine/io/file_range_reader.h"
#include "engine/io/path.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cctype>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <set>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <unordered_map>
#include <unordered_set>

#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#elif defined(TYLOINFER_PREFIX_OPENSSL)
#include <openssl/evp.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace tyloi::cache {
namespace detail {

// Internal observation point for the controlled sidecar-publication contract
// test. The caller keeps the probe alive until its writes have drained.
namespace {
std::atomic<const std::function<void()>*> text_write_probe{nullptr};
}

void set_prefix_text_write_probe_for_test(const std::function<void()>* probe) noexcept {
    text_write_probe.store(probe, std::memory_order_release);
}

} // namespace detail
namespace {

constexpr std::array<std::uint8_t, 8> kMagic{'M', 'F', 'Q', 'K', 'V', 'B', 0, 0};
constexpr std::uint64_t kHeaderBytes = 8 + 32 + 32 + 32 + 4 + 4 + 8 + 32;
constexpr std::string_view kHashDomain = "mfq-paged-prefix";
constexpr std::uint64_t kDiskSafeDenominator = 10;

std::string hex(const std::uint8_t* data, std::size_t size) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string result(size * 2, '0');
    for (std::size_t index = 0; index < size; ++index) {
        result[2 * index] = digits[data[index] >> 4];
        result[2 * index + 1] = digits[data[index] & 0x0f];
    }
    return result;
}

std::int64_t file_seconds(const std::filesystem::path& path, std::error_code& error) {
    const auto moment = std::filesystem::last_write_time(tyloi::native_path(path), error);
    if (error)
        return 0;
    const auto system = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
        moment - std::filesystem::file_time_type::clock::now() + std::chrono::system_clock::now());
    return std::chrono::duration_cast<std::chrono::seconds>(system.time_since_epoch()).count();
}

class PrefixFileLease : public std::enable_shared_from_this<PrefixFileLease> {
  public:
    PrefixFileLease(const std::filesystem::path& path, std::shared_ptr<const void> directory_lease)
        : directory_lease_(std::move(directory_lease)),
          file_(std::make_shared<tyloi::FileRangeReader>(path, tyloi::FileReadMode::Buffered)), bytes_(file_->size()) {}
    std::uint64_t size() const { return bytes_; }
    std::shared_ptr<const tyloi::FileRangeReader> reader() const {
        return std::shared_ptr<const tyloi::FileRangeReader>(shared_from_this(), file_.get());
    }
    void read(std::uint64_t offset, void* destination, std::size_t bytes) {
        if (offset > bytes_ || bytes > bytes_ - offset)
            throw std::out_of_range("borrowed SSD prefix byte range");
        if (tyloinfer::ScopedFileReadWindow::read(
                identity_, bytes_, offset, destination, bytes,
                [this](auto at, auto* output, auto count) { read_uncached(at, output, count); }))
            return;
        read_uncached(offset, destination, bytes);
    }
    void read_batch(const std::vector<tyloi::ReadSpan>& spans) {
        if (spans.size() == 1)
            file_->read(spans[0].offset, spans[0].destination, spans[0].size);
        else
            file_->read_batch(spans);
    }

  private:
    void read_uncached(std::uint64_t offset, void* destination, std::size_t bytes) {
        file_->read(offset, static_cast<std::byte*>(destination), bytes);
    }
    std::shared_ptr<const void> directory_lease_;
    std::shared_ptr<tyloi::FileRangeReader> file_;
    std::uint64_t bytes_ = 0;
    inline static std::atomic<std::uint64_t> next_identity_{1};
    const std::uint64_t identity_ = next_identity_.fetch_add(1, std::memory_order_relaxed);
};

#if defined(__APPLE__)
class Sha256State {
  public:
    Sha256State() { CC_SHA256_Init(&state_); }
    void update(const void* data, std::size_t size) {
        auto* bytes = static_cast<const std::uint8_t*>(data);
        while (size) {
            const auto count = std::min<std::size_t>(size, std::numeric_limits<CC_LONG>::max());
            CC_SHA256_Update(&state_, bytes, static_cast<CC_LONG>(count));
            bytes += count;
            size -= count;
        }
    }
    BlockHash finish() {
        BlockHash result{};
        CC_SHA256_Final(result.data(), &state_);
        return result;
    }

  private:
    CC_SHA256_CTX state_{};
};
#elif defined(_WIN32)
class Sha256State {
    static void check(NTSTATUS status) {
        if (status < 0)
            throw std::runtime_error("prefix SHA-256 failed: " + std::to_string(status));
    }
    struct Provider {
        BCRYPT_ALG_HANDLE algorithm = nullptr;
        ULONG object_bytes = 0;
        Provider() {
            check(BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0));
            ULONG received = 0;
            const auto status =
                BCryptGetProperty(algorithm, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&object_bytes),
                                  sizeof(object_bytes), &received, 0);
            if (status < 0) {
                BCryptCloseAlgorithmProvider(algorithm, 0);
                algorithm = nullptr;
                check(status);
            }
        }
        ~Provider() {
            if (algorithm)
                BCryptCloseAlgorithmProvider(algorithm, 0);
        }
    };
    static Provider& provider() {
        static Provider value;
        return value;
    }

  public:
    Sha256State() : object_(provider().object_bytes) {
        check(BCryptCreateHash(provider().algorithm, &hash_, object_.data(), static_cast<ULONG>(object_.size()),
                               nullptr, 0, 0));
    }
    ~Sha256State() {
        if (hash_)
            BCryptDestroyHash(hash_);
    }
    Sha256State(const Sha256State&) = delete;
    Sha256State& operator=(const Sha256State&) = delete;
    void update(const void* data, std::size_t size) {
        auto* bytes = static_cast<const std::uint8_t*>(data);
        while (size) {
            // Coalesce token-ID/header updates; bulk file buffers go directly
            // to the provider without another payload copy.
            if (!buffered_ && size >= buffer_.size()) {
                const auto count = static_cast<ULONG>(std::min<std::size_t>(size, std::numeric_limits<ULONG>::max()));
                check(BCryptHashData(hash_, const_cast<PUCHAR>(bytes), count, 0));
                bytes += count;
                size -= count;
            } else {
                const auto count = std::min(size, buffer_.size() - buffered_);
                std::memcpy(buffer_.data() + buffered_, bytes, count);
                buffered_ += count;
                bytes += count;
                size -= count;
                if (buffered_ == buffer_.size())
                    flush();
            }
        }
    }
    BlockHash finish() {
        flush();
        BlockHash result{};
        check(BCryptFinishHash(hash_, result.data(), static_cast<ULONG>(result.size()), 0));
        return result;
    }

  private:
    void flush() {
        if (buffered_)
            check(BCryptHashData(hash_, buffer_.data(), static_cast<ULONG>(buffered_), 0));
        buffered_ = 0;
    }
    std::vector<UCHAR> object_;
    BCRYPT_HASH_HANDLE hash_ = nullptr;
    std::array<UCHAR, 4096> buffer_{};
    std::size_t buffered_ = 0;
};
#elif defined(TYLOINFER_PREFIX_OPENSSL)
class Sha256State {
  public:
    Sha256State() : state_(EVP_MD_CTX_new()) {
        if (!state_)
            throw std::bad_alloc();
        if (EVP_DigestInit_ex(state_, EVP_sha256(), nullptr) != 1) {
            EVP_MD_CTX_free(state_);
            state_ = nullptr;
            throw std::runtime_error("prefix SHA-256 initialization failed");
        }
    }
    ~Sha256State() { EVP_MD_CTX_free(state_); }
    Sha256State(const Sha256State&) = delete;
    Sha256State& operator=(const Sha256State&) = delete;
    void update(const void* data, std::size_t size) {
        if (size && EVP_DigestUpdate(state_, data, size) != 1)
            throw std::runtime_error("prefix SHA-256 update failed");
    }
    BlockHash finish() {
        BlockHash result{};
        unsigned size = 0;
        if (EVP_DigestFinal_ex(state_, result.data(), &size) != 1 || size != result.size())
            throw std::runtime_error("prefix SHA-256 finalization failed");
        return result;
    }

  private:
    EVP_MD_CTX* state_;
};
#else
constexpr std::array<std::uint32_t, 64> kShaConstants{
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

std::uint32_t rotate_right(std::uint32_t value, int count) { return (value >> count) | (value << (32 - count)); }

class Sha256State {
  public:
    Sha256State()
        : state_{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                 0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U} {}

    void update(const void* data, std::size_t size) {
        const auto* bytes = static_cast<const std::uint8_t*>(data);
        total_bytes_ += size;
        while (size > 0) {
            const auto count = std::min(size, block_.size() - block_size_);
            std::memcpy(block_.data() + block_size_, bytes, count);
            block_size_ += count;
            bytes += count;
            size -= count;
            if (block_size_ == block_.size()) {
                transform(block_.data());
                block_size_ = 0;
            }
        }
    }

    BlockHash finish() {
        const std::uint64_t bit_count = total_bytes_ * 8;
        block_[block_size_++] = 0x80;
        if (block_size_ > 56) {
            std::fill(block_.begin() + block_size_, block_.end(), 0);
            transform(block_.data());
            block_size_ = 0;
        }
        std::fill(block_.begin() + block_size_, block_.begin() + 56, 0);
        for (int index = 0; index < 8; ++index) {
            block_[63 - index] = static_cast<std::uint8_t>(bit_count >> (index * 8));
        }
        transform(block_.data());
        BlockHash digest{};
        for (std::size_t index = 0; index < state_.size(); ++index) {
            digest[index * 4] = static_cast<std::uint8_t>(state_[index] >> 24);
            digest[index * 4 + 1] = static_cast<std::uint8_t>(state_[index] >> 16);
            digest[index * 4 + 2] = static_cast<std::uint8_t>(state_[index] >> 8);
            digest[index * 4 + 3] = static_cast<std::uint8_t>(state_[index]);
        }
        return digest;
    }

  private:
    void transform(const std::uint8_t* block) {
        std::array<std::uint32_t, 64> words{};
        for (std::size_t index = 0; index < 16; ++index) {
            words[index] = (static_cast<std::uint32_t>(block[index * 4]) << 24) |
                           (static_cast<std::uint32_t>(block[index * 4 + 1]) << 16) |
                           (static_cast<std::uint32_t>(block[index * 4 + 2]) << 8) |
                           static_cast<std::uint32_t>(block[index * 4 + 3]);
        }
        for (std::size_t index = 16; index < words.size(); ++index) {
            const auto s0 =
                rotate_right(words[index - 15], 7) ^ rotate_right(words[index - 15], 18) ^ (words[index - 15] >> 3);
            const auto s1 =
                rotate_right(words[index - 2], 17) ^ rotate_right(words[index - 2], 19) ^ (words[index - 2] >> 10);
            words[index] = words[index - 16] + s0 + words[index - 7] + s1;
        }
        auto a = state_[0];
        auto b = state_[1];
        auto c = state_[2];
        auto d = state_[3];
        auto e = state_[4];
        auto f = state_[5];
        auto g = state_[6];
        auto h = state_[7];
        for (std::size_t index = 0; index < words.size(); ++index) {
            const auto sum1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
            const auto choose = (e & f) ^ (~e & g);
            const auto temp1 = h + sum1 + choose + kShaConstants[index] + words[index];
            const auto sum0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
            const auto majority = (a & b) ^ (a & c) ^ (b & c);
            const auto temp2 = sum0 + majority;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<std::uint32_t, 8> state_;
    std::array<std::uint8_t, 64> block_{};
    std::size_t block_size_ = 0;
    std::uint64_t total_bytes_ = 0;
};
#endif

template <typename T> void hash_little_endian(Sha256State& state, T value) {
    std::array<std::uint8_t, sizeof(T)> bytes{};
    using Unsigned = std::make_unsigned_t<T>;
    const auto converted = static_cast<Unsigned>(value);
    for (std::size_t index = 0; index < bytes.size(); ++index) {
        bytes[index] = static_cast<std::uint8_t>(converted >> (index * 8));
    }
    state.update(bytes.data(), bytes.size());
}

template <typename T> void write_little_endian(std::ostream& output, T value) {
    std::array<std::uint8_t, sizeof(T)> bytes{};
    using Unsigned = std::make_unsigned_t<T>;
    const auto converted = static_cast<Unsigned>(value);
    for (std::size_t index = 0; index < bytes.size(); ++index) {
        bytes[index] = static_cast<std::uint8_t>(converted >> (index * 8));
    }
    output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

template <typename T> bool read_little_endian(std::istream& input, T& value) {
    std::array<std::uint8_t, sizeof(T)> bytes{};
    input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!input)
        return false;
    using Unsigned = std::make_unsigned_t<T>;
    Unsigned converted = 0;
    for (std::size_t index = 0; index < bytes.size(); ++index) {
        converted |= static_cast<Unsigned>(bytes[index]) << (index * 8);
    }
    value = static_cast<T>(converted);
    return true;
}

bool zero_hash(const BlockHash& hash) {
    return std::all_of(hash.begin(), hash.end(), [](std::uint8_t value) { return value == 0; });
}

struct HashHasher {
    std::size_t operator()(const BlockHash& hash) const noexcept {
        std::size_t value = 0;
        std::memcpy(&value, hash.data(), std::min(sizeof(value), hash.size()));
        return value;
    }
};

std::uint64_t monotonic_tick() {
    return static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
}

bool sync_regular_file(const std::filesystem::path& path) {
#if defined(_WIN32)
    const int descriptor = _wopen(tyloi::native_path(path).c_str(), _O_RDWR | _O_BINARY);
    if (descriptor < 0)
        return false;
    const bool synced = _commit(descriptor) == 0;
    (void)_close(descriptor);
    return synced;
#else
    const int descriptor = ::open(path.c_str(), O_RDONLY);
    if (descriptor < 0)
        return false;
#if defined(__APPLE__) && defined(F_FULLFSYNC)
    int result = ::fcntl(descriptor, F_FULLFSYNC);
    if (result != 0)
        result = ::fsync(descriptor);
#else
    const int result = ::fsync(descriptor);
#endif
    (void)::close(descriptor);
    return result == 0;
#endif
}

void sync_directory_best_effort(const std::filesystem::path& path) noexcept {
#if !defined(_WIN32)
    const int descriptor = ::open(path.c_str(), O_RDONLY);
    if (descriptor < 0)
        return;
    (void)::fsync(descriptor);
    (void)::close(descriptor);
#else
    (void)path;
#endif
}

struct PrefixDirectoryRegistration {
    std::function<void(const std::optional<std::string>&)> publish;
    bool active = true;
    bool queued = false;
    std::size_t calls = 0;
};

struct PrefixDirectoryCoordinator {
    std::mutex mutex;
    std::condition_variable changed;
    std::size_t active = 0;
    std::size_t retained = 0;
    std::size_t queued = 0;
    bool reclaiming = false;
    const PrefixDirectoryRegistration* discard_queue = nullptr;
    std::vector<std::weak_ptr<PrefixDirectoryRegistration>> owners;
};

std::mutex prefix_directories_mutex;
std::map<std::filesystem::path, std::weak_ptr<PrefixDirectoryCoordinator>> prefix_directories;

std::filesystem::path canonical_directory(const std::filesystem::path& path) {
    // Coordinator keys stay in the logical namespace. Strip only the
    // extended-length marker here so ordinary and extended spellings share
    // one owner; native_path() remains reserved for actual filesystem IO.
#if defined(_WIN32)
    auto key_path = path;
    const auto& text = key_path.native();
    if (text.rfind(LR"(\\?\UNC\)", 0) == 0) {
        key_path = std::filesystem::path(LR"(\\)" + text.substr(8));
    } else if (text.rfind(LR"(\\?\)", 0) == 0) {
        key_path = std::filesystem::path(text.substr(4));
    }
#else
    const auto& key_path = path;
#endif
    std::error_code error;
    auto result = std::filesystem::weakly_canonical(key_path, error);
    if (!error)
        return result;
    result = std::filesystem::absolute(key_path, error);
    return error ? key_path.lexically_normal() : result.lexically_normal();
}

std::shared_ptr<PrefixDirectoryCoordinator> directory_coordinator(const std::filesystem::path& path) {
    const auto key = canonical_directory(path);
    std::lock_guard lock(prefix_directories_mutex);
    if (const auto found = prefix_directories.find(key); found != prefix_directories.end())
        if (auto owner = found->second.lock())
            return owner;
    for (auto it = prefix_directories.begin(); it != prefix_directories.end();) {
        if (it->second.expired())
            it = prefix_directories.erase(it);
        else
            ++it;
    }
    auto result = std::make_shared<PrefixDirectoryCoordinator>();
    prefix_directories[key] = result;
    return result;
}

class PrefixDirectoryLease {
  public:
    PrefixDirectoryLease(std::shared_ptr<PrefixDirectoryCoordinator> owner, bool retained, bool writer)
        : owner_(std::move(owner)), retained_(retained), writer_(writer) {}
    ~PrefixDirectoryLease() {
        std::lock_guard lock(owner_->mutex);
        --owner_->active;
        if (retained_)
            --owner_->retained;
        if (writer_) {
            owner_->reclaiming = false;
            owner_->discard_queue = nullptr;
        }
        owner_->changed.notify_all();
    }
    PrefixDirectoryLease(const PrefixDirectoryLease&) = delete;
    PrefixDirectoryLease& operator=(const PrefixDirectoryLease&) = delete;
    void retain() const {
        std::lock_guard lock(owner_->mutex);
        if (!retained_) {
            ++owner_->retained;
            retained_ = true;
            owner_->changed.notify_all();
        }
    }

  private:
    std::shared_ptr<PrefixDirectoryCoordinator> owner_;
    mutable bool retained_ = false;
    bool writer_ = false;
};

std::shared_ptr<const void> acquire_directory_read(const std::shared_ptr<PrefixDirectoryCoordinator>& coordinator) {
    std::unique_lock lock(coordinator->mutex);
    coordinator->changed.wait(lock, [&] { return !coordinator->reclaiming; });
    auto lease = std::make_shared<PrefixDirectoryLease>(coordinator, false, false);
    ++coordinator->active;
    return std::static_pointer_cast<const void>(std::move(lease));
}

void try_start_directory_work(const std::shared_ptr<PrefixDirectoryCoordinator>& coordinator,
                              std::optional<PrefixDirectoryLease>& lease,
                              const PrefixDirectoryRegistration* registration = nullptr) {
    std::lock_guard lock(coordinator->mutex);
    // Queued work was accepted before the directory fence and may finish
    // unless that fence intends to discard this particular queue.
    if (registration ? coordinator->discard_queue == registration : coordinator->reclaiming)
        return;
    lease.emplace(coordinator, false, false);
    ++coordinator->active;
}

void retain_directory_file_read(const std::shared_ptr<const void>& lease) {
    std::static_pointer_cast<const PrefixDirectoryLease>(lease)->retain();
}

void set_directory_queue(const std::shared_ptr<PrefixDirectoryCoordinator>& coordinator,
                         PrefixDirectoryRegistration& registration, bool queued) {
    std::lock_guard lock(coordinator->mutex);
    if (registration.queued == queued)
        return;
    registration.queued = queued;
    if (queued)
        ++coordinator->queued;
    else
        --coordinator->queued;
    coordinator->changed.notify_all();
}

std::shared_ptr<const void> acquire_directory_write(const std::shared_ptr<PrefixDirectoryCoordinator>& coordinator,
                                                    const PrefixDirectoryRegistration* discard_queue = nullptr) {
    std::unique_lock lock(coordinator->mutex);
    coordinator->changed.wait(lock, [&] { return !coordinator->reclaiming; });
    coordinator->reclaiming = true;
    coordinator->discard_queue = discard_queue;
    coordinator->changed.wait(lock, [&] {
        if (discard_queue && coordinator->retained)
            return true;
        const auto queued = discard_queue && discard_queue->queued ? 1 : 0;
        return coordinator->active == coordinator->retained && coordinator->queued == queued;
    });
    if (coordinator->retained) {
        coordinator->reclaiming = false;
        coordinator->discard_queue = nullptr;
        coordinator->changed.notify_all();
        throw std::system_error(std::make_error_code(std::errc::device_or_resource_busy),
                                "prefix cache has active file readers");
    }
    try {
        auto lease = std::make_shared<PrefixDirectoryLease>(coordinator, false, true);
        ++coordinator->active;
        return std::static_pointer_cast<const void>(std::move(lease));
    } catch (...) {
        coordinator->reclaiming = false;
        coordinator->discard_queue = nullptr;
        coordinator->changed.notify_all();
        throw;
    }
}

std::vector<std::shared_ptr<PrefixDirectoryRegistration>>
directory_owners(const std::shared_ptr<PrefixDirectoryCoordinator>& coordinator) {
    std::vector<std::shared_ptr<PrefixDirectoryRegistration>> result;
    std::lock_guard lock(coordinator->mutex);
    result.reserve(coordinator->owners.size());
    for (auto owner = coordinator->owners.begin(); owner != coordinator->owners.end();) {
        auto registration = owner->lock();
        if (!registration) {
            owner = coordinator->owners.erase(owner);
            continue;
        }
        if (registration->active) {
            ++registration->calls;
            result.push_back(std::move(registration));
        }
        ++owner;
    }
    return result;
}

void finish_directory_owner_calls(const std::shared_ptr<PrefixDirectoryCoordinator>& coordinator,
                                  const std::vector<std::shared_ptr<PrefixDirectoryRegistration>>& owners) {
    std::lock_guard lock(coordinator->mutex);
    for (const auto& owner : owners) {
        if (owner->calls)
            --owner->calls;
    }
    coordinator->changed.notify_all();
}

void unregister_directory_owner(const std::shared_ptr<PrefixDirectoryCoordinator>& coordinator,
                                const std::shared_ptr<PrefixDirectoryRegistration>& registration) {
    std::unique_lock lock(coordinator->mutex);
    registration->active = false;
    coordinator->changed.wait(lock, [&] { return registration->calls == 0; });
    coordinator->owners.erase(std::remove_if(coordinator->owners.begin(), coordinator->owners.end(),
                                             [&](const auto& owner) {
                                                 auto found = owner.lock();
                                                 return !found || found == registration;
                                             }),
                              coordinator->owners.end());
}

struct RawPrefixHeader {
    BlockHash compatibility{}, hash{}, parent{}, payload_hash{};
    std::uint32_t block_size = 0, token_count = 0;
    std::uint64_t payload_bytes = 0;
};

bool read_raw_header(std::istream& input, RawPrefixHeader& header) {
    std::array<std::uint8_t, 8> magic{};
    input.read(reinterpret_cast<char*>(magic.data()), static_cast<std::streamsize>(magic.size()));
    if (!input || magic != kMagic)
        return false;
    input.read(reinterpret_cast<char*>(header.compatibility.data()), 32);
    input.read(reinterpret_cast<char*>(header.hash.data()), 32);
    input.read(reinterpret_cast<char*>(header.parent.data()), 32);
    if (!input || !read_little_endian(input, header.block_size) || !read_little_endian(input, header.token_count) ||
        !read_little_endian(input, header.payload_bytes))
        return false;
    input.read(reinterpret_cast<char*>(header.payload_hash.data()), 32);
    return static_cast<bool>(input);
}

constexpr std::size_t kTextHeaderBytes = 108;

bool hex_digest(std::string_view value) {
    return value.size() == 64 &&
           std::all_of(value.begin(), value.end(), [](unsigned char c) { return std::isxdigit(c) != 0; });
}

struct RawTextRecord {
    std::vector<std::int64_t> tokens;
    std::uintmax_t bytes = 0;
    bool valid = false;
};

RawTextRecord read_text_record(const std::filesystem::path& block, std::string_view space, std::string_view digest,
                               bool include_tokens) {
    RawTextRecord result;
    auto side = tyloi::native_path(block);
    side += ".tokens";
    std::ifstream input(side, std::ios::binary);
    if (!input)
        return result;
    std::string header(kTextHeaderBytes, '\0');
    input.read(header.data(), static_cast<std::streamsize>(header.size()));
    if (static_cast<std::size_t>(input.gcount()) != header.size())
        return result;
    std::error_code error;
    const auto total = std::filesystem::file_size(side, error);
    if (error || total < kTextHeaderBytes || total > (64u << 20) || std::memcmp(header.data(), "MFQTXT\0\0", 8) != 0 ||
        hex(reinterpret_cast<const std::uint8_t*>(header.data()) + 8, 32) != space ||
        hex(reinterpret_cast<const std::uint8_t*>(header.data()) + 40, 32) != digest)
        return result;
    std::uint32_t count = 0;
    std::memcpy(&count, header.data() + 72, sizeof(count));
    if (!count || count > 65536 || total != kTextHeaderBytes + std::uintmax_t(count) * 8)
        return result;
    result.bytes = total;
    result.valid = true;
    if (!include_tokens)
        return result;
    std::string payload(std::size_t(count) * 8, '\0');
    input.read(payload.data(), static_cast<std::streamsize>(payload.size()));
    if (static_cast<std::size_t>(input.gcount()) != payload.size()) {
        result.tokens.clear();
        return result;
    }
    const auto checksum = sha256(payload.data(), payload.size());
    if (std::memcmp(checksum.data(), header.data() + 76, 32) != 0) {
        result.tokens.clear();
        return result;
    }
    result.tokens.resize(count);
    for (std::uint32_t index = 0; index < count; ++index) {
        std::uint64_t value = 0;
        std::memcpy(&value, payload.data() + std::size_t(index) * 8, sizeof(value));
        if (value > 0xffffffffull) {
            result.tokens.clear();
            return result;
        }
        result.tokens[index] = static_cast<std::int64_t>(value);
    }
    return result;
}

PrefixIdentity read_identity(const std::filesystem::path& directory, std::string_view space) {
    PrefixIdentity result;
    if (!hex_digest(space))
        return result;
    const auto physical_directory = tyloi::native_path(directory);
    std::ifstream input(physical_directory / std::string(space) / "identity.txt", std::ios::binary);
    if (!input)
        return result;
    std::string text(32768, '\0');
    input.read(text.data(), static_cast<std::streamsize>(text.size()));
    const auto count = input.gcount();
    if (input.bad() || input.peek() != std::char_traits<char>::eof())
        return result;
    text.resize(static_cast<std::size_t>(count));
    std::istringstream lines(text);
    std::string line;
    if (!std::getline(lines, line) || line != "mfq-cache-identity")
        return result;
    if (!std::getline(lines, line) || line != "namespace=" + std::string(space))
        return result;
    while (std::getline(lines, line)) {
        const auto split = line.find('=');
        if (split == std::string::npos)
            continue;
        const auto key = line.substr(0, split), value = line.substr(split + 1);
        if (key == "codec" || key == "architecture") {
            auto* target = key == "codec" ? &result.codec : &result.architecture;
            *target = value.substr(0, 256);
        } else if (key == "context" && !value.empty() &&
                   std::all_of(value.begin(), value.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
            try {
                result.context_size = std::stoll(value);
            } catch (const std::exception&) {
            }
        } else if (key == "model_path") {
            result.model_path = value;
        } else if ((key == "shard" || key == "source") && value.rfind("0:", 0) == 0) {
            const auto last = value.rfind(':');
            const auto name = value.substr(2, last == std::string::npos ? std::string::npos : last - 2);
            const auto separator = name.rfind(':');
            result.model_name = name.substr(0, separator == std::string::npos ? std::string::npos : separator);
        }
    }
    return result;
}

struct ScannedPrefixBlock {
    PrefixBlockInfo info;
    std::filesystem::path path;
    RawPrefixHeader header;
    std::vector<std::int64_t> text_tokens;
};

bool prefix_block_path(const std::filesystem::path& path, std::string_view bucket) {
    const auto extension = path.extension();
    if (extension != ".tqkv" && extension != ".mfqkv")
        return false;
    const auto digest = path.stem().string();
    if (!hex_digest(digest) || bucket != std::string_view(digest).substr(0, 2))
        return false;
    std::error_code error;
    return std::filesystem::is_regular_file(std::filesystem::symlink_status(path, error)) && !error;
}

template <class Visit> void visit_prefix_blocks(const std::filesystem::path& space, Visit visit) {
    std::error_code error;
    const auto status = std::filesystem::symlink_status(space, error);
    if (error == std::errc::no_such_file_or_directory)
        return;
    if (error)
        throw std::filesystem::filesystem_error("inspect prefix cache namespace", space, error);
    if (!std::filesystem::is_directory(status))
        return;
    for (const auto& bucket : std::filesystem::directory_iterator(space)) {
        const auto bucket_name = bucket.path().filename().string();
        if (bucket_name.size() != 2 ||
            !std::all_of(bucket_name.begin(), bucket_name.end(),
                         [](unsigned char c) { return std::isxdigit(c) != 0; }) ||
            bucket.is_symlink() || !bucket.is_directory())
            continue;
        for (const auto& entry : std::filesystem::directory_iterator(bucket.path()))
            visit(entry.path(), bucket_name);
    }
}

std::optional<ScannedPrefixBlock> inspect_block(const std::filesystem::path& path, std::string_view space,
                                                std::string_view bucket, bool include_tokens) {
    const auto physical_path = tyloi::native_path(path);
    if (!prefix_block_path(physical_path, bucket))
        return {};
    std::error_code error;
    std::ifstream input(physical_path, std::ios::binary);
    RawPrefixHeader header;
    if (!input || !read_raw_header(input, header))
        return {};
    const auto total = std::filesystem::file_size(physical_path, error);
    const auto digest = block_hash_hex(header.hash);
    if (error || block_hash_hex(header.compatibility) != space || physical_path.stem().string() != digest ||
        !header.block_size || header.block_size > 65536 || !header.token_count ||
        header.token_count > header.block_size ||
        header.payload_bytes > std::numeric_limits<std::uintmax_t>::max() - kHeaderBytes ||
        total != kHeaderBytes + header.payload_bytes)
        return {};
    ScannedPrefixBlock result;
    result.path = physical_path;
    result.header = header;
    auto& info = result.info;
    info.space = space;
    info.digest = digest;
    info.parent = block_hash_hex(header.parent);
    info.tokens = header.token_count;
    info.block_size = header.block_size;
    info.payload = header.payload_bytes;
    info.bytes = total;
    info.modified = file_seconds(physical_path, error);
    auto text = read_text_record(physical_path, space, digest, include_tokens);
    info.text_saved = text.valid;
    info.text_bytes = text.bytes;
    result.text_tokens = std::move(text.tokens);
    return result;
}

bool compatible_legacy_prefix(const PrefixBlockStoreConfig& config, const std::filesystem::path& current) {
    if (!config.legacy_namespace || config.model_path.empty())
        return false;
    std::error_code error;
    if (std::filesystem::exists(current / "identity.txt", error) || error)
        return false;
    const auto space = block_hash_hex(*config.legacy_namespace);
    const auto old = read_identity(config.cache_dir, space);
    if (!old.model_path || old.model_path->empty() ||
        canonical_directory(tyloi::path_from_utf8(*old.model_path)) != canonical_directory(config.model_path))
        return false;
    // Older identities lack the page size. Check an actual page before allowing
    // recovery to treat a different page layout as a corrupt cache.
    const auto directory = tyloi::native_path(config.cache_dir) / space;
    if (!std::filesystem::is_directory(std::filesystem::symlink_status(directory, error)))
        return false;
    for (std::filesystem::recursive_directory_iterator
             it(directory, std::filesystem::directory_options::skip_permission_denied, error),
         end;
         it != end && !error; it.increment(error)) {
        const auto& path = it->path();
        if (path.extension() != ".mfqkv" && path.extension() != ".tqkv")
            continue;
        std::error_code entry_error;
        if (!std::filesystem::is_regular_file(it->symlink_status(entry_error)))
            continue;
        std::ifstream input(path, std::ios::binary);
        RawPrefixHeader header;
        if (input && read_raw_header(input, header) && header.compatibility == *config.legacy_namespace)
            return header.block_size == config.block_size_tokens;
    }
    return false;
}

bool prefix_temporary(std::string_view name) {
    auto digits = [](std::string_view value) {
        return !value.empty() && value.find_first_not_of("0123456789") == std::string_view::npos;
    };
    constexpr std::string_view page = ".mfqkv.tmp.", identity = ".identity.tmp.", text = ".mfqkv.tokens.tmp.";
    if (name.substr(0, page.size()) == page) {
        const auto suffix = name.substr(page.size());
        const auto split = suffix.find('.');
        return split != std::string_view::npos && digits(suffix.substr(0, split)) && digits(suffix.substr(split + 1));
    }
    if (name.substr(0, identity.size()) == identity)
        return digits(name.substr(identity.size()));
    return name.size() > 64 + text.size() && hex_digest(name.substr(0, 64)) && name.substr(64, text.size()) == text &&
           digits(name.substr(64 + text.size()));
}

std::vector<ScannedPrefixBlock> scan_directory(const std::filesystem::path& directory) {
    std::vector<ScannedPrefixBlock> result;
    const auto physical_directory = tyloi::native_path(directory);
    std::error_code ignored;
    if (!std::filesystem::is_directory(physical_directory, ignored)) {
        if (ignored && ignored != std::errc::no_such_file_or_directory)
            throw std::filesystem::filesystem_error("inspect prefix cache directory", directory, ignored);
        return result;
    }
    for (const auto& space : std::filesystem::directory_iterator(physical_directory)) {
        const auto namespace_name = space.path().filename().string();
        if (!hex_digest(namespace_name))
            continue;
        visit_prefix_blocks(space.path(), [&](const auto& path, const auto& bucket) {
            if (auto block = inspect_block(path, namespace_name, bucket, false))
                result.push_back(std::move(*block));
        });
    }
    return result;
}

} // namespace

BlockHash sha256(const void* data, std::size_t size) {
    Sha256State state;
    state.update(data, size);
    return state.finish();
}

BlockHash sha256(std::string_view value) { return sha256(value.data(), value.size()); }

std::string block_hash_hex(const BlockHash& hash) { return hex(hash.data(), hash.size()); }

BlockHash prefix_block_hash(const BlockHash& compatibility_hash, std::size_t block_size_tokens, const BlockHash& parent,
                            const std::int64_t* token_ids, std::size_t token_count, std::string_view extra_key) {
    if (token_ids == nullptr || token_count == 0 || token_count > block_size_tokens) {
        throw std::invalid_argument("invalid paged prefix token block");
    }
    Sha256State state;
    state.update(kHashDomain.data(), kHashDomain.size());
    state.update(compatibility_hash.data(), compatibility_hash.size());
    state.update(parent.data(), parent.size());
    hash_little_endian<std::uint64_t>(state, extra_key.size());
    state.update(extra_key.data(), extra_key.size());
    hash_little_endian<std::uint64_t>(state, token_count);
    for (std::size_t index = 0; index < token_count; ++index) {
        hash_little_endian<std::int64_t>(state, token_ids[index]);
    }
    return state.finish();
}

class PrefixBlockStore::Implementation {
  private:
    struct ReadLeaseMemo {
        std::weak_ptr<const PagedPrefixReadLease> lease;
        std::filesystem::file_time_type stamp{};
    };
    struct DiskEntry {
        std::filesystem::path path;
        BlockHash parent{};
        std::uint32_t token_count = 0;
        std::uint64_t payload_bytes = 0;
        std::uint64_t file_bytes = 0;
        std::uint64_t last_used = 0;
        std::size_t pins = 0;
        // Only a weak verified lease: retain neither payload RAM nor an idle
        // file handle. Replacing/reindexing an entry creates a new identity.
        std::shared_ptr<ReadLeaseMemo> reader = std::make_shared<ReadLeaseMemo>();
    };

    struct HotEntry {
        std::shared_ptr<const std::vector<std::uint8_t>> payload;
        std::uint64_t last_used = 0;
    };

    struct WriteRequest {
        BlockHash hash{};
        BlockHash parent{};
        std::uint32_t token_count = 0;
        std::shared_ptr<const std::vector<std::uint8_t>> payload;
        std::uint64_t epoch = 0;
        bool replace_existing = false;
        std::vector<std::int64_t> tokens;
        std::uint64_t retry_limit = 0;
    };

    using ParsedHeader = RawPrefixHeader;

    enum class LoadSource {
        Hot,
        Pending,
        Disk,
    };

    struct LoadRequest {
        BlockHash hash{};
        LoadSource source = LoadSource::Disk;
        PagedPrefixPayload payload;
        std::filesystem::path path;
    };

  public:
    explicit Implementation(PrefixBlockStoreConfig config)
        : config_(std::move(config)), compatibility_hash_(sha256(config_.compatibility_key)) {
        if (config_.cache_dir.empty()) {
            throw std::invalid_argument("paged prefix cache directory is empty");
        }
        if (config_.compatibility_key.empty()) {
            throw std::invalid_argument("paged prefix compatibility key is empty");
        }
        if (config_.block_size_tokens == 0 ||
            config_.block_size_tokens > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
            throw std::invalid_argument("invalid paged prefix block size");
        }
        if (config_.max_pending_writes == 0) {
            config_.max_pending_writes = 1;
        }
        if (config_.max_parallel_reads == 0) {
            config_.max_parallel_reads = 1;
        }
        directory_ = directory_coordinator(config_.cache_dir);
        const auto scan_lease = acquire_directory_read(directory_);
        namespace_dir_ = tyloi::native_path(config_.cache_dir) / block_hash_hex(compatibility_hash_);
        if (compatible_legacy_prefix(config_, namespace_dir_)) {
            compatibility_hash_ = *config_.legacy_namespace;
            namespace_dir_ = tyloi::native_path(config_.cache_dir) / block_hash_hex(compatibility_hash_);
        }
        if (config_.max_disk_bytes) {
            std::unique_lock lock(mutex_);
            scan(lock);
            enforce_disk_budget_locked();
            write_identity();
        }
        registration_ = std::make_shared<PrefixDirectoryRegistration>();
        registration_->publish = [this](const std::optional<std::string>& space) { publish_reclaim(space); };
        {
            std::lock_guard lock(directory_->mutex);
            directory_->owners.push_back(registration_);
        }
        worker_ = std::thread([this] { writer_loop(); });
    }

    ~Implementation() {
        if (config_.spill_hot_on_eviction)
            trim_hot(0);
        flush();
        if (registration_)
            unregister_directory_owner(directory_, registration_);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        work_available_.notify_all();
        if (worker_.joinable())
            worker_.join();
    }

    std::size_t block_size_tokens() const noexcept { return config_.block_size_tokens; }

    const BlockHash& compatibility_hash() const noexcept { return compatibility_hash_; }

    void touch_hot_prefix(const std::int64_t* tokens, std::size_t size, std::string_view extra_key) {
        // Partial checkpoint pages are siblings of the full page that follows.
        // Refresh the exact path without loading, pinning or counting a hit.
        BlockHash parent{};
        while (size) {
            const auto count = std::min(size, config_.block_size_tokens);
            const auto hash =
                prefix_block_hash(compatibility_hash_, config_.block_size_tokens, parent, tokens, count, extra_key);
            std::lock_guard<std::mutex> lock(mutex_);
            if (auto it = hot_.find(hash); it != hot_.end())
                it->second.last_used = ++clock_;
            else if (!disk_.count(hash) && !pending_.count(hash))
                break;
            parent = hash;
            tokens += count;
            size -= count;
        }
    }

    bool contains(const BlockHash& hash, const BlockHash& parent, std::size_t token_count) {
        const auto directory_lease = acquire_directory_read(directory_);
        std::lock_guard<std::mutex> lock(mutex_);
        auto disk = disk_.find(hash);
        if (disk != disk_.end() && (disk->second.parent != parent || disk->second.token_count != token_count)) {
            erase_corrupt_locked(hash);
        }
        if (auto hot = hot_.find(hash); hot != hot_.end()) {
            // An append reuses full pages without reading their payloads.
            // A matching partial tail may be discarded when the page grows.
            if (token_count == config_.block_size_tokens)
                hot->second.last_used = ++clock_;
            return true;
        }
        return disk_.count(hash) != 0 || pending_.count(hash) != 0;
    }

    std::vector<std::size_t> tail_lengths(const BlockHash& parent, std::size_t maximum) const {
        std::vector<std::size_t> result;
        std::lock_guard<std::mutex> lock(mutex_);
        const auto found = tail_lengths_.find(parent);
        if (found != tail_lengths_.end()) {
            for (auto it = found->second.rbegin(); it != found->second.rend(); ++it) {
                if (it->first <= maximum)
                    result.push_back(it->first);
            }
        }
        return result;
    }

    BlockHash store(const BlockHash& hash, const BlockHash& parent, const std::int64_t* token_ids,
                    std::size_t token_count, std::shared_ptr<const std::vector<std::uint8_t>> payload,
                    std::string_view extra_key, bool replace_existing) {
        if (!payload) {
            throw std::invalid_argument("paged prefix payload is null");
        }
        if (!token_ids || !token_count || token_count > config_.block_size_tokens) {
            throw std::invalid_argument("invalid paged prefix token block");
        }
        std::shared_ptr<const void> directory_lease;
        bool write_inline = false;
        std::uint64_t write_epoch = 0;
        const auto payload_bytes = static_cast<std::uint64_t>(payload->size());
        const auto allocation = static_cast<std::uint64_t>(payload->capacity());
        {
            std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
            directory_lease = await_directory_read(lock, [this, &hash, replace_existing] {
                return !clearing_ && (!replace_existing || pending_.count(hash) == 0);
            });
            if (!replace_existing && (disk_.count(hash) != 0 || pending_.count(hash) != 0)) {
                ++metrics_.deduplicated_writes;
                return hash;
            }
            schedule_tail_cleanup_locked(hash, parent, token_ids, token_count, extra_key);
            if (config_.spill_hot_on_eviction && payload->capacity() <= config_.max_hot_bytes &&
                config_.max_hot_bytes) {
                if (!replace_existing && hot_.count(hash)) {
                    hot_.at(hash).last_used = ++clock_;
                    ++metrics_.deduplicated_writes;
                    return hash;
                }
                deferred_[hash] = WriteRequest{hash,
                                               parent,
                                               static_cast<std::uint32_t>(token_count),
                                               payload,
                                               cache_epoch_,
                                               replace_existing,
                                               std::vector<std::int64_t>(token_ids, token_ids + token_count)};
                put_hot_locked(hash, std::move(payload));
                remember_tail_locked(hash, parent, token_count);
                prune_tail_cleanup_locked();
                trim_for_ram_pressure_locked();
                const bool drain =
                    pending_capacity_ > config_.max_pending_bytes || writes_.size() >= config_.max_pending_writes;
                lock.unlock();
                if (drain) {
                    directory_lease.reset();
                    flush();
                }
                return hash;
            }
            deferred_.erase(hash);
            if (config_.max_disk_bytes == 0) {
                if (!replace_existing && hot_.count(hash) != 0) {
                    ++metrics_.deduplicated_writes;
                    return hash;
                }
                put_hot_locked(hash, std::move(payload));
                if (hot_.count(hash) != 0)
                    remember_tail_locked(hash, parent, token_count);
                prune_tail_cleanup_locked();
                sync_metrics_locked();
                return hash;
            }
            const auto pending_files = static_cast<std::uint64_t>(pending_.size()) + 1;
            const auto pending_headers = pending_files > std::numeric_limits<std::uint64_t>::max() / kHeaderBytes
                                             ? std::numeric_limits<std::uint64_t>::max()
                                             : pending_files * kHeaderBytes;
            const auto pending_payloads =
                pending_write_bytes_ > std::numeric_limits<std::uint64_t>::max() - payload_bytes
                    ? std::numeric_limits<std::uint64_t>::max()
                    : pending_write_bytes_ + payload_bytes;
            const auto reserved_bytes = pending_payloads > std::numeric_limits<std::uint64_t>::max() - pending_headers
                                            ? std::numeric_limits<std::uint64_t>::max()
                                            : pending_payloads + pending_headers;
            enforce_disk_budget_locked(reserved_bytes);
            put_hot_locked(hash, payload);
            write_epoch = cache_epoch_;
            const bool pending_bytes_full = config_.max_pending_bytes == 0 || allocation > config_.max_pending_bytes ||
                                            pending_capacity_ > config_.max_pending_bytes - allocation;
            if (writes_.size() >= config_.max_pending_writes || pending_bytes_full) {
                write_inline = true;
                pending_[hash] = payload;
            } else {
                enqueue_write_locked(WriteRequest{
                    hash,
                    parent,
                    static_cast<std::uint32_t>(token_count),
                    std::move(payload),
                    write_epoch,
                    replace_existing,
                    std::vector<std::int64_t>(token_ids, token_ids + token_count),
                });
                pending_[hash] = writes_.back().payload;
            }
            pending_write_bytes_ += payload_bytes;
            pending_capacity_ += allocation;
            remember_tail_locked(hash, parent, token_count);
            if (write_inline)
                ++active_writes_;
            sync_metrics_locked();
        }
        if (write_inline) {
            const WriteRequest request{
                hash,
                parent,
                static_cast<std::uint32_t>(token_count),
                std::move(payload),
                write_epoch,
                replace_existing,
                std::vector<std::int64_t>(token_ids, token_ids + token_count),
            };
            bool success = false;
            try {
                success = write_file(request);
            } catch (...) {
                success = false;
            }
            finish_write(request, success);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                --active_writes_;
                writes_finished_.notify_all();
            }
        } else {
            work_available_.notify_one();
        }
        return hash;
    }

    std::optional<std::vector<std::uint8_t>> load(const BlockHash& hash) {
        const auto payloads = load_prefix({hash});
        if (payloads.empty())
            return std::nullopt;
        return *payloads.front();
    }

    std::shared_ptr<const PagedPrefixReadLease> borrow(const BlockHash& hash) {
        std::shared_ptr<PrefixFileLease> file;
        std::shared_ptr<ReadLeaseMemo> memo;
        std::filesystem::file_time_type stamp{};
        {
            std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
            const auto operation_lease = await_directory_read(lock, [&] { return pending_.count(hash) == 0; });
            // A deferred RAM replacement supersedes the old SSD file even
            // before it is persisted. Callers must load that current RAM
            // version; lending the old file can lose a new exact/MTP state.
            if (deferred_.count(hash))
                return {};
            const auto found = disk_.find(hash);
            if (found == disk_.end())
                return {};
            std::error_code error;
            stamp = std::filesystem::last_write_time(found->second.path, error);
            if (error)
                return {};
            if (auto retained = found->second.reader->lease.lock(); retained && found->second.reader->stamp == stamp) {
                found->second.last_used = ++clock_;
                return retained;
            }
            // A changed file must pass its checksum again. A verifier already
            // in flight keeps its own memo and cannot publish into this one.
            if (found->second.reader->stamp != stamp) {
                found->second.reader = std::make_shared<ReadLeaseMemo>();
                found->second.reader->stamp = stamp;
            }
            memo = found->second.reader;
            try {
                retain_directory_file_read(operation_lease);
                file = std::make_shared<PrefixFileLease>(found->second.path, operation_lease);
            } catch (...) {
                return {};
            }
            found->second.last_used = ++clock_;
        }
        try {
            std::string bytes(std::size_t(kHeaderBytes), '\0');
            file->read(0, bytes.data(), bytes.size());
            std::istringstream input(bytes, std::ios::in | std::ios::binary);
            ParsedHeader header;
            if (!read_header(input, header) || header.hash != hash ||
                header.payload_bytes > std::numeric_limits<std::size_t>::max() || file->size() < kHeaderBytes ||
                header.payload_bytes != file->size() - kHeaderBytes)
                return {};
            Sha256State checksum;
            std::array<std::uint8_t, 64 * 1024> buffer;
            for (std::uint64_t at = 0; at < header.payload_bytes;) {
                const auto count = std::size_t(std::min<std::uint64_t>(buffer.size(), header.payload_bytes - at));
                file->read(kHeaderBytes + at, buffer.data(), count);
                checksum.update(buffer.data(), count);
                at += count;
            }
            if (checksum.finish() != header.payload_hash)
                return {};
            auto result = std::make_shared<PagedPrefixReadLease>();
            result->payload_bytes = std::size_t(header.payload_bytes);
            result->file_reader = file->reader();
            result->file_offset = kHeaderBytes;
            result->read_range = [file, size = result->payload_bytes](std::size_t offset, std::size_t count) {
                if (offset > size || count > size - offset)
                    throw std::out_of_range("borrowed SSD prefix payload range");
                std::vector<std::uint8_t> bytes(count);
                file->read(kHeaderBytes + offset, bytes.data(), count);
                return bytes;
            };
            result->read_range_into =
                [file, size = result->payload_bytes](std::size_t offset, std::uint8_t* destination, std::size_t count) {
                    if (offset > size || count > size - offset)
                        throw std::out_of_range("borrowed SSD prefix payload range");
                    if (count && !destination)
                        throw std::invalid_argument("borrowed SSD prefix destination is null");
                    if (count)
                        file->read(kHeaderBytes + offset, destination, count);
                };
            result->read_ranges_into = [file, size = result->payload_bytes](const std::vector<tyloi::ReadSpan>& spans) {
                std::vector<tyloi::ReadSpan> absolute;
                absolute.reserve(spans.size());
                for (const auto& span : spans) {
                    if (span.offset > size || span.size > size - span.offset)
                        throw std::out_of_range("borrowed SSD prefix payload range");
                    if (span.size && !span.destination)
                        throw std::invalid_argument("borrowed SSD prefix destination is null");
                    absolute.push_back({kHeaderBytes + span.offset, span.destination, span.size});
                }
                if (spans.size() > 1)
                    if (const auto* option = std::getenv("TYLOINFER_TRACE_KERNEL_DISPATCH");
                        option && option[0] == '1') {
                        static std::atomic<bool> reported{false};
                        if (!reported.exchange(true, std::memory_order_relaxed))
                            std::fprintf(stderr,
                                         "prefix_random_read_batch actual_match=1 ranges=%zu exact_ranges=1 "
                                         "native_file_queue=1\n",
                                         spans.size());
                    }
                file->read_batch(absolute);
            };
            {
                std::lock_guard<std::mutex> lock(mutex_);
                const auto found = disk_.find(hash);
                if (found != disk_.end() && found->second.reader == memo) {
                    if (auto retained = memo->lease.lock())
                        return retained;
                    memo->stamp = stamp;
                    memo->lease = result;
                }
            }
            return result;
        } catch (...) {
            return {};
        }
    }

    std::vector<std::shared_ptr<const PagedPrefixReadLease>> borrow_prefix(const std::vector<BlockHash>& blocks) {
        std::vector<std::shared_ptr<const PagedPrefixReadLease>> result(blocks.size());
        std::size_t count = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (config_.max_disk_bytes == 0 || blocks.empty())
                return result;
            count = std::min(blocks.size(), config_.max_parallel_reads);
        }
        if (count == 1) {
            for (std::size_t i = 0; i < blocks.size(); ++i)
                result[i] = borrow(blocks[i]);
            return result;
        }
        std::atomic<std::size_t> next{0};
        std::mutex errors;
        std::exception_ptr failure;
        std::vector<std::thread> workers;
        struct Join {
            std::vector<std::thread>& workers;
            ~Join() {
                for (auto& worker : workers)
                    if (worker.joinable())
                        worker.join();
            }
        } join{workers};
        workers.reserve(count);
        for (std::size_t n = 0; n < count; ++n)
            workers.emplace_back([&] {
                for (auto i = next.fetch_add(1); i < blocks.size(); i = next.fetch_add(1))
                    try {
                        result[i] = borrow(blocks[i]);
                    } catch (...) {
                        std::lock_guard<std::mutex> lock(errors);
                        if (!failure)
                            failure = std::current_exception();
                    }
            });
        for (auto& worker : workers)
            worker.join();
        if (failure)
            std::rethrow_exception(failure);
        return result;
    }

    void record_borrow_hits(std::size_t count) {
        std::lock_guard<std::mutex> lock(mutex_);
        metrics_.disk_hits += count;
    }

    std::vector<PagedPrefixPayload> load_prefix(const std::vector<BlockHash>& hashes) {
        const auto directory_lease = acquire_directory_read(directory_);
        std::vector<LoadRequest> requests;
        requests.reserve(hashes.size());
        std::uint64_t load_epoch = 0;
        std::size_t payload_bytes = 0;
        try {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                load_epoch = cache_epoch_;
                for (const auto& hash : hashes) {
                    const auto hot = hot_.find(hash);
                    if (hot != hot_.end()) {
                        payload_bytes += hot->second.payload->size();
                        requests.push_back(LoadRequest{
                            hash,
                            LoadSource::Hot,
                            hot->second.payload,
                            {},
                        });
                        continue;
                    }
                    const auto queued = pending_.find(hash);
                    if (queued != pending_.end()) {
                        payload_bytes += queued->second->size();
                        requests.push_back(LoadRequest{
                            hash,
                            LoadSource::Pending,
                            queued->second,
                            {},
                        });
                        continue;
                    }
                    const auto found = disk_.find(hash);
                    if (found == disk_.end())
                        break;
                    payload_bytes += found->second.payload_bytes;
                    requests.push_back(LoadRequest{
                        hash,
                        LoadSource::Disk,
                        {},
                        found->second.path,
                    });
                    // Keep the durable copy alive after releasing mutex_: an
                    // overlapping write can enforce the SSD budget while
                    // these payloads are being read.
                    ++found->second.pins;
                }
            }

            if (config_.reserve_memory)
                config_.reserve_memory(payload_bytes);

            std::vector<std::optional<std::vector<std::uint8_t>>> cold_payloads(requests.size());
            std::vector<std::size_t> cold_indices;
            cold_indices.reserve(requests.size());
            for (std::size_t index = 0; index < requests.size(); ++index) {
                if (requests[index].source == LoadSource::Disk) {
                    cold_indices.push_back(index);
                }
            }

            const auto read_cold = [&](std::size_t cold_index) {
                const auto request_index = cold_indices[cold_index];
                const auto& request = requests[request_index];
                cold_payloads[request_index] = read_payload(request.path, request.hash);
            };
            if (cold_indices.size() == 1 || config_.max_parallel_reads == 1) {
                for (std::size_t index = 0; index < cold_indices.size(); ++index) {
                    read_cold(index);
                }
            } else if (!cold_indices.empty()) {
                const auto worker_count = std::min(cold_indices.size(), config_.max_parallel_reads);
                std::atomic<std::size_t> next{0};
                std::mutex error_mutex;
                std::exception_ptr first_error;
                std::vector<std::thread> readers;
                readers.reserve(worker_count);
                for (std::size_t worker = 0; worker < worker_count; ++worker) {
                    readers.emplace_back([&] {
                        while (true) {
                            const auto index = next.fetch_add(1);
                            if (index >= cold_indices.size())
                                break;
                            try {
                                read_cold(index);
                            } catch (...) {
                                std::lock_guard<std::mutex> lock(error_mutex);
                                if (!first_error) {
                                    first_error = std::current_exception();
                                }
                            }
                        }
                    });
                }
                for (auto& reader : readers)
                    reader.join();
                if (first_error)
                    std::rethrow_exception(first_error);
            }

            std::vector<PagedPrefixPayload> result;
            result.reserve(requests.size());
            std::lock_guard<std::mutex> lock(mutex_);
            if (load_epoch != cache_epoch_) {
                // clear() removed every entry carrying this load's leases.
                // A same-hash entry recreated in the new epoch must not be
                // charged for an older read.
                return result;
            }
            for (std::size_t index = 0; index < requests.size(); ++index) {
                auto& request = requests[index];
                if (request.source == LoadSource::Disk) {
                    if (!cold_payloads[index]) {
                        std::error_code error;
                        if (!std::filesystem::exists(request.path, error) && !error) {
                            const auto stale = disk_.find(request.hash);
                            if (stale != disk_.end()) {
                                disk_bytes_ -= stale->second.file_bytes;
                                disk_.erase(stale);
                                forget_tail_if_unused_locked(request.hash);
                                ++metrics_.evictions;
                            }
                        } else
                            erase_corrupt_locked(request.hash);
                        break;
                    }
                    request.payload =
                        std::make_shared<const std::vector<std::uint8_t>>(std::move(*cold_payloads[index]));
                    put_hot_locked(request.hash, request.payload);
                    const auto found = disk_.find(request.hash);
                    if (found != disk_.end()) {
                        found->second.last_used = ++clock_;
                    }
                    ++metrics_.disk_hits;
                } else {
                    if (request.source == LoadSource::Hot) {
                        const auto hot = hot_.find(request.hash);
                        if (hot != hot_.end()) {
                            hot->second.last_used = ++clock_;
                        }
                    }
                    ++metrics_.hot_hits;
                }
                const auto durable = disk_.find(request.hash);
                if (durable != disk_.end()) {
                    std::error_code error;
                    std::filesystem::last_write_time(durable->second.path,
                                                     std::filesystem::file_time_type::clock::now(), error);
                }
                result.push_back(std::move(request.payload));
            }
            release_disk_read_pins_locked(requests);
            return result;
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (load_epoch == cache_epoch_) {
                release_disk_read_pins_locked(requests);
            }
            throw;
        }
    }

    bool invalidate(const BlockHash& hash) {
        std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
        const auto directory_lease = await_directory_read(lock, [this, &hash] { return pending_.count(hash) == 0; });
        return erase_corrupt_locked(hash);
    }

    void pin(const std::vector<BlockHash>& blocks) {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& block : blocks) {
            ++pins_[block];
            auto found = disk_.find(block);
            if (found != disk_.end())
                ++found->second.pins;
        }
    }

    void unpin(const std::vector<BlockHash>& blocks) {
        const auto directory_lease = acquire_directory_read(directory_);
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& block : blocks) {
            auto pinned = pins_.find(block);
            if (pinned != pins_.end()) {
                if (--pinned->second == 0)
                    pins_.erase(pinned);
            }
            auto found = disk_.find(block);
            if (found != disk_.end() && found->second.pins > 0) {
                --found->second.pins;
            }
        }
        enforce_disk_budget_locked();
    }

    std::uint64_t reserve_ram(std::uint64_t allocation_bytes) {
        if (!config_.available_ram_bytes)
            return 0;
        const auto available = config_.available_ram_bytes();
        const auto reserve = config_.min_free_ram_bytes;
        const auto free = available > reserve ? available - reserve : 0;
        if (free >= allocation_bytes)
            return 0;
        const auto shortage = allocation_bytes - free;
        std::uint64_t target;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            target = hot_bytes_ > shortage ? hot_bytes_ - shortage : 0;
        }
        return trim_hot(target);
    }

    std::uint64_t trim_hot(std::uint64_t target_bytes) {
        auto directory_lease = acquire_directory_read(directory_);
        std::unique_lock<std::mutex> lock(mutex_);
        const auto before = hot_bytes_;
        const auto released = trim_hot_locked(target_bytes);
        sync_metrics_locked();
        lock.unlock();
        if (!config_.spill_hot_on_eviction)
            return released;
        directory_lease.reset();
        flush();
        lock.lock();
        return before > hot_bytes_ ? before - hot_bytes_ : 0;
    }

    std::uint64_t set_hot_limit(std::uint64_t max_bytes) {
        auto directory_lease = acquire_directory_read(directory_);
        std::unique_lock<std::mutex> lock(mutex_);
        config_.max_hot_bytes = max_bytes;
        metrics_.hot_pressure_bytes = 0;
        const auto before = hot_bytes_;
        // A failed explicit resize may keep the previous pages for a retry.
        const auto released = trim_hot_locked(max_bytes, before);
        sync_metrics_locked();
        lock.unlock();
        if (!config_.spill_hot_on_eviction)
            return released;
        directory_lease.reset();
        flush();
        lock.lock();
        return before > hot_bytes_ ? before - hot_bytes_ : 0;
    }

    void flush() {
        std::unique_lock<std::mutex> lock(mutex_);
        writes_finished_.wait(lock, [this] { return writes_.empty() && active_writes_ == 0 && !disk_budget_pending_; });
    }

    std::uint64_t set_disk_limit(std::uint64_t max_bytes) {
        std::lock_guard change(disk_limit_mutex_);
        const auto directory_lease = acquire_directory_read(directory_);
        std::unique_lock lock(mutex_);
        if (config_.max_disk_bytes == max_bytes)
            return 0;
        // Starting RAM-only must not apply a zero budget to a previous SSD cache.
        // Discover those pages once, when this store first opts into disk use.
        if (!disk_open_ && max_bytes) {
            // RAM replacements can themselves be evicted while the directory is scanned.
            scan_replacements_.emplace();
            try {
                for (const auto& [hash, entry] : hot_)
                    scan_replacements_->insert(hash);
                scan(lock);
            } catch (...) {
                if (!lock.owns_lock())
                    lock.lock();
                scan_replacements_.reset();
                throw;
            }
            scan_replacements_.reset();
        }
        disk_identity_pending_ |= config_.max_disk_bytes == 0 && max_bytes > 0;
        config_.max_disk_bytes = max_bytes;
        disk_budget_pending_ = true;
        update_directory_queue_locked();
        work_available_.notify_one();
        return 0;
    }

    std::size_t refresh_disk_index() {
        std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
        const auto directory_lease =
            await_directory_read(lock, [this] { return writes_.empty() && active_writes_ == 0; });
        std::size_t removed = 0;
        for (auto entry = disk_.begin(); entry != disk_.end();) {
            std::error_code error;
            if (std::filesystem::exists(entry->second.path, error) || error) {
                ++entry;
                continue;
            }
            const auto hash = entry->first;
            disk_bytes_ -= entry->second.file_bytes;
            entry = disk_.erase(entry);
            const auto hot = hot_.find(hash);
            if (hot != hot_.end()) {
                hot_bytes_ -= hot->second.payload->capacity();
                hot_.erase(hot);
            }
            deferred_.erase(hash);
            forget_tail_if_unused_locked(hash);
            ++removed;
        }
        sync_metrics_locked();
        return removed;
    }

    std::size_t clear() {
        const auto directory_lease = acquire_directory_write(directory_, registration_.get());
        // Another live store can have committed pages absent from this index.
        std::vector<std::filesystem::path> files;
        visit_prefix_blocks(namespace_dir_, [&](const auto& path, const auto& bucket) {
            if (prefix_block_path(path, bucket))
                files.push_back(path);
        });
        std::unique_lock<std::mutex> lock(mutex_);
        writes_finished_.wait(lock, [this] { return !clearing_; });
        if (disk_identity_pending_)
            write_identity();
        clearing_ = true;
        ++cache_epoch_;
        writes_.clear();
        disk_budget_pending_ = disk_identity_pending_ = false;
        update_directory_queue_locked();
        pending_.clear();
        pending_write_bytes_ = pending_capacity_ = 0;
        sync_metrics_locked();
        std::size_t removed = 0;
        for (const auto& path : files) {
            std::error_code error;
            if (std::filesystem::remove(path, error) && !error)
                ++removed;
            remove_text(path);
        }
        disk_.clear();
        hot_.clear();
        deferred_.clear();
        tail_cleanup_.clear();
        pins_.clear();
        tail_lengths_.clear();
        tail_metadata_.clear();
        disk_bytes_ = 0;
        hot_bytes_ = 0;
        sync_metrics_locked();
        clearing_ = false;
        lock.unlock();
        writes_finished_.notify_all();
        const auto owners = directory_owners(directory_);
        std::exception_ptr failure;
        for (const auto& owner : owners) {
            try {
                owner->publish(block_hash_hex(compatibility_hash_));
            } catch (...) {
                if (!failure)
                    failure = std::current_exception();
            }
        }
        finish_directory_owner_calls(directory_, owners);
        if (failure)
            std::rethrow_exception(failure);
        return removed;
    }

    PrefixBlockStoreMetrics metrics() const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto result = metrics_;
        result.disk_blocks = disk_.size();
        result.disk_bytes = disk_bytes_;
        result.hot_blocks = hot_.size();
        result.hot_bytes = hot_bytes_;
        result.blocks = disk_.size();
        for (const auto& [hash, entry] : hot_)
            if (!disk_.count(hash))
                ++result.blocks;
        for (const auto& [hash, entry] : pending_)
            if (!disk_.count(hash) && !hot_.count(hash))
                ++result.blocks;
        result.pending_writes = pending_.size();
        result.pending_bytes = pending_write_bytes_;
        result.deferred_writes = deferred_.size();
        result.dirty_bytes = 0;
        for (const auto& [hash, request] : deferred_)
            result.dirty_bytes += request.payload->size();
        result.pending_max_bytes = config_.max_pending_bytes;
        result.resident_bytes = hot_bytes_;
        for (const auto& [hash, payload] : pending_) {
            const auto hot = hot_.find(hash);
            if (hot == hot_.end() || hot->second.payload != payload)
                result.resident_bytes += payload->capacity();
        }
        return result;
    }

  private:
    template <class Ready>
    std::shared_ptr<const void> await_directory_read(std::unique_lock<std::mutex>& lock, Ready ready) {
        for (;;) {
            auto lease = acquire_directory_read(directory_);
            lock.lock();
            if (ready())
                return lease;
            // Clear may need to cancel the queued write this operation is
            // waiting for. Reenter the directory after the wait.
            lease.reset();
            writes_finished_.wait(lock, ready);
            lock.unlock();
        }
    }

    void update_directory_queue_locked() {
        set_directory_queue(directory_, *registration_, !writes_.empty() || disk_budget_pending_);
    }

    void enqueue_write_locked(WriteRequest request) {
        writes_.push_back(std::move(request));
        update_directory_queue_locked();
    }

    std::filesystem::path path_for(const BlockHash& hash) const {
        const auto text = block_hash_hex(hash);
        return namespace_dir_ / text.substr(0, 2) / (text + ".mfqkv");
    }

    static void remove_text(const std::filesystem::path& block) {
        auto side = tyloi::native_path(block);
        side += ".tokens";
        std::error_code error;
        std::filesystem::remove(side, error);
    }

    void write_text(const WriteRequest& request) {
        if (const auto* probe = detail::text_write_probe.load(std::memory_order_acquire))
            (*probe)();
        DiskWriteGuard space_guard(namespace_dir_, 108 + request.tokens.size() * 8, config_.min_disk_free_bytes);
        if (!space_guard.allowed())
            return;
        auto target = tyloi::native_path(path_for(request.hash));
        target += ".tokens";
        auto temporary = target;
        temporary += ".tmp." + std::to_string(monotonic_tick());
        std::vector<std::uint8_t> bytes;
        bytes.reserve(request.tokens.size() * 8);
        for (const auto token : request.tokens)
            for (std::size_t i = 0; i < 8; ++i)
                bytes.push_back(static_cast<std::uint8_t>(static_cast<std::uint64_t>(token) >> (i * 8)));
        const auto checksum = sha256(bytes.data(), bytes.size());
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output)
            return;
        output.write("MFQTXT\0\0", 8);
        output.write(reinterpret_cast<const char*>(compatibility_hash_.data()), 32);
        output.write(reinterpret_cast<const char*>(request.hash.data()), 32);
        write_little_endian(output, static_cast<std::uint32_t>(request.tokens.size()));
        output.write(reinterpret_cast<const char*>(checksum.data()), 32);
        output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        output.close();
        std::error_code error;
        if (output) {
            std::filesystem::permissions(temporary,
                                         std::filesystem::perms::owner_read | std::filesystem::perms::owner_write,
                                         std::filesystem::perm_options::replace, error);
            if (!error)
                std::filesystem::rename(temporary, target, error);
        }
        std::filesystem::remove(temporary, error);
    }

    bool read_header(std::istream& input, ParsedHeader& header) const {
        return read_raw_header(input, header) && header.compatibility == compatibility_hash_ &&
               header.block_size == config_.block_size_tokens && header.token_count > 0 &&
               header.token_count <= header.block_size &&
               header.payload_bytes <= static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max());
    }

    bool read_header(const std::filesystem::path& path, ParsedHeader& header) const {
        std::ifstream input(tyloi::native_path(path), std::ios::binary);
        return input && read_header(input, header);
    }

    std::optional<std::vector<std::uint8_t>> read_payload(const std::filesystem::path& path,
                                                          const BlockHash& expected_hash) const {
        std::ifstream input(tyloi::native_path(path), std::ios::binary);
        if (!input)
            return std::nullopt;
        ParsedHeader header;
        if (!read_header(input, header) || header.hash != expected_hash) {
            return std::nullopt;
        }
        const auto payload_start = input.tellg();
        input.seekg(0, std::ios::end);
        const auto file_end = input.tellg();
        if (payload_start != static_cast<std::streamoff>(kHeaderBytes) || file_end < 0 ||
            header.payload_bytes > std::numeric_limits<std::uint64_t>::max() - kHeaderBytes ||
            static_cast<std::uint64_t>(file_end) != kHeaderBytes + header.payload_bytes) {
            return std::nullopt;
        }
        input.seekg(payload_start);
        if (!input)
            return std::nullopt;
        std::vector<std::uint8_t> payload(static_cast<std::size_t>(header.payload_bytes));
        input.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        if (!input || sha256(payload.data(), payload.size()) != header.payload_hash) {
            return std::nullopt;
        }
        return payload;
    }

    bool write_file(const WriteRequest& request) {
        const auto final_path = path_for(request.hash);
        std::error_code error;
        std::filesystem::create_directories(final_path.parent_path(), error);
        if (error)
            return false;
        const auto space = std::filesystem::space(final_path.parent_path(), error);
        const auto bytes = static_cast<std::uint64_t>(request.payload->size());
        const auto overhead = kHeaderBytes + 108 + request.tokens.size() * 8;
        if (error || space.available < config_.min_disk_free_bytes ||
            space.available - config_.min_disk_free_bytes < overhead ||
            bytes > space.available - config_.min_disk_free_bytes - overhead) {
            std::lock_guard<std::mutex> lock(mutex_);
            ++metrics_.low_disk_space_skips;
            return false;
        }
        const auto temporary = final_path.parent_path() / (".mfqkv.tmp." + std::to_string(monotonic_tick()) + "." +
                                                           std::to_string(temp_counter_.fetch_add(1)));
        DiskWriteGuard space_guard(final_path.parent_path(), bytes + overhead, config_.min_disk_free_bytes);
        if (!space_guard.allowed())
            return false;
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output)
            return false;
        const auto payload_hash = sha256(request.payload->data(), request.payload->size());
        output.write(reinterpret_cast<const char*>(kMagic.data()), static_cast<std::streamsize>(kMagic.size()));
        output.write(reinterpret_cast<const char*>(compatibility_hash_.data()), 32);
        output.write(reinterpret_cast<const char*>(request.hash.data()), 32);
        output.write(reinterpret_cast<const char*>(request.parent.data()), 32);
        write_little_endian(output, static_cast<std::uint32_t>(config_.block_size_tokens));
        write_little_endian(output, request.token_count);
        write_little_endian(output, static_cast<std::uint64_t>(request.payload->size()));
        output.write(reinterpret_cast<const char*>(payload_hash.data()), 32);
        output.write(reinterpret_cast<const char*>(request.payload->data()),
                     static_cast<std::streamsize>(request.payload->size()));
        output.flush();
        output.close();
        if (!output) {
            std::filesystem::remove(temporary, error);
            return false;
        }
        if (!sync_regular_file(temporary)) {
            std::filesystem::remove(temporary, error);
            return false;
        }
        std::filesystem::permissions(temporary,
                                     std::filesystem::perms::owner_read | std::filesystem::perms::owner_write,
                                     std::filesystem::perm_options::replace, error);
        error.clear();
        if (!request.replace_existing) {
            // Publish immutable blocks with create-if-absent semantics. A
            // second MFQ process may already have upgraded this same token
            // block with a recurrent checkpoint, which a plain POSIX rename
            // would silently overwrite with the smaller base payload.
            std::filesystem::create_hard_link(temporary, final_path, error);
            if (!error) {
                std::filesystem::remove(temporary, error);
                sync_directory_best_effort(final_path.parent_path());
                return true;
            }
            if (std::filesystem::exists(final_path)) {
                error.clear();
                std::filesystem::remove(temporary, error);
                return true;
            }
            std::filesystem::remove(temporary, error);
            return false;
        }
        std::filesystem::rename(temporary, final_path, error);
        if (error) {
            if (std::filesystem::exists(final_path)) {
                error.clear();
                std::filesystem::remove(final_path, error);
                if (!error) {
                    std::filesystem::rename(temporary, final_path, error);
                }
                if (!error) {
                    sync_directory_best_effort(final_path.parent_path());
                    return true;
                }
            }
            std::filesystem::remove(temporary, error);
            return false;
        }
        sync_directory_best_effort(final_path.parent_path());
        return true;
    }

    // The caller holds a directory lease for the duration of this write.
    void write_identity() {
        DiskWriteGuard space_guard(namespace_dir_, 32768, config_.min_disk_free_bytes);
        if (!space_guard.allowed())
            return;
        const auto target = namespace_dir_ / "identity.txt";
        const auto temporary = namespace_dir_ / (".identity.tmp." + std::to_string(monotonic_tick()));
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output)
            return;
        const auto end = config_.compatibility_key.find("\ntensor=");
        output << "mfq-cache-identity\nnamespace=" << block_hash_hex(compatibility_hash_) << '\n'
               << config_.compatibility_key.substr(0, std::min<std::size_t>(end, 30000)) << '\n';
        const auto utf8 = config_.model_path.u8string();
        const std::string model(utf8.begin(), utf8.end());
        if (model.find_first_of("\r\n") == std::string::npos)
            output << "model_path=" << model << '\n';
        output.close();
        std::error_code error;
        if (output) {
            std::filesystem::permissions(temporary,
                                         std::filesystem::perms::owner_read | std::filesystem::perms::owner_write,
                                         std::filesystem::perm_options::replace, error);
            if (!error)
                std::filesystem::rename(temporary, target, error);
        }
        std::filesystem::remove(temporary, error);
    }

    void finish_write(const WriteRequest& request, bool success) {
        if (success) {
            bool current;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                current = request.epoch == cache_epoch_;
            }
            // Both the inline caller and writer_loop retain their directory
            // lease through this function. Clear cannot advance the epoch,
            // and pending_/active_writes_ still fence replacement and flush.
            // Sidecar filesystem work must not hold the cache index mutex.
            if (current) {
                try {
                    write_text(request);
                } catch (...) {
                }
            }
        }
        std::lock_guard<std::mutex> lock(mutex_);
        const auto pending = pending_.find(request.hash);
        if (pending != pending_.end()) {
            const auto bytes = static_cast<std::uint64_t>(pending->second->size());
            pending_write_bytes_ = bytes > pending_write_bytes_ ? 0 : pending_write_bytes_ - bytes;
            pending_capacity_ -= pending->second->capacity();
            pending_.erase(pending);
        }
        if (success && request.epoch == cache_epoch_) {
            const auto path = path_for(request.hash);
            std::error_code error;
            const auto file_bytes = std::filesystem::file_size(path, error);
            if (!error) {
                auto previous = disk_.find(request.hash);
                std::size_t disk_pins = pins_.count(request.hash) == 0 ? 0 : pins_.at(request.hash);
                if (previous != disk_.end()) {
                    disk_pins = std::max(disk_pins, previous->second.pins);
                    disk_bytes_ -= previous->second.file_bytes;
                }
                disk_[request.hash] = DiskEntry{
                    path, request.parent, request.token_count, request.payload->size(), file_bytes, ++clock_, disk_pins,
                };
                disk_bytes_ += file_bytes;
                ++metrics_.writes;
                enforce_disk_budget_locked();
            } else {
                ++metrics_.failed_writes;
            }
        } else if (!success) {
            ++metrics_.failed_writes;
            // Ordinary LRU victims and SSD-only writes are disposable. Restoring
            // each failed write here would grow RAM without bound on a full disk.
            const auto bytes = request.payload->capacity();
            if (request.retry_limit && request.epoch == cache_epoch_ && !clearing_ &&
                hot_bytes_ <= request.retry_limit && bytes <= request.retry_limit - hot_bytes_ &&
                hot_.emplace(request.hash, HotEntry{request.payload, ++clock_}).second) {
                deferred_.try_emplace(request.hash, request);
                hot_bytes_ += bytes;
                metrics_.hot_pressure_bytes = std::max(metrics_.hot_pressure_bytes, hot_bytes_);
            }
        } else {
            std::error_code error;
            const auto path = path_for(request.hash);
            std::filesystem::remove(path, error);
            remove_text(path);
            sync_directory_best_effort(path.parent_path());
        }
        forget_tail_if_unused_locked(request.hash);
        prune_tail_cleanup_locked();
        sync_metrics_locked();
        writes_finished_.notify_all();
    }

    void writer_loop() {
        while (true) {
            WriteRequest request;
            // Release directory access before destroying the caller's payload.
            std::optional<PrefixDirectoryLease> directory_lease;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                work_available_.wait_for(lock, std::chrono::milliseconds(250),
                                         [this] { return stopping_ || !writes_.empty() || disk_budget_pending_; });
                if (stopping_ && writes_.empty())
                    return;
                if (!writes_.empty() || disk_budget_pending_) {
                    try_start_directory_work(directory_, directory_lease, registration_.get());
                    if (!directory_lease) {
                        lock.unlock();
                        std::unique_lock directory_lock(directory_->mutex);
                        directory_->changed.wait(directory_lock,
                                                 [this] { return directory_->discard_queue != registration_.get(); });
                        continue;
                    }
                }
                if (!writes_.empty()) {
                    request = std::move(writes_.front());
                    writes_.pop_front();
                    ++active_writes_;
                    update_directory_queue_locked();
                }
            }
            if (request.payload) {
                bool success = false;
                try {
                    success = write_file(request);
                } catch (...) {
                    success = false;
                }
                finish_write(request, success);
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    --active_writes_;
                    writes_finished_.notify_all();
                }
                continue;
            }

            // RAM pressure and disk-budget work are unsolicited maintenance.
            // Unsolicited maintenance cannot delay a directory writer.
            if (!directory_lease)
                try_start_directory_work(directory_, directory_lease);
            if (!directory_lease) {
                std::unique_lock<std::mutex> lock(mutex_);
                work_available_.wait_for(lock, std::chrono::milliseconds(250),
                                         [this] { return stopping_ || !writes_.empty() || !disk_budget_pending_; });
                continue;
            }
            {
                std::unique_lock<std::mutex> lock(mutex_);
                if (!writes_.empty())
                    continue;
                if (!clearing_)
                    trim_for_ram_pressure_locked();
                if (disk_budget_pending_) {
                    const bool write_identity_file = disk_identity_pending_;
                    lock.unlock();
                    if (write_identity_file)
                        write_identity();
                    lock.lock();
                    if (disk_budget_pending_) {
                        disk_identity_pending_ = false;
                        disk_budget_pending_ = enforce_disk_budget_locked(0, 1);
                        update_directory_queue_locked();
                    }
                    writes_finished_.notify_all();
                }
            }
        }
    }

    void open_disk_directory() {
        std::error_code error;
        std::filesystem::create_directories(namespace_dir_, error);
        if (error) {
            throw std::runtime_error("cannot create paged prefix cache directory: " + error.message());
        }
        std::filesystem::permissions(namespace_dir_, std::filesystem::perms::owner_all,
                                     std::filesystem::perm_options::replace, error);
    }

    void scan(std::unique_lock<std::mutex>& lock) {
        // Keep disk writes disabled until discovery and stale-file cleanup finish.
        lock.unlock();
        open_disk_directory();
        std::size_t corrupt = 0;
        struct ScannedEntry {
            BlockHash hash{};
            DiskEntry entry;
            std::filesystem::file_time_type modified{};
        };

        std::vector<ScannedEntry> scanned;
        std::error_code error;
        for (std::filesystem::recursive_directory_iterator
                 iterator(namespace_dir_, std::filesystem::directory_options::skip_permission_denied, error),
             end;
             iterator != end && !error; iterator.increment(error)) {
            if (!iterator->is_regular_file(error)) {
                error.clear();
                continue;
            }
            if (iterator->path().extension() != ".mfqkv" && iterator->path().extension() != ".tqkv") {
                const auto name = iterator->path().filename().u8string();
                if (!prefix_temporary(std::string(name.begin(), name.end())))
                    continue;
                // Another cache instance may still be publishing the page or its sidecar.
                const auto modified = iterator->last_write_time(error);
                if (!error && modified < std::filesystem::file_time_type::clock::now() - std::chrono::hours(24))
                    std::filesystem::remove(iterator->path(), error);
                error.clear();
                continue;
            }
            const auto reject = [&] {
                std::error_code remove_error;
                std::filesystem::remove(iterator->path(), remove_error);
                remove_text(iterator->path());
                ++corrupt;
            };
            std::error_code symlink_error;
            if (iterator->is_symlink(symlink_error)) {
                reject();
                continue;
            }
            if (symlink_error)
                continue;
            ParsedHeader header;
            if (!read_header(iterator->path(), header)) {
                reject();
                continue;
            }
            auto legacy_path = path_for(header.hash);
            legacy_path.replace_extension(".tqkv");
            if (iterator->path().lexically_normal() != path_for(header.hash).lexically_normal() &&
                iterator->path().lexically_normal() != legacy_path.lexically_normal()) {
                reject();
                continue;
            }
            const auto file_bytes = iterator->file_size(error);
            if (error) {
                error.clear();
                continue;
            }
            if (header.payload_bytes > std::numeric_limits<std::uint64_t>::max() - kHeaderBytes ||
                file_bytes != kHeaderBytes + header.payload_bytes) {
                reject();
                continue;
            }
            const auto modified = iterator->last_write_time(error);
            const auto ordering_time = error ? std::filesystem::file_time_type::min() : modified;
            error.clear();
            scanned.push_back(ScannedEntry{
                header.hash,
                DiskEntry{
                    iterator->path(),
                    header.parent,
                    header.token_count,
                    header.payload_bytes,
                    file_bytes,
                    0,
                    0,
                },
                ordering_time,
            });
        }
        std::sort(scanned.begin(), scanned.end(), [](const ScannedEntry& left, const ScannedEntry& right) {
            if (left.modified != right.modified) {
                return left.modified < right.modified;
            }
            return left.entry.path.native() < right.entry.path.native();
        });
        lock.lock();
        // Do not expose a partial index under the old zero limit. A concurrent
        // RAM write can supersede another scanned page during cleanup.
        while (scan_replacements_ && !scan_replacements_->empty()) {
            std::vector<std::filesystem::path> stale;
            scanned.erase(std::remove_if(scanned.begin(), scanned.end(),
                                         [&](auto& item) {
                                             if (!scan_replacements_->count(item.hash))
                                                 return false;
                                             stale.push_back(std::move(item.entry.path));
                                             return true;
                                         }),
                          scanned.end());
            if (stale.empty())
                break;
            scan_replacements_->clear();
            lock.unlock();
            for (const auto& path : stale) {
                std::error_code remove_error;
                std::filesystem::remove(path, remove_error);
                remove_text(path);
            }
            lock.lock();
        }
        metrics_.corrupt_blocks += corrupt;
        for (auto& item : scanned) {
            if (auto pin = pins_.find(item.hash); pin != pins_.end())
                item.entry.pins = pin->second;
            item.entry.last_used = ++clock_;
            const auto file_bytes = item.entry.file_bytes;
            const auto insertion = disk_.emplace(item.hash, std::move(item.entry));
            if (insertion.second) {
                disk_bytes_ += file_bytes;
                remember_tail_locked(item.hash, insertion.first->second.parent, insertion.first->second.token_count);
            }
        }
        sync_metrics_locked();
        disk_open_ = true;
    }

    void put_hot_locked(const BlockHash& hash, std::shared_ptr<const std::vector<std::uint8_t>> payload) {
        if (scan_replacements_)
            scan_replacements_->insert(hash);
        auto previous = hot_.find(hash);
        if (previous != hot_.end()) {
            hot_bytes_ -= previous->second.payload->capacity();
            hot_.erase(previous);
        }
        // Vector growth can leave substantial unused space in an encoded page.
        // Charge the allocation until eviction, but write only its contents to disk.
        const auto needed = hot_bytes_ + payload->capacity();
        if (needed > config_.max_hot_bytes)
            metrics_.hot_pressure_bytes = std::max(metrics_.hot_pressure_bytes, needed);
        if (config_.max_hot_bytes == 0 || payload->capacity() > config_.max_hot_bytes) {
            sync_metrics_locked();
            return;
        }
        hot_[hash] = HotEntry{std::move(payload), ++clock_};
        hot_bytes_ += hot_[hash].payload->capacity();
        trim_hot_locked(config_.max_hot_bytes);
        sync_metrics_locked();
    }

    std::uint64_t trim_hot_locked(std::uint64_t target_bytes, std::uint64_t retry_limit = 0) {
        const auto before = hot_bytes_;
        while (hot_bytes_ > target_bytes && !hot_.empty()) {
            auto victim = hot_.end();
            for (auto iterator = hot_.begin(); iterator != hot_.end(); ++iterator) {
                // A block with no durable copy must remain available while a
                // live session pins it. Durable pinned blocks may still leave
                // the hot tier and be restored from SSD on demand.
                if (!config_.spill_hot_on_eviction && disk_.count(iterator->first) == 0 &&
                    pins_.count(iterator->first) != 0) {
                    continue;
                }
                if (victim == hot_.end() || iterator->second.last_used < victim->second.last_used) {
                    victim = iterator;
                }
            }
            if (victim == hot_.end())
                break;
            hot_bytes_ -= victim->second.payload->capacity();
            const auto hash = victim->first;
            const auto dirty = deferred_.find(hash);
            if (dirty != deferred_.end()) {
                bool reclaiming = false;
                {
                    std::lock_guard lock(directory_->mutex);
                    reclaiming = directory_->reclaiming && !directory_->discard_queue;
                }
                if (config_.max_disk_bytes > 0 && !reclaiming) {
                    dirty->second.retry_limit = retry_limit;
                    pending_[hash] = dirty->second.payload;
                    pending_write_bytes_ += dirty->second.payload->size();
                    pending_capacity_ += dirty->second.payload->capacity();
                    enqueue_write_locked(std::move(dirty->second));
                    work_available_.notify_one();
                }
                deferred_.erase(dirty);
            }
            hot_.erase(victim);
            forget_tail_if_unused_locked(hash);
        }
        return before - hot_bytes_;
    }

    void trim_for_ram_pressure_locked() {
        if (!config_.available_ram_bytes || hot_bytes_ == 0)
            return;
        const auto available = config_.available_ram_bytes();
        if (available >= config_.min_free_ram_bytes)
            return;
        const auto shortage = config_.min_free_ram_bytes - available;
        trim_hot_locked(hot_bytes_ > shortage ? hot_bytes_ - shortage : 0);
        sync_metrics_locked();
    }

    bool erase_corrupt_locked(const BlockHash& hash) {
        deferred_.erase(hash);
        bool removed = false;
        auto found = disk_.find(hash);
        if (found != disk_.end()) {
            std::error_code error;
            std::filesystem::remove(found->second.path, error);
            remove_text(found->second.path);
            disk_bytes_ -= found->second.file_bytes;
            disk_.erase(found);
            removed = true;
        }
        auto hot = hot_.find(hash);
        if (hot != hot_.end()) {
            hot_bytes_ -= hot->second.payload->capacity();
            hot_.erase(hot);
            removed = true;
        }
        if (removed) {
            forget_tail_if_unused_locked(hash);
            ++metrics_.corrupt_blocks;
            sync_metrics_locked();
        }
        return removed;
    }

    void release_disk_read_pins_locked(const std::vector<LoadRequest>& requests) {
        for (const auto& request : requests) {
            if (request.source != LoadSource::Disk)
                continue;
            auto found = disk_.find(request.hash);
            if (found != disk_.end() && found->second.pins > 0) {
                --found->second.pins;
            }
        }
        // A writer may have deferred LRU eviction while one of these files
        // was leased by the reader.
        enforce_disk_budget_locked();
    }

    std::uint64_t effective_disk_budget_locked() const {
        std::error_code error;
        const auto space = std::filesystem::space(namespace_dir_, error);
        if (error)
            return config_.max_disk_bytes;
        std::uint64_t managed_and_available = 0;
        try {
            managed_and_available = unreserved_disk_space(namespace_dir_, disk_bytes_);
        } catch (...) {
            return 0;
        }
        const auto safe_available = managed_and_available - managed_and_available / kDiskSafeDenominator;
        return std::min(config_.max_disk_bytes, safe_available);
    }

    bool enforce_disk_budget_locked(std::uint64_t reserved_bytes = 0,
                                    std::size_t max_evictions = std::numeric_limits<std::size_t>::max()) {
        const auto budget = effective_disk_budget_locked();
        const auto target = reserved_bytes >= budget ? 0 : budget - reserved_bytes;
        std::size_t evicted = 0;
        // A durable child needs its ancestors to match as a prefix. Removing
        // an old interior block would strand every newer block behind it.
        // Among branch leaves retain the existing LRU and reader-pin rules.
        // Only build this index when eviction is actually necessary.
        std::unordered_map<BlockHash, std::size_t, HashHasher> children;
        if (disk_bytes_ > target) {
            children.reserve(disk_.size());
            for (const auto& [hash, entry] : disk_)
                ++children[entry.parent];
        }
        while (disk_bytes_ > target && !disk_.empty()) {
            auto victim = disk_.end();
            for (auto iterator = disk_.begin(); iterator != disk_.end(); ++iterator) {
                const auto binding = pins_.find(iterator->first);
                const auto session_pins = binding == pins_.end() ? 0 : binding->second;
                // Disposable session bindings must not hold SSD above quota,
                // but active file readers still need their pin until read ends.
                if (iterator->second.pins > (config_.spill_hot_on_eviction ? session_pins : 0) ||
                    pending_.count(iterator->first) != 0) {
                    continue;
                }
                const auto descendants = children.find(iterator->first);
                if (descendants != children.end() && descendants->second)
                    continue;
                if (victim == disk_.end() || iterator->second.last_used < victim->second.last_used) {
                    victim = iterator;
                }
            }
            if (victim == disk_.end())
                break;
            std::error_code error;
            std::filesystem::remove(victim->second.path, error);
            if (error)
                break;
            remove_text(victim->second.path);
            disk_bytes_ -= victim->second.file_bytes;
            // Disk and RAM are independent tiers. A hot payload remains a
            // valid content-addressed hit after its durable copy is evicted.
            const auto hash = victim->first;
            if (config_.spill_hot_on_eviction && hot_.count(hash) && !deferred_.count(hash))
                deferred_[hash] = WriteRequest{
                    hash, victim->second.parent, victim->second.token_count, hot_.at(hash).payload, cache_epoch_, false,
                    {}};
            const auto parent = victim->second.parent;
            disk_.erase(victim);
            const auto siblings = children.find(parent);
            if (siblings != children.end() && siblings->second)
                --siblings->second;
            forget_tail_if_unused_locked(hash);
            ++metrics_.evictions;
            if (++evicted >= max_evictions)
                break;
        }
        sync_metrics_locked();
        return disk_bytes_ > target && evicted == max_evictions;
    }

    void schedule_tail_cleanup_locked(const BlockHash& hash, const BlockHash& parent, const std::int64_t* tokens,
                                      std::size_t count, std::string_view extra_key) {
        if (config_.retain_tail_versions == 0 || count > config_.block_size_tokens)
            return;
        const auto tails = tail_lengths_.find(parent);
        if (tails == tail_lengths_.end())
            return;
        std::size_t retained = 1;
        auto& victims = tail_cleanup_[hash];
        for (auto length = tails->second.rbegin(); length != tails->second.rend(); ++length) {
            if (length->first >= count)
                continue;
            const auto previous = prefix_block_hash(compatibility_hash_, config_.block_size_tokens, parent, tokens,
                                                    length->first, extra_key);
            if (tail_metadata_.count(previous) == 0)
                continue;
            if (retained++ >= config_.retain_tail_versions)
                victims.push_back(previous);
        }
        if (victims.empty())
            tail_cleanup_.erase(hash);
    }

    void prune_tail_cleanup_locked() {
        for (auto entry = tail_cleanup_.begin(); entry != tail_cleanup_.end();) {
            if (config_.max_disk_bytes != 0 && disk_.count(entry->first) == 0) {
                if (pending_.count(entry->first) != 0) {
                    ++entry;
                    continue;
                }
                entry = tail_cleanup_.erase(entry);
                continue;
            }
            if (config_.max_disk_bytes == 0 && hot_.count(entry->first) == 0) {
                entry = tail_cleanup_.erase(entry);
                continue;
            }
            auto& victims = entry->second;
            for (auto victim = victims.begin(); victim != victims.end();) {
                auto disk = disk_.find(*victim);
                if (pending_.count(*victim) != 0 || pins_.count(*victim) != 0 ||
                    (disk != disk_.end() && disk->second.pins != 0)) {
                    ++victim;
                    continue;
                }
                if (disk != disk_.end()) {
                    std::error_code error;
                    std::filesystem::remove(disk->second.path, error);
                    if (error) {
                        ++victim;
                        continue;
                    }
                    remove_text(disk->second.path);
                    disk_bytes_ -= disk->second.file_bytes;
                    disk_.erase(disk);
                }
                auto hot = hot_.find(*victim);
                if (hot != hot_.end()) {
                    hot_bytes_ -= hot->second.payload->capacity();
                    hot_.erase(hot);
                }
                deferred_.erase(*victim);
                forget_tail_if_unused_locked(*victim);
                ++metrics_.superseded_blocks;
                victim = victims.erase(victim);
            }
            if (victims.empty())
                entry = tail_cleanup_.erase(entry);
            else
                ++entry;
        }
    }

    void remember_tail_locked(const BlockHash& hash, const BlockHash& parent, std::size_t count) {
        if (count >= config_.block_size_tokens || tail_metadata_.count(hash) != 0)
            return;
        tail_metadata_.emplace(hash, std::make_pair(parent, count));
        ++tail_lengths_[parent][count];
    }

    void forget_tail_if_unused_locked(const BlockHash& hash) {
        if (disk_.count(hash) != 0 || pending_.count(hash) != 0 || hot_.count(hash) != 0)
            return;
        const auto metadata = tail_metadata_.find(hash);
        if (metadata == tail_metadata_.end())
            return;
        auto parent = tail_lengths_.find(metadata->second.first);
        if (parent != tail_lengths_.end()) {
            auto length = parent->second.find(metadata->second.second);
            if (length != parent->second.end() && --length->second == 0)
                parent->second.erase(length);
            if (parent->second.empty())
                tail_lengths_.erase(parent);
        }
        tail_metadata_.erase(metadata);
    }

    void sync_metrics_locked() {
        metrics_.disk_blocks = disk_.size();
        metrics_.disk_bytes = disk_bytes_;
        metrics_.hot_blocks = hot_.size();
        metrics_.hot_bytes = hot_bytes_;
        metrics_.pending_writes = pending_.size();
        metrics_.pending_bytes = pending_write_bytes_;
        metrics_.pending_max_bytes = config_.max_pending_bytes;
    }

    void publish_reclaim(const std::optional<std::string>& space) {
        const auto namespace_name = block_hash_hex(compatibility_hash_);
        if (space && *space != namespace_name)
            return;
        const auto surviving = scan_directory(config_.cache_dir);
        std::lock_guard<std::mutex> lock(mutex_);
        if (!pending_.empty() || !writes_.empty() || active_writes_ != 0)
            throw std::runtime_error("prefix cache index published while writes were active");
        disk_.clear();
        disk_bytes_ = 0;
        hot_.clear();
        deferred_.clear();
        hot_bytes_ = 0;
        disk_budget_pending_ = false;
        disk_identity_pending_ = false;
        tail_cleanup_.clear();
        pins_.clear();
        tail_lengths_.clear();
        tail_metadata_.clear();
        if (!config_.max_disk_bytes) {
            sync_metrics_locked();
            return;
        }
        for (const auto& block : surviving) {
            const auto& header = block.header;
            if (header.compatibility != compatibility_hash_ || header.block_size != config_.block_size_tokens)
                continue;
            const auto inserted =
                disk_.emplace(header.hash, DiskEntry{block.path, header.parent, header.token_count,
                                                     header.payload_bytes, block.info.bytes, ++clock_, 0});
            if (!inserted.second)
                continue;
            disk_bytes_ += block.info.bytes;
            remember_tail_locked(header.hash, header.parent, header.token_count);
        }
        sync_metrics_locked();
    }

    PrefixBlockStoreConfig config_;
    BlockHash compatibility_hash_{};
    std::filesystem::path namespace_dir_;
    std::shared_ptr<PrefixDirectoryCoordinator> directory_;
    std::shared_ptr<PrefixDirectoryRegistration> registration_;
    mutable std::mutex mutex_;
    std::mutex disk_limit_mutex_;
    std::optional<std::unordered_set<BlockHash, HashHasher>> scan_replacements_;
    std::condition_variable work_available_;
    std::condition_variable writes_finished_;
    std::thread worker_;
    std::deque<WriteRequest> writes_;
    std::unordered_map<BlockHash, std::shared_ptr<const std::vector<std::uint8_t>>, HashHasher> pending_;
    std::unordered_map<BlockHash, DiskEntry, HashHasher> disk_;
    std::unordered_map<BlockHash, HotEntry, HashHasher> hot_;
    std::unordered_map<BlockHash, WriteRequest, HashHasher> deferred_;
    std::unordered_map<BlockHash, std::size_t, HashHasher> pins_;
    std::unordered_map<BlockHash, std::map<std::size_t, std::size_t>, HashHasher> tail_lengths_;
    std::unordered_map<BlockHash, std::pair<BlockHash, std::size_t>, HashHasher> tail_metadata_;
    std::unordered_map<BlockHash, std::vector<BlockHash>, HashHasher> tail_cleanup_;
    std::uint64_t disk_bytes_ = 0;
    std::uint64_t hot_bytes_ = 0;
    // SSD space uses encoded lengths. The queue also retains unused vector storage.
    std::uint64_t pending_write_bytes_ = 0;
    std::uint64_t pending_capacity_ = 0;
    std::uint64_t clock_ = 0;
    std::uint64_t cache_epoch_ = 0;
    std::size_t active_writes_ = 0;
    bool stopping_ = false;
    bool disk_budget_pending_ = false;
    bool disk_identity_pending_ = false;
    bool disk_open_ = false;
    bool clearing_ = false;
    PrefixBlockStoreMetrics metrics_;
    std::atomic<std::uint64_t> temp_counter_{0};
};

PrefixBlockStore::PrefixBlockStore(PrefixBlockStoreConfig config)
    : implementation_(std::make_unique<Implementation>(std::move(config))) {}

PrefixBlockStore::~PrefixBlockStore() = default;

PrefixInspection PrefixBlockStore::inspect_directory(const std::filesystem::path& directory) {
    const auto coordinator = directory_coordinator(directory);
    const auto directory_lease = acquire_directory_read(coordinator);
    const auto scanned = scan_directory(directory);
    PrefixInspection result;
    std::set<std::string> spaces;
    result.blocks.reserve(scanned.size());
    for (const auto& block : scanned) {
        spaces.insert(block.info.space);
        result.blocks.push_back(block.info);
    }
    for (const auto& space : spaces)
        result.identities.emplace(space, read_identity(directory, space));
    return result;
}

PrefixText PrefixBlockStore::read_text_tokens(const std::filesystem::path& directory, std::string_view space,
                                              std::string_view block) {
    const auto coordinator = directory_coordinator(directory);
    const auto directory_lease = acquire_directory_read(coordinator);
    PrefixText result;
    if (!hex_digest(space) || !hex_digest(block))
        return result;
    const auto physical_directory = tyloi::native_path(directory);
    const auto namespace_dir = physical_directory / std::string(space);
    const auto bucket = std::string(block.substr(0, 2));
    const auto bucket_dir = namespace_dir / bucket;
    for (const auto& parent : {namespace_dir, bucket_dir}) {
        std::error_code error;
        if (!std::filesystem::is_directory(std::filesystem::symlink_status(parent, error)) || error)
            return result;
    }
    result.identity = read_identity(physical_directory, space);
    for (const auto* extension : {".mfqkv", ".tqkv"}) {
        if (auto item = inspect_block(bucket_dir / (std::string(block) + extension), space, bucket, true)) {
            if (item->text_tokens.empty())
                continue;
            result.tokens = std::move(item->text_tokens);
            return result;
        }
    }
    return result;
}

PrefixReclaim PrefixBlockStore::reclaim_directory(const std::filesystem::path& directory,
                                                  const std::optional<std::string>& space) {
    if (space && !hex_digest(*space))
        throw std::invalid_argument("prefix cache namespace must be a hex digest");
    const auto coordinator = directory_coordinator(directory);
    const auto directory_lease = acquire_directory_write(coordinator);
    const auto scanned = scan_directory(directory);
    PrefixReclaim result;
    result.found = !space.has_value();
    std::set<std::filesystem::path> namespaces;
    for (const auto& block : scanned) {
        if (space && block.info.space != *space)
            continue;
        result.found = true;
        namespaces.insert(block.path.parent_path().parent_path());
        bool failed = false;
        std::error_code error;
        const auto bytes = std::filesystem::file_size(block.path, error);
        if (error) {
            failed = true;
        } else if (std::filesystem::remove(block.path, error) && !error) {
            ++result.removed_blocks;
            result.released_bytes += bytes;
        } else {
            failed = true;
        }
        if (block.info.text_saved) {
            auto side = block.path;
            side += ".tokens";
            error.clear();
            const auto text_bytes = std::filesystem::file_size(side, error);
            if (error) {
                failed = true;
            } else if (std::filesystem::remove(side, error) && !error) {
                result.released_bytes += text_bytes;
            } else {
                failed = true;
            }
        }
        result.failed_blocks += failed;
    }
    if (!result.found)
        return result;
    std::exception_ptr cleanup_failure;
    const auto remember_cleanup_failure = [&](const std::error_code& error, const char* operation) {
        if (error && error != std::errc::directory_not_empty && !cleanup_failure)
            cleanup_failure = std::make_exception_ptr(std::system_error(error, operation));
    };
    for (const auto& namespace_dir : namespaces) {
        std::error_code error;
        const auto namespace_status = std::filesystem::symlink_status(namespace_dir, error);
        remember_cleanup_failure(error, "inspect prefix cache namespace");
        if (!error && std::filesystem::is_directory(namespace_status)) {
            std::filesystem::directory_iterator iterator(
                namespace_dir, std::filesystem::directory_options::skip_permission_denied, error);
            remember_cleanup_failure(error, "scan prefix cache namespace");
            const std::filesystem::directory_iterator end;
            while (!error && iterator != end) {
                std::error_code entry_error;
                if (iterator->is_symlink(entry_error)) {
                    remember_cleanup_failure(entry_error, "inspect prefix cache bucket");
                } else if (!entry_error && iterator->is_directory(entry_error)) {
                    const auto name = iterator->path().filename().string();
                    std::error_code remove_error;
                    if (name.size() == 2 &&
                        std::all_of(name.begin(), name.end(), [](unsigned char c) { return std::isxdigit(c) != 0; }))
                        std::filesystem::remove(iterator->path(), remove_error);
                    remember_cleanup_failure(remove_error, "remove empty prefix cache bucket");
                } else {
                    remember_cleanup_failure(entry_error, "inspect prefix cache bucket");
                }
                iterator.increment(error);
                remember_cleanup_failure(error, "scan prefix cache namespace");
            }
            error.clear();
            // This is deliberately a non-recursive remove. identity.txt or
            // any other non-cache entry keeps the namespace in place.
            std::filesystem::remove(namespace_dir, error);
            remember_cleanup_failure(error, "remove empty prefix cache namespace");
        }
    }
    const auto owners = directory_owners(coordinator);
    std::exception_ptr failure = cleanup_failure;
    for (const auto& owner : owners) {
        try {
            owner->publish(space);
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
    }
    finish_directory_owner_calls(coordinator, owners);
    if (failure)
        std::rethrow_exception(failure);
    return result;
}

std::size_t PrefixBlockStore::block_size_tokens() const noexcept { return implementation_->block_size_tokens(); }

const BlockHash& PrefixBlockStore::compatibility_hash() const noexcept { return implementation_->compatibility_hash(); }

BlockHash PrefixBlockStore::store(const BlockHash& hash, const BlockHash& parent, const std::int64_t* token_ids,
                                  std::size_t token_count, PagedPrefixPayload payload, std::string_view extra_key,
                                  bool replace_existing) {
    return implementation_->store(hash, parent, token_ids, token_count, std::move(payload), extra_key,
                                  replace_existing);
}

void PrefixBlockStore::touch_hot_prefix(const std::int64_t* tokens, std::size_t size, std::string_view extra_key) {
    implementation_->touch_hot_prefix(tokens, size, extra_key);
}

bool PrefixBlockStore::contains(const BlockHash& hash, const BlockHash& parent, std::size_t token_count) {
    return implementation_->contains(hash, parent, token_count);
}

std::vector<std::size_t> PrefixBlockStore::tail_lengths(const BlockHash& parent, std::size_t maximum) const {
    return implementation_->tail_lengths(parent, maximum);
}

std::optional<std::vector<std::uint8_t>> PrefixBlockStore::load(const BlockHash& hash) {
    return implementation_->load(hash);
}

std::vector<PagedPrefixPayload> PrefixBlockStore::load_prefix(const std::vector<BlockHash>& blocks) {
    return implementation_->load_prefix(blocks);
}

std::shared_ptr<const PagedPrefixReadLease> PrefixBlockStore::borrow(const BlockHash& block) {
    return implementation_->borrow(block);
}
std::vector<std::shared_ptr<const PagedPrefixReadLease>>
PrefixBlockStore::borrow_prefix(const std::vector<BlockHash>& blocks) {
    return implementation_->borrow_prefix(blocks);
}

void PrefixBlockStore::record_borrow_hits(std::size_t count) { implementation_->record_borrow_hits(count); }

bool PrefixBlockStore::invalidate(const BlockHash& block) { return implementation_->invalidate(block); }

void PrefixBlockStore::pin(const std::vector<BlockHash>& blocks) { implementation_->pin(blocks); }

void PrefixBlockStore::unpin(const std::vector<BlockHash>& blocks) { implementation_->unpin(blocks); }

std::uint64_t PrefixBlockStore::set_hot_limit(std::uint64_t max_bytes) {
    return implementation_->set_hot_limit(max_bytes);
}

std::uint64_t PrefixBlockStore::set_disk_limit(std::uint64_t max_bytes) {
    return implementation_->set_disk_limit(max_bytes);
}

std::size_t PrefixBlockStore::refresh_disk_index() { return implementation_->refresh_disk_index(); }

std::uint64_t PrefixBlockStore::trim_hot(std::uint64_t target_bytes) { return implementation_->trim_hot(target_bytes); }

std::uint64_t PrefixBlockStore::reserve_ram(std::uint64_t allocation_bytes) {
    return implementation_->reserve_ram(allocation_bytes);
}

void PrefixBlockStore::flush() { implementation_->flush(); }

std::size_t PrefixBlockStore::clear() { return implementation_->clear(); }

PrefixBlockStoreMetrics PrefixBlockStore::metrics() const { return implementation_->metrics(); }

} // namespace tyloi::cache
