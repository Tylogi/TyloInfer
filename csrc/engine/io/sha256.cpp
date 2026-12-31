#include "engine/io/sha256.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#elif defined(TYLOINFER_SHA256_OPENSSL)
#include <openssl/evp.h>
#endif

namespace tyloi::io {

#if defined(__APPLE__)
struct Sha256::Impl {
    CC_SHA256_CTX state{};
    Impl() { CC_SHA256_Init(&state); }
    void update(const void* data, std::size_t size) {
        const auto* bytes = static_cast<const std::uint8_t*>(data);
        while (size) {
            const auto count = std::min<std::size_t>(size, std::numeric_limits<CC_LONG>::max());
            CC_SHA256_Update(&state, bytes, static_cast<CC_LONG>(count));
            bytes += count;
            size -= count;
        }
    }
    Sha256Digest finish() {
        Sha256Digest result{};
        CC_SHA256_Final(result.data(), &state);
        return result;
    }
};
#elif defined(_WIN32)
struct Sha256::Impl {
    static void check(NTSTATUS status) {
        if (status < 0)
            throw std::runtime_error("SHA-256 failed: " + std::to_string(status));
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

    std::vector<UCHAR> object;
    BCRYPT_HASH_HANDLE hash = nullptr;
    std::array<UCHAR, 4096> buffer{};
    std::size_t buffered = 0;

    Impl() : object(provider().object_bytes) {
        check(BCryptCreateHash(provider().algorithm, &hash, object.data(), static_cast<ULONG>(object.size()), nullptr,
                               0, 0));
    }
    ~Impl() {
        if (hash)
            BCryptDestroyHash(hash);
    }
    void flush() {
        if (buffered)
            check(BCryptHashData(hash, buffer.data(), static_cast<ULONG>(buffered), 0));
        buffered = 0;
    }
    void update(const void* data, std::size_t size) {
        const auto* bytes = static_cast<const std::uint8_t*>(data);
        while (size) {
            if (!buffered && size >= buffer.size()) {
                const auto count = static_cast<ULONG>(std::min<std::size_t>(size, std::numeric_limits<ULONG>::max()));
                check(BCryptHashData(hash, const_cast<PUCHAR>(bytes), count, 0));
                bytes += count;
                size -= count;
            } else {
                const auto count = std::min(size, buffer.size() - buffered);
                std::memcpy(buffer.data() + buffered, bytes, count);
                buffered += count;
                bytes += count;
                size -= count;
                if (buffered == buffer.size())
                    flush();
            }
        }
    }
    Sha256Digest finish() {
        flush();
        Sha256Digest result{};
        check(BCryptFinishHash(hash, result.data(), static_cast<ULONG>(result.size()), 0));
        return result;
    }
};
#elif defined(TYLOINFER_SHA256_OPENSSL)
struct Sha256::Impl {
    EVP_MD_CTX* state = nullptr;
    Impl() : state(EVP_MD_CTX_new()) {
        if (!state)
            throw std::bad_alloc();
        if (EVP_DigestInit_ex(state, EVP_sha256(), nullptr) != 1) {
            EVP_MD_CTX_free(state);
            state = nullptr;
            throw std::runtime_error("SHA-256 initialization failed");
        }
    }
    ~Impl() { EVP_MD_CTX_free(state); }
    void update(const void* data, std::size_t size) {
        if (size && EVP_DigestUpdate(state, data, size) != 1)
            throw std::runtime_error("SHA-256 update failed");
    }
    Sha256Digest finish() {
        Sha256Digest result{};
        unsigned size = 0;
        if (EVP_DigestFinal_ex(state, result.data(), &size) != 1 || size != result.size())
            throw std::runtime_error("SHA-256 finalization failed");
        return result;
    }
};
#else
namespace {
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
} // namespace

struct Sha256::Impl {
    std::array<std::uint32_t, 8> state{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                                       0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
    std::array<std::uint8_t, 64> block{};
    std::size_t block_size = 0;
    std::uint64_t total_bytes = 0;

    void transform(const std::uint8_t* data) {
        std::array<std::uint32_t, 64> words{};
        for (std::size_t index = 0; index < 16; ++index) {
            words[index] = (static_cast<std::uint32_t>(data[index * 4]) << 24) |
                           (static_cast<std::uint32_t>(data[index * 4 + 1]) << 16) |
                           (static_cast<std::uint32_t>(data[index * 4 + 2]) << 8) |
                           static_cast<std::uint32_t>(data[index * 4 + 3]);
        }
        for (std::size_t index = 16; index < words.size(); ++index) {
            const auto s0 =
                rotate_right(words[index - 15], 7) ^ rotate_right(words[index - 15], 18) ^ (words[index - 15] >> 3);
            const auto s1 =
                rotate_right(words[index - 2], 17) ^ rotate_right(words[index - 2], 19) ^ (words[index - 2] >> 10);
            words[index] = words[index - 16] + s0 + words[index - 7] + s1;
        }
        auto a = state[0], b = state[1], c = state[2], d = state[3];
        auto e = state[4], f = state[5], g = state[6], h = state[7];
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
        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }

    void update(const void* data, std::size_t size) {
        const auto* bytes = static_cast<const std::uint8_t*>(data);
        total_bytes += size;
        while (size > 0) {
            const auto count = std::min(size, block.size() - block_size);
            std::memcpy(block.data() + block_size, bytes, count);
            block_size += count;
            bytes += count;
            size -= count;
            if (block_size == block.size()) {
                transform(block.data());
                block_size = 0;
            }
        }
    }

    Sha256Digest finish() {
        const std::uint64_t bit_count = total_bytes * 8;
        block[block_size++] = 0x80;
        if (block_size > 56) {
            std::fill(block.begin() + block_size, block.end(), 0);
            transform(block.data());
            block_size = 0;
        }
        std::fill(block.begin() + block_size, block.begin() + 56, 0);
        for (int index = 0; index < 8; ++index)
            block[63 - index] = static_cast<std::uint8_t>(bit_count >> (index * 8));
        transform(block.data());
        Sha256Digest digest{};
        for (std::size_t index = 0; index < state.size(); ++index) {
            digest[index * 4] = static_cast<std::uint8_t>(state[index] >> 24);
            digest[index * 4 + 1] = static_cast<std::uint8_t>(state[index] >> 16);
            digest[index * 4 + 2] = static_cast<std::uint8_t>(state[index] >> 8);
            digest[index * 4 + 3] = static_cast<std::uint8_t>(state[index]);
        }
        return digest;
    }
};
#endif

Sha256::Sha256() : impl_(std::make_unique<Impl>()) {}
Sha256::~Sha256() = default;

void Sha256::update(const void* data, std::size_t size) { impl_->update(data, size); }
Sha256Digest Sha256::finish() { return impl_->finish(); }

Sha256Digest sha256(const void* data, std::size_t size) {
    Sha256 state;
    state.update(data, size);
    return state.finish();
}

Sha256Digest sha256(std::string_view value) { return sha256(value.data(), value.size()); }

std::string sha256_hex(const Sha256Digest& digest) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string result(digest.size() * 2, '0');
    for (std::size_t index = 0; index < digest.size(); ++index) {
        result[2 * index] = digits[digest[index] >> 4];
        result[2 * index + 1] = digits[digest[index] & 0x0f];
    }
    return result;
}

} // namespace tyloi::io
