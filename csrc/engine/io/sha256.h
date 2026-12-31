#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace tyloi::io {

using Sha256Digest = std::array<std::uint8_t, 32>;

class Sha256 {
  public:
    Sha256();
    ~Sha256();
    Sha256(const Sha256&) = delete;
    Sha256& operator=(const Sha256&) = delete;

    void update(const void* data, std::size_t size);
    void update(std::string_view value) { update(value.data(), value.size()); }
    Sha256Digest finish();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

Sha256Digest sha256(const void* data, std::size_t size);
Sha256Digest sha256(std::string_view value);
std::string sha256_hex(const Sha256Digest& digest);

} // namespace tyloi::io
