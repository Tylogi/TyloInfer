#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace tyloi::io {

// An exclusive, anonymous file. Closing its last owner deletes the backing.
// The caller chooses the directory and owns all placement/budget decisions.
class TemporaryFile final {
  public:
    explicit TemporaryFile(const std::filesystem::path& directory, const std::string& prefix = "tyloinfer-bytes-");
    ~TemporaryFile();
    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;
    std::int64_t read_some(void* destination, std::size_t bytes, std::int64_t offset) const;
    std::int64_t write_some(const void* source, std::size_t bytes, std::int64_t offset);
    bool truncate(std::int64_t bytes) noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tyloi::io
