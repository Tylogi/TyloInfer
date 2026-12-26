#pragma once

#include "source.h"

namespace tyloi::source {

// An immutable byte source for inputs that cannot retain their original reader.
// Appends write directly from the caller's bytes. There is no RAM cache, worker
// queue, admission policy or eviction state here; the common cache owns those.
class OwnedRanges final {
  public:
    struct Range {
        std::uint64_t offset = 0;
        std::size_t bytes = 0;
    };
    struct Stats {
        std::uint64_t backing_bytes = 0, written_bytes = 0, read_bytes = 0, reads = 0;
        std::size_t resident_payload_bytes = 0;
        bool sealed = false, failed = false;
    };
    explicit OwnedRanges(const std::filesystem::path& directory);
    ~OwnedRanges();
    OwnedRanges(const OwnedRanges&) = delete;
    OwnedRanges& operator=(const OwnedRanges&) = delete;
    Range append(const std::byte* data, std::size_t bytes);
    // Publishing is explicit. A failed append invalidates and releases all
    // unpublished bytes. No reader can observe a partially written source.
    void seal();
    // Discard an import with no published readers. Retained readers remain valid.
    void abort() noexcept;
    Source::TensorReader reader() const;
    Source::TensorBatchReader batch_reader() const;
    Stats stats() const;
    // Weak ownership is useful for joining lifetimes and observing release.
    std::weak_ptr<const void> weak_owner() const noexcept;

  private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace tyloi::source
