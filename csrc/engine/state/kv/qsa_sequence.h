#pragma once

#include "engine/state/kv/qsa_blocks.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace tyloi::cache {

struct QsaKvSequenceSnapshot {
    std::shared_ptr<QsaKvStore> store;
    std::size_t row_bytes = 0;
    std::size_t block_rows = 0;
    std::size_t position = 0;
    int priority = 0;
    std::vector<QsaKvStore::BlockPtr> blocks;
    std::vector<std::uint8_t> tail;
    QsaKvStore::BlockPtr tail_block;

    QsaKvSequenceSnapshot prefix(std::size_t rows) const;
    void read_rows(
        std::size_t start, std::size_t rows, std::uint8_t* output) const;
    // Gather caller-selected groups, clipped at the query visibility boundary.
    std::size_t read_groups(const std::vector<std::size_t>& groups, std::size_t visible_rows,
                            std::uint8_t* output, std::size_t capacity) const;
};

class QsaKvSequence {
public:
    QsaKvSequence(
        std::shared_ptr<QsaKvStore> store,
        std::size_t row_bytes,
        std::size_t block_rows,
        int priority = 0);
    void append(const std::uint8_t* rows, std::size_t count);
    void seal_tail();
    void trim(std::size_t position);
    void restore(const QsaKvSequenceSnapshot& state);
    QsaKvSequenceSnapshot snapshot() const;
    const QsaKvSequenceSnapshot& view() const noexcept { return state_; }
    std::size_t position() const noexcept { return state_.position; }

private:
    QsaKvSequenceSnapshot state_;
};

} // namespace tyloi::cache
