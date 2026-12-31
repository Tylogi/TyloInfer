#pragma once

#include "engine/tensor/encoding/readers/span.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::encoding {
inline void rebase_packed_range(std::span<std::uint8_t> output, std::span<const std::uint8_t> source, unsigned shift,
                                unsigned tail) {
    if (shift)
        for (std::size_t i = 0; i < output.size(); ++i) {
            std::uint16_t word = source[i];
            if (i + 1 < source.size())
                word |= std::uint16_t(source[i + 1]) << 8;
            output[i] = static_cast<std::uint8_t>(word >> shift);
        }
    if (tail)
        output.back() &= static_cast<std::uint8_t>((1u << tail) - 1);
}

// The owner retains all output and rebasing buffers until its file reads
// complete. The descriptor list can be merged with other experts' reads.
class PackedRowRead {
  public:
    std::vector<std::uint8_t> bytes;

    void append(std::size_t stream, std::uint64_t bit, std::uint64_t count) {
        if (!count)
            return;
        const auto shift = unsigned(bit & 7);
        if (count > std::numeric_limits<std::uint64_t>::max() - shift - 7)
            throw std::overflow_error("packed row range is too large");
        const auto target = (count + 7) / 8, source = (count + shift + 7) / 8;
        if (source > SIZE_MAX || bit / 8 > SIZE_MAX - stream || target > bytes.max_size() - bytes.size())
            throw std::overflow_error("packed row range is too large");
        fields_.push_back({stream + std::size_t(bit / 8), bytes.size(), std::size_t(target), shift, unsigned(count & 7),
                           std::vector<std::uint8_t>(shift ? std::size_t(source) : 0)});
        bytes.resize(bytes.size() + std::size_t(target));
    }

    void append_reads(std::vector<ReadSpan>& spans) {
        for (auto& field : fields_) {
            auto* data = field.scratch.empty() ? bytes.data() + field.destination : field.scratch.data();
            spans.push_back({field.offset, reinterpret_cast<std::byte*>(data),
                             field.scratch.empty() ? field.bytes : field.scratch.size()});
        }
    }

    void finish() {
        for (const auto& field : fields_)
            if (field.shift || field.tail)
                rebase_packed_range(std::span(bytes).subspan(field.destination, field.bytes), field.scratch,
                                    field.shift, field.tail);
    }

  private:
    struct Field {
        std::size_t offset, destination, bytes;
        unsigned shift, tail;
        std::vector<std::uint8_t> scratch;
    };
    std::vector<Field> fields_;
};

// Copy a contiguous bit interval without changing any encoded value. A
// non-byte-aligned interval is rebased to bit zero and its padding is zeroed.
// Reads are bounded by the exact source interval; no guard bytes are assumed.
template <class Read>
void append_packed_range(std::vector<std::uint8_t>& output, const Read& read, std::size_t stream, std::uint64_t bit,
                         std::uint64_t count) {
    if (!count)
        return;
    const auto shift = static_cast<unsigned>(bit & 7);
    if (count > std::numeric_limits<std::uint64_t>::max() - shift - 7)
        throw std::overflow_error("packed row range is too large");
    const auto bytes64 = (count + 7) / 8, source64 = (count + shift + 7) / 8;
    if (source64 > std::numeric_limits<std::size_t>::max() ||
        bit / 8 > std::numeric_limits<std::size_t>::max() - stream || bytes64 > output.max_size() - output.size())
        throw std::overflow_error("packed row range is too large");
    const auto offset = stream + static_cast<std::size_t>(bit / 8);
    const auto bytes = static_cast<std::size_t>(bytes64), start = output.size();
    output.resize(start + bytes);
    if (!shift)
        read(offset, output.data() + start, bytes);
    else {
        std::vector<std::uint8_t> source(static_cast<std::size_t>(source64));
        read(offset, source.data(), source.size());
        rebase_packed_range(std::span(output).subspan(start, bytes), source, shift, 0);
    }
    if (count & 7)
        output.back() &= static_cast<std::uint8_t>((1u << (count & 7)) - 1);
}
} // namespace tyloi::encoding
