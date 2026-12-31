#include "tq_cache_cases.h"

#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::cuda::test::tq_cache_cases {

void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

double metric(TqCache& cache, const char* name) {
    for (const auto& [key, value] : cache.metrics())
        if (key == name)
            return value;
    throw std::runtime_error("missing cache metric");
}

Bytes expert(unsigned salt, unsigned width, unsigned rows) {
    constexpr unsigned gs = 16;
    const unsigned bits = 3 + salt % 2;
    const unsigned scales = rows * (width / gs) / 2;
    const unsigned packed = rows * width * bits / 8;
    Bytes wire(64 + rows * 8 + scales + packed);
    std::memcpy(wire.data(), "RTRELL05", 8);
    for (const auto [offset, value] :
         std::vector<std::pair<unsigned, unsigned>>{{8, 5}, {12, rows}, {16, width}, {24, gs}, {28, packed}})
        encoding::TqLayout::integer(wire.data() + offset, value, 4);
    for (unsigned row = 0; row < rows; ++row)
        encoding::TqLayout::integer(
            wire.data() + 64 + row * 8,
            row * width * bits / 32 | (std::uint64_t(bits - 1) << 32) | (std::uint64_t(0x3c00) << 40), 8);
    std::fill(wire.begin() + 64 + rows * 8, wire.end(), std::uint8_t(salt));
    return wire;
}

std::shared_ptr<encoding::TqTable> test_table(std::vector<Bytes> images, std::int64_t columns) {
    std::vector<std::shared_ptr<encoding::TqRows>> rows;
    std::size_t payload = 0, count = 0;
    for (auto& image : images) {
        const encoding::TqLayout layout(image.data(), image.size());
        count += layout.rows;
        payload += image.size();
        auto wire = std::make_shared<Bytes>(std::move(image));
        rows.push_back(std::make_shared<encoding::TqRows>(
            wire->size(), [wire](std::uint64_t offset, std::byte* target, std::size_t size) {
                if (offset > wire->size() || size > wire->size() - offset)
                    throw std::out_of_range("TQ oracle source read");
                std::memcpy(target, wire->data() + offset, size);
            }));
    }
    return std::make_shared<encoding::TqTable>(std::move(rows), columns, count, payload);
}

Bytes column_expert(unsigned salt, unsigned stored, unsigned rows) {
    const unsigned bits = (stored / 32) % 2 ? 4 : 3 + salt % 2;
    const unsigned packed = rows * stored * bits / 8;
    Bytes wire(64 + rows * 8 + stored * 2 + packed);
    std::memcpy(wire.data(), "RTRELL06", 8);
    for (const auto [offset, value] :
         std::vector<std::pair<unsigned, unsigned>>{{8, 6}, {12, rows}, {16, stored}, {20, 1}, {28, packed}})
        encoding::TqLayout::integer(wire.data() + offset, value, 4);
    for (unsigned row = 0; row < rows; ++row)
        encoding::TqLayout::integer(
            wire.data() + 64 + row * 8,
            row * stored * bits / 32 | (std::uint64_t(bits - 1) << 32) | (std::uint64_t(0x3400) << 40), 8);
    for (unsigned column = 0; column < stored; ++column)
        encoding::TqLayout::integer(wire.data() + 64 + rows * 8 + column * 2, 0x3c00, 2);
    std::fill(wire.end() - packed, wire.end(), static_cast<std::uint8_t>(salt));
    return wire;
}

} // namespace tyloi::cuda::test::tq_cache_cases
