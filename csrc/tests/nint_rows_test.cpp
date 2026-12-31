#include "tests/support/check.h"
#include "engine/tensor/encoding/readers/nint_rows.h"
#include "engine/weights/tables/rows.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

using tyloi::test::require;

namespace {
std::vector<std::uint8_t> make_table() {
    constexpr std::uint32_t rows = 4, width = 4, groups = 2;
    std::vector<std::uint8_t> data(42 + rows * 4 + groups * 2 + 4, 0);
    const auto write = [&](std::size_t offset, auto value) {
        std::memcpy(data.data() + offset, &value, sizeof(value));
    };
    write(0, std::uint8_t(2));
    write(1, std::uint8_t(2));
    write(2, std::int32_t(2));
    write(6, std::int32_t(0));
    write(10, std::int32_t(width));
    write(14, std::uint32_t(2));
    write(18, std::int64_t(rows));
    write(26, std::int64_t(width));
    write(34, rows);
    write(38, groups);
    for (std::size_t row = 0; row < rows; ++row) {
        write(42 + row * 2, std::uint16_t(0x3c00 + row));
        write(42 + rows * 2 + row * 2, std::uint16_t(0x3c00));
    }
    return data;
}

tyloi::encoding::NintRowBatch read(const std::vector<std::uint8_t>& data, bool parallel, int threads,
                                   std::atomic<int>& calls) {
    tyloi::encoding::NintRows table(
        data.size(),
        [&data, &calls](std::size_t offset, std::uint8_t* output, std::size_t bytes) {
            ++calls;
            std::memcpy(output, data.data() + offset, bytes);
        },
        parallel);
    const std::int64_t selected[] = {3, 0, 2, 1};
    tyloi::encoding::NintRowBatch result;
    tyloi::weights::append_nint_rows(table, selected, 4, result, threads);
    result.validate();
    return result;
}
} // namespace

int main() {
    const auto data = make_table();
    std::atomic<int> serial_calls = 0, parallel_calls = 0;
    const auto serial = read(data, true, 1, serial_calls);
    const auto parallel = read(data, true, 4, parallel_calls);
    require(serial.packed() == parallel.packed());
    require(serial.descriptors() == parallel.descriptors());
    require(serial.source_bytes_read() == parallel.source_bytes_read());
    require(parallel_calls > 0 && parallel_calls.load() == serial_calls.load());
    const tyloi::encoding::NintRows table(data.data(), data.size());
    const std::int64_t invalid[] = {0, table.rows()};
    auto existing = serial;
    try {
        tyloi::weights::append_nint_rows(table, invalid, 2, existing, 4);
        require(false);
    } catch (const std::out_of_range&) {
    }
    require(existing.packed() == serial.packed() && existing.descriptors() == serial.descriptors());
}
