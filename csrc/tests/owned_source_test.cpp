#include "engine/weights/source/source.h"
#include "engine/io/temporary_file.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
template <class Function> void rejected(Function function, const char* message) {
    bool threw = false;
    try {
        function();
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw, message);
}
struct Directory {
    std::filesystem::path path;
    explicit Directory(const std::filesystem::path& root) {
        path = root / ("owned-source-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(path);
    }
    ~Directory() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

void verify_file(const std::filesystem::path& directory) {
    const std::array<std::byte, 6> payload{std::byte{1},  std::byte{3},  std::byte{7},
                                           std::byte{11}, std::byte{19}, std::byte{23}};
    {
        tyloi::io::TemporaryFile file(directory);
        require(file.write_some(payload.data(), payload.size(), 0) == payload.size(), "temporary write failed");
        std::array<std::byte, 6> actual{};
        require(file.read_some(actual.data(), actual.size(), 0) == actual.size() && actual == payload,
                "temporary positional read changed bytes");
        require(file.truncate(2), "temporary truncate failed");
        require(file.read_some(actual.data(), actual.size(), 0) == 2, "temporary truncate retained old bytes");
    }
    require(std::filesystem::is_empty(directory), "temporary file survived final release");
}

void verify_source(const std::filesystem::path& directory) {
    using tyloi::weights::OwnedRanges;
    using tyloi::weights::Source;
    Source::TensorReader read;
    Source::TensorBatchReader batch;
    std::weak_ptr<const void> lifetime;
    std::vector<std::byte> first(8193), second(131101);
    for (std::size_t i = 0; i < first.size(); ++i)
        first[i] = std::byte((i * 17 + 5) & 255);
    for (std::size_t i = 0; i < second.size(); ++i)
        second[i] = std::byte((i * 29 + 3) & 255);
    tyloi::weights::OwnedRanges::Range a, b;
    {
        tyloi::weights::OwnedRanges source(directory);
        lifetime = source.weak_owner();
        rejected([&] { source.reader(); }, "unpublished source returned a reader");
        a = source.append(first.data(), first.size());
        b = source.append(second.data(), second.size());
        require(a.offset == 0 && b.offset == first.size(), "owned source extents overlap");
        auto stats = source.stats();
        require(stats.backing_bytes == first.size() + second.size() && stats.written_bytes == stats.backing_bytes &&
                    stats.resident_payload_bytes == 0,
                "owned source retained an unaccounted payload copy");
        source.seal();
        read = source.reader();
        batch = source.batch_reader();
        rejected([&] { source.append(first.data(), first.size()); }, "published source accepted a mutation");
        source.abort();
        require(source.stats().sealed && !source.stats().failed, "abort invalidated a published source");
        std::array<std::byte, 11> slice{};
        read(b.offset + 13, slice.data(), slice.size());
        require(std::memcmp(slice.data(), second.data() + 13, slice.size()) == 0, "owned source subrange differs");
        stats = source.stats();
        require(stats.reads == 1 && stats.read_bytes == slice.size(), "owned source read statistics differ");
    }
    require(!lifetime.expired(), "retained reader lost its source");
    std::vector<std::future<void>> concurrent;
    for (int worker = 0; worker < 4; ++worker)
        concurrent.push_back(std::async(std::launch::async, [&, worker] {
            std::vector<std::byte> actual(second.size());
            read(b.offset, actual.data(), actual.size());
            require(actual == second, "concurrent owned source reads changed bytes");
            const auto offset = std::size_t(worker) * 7;
            read(a.offset + offset, actual.data(), first.size() - offset);
            require(std::memcmp(actual.data(), first.data() + offset, first.size() - offset) == 0,
                    "concurrent owned source range differs");
        }));
    for (auto& future : concurrent)
        future.get();
    std::vector<std::byte> x(first.size()), y(second.size());
    batch({{b.offset, y.data(), y.size()}, {a.offset, x.data(), x.size()}});
    require(x == first && y == second, "owned source batch order changed bytes");
    std::fill(x.begin(), x.end(), std::byte{0});
    rejected([&] { batch({{a.offset, x.data(), x.size()}, {b.offset, y.data(), y.size() + 1}}); },
             "owned batch accepted an out-of-bounds range");
    require(x.front() == std::byte{0}, "invalid owned batch modified an earlier destination");
    read = {};
    require(!lifetime.expired(), "batch reader did not retain its backing");
    batch = {};
    require(lifetime.expired(), "owned source survived its last reader");
    require(std::filesystem::is_empty(directory), "owned source file survived its last reader");
}

void verify_failure(const std::filesystem::path& directory) {
    using tyloi::weights::OwnedRanges;
    const std::array<std::byte, 1> payload{std::byte{9}};
    {
        tyloi::weights::OwnedRanges source(directory);
        source.append(payload.data(), payload.size());
        rejected([&] { source.append(nullptr, 1); }, "invalid append unexpectedly succeeded");
        const auto stats = source.stats();
        require(stats.failed && !stats.sealed && stats.backing_bytes == 0 && stats.resident_payload_bytes == 0,
                "failed import retained unpublished backing");
        require(std::filesystem::is_empty(directory), "failed import did not close its file");
        rejected([&] { source.seal(); }, "failed import was published");
        rejected([&] { source.reader(); }, "failed import returned a reader");
    }
    {
        tyloi::weights::OwnedRanges source(directory);
        source.append(payload.data(), payload.size());
        source.abort();
        require(source.stats().failed && source.stats().backing_bytes == 0, "aborted import retained bytes");
        require(std::filesystem::is_empty(directory), "abort did not close its file");
    }
    {
        tyloi::weights::OwnedRanges source(directory);
        source.append(payload.data(), payload.size());
        source.seal();
        source.abort();
        require(source.stats().failed && std::filesystem::is_empty(directory),
                "failed publication without retained readers left its backing alive");
    }
    const auto obstruction = directory / "regular-file";
    {
        std::ofstream output(obstruction);
        output << 'x';
    }
    rejected([&] { tyloi::weights::OwnedRanges source(obstruction / "child"); },
             "unwritable backing path was accepted");
    std::filesystem::remove(obstruction);
    require(std::filesystem::is_empty(directory), "failed source construction left files");
}
} // namespace

int main(int argc, char** argv) {
    try {
        Directory directory(argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::current_path());
        verify_file(directory.path);
        verify_source(directory.path);
        verify_failure(directory.path);
        std::cout << "owned byte source: positional/batched/concurrent reads, accounting, retained lifetime and "
                     "rollback PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
