#include "execution_fixture.h"
#include "capture_fixture.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/ops/projection/tq/rows.h"
#include "engine/weights/rows/tq.h"
#include "engine/weights/encoding/rows.h"
#include "tests/packed_tq_fixture.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <atomic>
#include <chrono>
#include <numeric>
#include <set>
#include <map>
#include <iomanip>
#include "nlohmann/json.hpp"
#ifndef _WIN32
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {
using namespace tyloi;
using Bytes = std::vector<std::uint8_t>;
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
std::shared_ptr<TqRows> memory_rows(std::shared_ptr<Bytes> wire) {
    return std::make_shared<TqRows>(wire->size(), [wire](std::uint64_t at, std::byte* out, std::size_t n) {
        if (at > wire->size() || n > wire->size() - at)
            throw std::out_of_range("fixture read");
        std::memcpy(out, wire->data() + at, n);
    });
}
std::vector<std::uint16_t> host(const Tensor& value) {
    auto dense = value.dense().cpu().contiguous();
    require(dense.scalar_type() == kFloat16, "PLE output must preserve FP16 decode");
    std::vector<std::uint16_t> out(dense.numel());
    std::memcpy(out.data(), dense.data_ptr(), out.size() * 2);
    return out;
}
using Results = std::vector<std::pair<std::string, std::vector<std::uint16_t>>>;
Results exercise(const std::vector<std::shared_ptr<TqTable>>& tables, std::int64_t shard_rows,
                 const std::vector<std::int64_t>& ids, Device device, bool native_paths = false) {
    Results result;
    const std::vector<std::int64_t> shape{std::int64_t(ids.size())};
    result.emplace_back("direct", host(cuda::tq::lookup_rows(tables, shard_rows, ids, device)));
    auto source = weights::TqRead::source(tables, shard_rows);
    auto read = std::make_shared<weights::TqRead>(source);
    auto stage = cuda::tq::make_row_stage(tables, shard_rows, shape, device, read);
    for (const auto* label : {"staged", "cached", "prefetched"}) {
        if (std::string(label) == "prefetched")
            require(read->issue(ids, shape), "prefetch must execute");
        stage->upload(ids, shape);
        stage->decode();
        result.emplace_back(label, host(stage->output()));
        require(result.back().second == result.front().second, "PLE direct/staged/cache/prefetch mismatch");
    }
    if (native_paths) {
        std::vector<Tensor> encoded;
        for (const auto& table : tables)
            encoded.emplace_back(std::make_shared<weights::Rows>(table));
        weights::RowReader native(weights::RowReader::source(std::move(encoded), shard_rows));
        for (const auto* label : {"native", "native_cached", "native_prefetched"}) {
            if (std::string(label) == "native_prefetched")
                require(native.prefetch(ids, shape, false), "native prefetch must execute");
            result.emplace_back(label, host(native.collect(ids, shape, device)));
            require(result.back().second == result.front().second, "native RowReader collect changed decoded bits");
        }
        // A pending prefetch must be replaced when collect receives different
        // IDs with the same shape; a stale packet can otherwise look valid.
        auto changed = ids;
        std::reverse(changed.begin(), changed.end());
        std::vector<std::uint16_t> changed_expected;
        for (std::size_t i = ids.size(); i > 0; --i)
            changed_expected.insert(changed_expected.end(), result.front().second.begin() + (i - 1) * 128,
                                    result.front().second.begin() + i * 128);
        require(native.prefetch(ids, shape, false), "replacement prefetch must execute");
        require(host(native.collect(changed, shape, device)) == changed_expected,
                "native collect consumed stale prefetch IDs");
        const auto empty = native.collect({}, {0}, device);
        require(empty.numel() == 0 && empty.dim() == 2 && empty.size(1) == 128, "empty row collection changed shape");
    }
    // Out-of-bounds IDs must fail before any CUDA decode is submitted.
    for (auto bad : {-1LL, static_cast<long long>((tables.size() - 1) * shard_rows + tables.back()->rows())}) {
        auto invalid = ids;
        invalid[0] = bad;
        bool rejected = false;
        try {
            stage->upload(invalid, shape);
        } catch (const std::out_of_range&) {
            rejected = true;
        }
        require(rejected, "invalid paired row accepted");
    }
    return result;
}
void synthetic(Device device) {
    const test::packed_tq::Fixture a(8, 256, true, 5, 101), b(8, 256, true, 5, 217);
    auto aw = std::make_shared<Bytes>(a.wire()), bw = std::make_shared<Bytes>(b.wire());
    auto ar = memory_rows(aw), br = memory_rows(bw);
    auto table = std::make_shared<TqTable>(std::vector{ar, br}, 128, 32, aw->size() + bw->size(),
                                           std::vector<TqOrigin>{}, std::vector<std::size_t>{}, true);
    require(table->paired_rows() && table->segment_end(0) == 16 && table->segment_end(1) == 32,
            "paired logical segment boundaries");
    require(table->physical_row(3) == 1 && table->column_offset(3) == 128 && table->column_offset(2) == 0,
            "paired logical mapping");
    // Two shards, two segments per shard; every bit rate 1..8 and both phases.
    std::vector<std::int64_t> ids{63, 0, 1, 31, 32, 33, 15, 16, 17, 1, 0};
    for (int i = 0; i < 64; ++i)
        ids.push_back(i);
    auto second = std::make_shared<TqTable>(std::vector{br, ar}, 128, 32, aw->size() + bw->size(),
                                            std::vector<TqOrigin>{}, std::vector<std::size_t>{}, true);
    const std::vector<std::shared_ptr<TqTable>> tables{table, second};
    const auto expected = [&](const std::vector<std::int64_t>& selected) {
        std::vector<std::uint16_t> output;
        for (auto id : selected) {
            const bool reversed = id >= 32;
            id %= 32;
            const auto& fixture = ((id < 16) != reversed) ? a : b;
            const auto local = id % 16;
            for (int col = 0; col < 128; ++col)
                output.push_back(ggml_fp32_to_fp16(fixture.decoded(local / 2, (local % 2) * 128 + col)));
        }
        return output;
    };
    const auto result = exercise(tables, 32, ids, device, true);
    require(result.front().second == expected(ids), "paired decode differs from independent CPU ring reference");
    // A small packet mixes cached even rows with uncached odd partners. The
    // missing rows occupy noncontiguous slots across both logical shards.
    const std::vector<std::int64_t> warm_ids{0, 2, 4, 6, 32, 34, 36, 38};
    const std::vector<std::int64_t> mixed_cache_ids{0, 1, 34, 35, 6, 7, 38, 39};
    const std::vector<std::int64_t> small_shape{8};
    auto small_read = std::make_shared<weights::TqRead>(weights::TqRead::source(tables, 32));
    auto small_stage = cuda::tq::make_row_stage(tables, 32, small_shape, device, small_read);
    for (const auto& selected : {warm_ids, mixed_cache_ids}) {
        small_stage->upload(selected, small_shape);
        small_stage->decode();
        require(host(small_stage->output()) == expected(selected),
                "interleaved cached/missing paired rows changed output positions or phase");
    }
    // Reuse one captured decode with new phase, row order and shard selections.
    const std::vector<std::int64_t> shape{std::int64_t(ids.size())};
    auto read = std::make_shared<weights::TqRead>(weights::TqRead::source(tables, 32));
    auto stage = cuda::tq::make_row_stage(tables, 32, shape, device, read);
    stage->upload(ids, shape);
    stage->decode();
    (void)host(stage->output());
    auto pool = cuda::GraphPoolLease::acquire(cuda::default_context(device.index), mfq_current_cuda_stream());
    cuda::DecodeWindow window(mfq_current_cuda_stream());
    cuda::test::capture_test_window(window, [&] { stage->decode(); }, [] {});
    auto alternate = ids;
    std::reverse(alternate.begin(), alternate.end());
    for (auto& id : alternate)
        id ^= 1;
    for (const auto& selected : {alternate, ids, alternate}) {
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
        stage->upload_graph(selected, shape);
        window.run();
        require(host(stage->output()) == expected(selected), "paired graph replay retained stale row phase");
    }
    bool rejected = false;
    try {
        table->slice_rows(0, 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "paired projection slice lost ring phase");
    for (bool columns : {false, true}) {
        const test::packed_tq::Fixture fixture(8, 256, columns, 5, 311);
        auto wire = std::make_shared<Bytes>(fixture.wire());
        auto ordinary = std::make_shared<TqTable>(std::vector{memory_rows(wire)}, 128, 8, wire->size(),
                                                  std::vector<TqOrigin>{}, std::vector<std::size_t>{}, true);
        require(!ordinary->paired_rows(), "ordinary padded table became paired");
        const std::vector<std::int64_t> selected{7, 0, 1, 2, 3, 4, 5, 6, 7, 1};
        const auto actual = exercise({ordinary}, 8, selected, device, true);
        std::vector<std::uint16_t> reference;
        for (auto row : selected)
            for (int col = 0; col < 128; ++col)
                reference.push_back(ggml_fp32_to_fp16(fixture.decoded(row, col)));
        require(actual.front().second == reference, "ordinary padded TQ regression");
        const std::vector<std::int64_t> mixed_ids{0, 1, 15, 16, 31, 32, 33, 39, 1, 32};
        const auto mixed = exercise({table, ordinary}, 32, mixed_ids, device, true);
        std::vector<std::uint16_t> mixed_expected;
        for (auto id : mixed_ids)
            for (int col = 0; col < 128; ++col) {
                const float value = id < 32 ? (id < 16 ? a : b).decoded((id % 16) / 2, (id % 2) * 128 + col)
                                            : fixture.decoded(id - 32, col);
                mixed_expected.push_back(ggml_fp32_to_fp16(value));
            }
        require(mixed.front().second == mixed_expected, "mixed paired/ordinary source changed row geometry");
    }
    std::cout
        << "paired PLE: 1..8-bit phases, duplicate/edge IDs, distinct shards/segments, direct/staged/cache/prefetch, "
           "changing graph replay, ordinary/mixed rows, interleaved cache hits/misses and prefetch replacement PASS\n";
}
void records(const std::filesystem::path& manifest, const std::filesystem::path& directory, Device device) {
    std::ifstream input(manifest);
    require(bool(input), "cannot read record manifest");
    std::filesystem::create_directories(directory);
    std::string line;
    std::size_t index = 0;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream fields(line);
        std::string path, offset, size, rows;
        require(bool(std::getline(fields, path, '\t') && std::getline(fields, offset, '\t') &&
                     std::getline(fields, size, '\t') && std::getline(fields, rows, '\t')),
                "expected FILE OFFSET NBYTES LOGICAL_ROWS TSV");
        const auto start = std::stoull(offset), bytes = std::stoull(size), logical = std::stoull(rows);
        auto file = std::make_shared<std::ifstream>(path, std::ios::binary);
        require(bool(*file), "cannot open record file");
        auto mutex = std::make_shared<std::mutex>();
        TqRead read = [file, mutex, start, bytes](std::uint64_t at, std::byte* out, std::size_t n) {
            if (at > bytes || n > bytes - at)
                throw std::out_of_range("record read bounds");
            std::lock_guard lock(*mutex);
            file->clear();
            file->seekg(start + at);
            file->read(reinterpret_cast<char*>(out), n);
            if (!*file)
                throw std::runtime_error("short record read");
        };
        (void)tq_tensor_shape(bytes, read, {std::int64_t(logical), 128});
        auto segment = std::make_shared<TqRows>(bytes, read);
        auto table = std::make_shared<TqTable>(std::vector{segment}, 128, logical, bytes, std::vector<TqOrigin>{},
                                               std::vector<std::size_t>{}, true);
        require(table->paired_rows(), "manifest record is not paired PLE");
        require(logical >= 4 && logical <= INT32_MAX, "record logical count invalid");
        const std::vector<std::int64_t> ids{0,
                                            1,
                                            2,
                                            3,
                                            std::int64_t(logical - 2),
                                            std::int64_t(logical - 1),
                                            std::int64_t(logical / 2),
                                            std::int64_t(logical / 2 + 1),
                                            1,
                                            0,
                                            std::int64_t(logical - 1)};
        const auto outputs = exercise({table}, logical, ids, device, true);
        const auto prefix = directory / std::to_string(index);
        std::ofstream idfile(prefix.string() + ".ids.txt");
        for (auto id : ids)
            idfile << id << '\n';
        for (const auto& [name, data] : outputs) {
            std::ofstream output(prefix.string() + "." + name + ".f16", std::ios::binary);
            output.write(reinterpret_cast<const char*>(data.data()), data.size() * 2);
            require(bool(output), "cannot write decoded rows");
        }
        std::cout << "record " << index++ << " rows=" << logical << " paths=" << outputs.size() << " PASS\n";
    }
    require(index > 0, "empty record manifest");
}

struct ReadCounts {
    std::atomic<std::uint64_t> calls{0}, bytes{0};
    void reset() {
        calls = 0;
        bytes = 0;
    }
};
struct BenchTables {
    std::vector<std::shared_ptr<TqTable>> tables;
    std::shared_ptr<ReadCounts> counts = std::make_shared<ReadCounts>();
    std::string name;
    std::int64_t shard_rows = 0;
    void add(std::size_t bytes, TqRead underlying, std::int64_t rows) {
        auto counter = counts;
        TqRead read = [counter, underlying](std::uint64_t offset, std::byte* out, std::size_t size) {
            counter->calls.fetch_add(1, std::memory_order_relaxed);
            counter->bytes.fetch_add(size, std::memory_order_relaxed);
            underlying(offset, out, size);
        };
        auto segment = std::make_shared<TqRows>(bytes, std::move(read));
        require(!shard_rows || shard_rows == rows, "bench shards must have equal logical rows");
        shard_rows = rows;
        tables.push_back(std::make_shared<TqTable>(std::vector{segment}, 128, rows, bytes, std::vector<TqOrigin>{},
                                                   std::vector<std::size_t>{}, true));
        require(tables.back()->paired_rows(), "bench requires paired PLE");
    }
};
BenchTables synthetic_bench(int bits, int shards) {
    constexpr unsigned rows = 65536, width = 256;
    const auto packed = std::size_t(rows) * width * bits / 8;
    auto wire = std::make_shared<Bytes>(64 + rows * 8 + width * 2 + packed, 0);
    std::memcpy(wire->data(), "RTRELL05", 8);
    for (auto [at, value] : std::vector<std::pair<unsigned, unsigned>>{
             {8, 5}, {12, rows}, {16, width}, {20, 1}, {24, 32}, {28, unsigned(packed)}})
        TqLayout::integer(wire->data() + at, value, 4);
    for (unsigned row = 0; row < rows; ++row)
        TqLayout::integer(wire->data() + 64 + row * 8,
                          std::uint64_t(row) * width * bits / 32 | (std::uint64_t(bits - 1) << 32) |
                              (std::uint64_t(0x3c00) << 40),
                          8);
    for (unsigned col = 0; col < width; ++col)
        TqLayout::integer(wire->data() + 64 + rows * 8 + col * 2, 0x3800 + col, 2);
    for (std::size_t i = 64 + rows * 8 + width * 2; i < wire->size(); ++i)
        (*wire)[i] = std::uint8_t(i * 79 + i / 7);
    BenchTables result;
    result.name = "synthetic_tq" + std::to_string(bits);
    for (int shard = 0; shard < shards; ++shard)
        result.add(
            wire->size(),
            [wire](auto at, auto out, auto n) {
                if (at > wire->size() || n > wire->size() - at)
                    throw std::out_of_range("bench source");
                std::memcpy(out, wire->data() + at, n);
            },
            rows * 2);
    return result;
}
#ifndef _WIN32
struct MappedBenchFile {
    int fd = -1;
    void* data = MAP_FAILED;
    std::size_t size = 0;
    explicit MappedBenchFile(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        require(fd >= 0, "bench open failed");
        struct stat stat{};
        if (fstat(fd, &stat) != 0) {
            ::close(fd);
            throw std::runtime_error("bench stat failed");
        }
        size = stat.st_size;
        data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (data == MAP_FAILED) {
            ::close(fd);
            throw std::runtime_error("bench mmap failed");
        }
    }
    ~MappedBenchFile() {
        if (data != MAP_FAILED)
            munmap(data, size);
        if (fd >= 0)
            ::close(fd);
    }
};
BenchTables records_bench(const std::filesystem::path& manifest) {
    BenchTables result;
    result.name = manifest.filename().string();
    std::ifstream input(manifest);
    require(bool(input), "bench manifest open failed");
    std::map<std::string, std::shared_ptr<MappedBenchFile>> mappings;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream fields(line);
        std::string path, offset, size, rows;
        require(bool(std::getline(fields, path, '\t') && std::getline(fields, offset, '\t') &&
                     std::getline(fields, size, '\t') && std::getline(fields, rows, '\t')),
                "expected bench TSV");
        const auto start = std::stoull(offset), bytes = std::stoull(size), logical = std::stoull(rows);
        auto& mapped = mappings[path];
        if (!mapped)
            mapped = std::make_shared<MappedBenchFile>(path);
        require(start <= mapped->size && bytes <= mapped->size - start, "bench record bounds");
        result.add(
            bytes,
            [mapped, start, bytes](auto at, auto out, auto n) {
                if (at > bytes || n > bytes - at)
                    throw std::out_of_range("bench record read");
                std::memcpy(out, static_cast<const std::byte*>(mapped->data) + start + at, n);
            },
            logical);
    }
    require(!result.tables.empty(), "empty bench manifest");
    return result;
}
#endif
std::vector<std::int64_t> bench_ids(const BenchTables& source, int count, const std::string& pattern, int epoch) {
    std::vector<std::int64_t> ids;
    ids.reserve(count);
    const auto shards = source.tables.size();
    // Advance cold batches without collisions; mix the row index to exercise
    // sparse pages. Pair/duplicate partners stay in the same logical shard.
    for (int i = 0; i < count; ++i) {
        const auto ordinal = pattern == "repeat" ? i / 4 : i;
        const auto pair = pattern == "pairs" ? ordinal / 2 : ordinal;
        const auto shard = std::size_t(pair) % shards;
        const auto rank = std::uint64_t(epoch) * std::uint64_t(count + 1) + std::uint64_t(pair) / shards;
        const auto ring = (rank * 7919 + 1237) % std::uint64_t(source.shard_rows / 2);
        const auto phase = pattern == "pairs" ? ordinal % 2 : int(rank % 2);
        ids.push_back(shard * source.shard_rows + ring * 2 + phase);
    }
    return ids;
}
double quantile(std::vector<double> values, double q) {
    std::sort(values.begin(), values.end());
    return values[std::min(values.size() - 1, std::size_t(q * (values.size() - 1)))];
}
void bench_case(BenchTables& source, int count, const std::string& pattern, const std::string& mode, int iterations,
                Device device) {
    using Clock = std::chrono::steady_clock;
    const auto micros = [](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
    const auto ids = bench_ids(source, count, pattern, 0);
    const std::vector<std::int64_t> shape{count};
    auto reader_source = weights::TqRead::source(source.tables, source.shard_rows);
    auto reader = std::make_shared<weights::TqRead>(reader_source);
    auto stage = cuda::tq::make_row_stage(source.tables, source.shard_rows, shape, device, reader);
    std::vector<Tensor> table_tensors;
    for (const auto& table : source.tables)
        table_tensors.emplace_back(std::make_shared<weights::Rows>(table));
    weights::RowReader native_reader(weights::RowReader::source(std::move(table_tensors), source.shard_rows));
    cuda::Event begin(cudaEventDefault), end(cudaEventDefault);
    const auto stream = mfq_current_cuda_stream();
    // Sample native packet geometry outside timing. This remains valid if a
    // later implementation deduplicates physical rings instead of logical IDs.
    std::vector<std::uint8_t> packet(count * reader->stride());
    auto selected = reader->collect(ids, shape, packet.data(), packet.size());
    std::size_t packet_bytes = count * sizeof(TrellisProjectionView) + selected.rows.size() * reader->stride();
    std::set<std::int64_t> unique(ids.begin(), ids.end()), physical;
    for (auto id : ids)
        physical.insert(id / 2);
    std::vector<double> totals, uploads, prefetches, kernels;
    std::uint64_t read_calls = 0, read_bytes = 0;
    for (int repeat = -3; repeat < iterations; ++repeat) {
        const auto current =
            (mode == "stage_miss" || mode == "prefetch_miss") ? bench_ids(source, count, pattern, repeat + 4) : ids;
        source.counts->reset();
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto started = Clock::now();
        double upload_us = 0, prefetch_us = 0, kernel_us = 0;
        if (mode == "direct" || mode == "row_reader" || mode == "row_reader_prefetch" || mode == "fresh_stage") {
            Tensor value;
            if (mode == "direct")
                value = cuda::tq::lookup_rows(source.tables, source.shard_rows, current, device);
            else if (mode == "fresh_stage") {
                auto fresh = cuda::tq::make_row_stage(source.tables, source.shard_rows, shape, device, reader);
                fresh->upload(current, shape);
                fresh->decode();
                value = fresh->output();
            } else {
                if (mode == "row_reader_prefetch")
                    require(native_reader.prefetch(current, shape, false), "native prefetch skipped");
                value = native_reader.collect(current, shape, device);
            }
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            auto t = Clock::now();
            if (mode == "prefetch_miss" || mode == "prefetch_cached") {
                require(reader->issue(current, shape), "bench prefetch was skipped");
                prefetch_us = micros(t, Clock::now());
            }
            t = Clock::now();
            stage->upload(current, shape);
            upload_us = micros(t, Clock::now());
            begin.record(stream);
            stage->decode();
            end.record(stream);
            end.synchronize();
            float elapsed = 0;
            TYLOINFER_CUDA_CHECK(cudaEventElapsedTime(&elapsed, begin.get(), end.get()));
            kernel_us = elapsed * 1000;
        }
        const auto total = micros(started, Clock::now());
        if (repeat >= 0) {
            totals.push_back(total);
            uploads.push_back(upload_us);
            prefetches.push_back(prefetch_us);
            kernels.push_back(kernel_us);
            read_calls += source.counts->calls.load();
            read_bytes += source.counts->bytes.load();
        }
    }
    const auto mean = [](const auto& values) {
        return std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    };
    nlohmann::json output{
        {"dataset", source.name},
        {"shards", source.tables.size()},
        {"ids", count},
        {"pattern", pattern},
        {"mode", mode},
        {"iterations", iterations},
        {"mapped", stage->mapped_rows()},
        {"unique_logical", unique.size()},
        {"unique_physical", physical.size()},
        {"packet_images", selected.rows.size()},
        {"packet_stride_bytes", reader->stride()},
        {"packet_upload_bytes", stage->mapped_rows() ? 0 : packet_bytes},
        {"packet_exposed_bytes", packet_bytes},
        {"packet_bytes_scope", "one full-shard collect packet; excludes construction and index copies"},
        {"source_read_calls_mean", double(read_calls) / iterations},
        {"source_read_bytes_mean", double(read_bytes) / iterations},
        {"host_us_mean", mean(totals)},
        {"host_us_p50", quantile(totals, .5)},
        {"host_us_p95", quantile(totals, .95)},
        {"upload_host_us_mean", mean(uploads)},
        {"prefetch_issue_host_us_mean", mean(prefetches)},
        {"decode_gpu_us_mean",
         (mode == "direct" || mode == "row_reader" || mode == "row_reader_prefetch" || mode == "fresh_stage")
             ? nlohmann::json(nullptr)
             : nlohmann::json(mean(kernels))}};
    std::cout << output.dump() << '\n' << std::flush;
}
void benchmark(BenchTables& source, int iterations, Device device) {
    require(iterations > 0 && iterations <= 1000, "bench iterations must be in [1,1000]");
    for (int count : {4, 16, 128, 1024, 2048})
        for (const auto* pattern : {"unique", "pairs", "repeat"})
            for (const auto* mode : {"direct", "fresh_stage", "row_reader", "row_reader_prefetch", "stage_miss",
                                     "cached", "prefetch_miss", "prefetch_cached"})
                bench_case(source, count, pattern, mode, iterations, device);
}

void cpu_benchmark(BenchTables& source, int iterations) {
    using Clock = std::chrono::steady_clock;
    require(iterations > 0 && iterations <= 1000, "CPU benchmark iterations invalid");
    for (int count : {4, 16, 32, 128, 2048})
        for (bool cached : {false, true}) {
            const std::vector<std::int64_t> shape{count};
            std::vector<std::vector<std::int64_t>> batches;
            for (int i = 0; i < iterations + 3; ++i)
                batches.push_back(bench_ids(source, count, "unique", cached ? 0 : i));
            // Touch only the selected source pages using a disposable reader. The
            // timed readers below receive fresh row caches for both policy arms.
            {
                weights::TqRead warm(weights::TqRead::source(source.tables, source.shard_rows));
                std::vector<std::uint8_t> packet(count * warm.stride());
                for (const auto& ids : batches)
                    (void)warm.collect(ids, shape, packet.data(), packet.size());
            }
            for (bool parallel : {true, false}) {
                std::vector<std::shared_ptr<TqTable>> tables;
                for (const auto& table : source.tables) {
                    std::vector<std::shared_ptr<TqRows>> segments;
                    for (std::size_t i = 0; i < table->segment_count(); ++i)
                        segments.push_back(std::make_shared<TqRows>(table->segment(i)));
                    tables.push_back(std::make_shared<TqTable>(std::move(segments), table->width(), table->rows(),
                                                               table->storage_bytes(), std::vector<TqOrigin>{},
                                                               std::vector<std::size_t>{}, parallel));
                }
                weights::TqRead read(weights::TqRead::source(tables, source.shard_rows));
                std::vector<std::uint8_t> packet(count * read.stride());
                std::vector<double> elapsed;
                std::uint64_t calls = 0, bytes = 0;
                for (int i = 0; i < iterations + 3; ++i) {
                    source.counts->reset();
                    const auto begin = Clock::now();
                    auto selection = read.collect(batches[i], shape, packet.data(), packet.size());
                    const auto end = Clock::now();
                    require(selection.inverse.size() == std::size_t(count), "CPU collect omitted IDs");
                    if (i >= 3) {
                        elapsed.push_back(std::chrono::duration<double, std::micro>(end - begin).count());
                        calls += source.counts->calls.load();
                        bytes += source.counts->bytes.load();
                    }
                }
                nlohmann::json out{{"suite", "cpu_collect"},
                                   {"dataset", source.name},
                                   {"shards", tables.size()},
                                   {"ids", count},
                                   {"pattern", "unique"},
                                   {"row_cache", cached ? "warm" : "miss"},
                                   {"source_pages", "selected pages touched before both arms"},
                                   {"parallel_reads", parallel},
                                   {"iterations", iterations},
                                   {"host_us_mean", std::accumulate(elapsed.begin(), elapsed.end(), 0.0) / iterations},
                                   {"host_us_p50", quantile(elapsed, .5)},
                                   {"host_us_p95", quantile(elapsed, .95)},
                                   {"source_read_calls_mean", double(calls) / iterations},
                                   {"source_read_bytes_mean", double(bytes) / iterations}};
                std::cout << out.dump() << '\n' << std::flush;
            }
        }
}

} // namespace
#include "decode_host_chain_fixture.h"

int main(int argc, char** argv) try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    TestExecution execution;
    if ((argc == 2 || argc == 3) &&
        (std::string(argv[1]) == "--host-chain" || std::string(argv[1]) == "--host-chain-reverse"))
        tyloi::cuda::test::decode_host_chain(argc == 3 ? std::stoi(argv[2]) : 200, execution.device,
                                             std::string(argv[1]) == "--host-chain-reverse");
    else if (argc == 2 && std::string(argv[1]) == "--readout-contract")
        tyloi::cuda::test::decode_readout_contract(execution.device);
    else if (argc == 4 && std::string(argv[1]) == "--records")
        records(argv[2], argv[3], execution.device);
    else if ((argc == 2 || argc == 3) && std::string(argv[1]) == "--bench") {
        const int iterations = argc == 3 ? std::stoi(argv[2]) : 20;
        for (int bits : {4, 8})
            for (int shards : {1, 128}) {
                auto tables = synthetic_bench(bits, shards);
                benchmark(tables, iterations, execution.device);
            }
    }
#ifndef _WIN32
    else if ((argc == 3 || argc == 4) && std::string(argv[1]) == "--bench-cpu-records") {
        auto tables = records_bench(argv[2]);
        cpu_benchmark(tables, argc == 4 ? std::stoi(argv[3]) : 100);
    } else if ((argc == 3 || argc == 4) && std::string(argv[1]) == "--bench-records") {
        auto tables = records_bench(argv[2]);
        benchmark(tables, argc == 4 ? std::stoi(argv[3]) : 20, execution.device);
    }
#endif
    else if (argc == 1)
        synthetic(execution.device);
    else
        throw std::invalid_argument(
            "usage: paired-ple-test [--records records.tsv output-directory | --bench [iterations] | --bench-records "
            "records.tsv [iterations] | --bench-cpu-records records.tsv [iterations]]");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
