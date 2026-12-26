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
#include "nlohmann/json.hpp"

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
    else if (argc == 1)
        synthetic(execution.device);
    else
        throw std::invalid_argument("usage: paired-ple-test [--records records.tsv output-directory]");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
