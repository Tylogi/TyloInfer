#include "gguf_prefill_fusion_cases.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph/row_stage.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/weights/tables/rows.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/weights/source/source.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <future>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace tyloi::cuda::test {
namespace row_prefetch_detail {

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

struct RowImage {
    static constexpr std::int64_t width = 256;
    const std::size_t stride = ggml_row_size(GGML_TYPE_Q4_0, width);
    std::vector<std::byte> bytes;
    std::vector<float> decoded;
    const std::thread::id caller = std::this_thread::get_id();
    mutable std::mutex mutex;
    std::vector<std::int64_t> reads;
    std::size_t batches = 0;
    std::atomic<bool> fail_next{false}, failed_on_worker{false};

    RowImage(std::int64_t rows, int shard) : bytes(std::size_t(rows) * stride), decoded(std::size_t(rows * width)) {
        std::array<float, width> values;
        for (std::int64_t row = 0; row < rows; ++row) {
            for (std::int64_t column = 0; column < width; ++column)
                values[column] =
                    float(((column * 7 + row * 11 + shard * 13) % 43) - 21) * float(row + shard * 3 + 1) / 128.f;
            auto* output = reinterpret_cast<block_q4_0*>(bytes.data() + row * stride);
            quantize_row_q4_0_ref(values.data(), output, width);
            dequantize_row_q4_0(output, decoded.data() + row * width, width);
        }
    }

    void copy(std::uint64_t offset, std::byte* output, std::size_t size) {
        require(size == stride && offset % stride == 0 && offset < bytes.size() && output,
                "row prefetch requested an unbounded or partial fixture row");
        if (fail_next.exchange(false)) {
            failed_on_worker = std::this_thread::get_id() != caller;
            throw std::runtime_error("row prefetch fixture read failure");
        }
        std::lock_guard lock(mutex);
        reads.push_back(std::int64_t(offset / stride));
        std::memcpy(output, bytes.data() + offset, size);
    }

    std::vector<std::int64_t> readset() const {
        std::lock_guard lock(mutex);
        auto result = reads;
        std::sort(result.begin(), result.end());
        return result;
    }

    void expect(std::vector<std::int64_t> expected, const char* message) const {
        std::sort(expected.begin(), expected.end());
        // Keep duplicates in the recorded set: repeated physical reads must fail.
        require(readset() == expected, message);
    }
};

class Source final : public weights::Source {
  public:
    std::vector<std::shared_ptr<RowImage>> images;
    std::vector<weights::TensorMetadata> records;
    const bool parallel, batched;

    Source(std::vector<std::int64_t> rows, bool batch, bool concurrent = true) : parallel(concurrent), batched(batch) {
        for (std::size_t shard = 0; shard < rows.size(); ++shard) {
            auto image = std::make_shared<RowImage>(rows[shard], int(shard));
            records.push_back({"rows." + std::to_string(shard), "GGUF_Q4_0", "GGUF_Q4_0",
                               std::vector<std::int64_t>{rows[shard], RowImage::width}, image->bytes.size()});
            images.push_back(std::move(image));
        }
    }

    const std::vector<std::filesystem::path>& source_paths() const noexcept override {
        static const std::vector<std::filesystem::path> empty;
        return empty;
    }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override {
        static const std::unordered_map<std::string, std::string> empty;
        return empty;
    }
    const std::vector<weights::TensorMetadata>& tensors() const noexcept override { return records; }
    const weights::TensorMetadata* find_tensor(std::string_view name) const noexcept override {
        for (const auto& record : records)
            if (record.name == name)
                return &record;
        return nullptr;
    }
    std::shared_ptr<RowImage> image(std::string_view name) const {
        for (std::size_t i = 0; i < records.size(); ++i)
            if (records[i].name == name)
                return images[i];
        throw std::out_of_range("row prefetch fixture tensor");
    }
    bool supports_parallel_tensor_reads() const noexcept override { return parallel; }
    TensorReader tensor_reader(std::string_view name) const override {
        return [data = image(name)](std::uint64_t offset, std::byte* output, std::size_t size) {
            data->copy(offset, output, size);
        };
    }
    TensorBatchReader tensor_batch_reader(std::string_view name) const override {
        if (!batched)
            return {};
        return [data = image(name)](const std::vector<encoding::ReadSpan>& spans) {
            {
                std::lock_guard lock(data->mutex);
                ++data->batches;
            }
            for (const auto& span : spans)
                data->copy(span.offset, span.destination, span.size);
        };
    }
    void read_range_into(std::string_view name, std::uint64_t offset, std::byte* output,
                         std::size_t size) const override {
        image(name)->copy(offset, output, size);
    }
    const std::vector<std::string>& assets() const noexcept override {
        static const std::vector<std::string> empty;
        return empty;
    }
    bool has_asset(std::string_view) const noexcept override { return false; }
    std::vector<std::byte> read_asset(std::string_view) const override {
        throw std::out_of_range("row prefetch fixture asset");
    }

    std::shared_ptr<const weights::RowReader::Source> reader_source(bool alias = false) const {
        std::vector<tensor::Tensor> tables;
        for (const auto& record : records) {
            auto rows = std::make_shared<weights::GgufRows>(*this, record.name);
            tables.emplace_back(std::make_shared<weights::Rows>(std::move(rows)));
        }
        if (alias)
            tables.push_back(tables.front());
        return weights::RowReader::source(std::move(tables), 11);
    }
};

void same_rows(const tensor::Tensor& output, const Source& source, const std::vector<std::int64_t>& ids,
               const std::vector<std::int64_t>& shape, bool alias = false) {
    auto expected_shape = shape;
    expected_shape.push_back(RowImage::width);
    const auto value = output.dense().to(tensor::kCPU, tensor::kFloat32).contiguous();
    require(value.sizes().vec() == expected_shape && output.scalar_type() == tensor::kFloat16,
            "row prefetch changed output shape or CUDA precision");
    for (std::size_t row = 0; row < ids.size(); ++row) {
        const auto& image = source.images[alias ? 0 : std::size_t(ids[row] / 11)];
        for (std::int64_t column = 0; column < RowImage::width; ++column) {
            const auto exact = image->decoded[(ids[row] % 11) * RowImage::width + column];
            const auto rounded = ggml_fp16_to_fp32(ggml_fp32_to_fp16(exact));
            require(value.data_ptr<float>()[row * RowImage::width + column] == rounded,
                    "row prefetch changed shard, duplicate, tail or row order");
        }
    }
}

void shards(tensor::Device device, bool batched, bool alias) {
    Source source(alias ? std::vector<std::int64_t>{11} : std::vector<std::int64_t>{11, 7}, batched);
    weights::RowReader reader(source.reader_source(alias));
    std::vector<std::set<std::int64_t>> expected(source.images.size());
    const auto rows = alias ? 22 : 18;
    for (const int count : {9, 17, 33}) {
        const std::vector<std::int64_t> shape{1, count};
        std::vector<std::int64_t> ids(count);
        for (int row = 0; row < count; ++row) {
            ids[row] = (row * 7) % rows;
            expected[alias ? 0 : std::size_t(ids[row] / 11)].insert(ids[row] % 11);
        }
        require(reader.prefetch(ids, shape, false), "parallel PLE provider did not prefetch");
        same_rows(reader.collect(ids, shape, device), source, ids, shape, alias);
        for (std::size_t shard = 0; shard < source.images.size(); ++shard)
            source.images[shard]->expect({expected[shard].begin(), expected[shard].end()},
                                         "multi-shard PLE read an extra, omitted or repeated row");
    }
    for (const auto& image : source.images)
        require((image->batches > 0) == batched, "PLE did not use the provider's batch capability");
    for (const std::int64_t invalid : {-1, rows, rows + 11}) {
        bool rejected = false;
        try {
            reader.prefetch({invalid}, {1}, false);
        } catch (const std::out_of_range&) {
            rejected = true;
        }
        require(rejected, "row prefetch accepted an invalid shard or partial-shard tail");
    }
    for (std::size_t shard = 0; shard < source.images.size(); ++shard)
        source.images[shard]->expect({expected[shard].begin(), expected[shard].end()},
                                     "invalid PLE request reached the source");
}

void cancellation(tensor::Device device, bool batched) {
    Source source({11}, batched);
    const auto shared = source.reader_source();
    {
        weights::RowReader cancelled(shared);
        require(cancelled.prefetch({7, 1, 7}, {3}, false), "cold PLE cancellation did not submit");
    }
    source.images[0]->expect({1, 7}, "cancelling PLE did not finish exactly its unique readset");
    {
        weights::RowReader cancelled(shared);
        require(cancelled.prefetch({3, 10, 0}, {3}, false), "second PLE cancellation did not submit");
    }
    source.images[0]->expect({0, 1, 3, 7, 10}, "cancelling PLE lost completed cached rows");
    {
        weights::RowReader cancelled(shared);
        require(cancelled.prefetch({0, 1, 1}, {3}, false), "cached PLE cancellation did not submit");
    }
    source.images[0]->expect({0, 1, 3, 7, 10}, "cancelling cached PLE repeated source reads");
    weights::RowReader reader(shared);
    const std::vector<std::int64_t> ids{7, 1, 7, 3, 10, 0};
    same_rows(reader.collect(ids, {6}, device), source, ids, {6});
    source.images[0]->expect({0, 1, 3, 7, 10}, "collect after cancellation changed the exact five-row readset");
}

void stage_cache(tensor::Device device, bool batched) {
    Source source({11}, batched);
    const auto shared = source.reader_source();
    weights::RowReader reader(shared);
    std::size_t pinned = 0;
    const auto growth = weights::RowReader::stage_growth(shared, {3}, device, &pinned);
    require(growth == weights::RowReader::stage_growth(shared, {3}, device) && growth.front().first.is_cpu() &&
                pinned > 0 && pinned < growth.front().second,
            "GGUF row accounting includes pageable source bytes in the pinned subset");
    const auto host_before = memory::tensor_host_bytes.load();
    auto stage = reader.stage({3}, device);
    require(memory::tensor_host_bytes.load() == host_before + pinned,
            "GGUF row accounting differs from the pinned stage allocation");
    auto cpu_pinned = pinned;
    weights::RowReader::stage_growth(shared, {3}, tensor::Device(tensor::kCPU), &cpu_pinned);
    require(cpu_pinned == 0, "CPU GGUF row growth included pinned memory");
    const auto address = stage->output().dense().data_ptr();
    DecodeWindow window(current_stream(device.index).stream());
    window.prepare_pool();
    auto recording = window.begin_capture();
    while (recording->next()) {
        stage->decode();
        if (recording->finish()) {
            recording->pause();
            recording->resume();
        }
    }
    recording->complete();
    source.images[0]->expect({}, "row graph capture read source payloads");
    for (const std::vector<std::int64_t> ids : {std::vector<std::int64_t>{7, 1, 7}, {3, 10, 0}, {7, 1, 7}}) {
        stage->upload(ids, {3});
        window.run();
        same_rows(stage->output(), source, ids, {3});
        require(stage->output().dense().data_ptr() == address, "row Graph replay moved its output");
    }
    source.images[0]->expect({0, 1, 3, 7, 10}, "row stage must read exactly five unique source rows");
}

void serial_and_failure(tensor::Device device, bool batched) {
    Source serial({11}, batched, false);
    weights::RowReader serial_reader(serial.reader_source());
    require(!serial_reader.prefetch({1, 2}, {2}, false),
            "PLE scheduled concurrent reads for a provider with a shared seek cursor");
    serial.images[0]->expect({}, "serial-only provider was read during prefetch");
    same_rows(serial_reader.collect({1, 2}, {2}, device), serial, {1, 2}, {2});
    serial.images[0]->expect({1, 2}, "serial-only provider did not serve the exact requested rows");

    Source source({11}, batched);
    weights::RowReader reader(source.reader_source());
    const std::vector<std::int64_t> ids{7, 1, 7};
    source.images[0]->fail_next = true;
    require(reader.prefetch(ids, {3}, false), "failing PLE read was not submitted");
    bool rejected = false;
    try {
        (void)reader.collect(ids, {3}, device);
    } catch (const std::runtime_error& error) {
        rejected = std::string(error.what()) == "row prefetch fixture read failure";
    }
    require(rejected && source.images[0]->failed_on_worker,
            "PLE swallowed a provider exception or executed the read on the caller");
    require(reader.prefetch(ids, {3}, false), "PLE could not retry after a source failure");
    same_rows(reader.collect(ids, {3}, device), source, ids, {3});
    source.images[0]->expect({1, 7}, "PLE failure/retry repeated or omitted successful source reads");
}

class DenseSource final : public weights::Source {
  public:
    static constexpr std::int64_t width = 8, rows = 11;
    static constexpr std::size_t header = 20, row_bytes = width * 2;
    struct Image {
        std::vector<std::byte> bytes;
        std::mutex mutex;
        std::vector<std::int64_t> reads;
        std::atomic<bool> fail{false}, worker{false};
        std::atomic<unsigned> active{0}, maximum_active{0};
        bool probe_concurrency = false;
        std::thread::id caller = std::this_thread::get_id();
        Image() : bytes(header + rows * row_bytes) {
            const std::uint32_t rank = 2;
            const std::int64_t dimensions[]{rows, width};
            std::memcpy(bytes.data(), &rank, 4);
            std::memcpy(bytes.data() + 4, dimensions, 16);
            for (std::int64_t row = 0; row < rows; ++row)
                for (std::int64_t column = 0; column < width; ++column) {
                    const auto value = std::uint16_t(0x3f80 + row * 13 + column);
                    std::memcpy(bytes.data() + header + row * row_bytes + column * 2, &value, 2);
                }
        }
        void copy(std::uint64_t offset, std::byte* target, std::size_t size) {
            require(offset <= bytes.size() && size <= bytes.size() - offset, "dense fixture range exceeds source");
            if (offset >= header) {
                require(size == row_bytes && (offset - header) % row_bytes == 0, "dense fixture read a partial row");
                worker = std::this_thread::get_id() != caller;
                if (fail.exchange(false))
                    throw std::runtime_error("dense row fixture failure");
                if (probe_concurrency) {
                    const auto count = active.fetch_add(1) + 1;
                    auto maximum = maximum_active.load();
                    while (maximum < count && !maximum_active.compare_exchange_weak(maximum, count)) {
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    active.fetch_sub(1);
                }
                std::lock_guard lock(mutex);
                reads.push_back(std::int64_t((offset - header) / row_bytes));
            }
            std::memcpy(target, bytes.data() + offset, size);
        }
        void expect(std::vector<std::int64_t> wanted) {
            std::lock_guard lock(mutex);
            auto actual = reads;
            std::sort(actual.begin(), actual.end());
            std::sort(wanted.begin(), wanted.end());
            require(actual == wanted, "dense row packet repeated or omitted a source row");
        }
    };
    std::shared_ptr<Image> image = std::make_shared<Image>();
    bool parallel, mapped;
    std::vector<weights::TensorMetadata> records;
    explicit DenseSource(bool concurrent = true, bool mapping = false) : parallel(concurrent), mapped(mapping) {
        records.push_back({"dense", "BF16", "BF16", std::vector<std::int64_t>{rows, width}, image->bytes.size()});
    }
    const std::vector<std::filesystem::path>& source_paths() const noexcept override {
        static const std::vector<std::filesystem::path> empty;
        return empty;
    }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override {
        static const std::unordered_map<std::string, std::string> empty;
        return empty;
    }
    const std::vector<weights::TensorMetadata>& tensors() const noexcept override { return records; }
    const weights::TensorMetadata* find_tensor(std::string_view name) const noexcept override {
        return name == "dense" ? &records.front() : nullptr;
    }
    bool supports_parallel_tensor_reads() const noexcept override { return parallel; }
    TensorReader tensor_reader(std::string_view) const override {
        return [data = image](auto offset, auto* target, auto size) { data->copy(offset, target, size); };
    }
    TensorBatchReader tensor_batch_reader(std::string_view) const override {
        return [data = image](const auto& spans) {
            for (const auto& span : spans)
                data->copy(span.offset, span.destination, span.size);
        };
    }
    TensorBatchReader mapped_tensor_batch_reader(std::string_view name) const override {
        return mapped ? tensor_batch_reader(name) : TensorBatchReader{};
    }
    void read_range_into(std::string_view, std::uint64_t offset, std::byte* target, std::size_t size) const override {
        image->copy(offset, target, size);
    }
    const std::vector<std::string>& assets() const noexcept override {
        static const std::vector<std::string> empty;
        return empty;
    }
    bool has_asset(std::string_view) const noexcept override { return false; }
    std::vector<std::byte> read_asset(std::string_view) const override {
        throw std::out_of_range("dense fixture asset");
    }
    std::shared_ptr<const weights::RowReader::Source> reader_source() const {
        return weights::RowReader::source({tensor::Tensor(weights::load_dense_rows(*this, "dense"))}, rows);
    }
};

void same_dense_rows(const tensor::Tensor& output, const DenseSource& source, const std::vector<std::int64_t>& ids,
                     const char* context = "collect") {
    const auto actual = output.dense().to(tensor::kCPU).contiguous();
    require(actual.scalar_type() == tensor::kBFloat16 &&
                actual.numel() == std::int64_t(ids.size()) * DenseSource::width,
            "dense rows changed source precision or shape");
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto* found = static_cast<const std::byte*>(actual.data_ptr()) + i * DenseSource::row_bytes;
        const auto* expected = source.image->bytes.data() + DenseSource::header + ids[i] * DenseSource::row_bytes;
        if (std::memcmp(found, expected, DenseSource::row_bytes)) {
            std::uint16_t found_bits = 0, expected_bits = 0;
            std::memcpy(&found_bits, found, sizeof(found_bits));
            std::memcpy(&expected_bits, expected, sizeof(expected_bits));
            throw std::runtime_error(std::string("dense row packet changed BF16 data context=") + context +
                                     " row=" + std::to_string(i) + " source_id=" + std::to_string(ids[i]) +
                                     " first_bits=" + std::to_string(found_bits) +
                                     " expected_bits=" + std::to_string(expected_bits));
        }
    }
}

void same_dense_packet(const tensor::DenseTensor& packet, const DenseSource& source,
                       const std::vector<std::int64_t>& ids) {
    require(packet.is_cpu() && packet.scalar_type() == tensor::kUInt8 && packet.dim() == 2 &&
                packet.size(0) == std::int64_t(ids.size()) && packet.size(1) == DenseSource::row_bytes,
            "fixed row reader changed its encoded byte-packet contract");
    for (std::size_t i = 0; i < ids.size(); ++i)
        require(!std::memcmp(static_cast<const std::byte*>(packet.data_ptr()) + i * DenseSource::row_bytes,
                             source.image->bytes.data() + DenseSource::header + ids[i] * DenseSource::row_bytes,
                             DenseSource::row_bytes),
                "fixed row packet changed BF16 source bytes");
}

void dense_packets(tensor::Device device) {
    DenseSource source;
    const auto shared = source.reader_source();
    weights::RowReader reader(shared);
    std::size_t pinned = 0;
    const auto growth = weights::RowReader::stage_growth(shared, {3}, device, &pinned);
    require(growth.front().first.is_cpu() && pinned == 3 * DenseSource::row_bytes &&
                growth.front().second == 2 * pinned,
            "dense row accounting must separate the pageable reader packet from the pinned upload buffer");
    weights::RowPrefetchGroup group;
    const std::vector<std::int64_t> first{7, 1, 7}, second{3, 10, 0};
    require(reader.prefetch(first, {3}, false, &group) && reader.prefetch(first, {3}, false, &group) &&
                group.submit() == 1,
            "dense prefetch did not reuse one pending group transaction");
    same_dense_rows(reader.collect(first, {3}, device), source, first);
    require(source.image->worker, "parallel dense rows ran on the scheduler thread");
    source.image->expect({1, 7});
    require(reader.prefetch(first, {3}, false) && reader.prefetch(second, {3}, false),
            "dense prefetch did not replace a submitted request");
    same_dense_rows(reader.collect(second, {3}, device), source, second);
    {
        weights::RowReader cancelled(shared);
        require(cancelled.prefetch({9}, {1}, false), "dense cancellation did not submit");
    }
    same_dense_rows(reader.collect({9}, {1}, device), source, {9});
    source.image->expect({0, 1, 3, 7, 9, 10});
    source.image->fail = true;
    require(reader.prefetch({2}, {1}, false), "failing dense prefetch did not submit");
    bool failed = false;
    try {
        (void)reader.collect({2}, {1}, device);
    } catch (const std::runtime_error& error) {
        failed = std::string(error.what()) == "dense row fixture failure";
    }
    require(failed && reader.prefetch({2}, {1}, false), "dense provider failure was swallowed or prevented retry");
    same_dense_rows(reader.collect({2}, {1}, device), source, {2});
    for (const auto ids : {std::vector<std::int64_t>{-1}, {DenseSource::rows}}) {
        bool rejected = false;
        try {
            reader.prefetch(ids, {1}, false);
        } catch (const std::out_of_range&) {
            rejected = true;
        }
        require(rejected, "dense prefetch accepted an invalid row");
    }
    DenseSource serial(false);
    weights::RowReader serial_reader(serial.reader_source());
    require(!serial_reader.prefetch(first, {3}, false), "dense unknown callback advertised parallel reads");
    same_dense_rows(serial_reader.collect(first, {3}, device), serial, first);
    require(!serial.image->worker, "serial dense source ran on a worker");
    // Independently owned readers can still share one serial table callback.
    // Exercise both public copy and relocation without relying on cache hits.
    const auto original = weights::load_dense_rows(serial, "dense");
    const std::array<tensor::Tensor, 2> aliases{tensor::Tensor(std::make_shared<weights::Rows>(*original)),
                                                tensor::Tensor(original->relocated(tensor::Device(tensor::kCPU)))};
    serial.image->probe_concurrency = true;
    int shift = 0;
    for (const auto& alias : aliases) {
        weights::RowPacketRead left(weights::dense_row_packet_source({tensor::Tensor(original)}, DenseSource::rows));
        weights::RowPacketRead right(weights::dense_row_packet_source({alias}, DenseSource::rows));
        serial.image->maximum_active = 0;
        std::promise<void> begin;
        const auto ready = begin.get_future().share();
        const auto first_id = std::int64_t(4 + shift), second_id = std::int64_t(5 + shift);
        auto a = std::async(std::launch::async, [&left, ready, first_id] {
            ready.wait();
            return left.collect({first_id}, {1});
        });
        auto b = std::async(std::launch::async, [&right, ready, second_id] {
            ready.wait();
            return right.collect({second_id}, {1});
        });
        begin.set_value();
        same_dense_packet(a.get(), serial, {first_id});
        same_dense_packet(b.get(), serial, {second_id});
        require(serial.image->maximum_active == 1,
                "copied or relocated Rows let two readers overlap a serial source callback");
        shift += 2;
    }
    DenseSource mapped(false, true);
    weights::RowReader mapped_reader(mapped.reader_source());
    require(mapped_reader.prefetch(first, {3}, false), "dense mapped capability did not enable safe prefetch");
    same_dense_rows(mapped_reader.collect(first, {3}, device), mapped, first);

    auto side_owner = std::make_shared<Stream>(device.index);
    const StreamHandle side(device.index, side_owner->get(), side_owner);
    std::shared_ptr<weights::RowStage> stage;
    const auto host_before = memory::tensor_host_bytes.load();
    {
        StreamGuard selected(side);
        stage = reader.stage({3}, device);
    }
    require(memory::tensor_host_bytes.load() == host_before + pinned,
            "dense row accounting differs from the pinned stage allocation");
    stage->upload_graph(first, {3});
    stage->decode();
    same_dense_rows(stage->output(), source, first, "first cross-stream upload_graph");
    // Record a cross-stream dependency on the upload event, then replay it
    // after each new upload generation without moving the stage's output.
    {
        StreamGuard selected(side);
        stage->upload(first, {3});
    }
    auto copied = cuda::empty({3, DenseSource::width}, tensor::TensorOptions().device(device).dtype(tensor::kBFloat16));
    const auto address = stage->output().dense().data_ptr();
    DecodeWindow window(current_stream(device.index).stream());
    window.prepare_pool();
    auto recording = window.begin_capture();
    while (recording->next()) {
        stage->decode();
        copied.copy_(stage->output().dense());
        if (recording->finish()) {
            recording->pause();
            recording->resume();
        }
    }
    recording->complete();
    for (const auto& ids : {first, second, first}) {
        require(reader.prefetch(ids, {3}, false), "dense Graph input did not prefetch");
        {
            StreamGuard selected(side);
            stage->upload_graph(ids, {3});
        }
        window.run();
        same_dense_rows(tensor::Tensor(copied), source, ids, "cross-stream Graph replay");
        require(stage->output().dense().data_ptr() == address, "dense Graph replay replaced its row storage");
    }
    source.image->expect({0, 1, 2, 3, 7, 9, 10});
}

template <class Source, class Check> void deferred_stage(tensor::Device device, Source& source, Check check) {
    weights::RowReader reader(source.reader_source());
    DecodeWindow window(current_stream(device.index).stream());
    window.prepare_pool();
    auto stage = graph_row_stage(window, reader.stage({3}, device));
    const auto address = stage->output().dense().data_ptr();
    std::vector<std::int64_t> previous{7, 1, 7};
    reader.prefetch(previous, {3}, false);
    stage->upload_graph(previous, {3});
    auto recording = window.begin_capture();
    while (recording->next()) {
        stage->decode();
        if (recording->finish()) {
            recording->pause();
            recording->resume();
        }
    }
    recording->complete();
    window.run();
    check(stage->output(), previous);
    for (const std::vector<std::int64_t> ids : {std::vector<std::int64_t>{3, 10, 0}, {7, 1, 7}, {2, 9, 2}}) {
        reader.prefetch(ids, {3}, false);
        stage->upload_graph(ids, {3});
        check(stage->output(), previous);
        window.run();
        check(stage->output(), ids);
        require(stage->output().dense().data_ptr() == address, "deferred row stage replaced Graph storage");
        previous = ids;
    }
}

void deferred_stages(tensor::Device device) {
    Source quantized({11}, true);
    deferred_stage(device, quantized,
                   [&](const tensor::Tensor& value, const auto& ids) { same_rows(value, quantized, ids, {3}); });
    DenseSource dense(true);
    deferred_stage(device, dense, [&](const tensor::Tensor& value, const auto& ids) {
        same_dense_rows(value, dense, ids, "deferred dense row replay");
    });
}

void failed_stage_retirement(tensor::Device device) {
    ContextSet contexts;
    const ContextGuard context_scope(contexts);
    const auto context = default_context(device.index);
    const auto stream = stream_from_pool(false, device.index);
    const StreamGuard stream_scope(stream);
    Source source({11}, false);
    weights::RowReader reader(source.reader_source());
    const auto before = memory::tensor_host_bytes.load();
    auto stage = reader.stage({3}, device);
    const std::weak_ptr<tensor::TensorStorage> output = stage->output().dense().storage();
    const auto charged = memory::tensor_host_bytes.load();
    require(charged > before, "GGUF retirement fixture did not allocate a pinned stage");

    // CUDA disallows synchronizing this stream while it is capturing. This
    // exercises the actual stage destructor without inducing a device fault.
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamBeginCapture(stream.stream(), cudaStreamCaptureModeThreadLocal));
    stage.reset();
    cudaGraph_t abandoned = nullptr;
    const auto ended = cudaStreamEndCapture(stream.stream(), &abandoned);
    if (ended != cudaErrorStreamCaptureInvalidated)
        TYLOINFER_NATIVE_CUDA_CHECK(ended);
    (void)cudaGetLastError();
    if (abandoned)
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphDestroy(abandoned));
    require(context->has_failed_retirements() && !output.expired() && memory::tensor_host_bytes.load() == charged,
            "GGUF stage released pinned or device storage before its Context could drain");
    const auto failure_message = [&] {
        try {
            context->check_failure();
        } catch (const std::exception& error) {
            return std::string(error.what());
        }
        return std::string{};
    };
    const auto original = failure_message();
    require(original.find("cudaStreamSynchronize") != std::string::npos,
            "GGUF stage did not preserve its stream synchronization error");
    bool reported = false;
    try {
        context->drain_graph_retirements();
    } catch (const std::exception& error) {
        require(original == error.what(), "GGUF retirement changed the first CUDA error");
        reported = true;
    }
    require(reported && !context->has_failed_retirements() && output.expired() &&
                memory::tensor_host_bytes.load() == before,
            "GGUF failed stage storage survived a confirmed Context drain");
    require(failure_message() == original, "GGUF retirement allowed new work on the failed CUDA Context");
}

} // namespace row_prefetch_detail

void verify_row_prefetch_contract() {
    const tensor::Device device(tensor::kCUDA, current_stream().device_index());
    row_prefetch_detail::dense_packets(device);
    row_prefetch_detail::deferred_stages(device);
    for (const bool batched : {false, true}) {
        row_prefetch_detail::shards(device, batched, false);
        row_prefetch_detail::shards(device, batched, true);
        row_prefetch_detail::cancellation(device, batched);
        row_prefetch_detail::stage_cache(device, batched);
        row_prefetch_detail::serial_and_failure(device, batched);
    }
    row_prefetch_detail::failed_stage_retirement(device);
    std::cout << "Public PLE shards/alias/tail, exact five-row cache/cancel, Graph and worker retry PASS\n";
}
} // namespace tyloi::cuda::test
