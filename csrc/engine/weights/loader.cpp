#include "engine/weights/layout/prefetch.h"
#include "engine/weights/loader.h"
#include "engine/weights/memory.h"
#include "engine/weights/tables/rows.h"

#include <array>
#include <condition_variable>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

tyloi::weights::Loader::Loader(const Source& source, Residency& residency, Options options, Placement placement)
    : source(source), residency(residency), options(std::move(options)), placement(std::move(placement)) {}

const tyloi::weights::LayerFileRanges& tyloi::weights::Loader::layer_files() const noexcept {
    static const LayerFileRanges empty;
    return layer_files_ ? *layer_files_ : empty;
}

namespace tyloi::weights {
namespace {
class Workers {
  public:
    Workers() {
        try {
            for (auto& worker : workers_)
                worker = std::thread([this] { work(); });
        } catch (...) {
            {
                std::lock_guard lock(mutex_);
                stopping_ = true;
            }
            ready_.notify_all();
            for (auto& worker : workers_)
                if (worker.joinable())
                    worker.join();
            throw;
        }
    }
    ~Workers() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& worker : workers_)
            worker.join();
    }
    void submit(std::packaged_task<void()> job) {
        {
            std::lock_guard lock(mutex_);
            jobs_.push(std::move(job));
        }
        ready_.notify_one();
    }

  private:
    void work() {
        for (;;) {
            std::packaged_task<void()> job;
            {
                std::unique_lock lock(mutex_);
                ready_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
                if (jobs_.empty())
                    return;
                job = std::move(jobs_.front());
                jobs_.pop();
            }
            job();
        }
    }
    std::mutex mutex_;
    std::condition_variable ready_;
    std::queue<std::packaged_task<void()>> jobs_;
    std::array<std::thread, 2> workers_;
    bool stopping_ = false;
};
} // namespace

PackedRowRead read_packed_rows(const Source::TensorBatchReader& read, std::span<const std::int64_t> ids,
                               std::size_t width) {
    if (!width || ids.size() > std::numeric_limits<std::size_t>::max() / width)
        throw std::overflow_error("Invalid packed row packet size");
    PackedRowRead packet{std::vector<std::byte>(ids.size() * width), std::vector<std::size_t>(ids.size())};
    std::vector<encoding::ReadSpan> spans;
    spans.reserve(ids.size());
    std::unordered_map<std::int64_t, std::size_t> first_rows;
    first_rows.reserve(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        packet.source_rows[i] = i;
        if (ids[i] < 0)
            continue;
        const auto [entry, first] = first_rows.try_emplace(ids[i], i);
        packet.source_rows[i] = entry->second;
        if (first) {
            const auto row = static_cast<std::uint64_t>(ids[i]);
            if (row > std::numeric_limits<std::uint64_t>::max() / width)
                throw std::overflow_error("Invalid packed row offset");
            spans.push_back({row * width, packet.packed.data() + i * width, width});
        }
    }
    if (!spans.empty())
        read(spans);
    return packet;
}

void submit_weight_prefetch(std::packaged_task<void()> job) {
    static Workers workers;
    workers.submit(std::move(job));
}

std::future<PackedRowRead> prefetch_packed_rows(const Source::TensorBatchReader& read,
                                                std::span<const std::int64_t> ids, std::size_t width) {
    constexpr auto row_metadata = sizeof(std::int64_t) + sizeof(std::size_t);
    if (!read || ids.empty() || !width || width > row_prefetch_limit - row_metadata ||
        ids.size() > row_prefetch_limit / (width + row_metadata))
        return {};
    std::packaged_task<PackedRowRead()> job([read, rows = std::vector<std::int64_t>(ids.begin(), ids.end()), width] {
        return read_packed_rows(read, rows, width);
    });
    auto result = job.get_future();
    submit_weight_prefetch(std::packaged_task<void()>(std::move(job)));
    return result;
}

void RowPrefetchGroup::require_new_reader(const void* reader) const {
    for (const auto& job : jobs_)
        if (job.reader == reader)
            throw std::logic_error("row prefetch must submit before replacing a pending read");
}

void RowPrefetchGroup::add(const void* reader, std::packaged_task<void()> job) {
    jobs_.push_back({reader, std::move(job)});
}

std::size_t RowPrefetchGroup::submit() {
    const auto count = jobs_.size();
    if (!count)
        return 0;
    auto jobs = std::make_unique<decltype(jobs_)>();
    jobs->swap(jobs_);
    submit_weight_prefetch(std::packaged_task<void()>([jobs = std::move(jobs)] {
        for (auto& job : *jobs)
            job.run();
    }));
    return count;
}

void submit_row_prefetch(const void* reader, std::packaged_task<void()> job, RowPrefetchGroup* group) {
    if (group)
        group->add(reader, std::move(job));
    else
        submit_weight_prefetch(std::move(job));
}

tensor::Tensor Loader::read_host(const std::string& name) const {
    tensor::Tensor result(read_host_value(name));
    observe_weight(result);
    return result;
}

tensor::DenseTensor Loader::read_host_value(const std::string& name) const {
    const auto& record = require_tensor(source, name);
    tensor::ScalarType type;
    if (record.dtype == "F32")
        type = tensor::kFloat32;
    else if (record.dtype == "F16")
        type = tensor::kFloat16;
    else if (record.dtype == "BF16")
        type = tensor::kBFloat16;
    else if (record.dtype == "I32")
        type = tensor::kInt32;
    else if (record.dtype == "I64")
        type = tensor::kInt64;
    else
        throw std::invalid_argument("expected dense weight: " + name);
    const auto layout = read_dense_layout(source, record, tensor::scalar_size(type));
    const auto bytes = static_cast<std::size_t>(record.nbytes) - layout.offset;
    auto payload = std::make_shared<std::vector<std::uint8_t>>(bytes);
    if (bytes)
        source.read_range_into(record.name, layout.offset, reinterpret_cast<std::byte*>(payload->data()), bytes);
    if (placement.drop_cache)
        source.drop_file_cache();
    auto storage = std::make_shared<tensor::TensorStorage>();
    storage->owner = payload;
    storage->base = payload->data();
    storage->bytes = bytes;
    storage->device = tensor::Device{};
    return tensor::DenseTensor(storage,
                               tensor::make_contiguous_view(storage->base, layout.shape, type, tensor::Device{}));
}

} // namespace tyloi::weights
