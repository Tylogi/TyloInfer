#include "engine/weights/prefetch.h"
#include "engine/weights/rows/source.h"

#include <array>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <utility>

namespace tyloi::weights {
namespace {
class Workers {
public:
    Workers() {
        try {
            for (auto& worker : workers_) worker = std::thread([this] { work(); });
        } catch (...) {
            { std::lock_guard lock(mutex_); stopping_ = true; }
            ready_.notify_all();
            for (auto& worker : workers_) if (worker.joinable()) worker.join();
            throw;
        }
    }
    ~Workers() {
        { std::lock_guard lock(mutex_); stopping_ = true; }
        ready_.notify_all();
        for (auto& worker : workers_) worker.join();
    }
    void submit(std::packaged_task<void()> job) {
        { std::lock_guard lock(mutex_); jobs_.push(std::move(job)); }
        ready_.notify_one();
    }
private:
    void work() {
        for (;;) {
            std::packaged_task<void()> job;
            {
                std::unique_lock lock(mutex_);
                ready_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
                if (jobs_.empty()) return;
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

void submit_weight_prefetch(std::packaged_task<void()> job) {
    static Workers workers;
    workers.submit(std::move(job));
}

std::future<PackedRowRead> prefetch_packed_rows(const source::Source::TensorBatchReader& read,
        std::span<const std::int64_t> ids, std::size_t width) {
    constexpr auto row_metadata = sizeof(std::int64_t) + sizeof(std::size_t);
    if (!read || ids.empty() || !width || width > row_prefetch_limit - row_metadata ||
        ids.size() > row_prefetch_limit / (width + row_metadata))
        return {};
    std::packaged_task<PackedRowRead()> job(
        [read, rows = std::vector<std::int64_t>(ids.begin(), ids.end()), width] {
            return read_packed_rows(read, rows, width);
        });
    auto result = job.get_future();
    submit_weight_prefetch(std::packaged_task<void()>(std::move(job)));
    return result;
}

void RowPrefetchGroup::require_new_reader(const void* reader) const {
    for (const auto& job : jobs_)
        if (job.reader == reader) throw std::logic_error("row prefetch must submit before replacing a pending read");
}

void RowPrefetchGroup::add(const void* reader, std::packaged_task<void()> job) {
    jobs_.push_back({reader, std::move(job)});
}

std::size_t RowPrefetchGroup::submit() {
    const auto count = jobs_.size();
    if (!count) return 0;
    auto jobs = std::make_unique<decltype(jobs_)>();
    jobs->swap(jobs_);
    submit_weight_prefetch(std::packaged_task<void()>(
        [jobs = std::move(jobs)] {
            for (auto& job : *jobs) job.run();
        }));
    return count;
}

void submit_row_prefetch(const void* reader, std::packaged_task<void()> job, RowPrefetchGroup* group) {
    if (group) group->add(reader, std::move(job));
    else submit_weight_prefetch(std::move(job));
}

} // namespace tyloi::weights
