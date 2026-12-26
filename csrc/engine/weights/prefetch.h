#pragma once

#include <future>
#include <cstddef>
#include <vector>

namespace tyloi::weights {

inline constexpr std::size_t row_prefetch_limit = 64u << 20;

void submit_weight_prefetch(std::packaged_task<void()> job);

// One request's immutable row reads share a worker submission. Each reader
// still owns its individual result and can consume it in any order.
// Submit the group before collecting or replacing its reads.
class RowPrefetchGroup {
  public:
    void require_new_reader(const void* reader) const;
    void add(const void* reader, std::packaged_task<void()> job);
    std::size_t submit();

  private:
    struct Read {
        const void* reader;
        std::packaged_task<void()> run;
    };
    std::vector<Read> jobs_;
};

void submit_row_prefetch(const void* reader, std::packaged_task<void()> job, RowPrefetchGroup* group);

} // namespace tyloi::weights
