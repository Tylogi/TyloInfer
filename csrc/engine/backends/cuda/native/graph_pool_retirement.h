#pragma once

#include <cstddef>
#include <exception>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace tyloi::cuda::detail {

struct GraphPoolRetirement {
    std::map<std::size_t, std::vector<void*>> allocations;
    std::size_t submitted = 0;
    bool synchronized = false, accounted = false;
};

// A producer can prepend another record while retirement fences run without
// the queue lock. Remove only the completed record, preserving that new head.
// The caller holds the queue lock and destroys the result after unlocking.
template <class Record>
std::unique_ptr<Record> extract_retired_record(std::unique_ptr<Record>& head, Record* completed) noexcept {
    auto* link = &head;
    while (*link && link->get() != completed)
        link = &(*link)->next;
    if (!*link)
        return {};
    auto result = std::move(*link);
    *link = std::move(result->next);
    return result;
}

// A successful async free submission is not proof that its storage is gone.
// Retain both the addresses and their charge until the fence succeeds. Failed
// retries resume after the last accepted free, never submitting it twice.
template <class Free, class Synchronize, class Account, class Failure>
bool retire_graph_pool(GraphPoolRetirement& state, Free free, Synchronize synchronize, Account account,
                       Failure failure) noexcept {
    try {
        std::size_t index = 0;
        for (const auto& [bytes, pointers] : state.allocations)
            for (void* pointer : pointers) {
                if (index++ < state.submitted)
                    continue;
                free(pointer);
                ++state.submitted;
            }
        if (!state.synchronized) {
            synchronize();
            state.synchronized = true;
        }
        if (!state.accounted) {
            account(state.allocations);
            state.accounted = true;
        }
        return true;
    } catch (...) {
        failure(std::current_exception());
        return false;
    }
}

} // namespace tyloi::cuda::detail
