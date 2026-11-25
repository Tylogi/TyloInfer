#pragma once

#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/weights/cache/routed_storage.h"
#include "engine/weights/moe/routed_groups.h"

#include <array>
#include <map>
#include <shared_mutex>
#include <utility>

namespace tyloi::cuda {

class RoutedGraphWorkspace {
public:
    template<class Cache>
    std::shared_ptr<void> retain(const Cache& cache) {
        auto& saved = readers_[&cache];
        auto reader = saved.lock();
        if (!reader) {
            reader = std::make_shared<std::shared_lock<std::shared_mutex>>(cache.lock_residency());
            saved = reader;
        }
        return reader;
    }

    weights::RoutedUploadPacket upload;

    static RoutedGraphWorkspace& of(DecodeWindow& window) {
        static const char identity{};
        return *window.workspace<RoutedGraphWorkspace>(&identity, [] {
            return std::make_shared<RoutedGraphWorkspace>();
        });
    }

private:
    std::map<const void*, std::weak_ptr<void>> readers_;
};

inline DecodeWindow::Task routed_graph_task(const void* identity,
        std::array<DecodeWindow::Signal*, 2> uploads,
        std::function<void()> reset_payload, std::function<void()> cancel_payload,
        std::function<void()> release_images, std::function<void()> commit_routes,
        std::function<std::shared_ptr<void>()> retain) {
    return {identity, [uploads, reset_payload = std::move(reset_payload)] {
        if (reset_payload) reset_payload();
        for (auto* signal : uploads) if (signal) signal->reset();
    }, {}, [release_images, commit_routes = std::move(commit_routes)] {
        release_images();
        if (commit_routes) commit_routes();
    }, [uploads, cancel_payload = std::move(cancel_payload)] {
        if (cancel_payload) cancel_payload();
        for (auto* signal : uploads) if (signal) signal->cancel();
    }, release_images, release_images, std::move(retain)};
}

// A mapped mailbox is serviced within its graph submission. A non-mapped
// mailbox can be read only after the producing graph segment finishes.
template<class Wait, class Warmup, class Serve>
void prepare_routed_graph(DecodeWindow& window, bool capture, bool mapped, bool direct,
        DecodeWindow::Task task, Wait wait, Warmup warmup, Serve serve) {
    if (!capture) warmup();
    task.serve = [mapped, wait, serve] {
        if (!mapped) return;
        wait();
        serve();
    };
    window.enroll(std::move(task));
    if (!direct) window.host_barrier([mapped, serve] {
        if (!mapped) serve();
    });
}

// The resident and streamed paths write disjoint slots, preserving the
// original router order for the final reduction.
template<class Resident, class Join, class GateUp, class Down, class Reduce>
auto execute_routed_moe(Resident resident, Join join, GateUp gate_up, Down down, Reduce reduce) {
    resident();
    join(weights::RoutedPhase::gate_up);
    gate_up();
    join(weights::RoutedPhase::down);
    down();
    return reduce();
}

} // namespace tyloi::cuda
