#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#include <cuda_runtime_api.h>
#include "engine/backends/cuda/native/stream.h"

namespace tyloi::cuda {
// Host registration and resource destruction can enter the driver. Keep them
// outside captures and replays that wait for CPU expert loading.
class HostRegistrationBlock {
    std::shared_ptr<void> state_;

  public:
    HostRegistrationBlock();
};
std::unique_lock<std::mutex> try_host_registration();
struct GraphRetirement {
    void* owner = nullptr;
    void (*dispose)(void*) noexcept = nullptr;
    GraphRetirement* next = nullptr;
};
// Retire without allocating when a replay evicts cached resources.
void retire_graph_resource(GraphRetirement*) noexcept;

template <class T, class... Args> std::shared_ptr<T> make_graph_resource(Args&&... args) {
    struct Owner {
        T value;
        GraphRetirement retirement;
        explicit Owner(Args&&... arguments)
            : value(std::forward<Args>(arguments)...),
              retirement{this, [](void* owner) noexcept { delete static_cast<Owner*>(owner); }} {}
    };
    auto* owner = new Owner(std::forward<Args>(args)...);
    return {&owner->value, [owner](T*) noexcept { retire_graph_resource(&owner->retirement); }};
}

class CapturedGraph {
  public:
    ~CapturedGraph();
    CapturedGraph(CapturedGraph&&) noexcept;
    CapturedGraph& operator=(CapturedGraph&&) noexcept;
    CapturedGraph(const CapturedGraph&) = delete;
    CapturedGraph& operator=(const CapturedGraph&) = delete;
    bool launch(void* stream, std::string& error) const;
    bool wait_ms(int timeout_ms) const;
    std::size_t nodes() const;
    bool valid() const;
    void set_kernel_rows(cudaGraphNode_t node, unsigned rows) const;
    void set_wait_event(cudaGraphNode_t node, const Event& event) const;

  private:
    friend class GraphRegistry;
    CapturedGraph(void* stream, const std::vector<StreamHandle>& participants);
    void finish();
    void finish(bool allow_empty);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class GraphRegistry {
  public:
    explicit GraphRegistry(void* stream) : stream_(stream) {}
    /** Retain the streams participating in each shared-pool capture. */
    void participants(std::vector<StreamHandle> streams) { participants_ = std::move(streams); }
    const CapturedGraph* find(std::uint64_t identity, int tokens) const;
    bool launch(std::uint64_t identity, int tokens, int timeout_ms, std::string& error) const;
    std::size_t size() const { return graphs_.size(); }
    std::size_t captures() const { return captures_; }
    void abort_captures();
    // The caller ended our captures or marked their Context failed.
    void discard() noexcept { graphs_.clear(); }
    void clear();
    void begin(std::uint64_t identity, int tokens);
    void end(std::uint64_t identity, int tokens);
    // Host barriers may delimit an empty device segment.
    void end_segment(std::uint64_t identity, int tokens);

  private:
    void* stream_;
    std::vector<StreamHandle> participants_;
    std::map<std::pair<std::uint64_t, int>, CapturedGraph> graphs_;
    std::size_t captures_ = 0;
};
} // namespace tyloi::cuda
