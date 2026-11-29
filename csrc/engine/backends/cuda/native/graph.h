#pragma once

#include "stream.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace tyloi::cuda {

class Context;

class Graph final {
public:
    Graph() = default;
    ~Graph() noexcept;

    Graph(Graph&& other) noexcept;
    Graph& operator=(Graph&& other) noexcept;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;

    void prepare_memory();
    void prepare_memory(
        const std::vector<StreamHandle>& participant_streams);
    void capture_begin();
    // Record in a pool already owned by a decoder or expert-cache lifetime.
    void capture_begin_shared(const std::vector<StreamHandle>& participants = {});
    void capture_end();
    void replay();
    void abort_capture();
    void reset();
    bool valid() const noexcept { return executable_ != nullptr; }
    cudaGraphExec_t native_executable() const noexcept { return executable_; }
    std::size_t nodes() const;

private:
    int device_ = 0;
    StreamHandle stream_;
    std::shared_ptr<Context> context_;
    std::vector<StreamHandle> pool_streams_;
    std::vector<std::shared_ptr<Context>> pool_contexts_;
    std::vector<StreamHandle> shared_streams_;
    std::vector<std::shared_ptr<Context>> shared_contexts_;
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t executable_ = nullptr;
    bool capture_active_ = false;
    bool shared_pool_ = false;
    bool shared_capture_active_ = false;
};

class GraphWarmupScope {
public:
    GraphWarmupScope(std::shared_ptr<Context> context, cudaStream_t stream);
    ~GraphWarmupScope();
    GraphWarmupScope(const GraphWarmupScope&) = delete;

private:
    std::shared_ptr<Context> context_;
    cudaStream_t stream_;
};

}  // namespace tyloi::cuda
