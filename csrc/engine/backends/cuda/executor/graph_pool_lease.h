#pragma once
#include "engine/backends/cuda/native/context.h"
#include <memory>

namespace tyloi::cuda {
// Captured intermediate buffers remain in the stream pool after their local
// tensors die. Several retained graphs must share its entire lifetime.
class GraphPoolLease {
    std::shared_ptr<Context> context_;
    cudaStream_t stream_;
    GraphPoolLease(std::shared_ptr<Context> context, cudaStream_t stream, GraphAllocationPlan* plan)
        : context_(std::move(context)), stream_(stream) {
        if (plan && plan->release_pool(context_->device(), stream_))
            return;
        if (!context_->retain_graph_pool(stream_))
            context_->begin_graph_pool(stream_);
    }

  public:
    GraphPoolLease(const GraphPoolLease&) = delete;
    GraphPoolLease& operator=(const GraphPoolLease&) = delete;
    ~GraphPoolLease() { context_->end_graph_pool(stream_); }
    static std::shared_ptr<GraphPoolLease> acquire(std::shared_ptr<Context> context, cudaStream_t stream,
                                                   GraphAllocationPlan* plan = nullptr) {
        return std::shared_ptr<GraphPoolLease>(new GraphPoolLease(std::move(context), stream, plan));
    }
};
} // namespace tyloi::cuda
