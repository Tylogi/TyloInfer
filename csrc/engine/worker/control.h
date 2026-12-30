#pragma once

#include "transport/rpc/bearer.h"
#include "worker.grpc.pb.h"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>

namespace tyloi::worker {

class Runtime;

class WorkerControl final : public WorkerControlService::Service {
  public:
    explicit WorkerControl(std::function<void()> request_stop);
    ~WorkerControl() override;

    WorkerControl(const WorkerControl&) = delete;
    WorkerControl& operator=(const WorkerControl&) = delete;

    void authenticate(grpc::ServerBuilder& builder, const std::string& token);
    grpc::Status authorize(const grpc::ServerContext& context) const;

    // The returned owner keeps the selected runtime alive and releases one
    // request slot when the caller drops it.
    std::shared_ptr<Runtime> acquire(grpc::ServerContext* stream = nullptr);

    // Stop accepting work, drain active calls, and release the runtime.
    bool shutdown(std::int32_t grace_ms = 10'000);
    bool stopping() const;
    bool wait_for_lease(std::chrono::milliseconds timeout);

    grpc::Status AttachLease(grpc::ServerContext* context,
                             grpc::ServerReaderWriter<LeasePong, LeasePing>* stream) override;
    grpc::Status Initialize(grpc::ServerContext* context, const LoadSpec* request,
                            grpc::ServerWriter<LoadEvent>* writer) override;
    grpc::Status Reload(grpc::ServerContext* context, const ReloadWorkerRequest* request,
                        grpc::ServerWriter<LoadEvent>* writer) override;
    grpc::Status UpdateMemoryBudget(grpc::ServerContext* context, const UpdateMemoryBudgetRequest* request,
                                    MemoryBudgetResponse* response) override;
    grpc::Status ManageCache(grpc::ServerContext* context, const ManageCacheRequest* request,
                             ManageCacheResponse* response) override;
    grpc::Status ManageSession(grpc::ServerContext* context, const ManageSessionRequest* request,
                               ManageSessionResponse* response) override;
    grpc::Status GetTelemetry(grpc::ServerContext* context, const WorkerTelemetryRequest* request,
                              WorkerTelemetrySnapshot* response) override;
    grpc::Status Shutdown(grpc::ServerContext* context, const ShutdownRequest* request,
                          ShutdownResponse* response) override;

  private:
    grpc::Status load(grpc::ServerContext& context, const LoadSpec& spec, grpc::ServerWriter<LoadEvent>& writer,
                      bool replace);
    void release(grpc::ServerContext* stream);
    bool valid_instance(const Runtime& runtime, const std::string& instance_id) const;

    mutable std::mutex mutex_;
    std::condition_variable wake_;
    std::shared_ptr<Runtime> runtime_;
    std::size_t active_ = 0;
    bool transitioning_ = false;
    bool leased_ = false;
    bool stopping_ = false;
    bool shutdown_started_ = false;
    bool last_shutdown_drained_ = false;
    std::function<void()> request_stop_;
    std::unordered_set<grpc::ServerContext*> streams_;
    std::optional<rpc::internal::BearerAuth> auth_;
};

} // namespace tyloi::worker
