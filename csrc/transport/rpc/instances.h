#pragma once

#include "forward.h"
#include "server.h"
#include "host.grpc.pb.h"

#include <condition_variable>
#include <deque>
#include <future>
#include <map>
#include <mutex>

namespace tyloi::rpc {
class Instances : public HostControlService::Service {
  public:
    explicit Instances(Control control);
    ~Instances() override;
    Route lookup(const std::string& id);
    virtual grpc::Status authorize(const grpc::ServerContextBase&) const = 0;
    grpc::Status ListInstances(grpc::ServerContext*, const ListInstancesRequest*, ListInstancesResponse*) override;
    grpc::Status LoadInstance(grpc::ServerContext*, const LoadSpec*, grpc::ServerWriter<LoadEvent>*) override;
    grpc::Status ReloadInstance(grpc::ServerContext*, const ReloadInstanceRequest*,
                                grpc::ServerWriter<LoadEvent>*) override;
    grpc::Status UnloadInstance(grpc::ServerContext*, const UnloadInstanceRequest*, UnloadInstanceResponse*) override;
    grpc::Status UpdateMemoryBudget(grpc::ServerContext*, const UpdateMemoryBudgetRequest*,
                                    MemoryBudgetResponse*) override;
    grpc::Status ManageCache(grpc::ServerContext*, const ManageCacheRequest*, ManageCacheResponse*) override;
    grpc::Status ManageSession(grpc::ServerContext*, const ManageSessionRequest*, ManageSessionResponse*) override;
    grpc::Status WatchTelemetry(grpc::ServerContext*, const WatchTelemetryRequest*,
                                grpc::ServerWriter<TelemetryEvent>*) override;
    void stop();

  protected:
    Control control_;

  private:
    struct Entry;
    using Worker = std::shared_ptr<Entry>;
    Worker find(const std::string& id);
    grpc::Status load(grpc::ServerContext&, LoadSpec, bool reload, grpc::ServerWriter<LoadEvent>&);
    grpc::Status shutdown(const Worker&, std::chrono::milliseconds grace);
    void monitor(Worker);
    void collect();
    template <class Request, class Response, class Method>
    grpc::Status change(grpc::ServerContext&, const Request&, Response&, Method);

    std::mutex mutex_;
    std::condition_variable wake_;
    std::map<std::string, Worker> workers_;
    std::vector<std::future<void>> monitors_;
    std::deque<ErrorDetail> crashes_;
    std::uint64_t next_crash_ = 0, next_id_ = 1;
    bool stopping_ = false;
};
} // namespace tyloi::rpc
