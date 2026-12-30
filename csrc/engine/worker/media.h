#pragma once

#include "inference.h"
#include "worker.grpc.pb.h"

#include <functional>
#include <memory>
#include <mutex>

namespace tyloi::engine {
struct EngineRequest;
struct EngineInfo;
} // namespace tyloi::engine

namespace tyloi::worker {

class Runtime;

class MediaService : public WorkerInferenceService::Service {
  public:
    MediaService(std::function<std::shared_ptr<Runtime>()> acquire, Authorize authorize);

    grpc::Status Decide(grpc::ServerContext*, const DecideRequest*, DecideResponse*) override;
    grpc::Status Realtime(grpc::ServerContext*,
                          grpc::ServerReaderWriter<RealtimeServerEvent, RealtimeClientEvent>*) override;
    grpc::Status PrepareMedia(grpc::ServerContext*, grpc::ServerReader<PrepareMediaChunk>*,
                              PrepareMediaResponse*) override;
    grpc::Status ComputeMel(grpc::ServerContext*, const ComputeMelRequest*, ComputeMelResponse*) override;

  protected:
    std::function<std::shared_ptr<Runtime>()> acquire_;
    Authorize authorize_;

    // Decode the wire media envelope into the engine's native multimodal input.
    void attach_media(const google::protobuf::RepeatedPtrField<MediaAttachment>&, engine::EngineRequest&,
                      const Runtime&, const engine::EngineInfo&) const;

  private:
    std::timed_mutex realtime_mutex_;
};

} // namespace tyloi::worker
