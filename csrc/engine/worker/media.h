#pragma once

#include "inference.h"
#include "worker.grpc.pb.h"

#include <mutex>

namespace tyloi::engine {
struct EngineRequest;
struct EngineInfo;
} // namespace tyloi::engine

namespace tyloi::worker {

class Runtime;

class MediaService : public WorkerInferenceService::Service {
  public:
    explicit MediaService(WorkerControl& control) : control_(control) {}

    grpc::Status Decide(grpc::ServerContext*, const DecideRequest*, DecideResponse*) override;
    grpc::Status Realtime(grpc::ServerContext*,
                          grpc::ServerReaderWriter<RealtimeServerEvent, RealtimeClientEvent>*) override;
    grpc::Status PrepareMedia(grpc::ServerContext*, grpc::ServerReader<PrepareMediaChunk>*,
                              PrepareMediaResponse*) override;
    grpc::Status ComputeMel(grpc::ServerContext*, const ComputeMelRequest*, ComputeMelResponse*) override;
    grpc::Status DecodeAudio(grpc::ServerContext*, const DecodeAudioRequest*, DecodeAudioResponse*) override;

  protected:
    WorkerControl& control_;

    // Decode the wire media envelope into the engine's native multimodal input.
    void attach_media(const google::protobuf::RepeatedPtrField<MediaAttachment>&, engine::EngineRequest&,
                      const Runtime&, const engine::EngineInfo&) const;

  private:
    std::timed_mutex realtime_mutex_;
};

} // namespace tyloi::worker
