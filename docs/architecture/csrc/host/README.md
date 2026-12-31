# Resident C++ Host

[InferenceService](../../../../app/inference/service.ts) starts one `tyloi-host` per catalog. Place `tyloi-engine` next to it. The Node server accepts the Host path through `--runtime` or `TYLOINFER_RUNTIME`.

```sh
node app/server/main.ts --runtime "$PWD/build/tyloi-host" --models /path/to/models
```

The [local gRPC client](../../../../app/inference/rpc/client.ts) opens separate control and inference channels. Unix uses a private socket. Windows uses a loopback port and an owner-only endpoint file containing a fresh bearer token. The `AttachOwnerLease` stream binds the Host lifetime to its caller.

## Loading and unloading

The Host inspects model metadata and runs the CPU planner. On load, the [instance manager](../../../../csrc/transport/rpc/instances.cpp) checks the device ledger under lock, reserves capacity and starts a worker. The worker receives a typed `LoadSpec` over gRPC. The Host relays progress, then calibrates its reservation from the ready snapshot. Reload, unload and budget changes are serialized per instance.

On unload the Host asks the worker to drain, waits for process exit and releases the reservation. Unexpected exits are reported through `WatchTelemetry`. Dropping the owner lease shuts down the workers and the Host.

## Inference

The [inference forwarder](../../../../csrc/transport/rpc/forward.cpp) routes by instance ID and propagates deadlines and cancellation to the selected worker. Media uploads use client streaming, generation uses server streaming and realtime sessions use bidirectional streaming. See the [wire contracts](../../../../protocol) and [gRPC design](../../../design/grpc-architecture.md).
