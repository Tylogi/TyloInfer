# Native runtime transport

The TypeScript Server and local clients use gRPC to connect to `tyloi-host`.
The Host owns the native service and starts `tyloi-engine` worker processes for
loaded model instances. The Worker exposes only the internal gRPC services; it
is not a standalone HTTP or command-line inference server.

## Local endpoints

The endpoint is selected by the launcher:

- Linux and macOS use a Unix domain socket such as
  `unix:///tmp/tylo-host-XXXX/host.sock`.
- Windows binds `127.0.0.1:0`, writes the selected port and bearer token to an
  endpoint file, and the client uses that file to connect.

The TypeScript Server creates and owns the Host connection. Keep the matching
`tyloi-engine` executable beside `tyloi-host`, or pass an explicit worker path
when starting the Host. The public HTTP API remains in the TypeScript Server;
the native processes do not expose private HTTP routes.

## Bootstrap and model loading

Only process-bootstrap options belong on the native executables:

```text
tyloi-host   --listen <address> [--endpoint-file <path>] [--worker-bin <path>] [--log-level <level>]
tyloi-engine --listen <address> [--endpoint-file <path>] [--log-level <level>]
```

`tyloi-engine` is normally started by the Host. Model paths, context and KV
placement, batching, speculative decoding, paired decision models, and other
runtime settings travel in the typed `LoadSpec` sent through
`Initialize(LoadSpec)`. Do not put model or inference settings on the native
process command line.

The usual local launch is:

```sh
node app/server/main.ts --models /absolute/models --runtime /absolute/path/to/tyloi-host
```

The Host keeps control and inference traffic on gRPC services. Cancellation,
deadlines, streaming responses, and process shutdown use the gRPC connection;
there is no stdin/stdout framing or hand-written request protocol to maintain.

## Request and execution lifecycle

Finite generation requests, prepared multimodal input, MTP, and supported
continuous batches enter the scheduler and advance through the engine and
generation flow. They share preparation, session transactions, output,
cancellation, and terminal cleanup. Batching combines eligible numerical work;
each request retains its own KV, recurrent state, token history, and logical
position.

Internal execution steps distinguish waiting, progress, and completion. CUDA
vision and MiniCPM preparation can yield between encoder or preparation stages,
allowing cancellation to release suspended tensors before text prefill.

Metal uses the same engine interfaces. Its asynchronous
MLX generation pipeline runs on a device-owning thread and publishes owned
token and timing values through its internal event queue. Cancellation is
observed at preparation reports and token boundaries; in-flight device work is
drained before terminal completion, reload, shutdown, or resource destruction.

Generation cleanup is serialized, and each batch row releases its physical
slot. The executor completes cleanup before publishing a terminal event. A
cleanup failure marks the engine unhealthy, including a failure during explicit
shutdown.

## Media and public HTTP

The TypeScript Server validates media, prepares processor tensors, and sends
typed media attachments or prepared-media handles through the gRPC inference
service. Public HTTP routes such as `/v1/chat/completions` and the model APIs
are translated by the TypeScript Server; they are not native transport modes.
