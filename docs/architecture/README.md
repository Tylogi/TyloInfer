# TyloInfer architecture

Studio's TypeScript Server and the Agent plugin both use [the shared inference service](../../app/shared/inference/service.ts) to manage models and run inference. It connects to [Native Host](native-host.md) for inspection, media preparation and inference. [Run the TypeScript Server](../guide/server.md)

## Application layout

| Directory | Responsibility |
| --- | --- |
| [`app/server/`](../../app/server/) | TypeScript API, model lifecycle, sessions, downloads, and native engine control. |
| [`app/web/`](../../app/web/) | Studio browser UI and its HTTP client. |
| [`app/plugins/`](../../app/plugins/) | DSH Host and browser Client, shipped together in the DSH and DS Bot plugin bundles. |
| [`app/shared/`](../../app/shared/) | Presentation, styles, and contracts reused by Studio and the plugin. |
| [`app/desktop/studio/`](../../app/desktop/studio/) | Studio desktop launcher, preload bridge, and updates. |
| [`app/desktop/agent/`](../../app/desktop/agent/) | Agent desktop launcher and DSH host startup. |
| [`csrc/`](../../csrc/) | Native inference engine, scheduler, transport, and CUDA, Metal, and HIP backends. |

Studio and the plugin use separate entry points and transports. Both may import shared code via `@shared`. Shared code has no dependency on either product's private code. Studio uses HTTP directly. The plugin Client calls its DSH Host over RPC. The plugin Host invokes the shared inference service directly for local inference.

The [app workspace](../../app/package.json) owns the frontend lockfile, TypeScript configuration, and build scripts. `build:studio` produces Studio's web assets. `build:plugins` and `build:dsbot` produce the plugin bundles. CMake builds the native components. [Build the plugin](../guide/agent.md#build-the-plugin) · [Package a release](../guide/build.md#desktop-packaging)

## Server and Agent

- [TypeScript Server](server.md) explains resource ownership, generation and cancellation, downloads, and the API surface.
- [Agent](agent.md) explains provider routing, the Host RPC boundary, and the browser Client.

## Native runtime

- [Native engine](engine.md) defines the module layout, tensor contract, executor scope, weight residency and numerical verification.
- [Native runtime](runtime.md) covers transport, scheduling, tokenizer, sampling profiles, TQ, and model execution.
- [Native Host and Engine IPC design](native-host.md) describes hardware inspection before loading, process ownership, and concurrent control and inference.
- [CUDA runtime](cuda.md) covers KV memory, speculative decoding, expert residency, and continuous batching.
