# TyloInfer architecture

Studio and the Agent plugin use the TypeScript Server to manage models and run inference. The Server starts a C++ engine for local inference and uses a private Python worker to prepare model inputs and parse model-specific outputs. [Run the TypeScript Server](../guide/server.md)

## Application layout

| Directory | Responsibility |
| --- | --- |
| [`app/server/`](../../app/server/) | TypeScript API, model lifecycle, sessions, downloads, and native engine control. |
| [`tyloinfer/`](../../tyloinfer/) | Python numerical tools used by the adapter. |
| [`app/python/adapters/`](../../app/python/adapters/) | Private model worker launched by the TypeScript Server. |
| [`app/web/`](../../app/web/) | Studio browser UI and its HTTP client. |
| [`app/plugins/`](../../app/plugins/) | DSH Host and browser Client, shipped together in the DSH and DS Bot plugin bundles. |
| [`app/shared/`](../../app/shared/) | Presentation, styles, and contracts reused by Studio and the plugin. |
| [`app/desktop/studio/`](../../app/desktop/studio/) | Studio desktop launcher, preload bridge, and updates. |
| [`app/desktop/agent/`](../../app/desktop/agent/) | Agent desktop launcher and DSH host startup. |
| [`csrc/`](../../csrc/) | Native inference engine, scheduler, transport, and CUDA, Metal, and HIP backends. |

Studio and the plugin use separate entry points and transports. Both may import shared code via `@shared`. Shared code has no dependency on either product's private code. Studio uses HTTP directly. The plugin Client calls its Host over DSH RPC, and the Host makes the HTTP requests.

The [app workspace](../../app/package.json) owns the frontend lockfile, TypeScript configuration, and build scripts. `build:studio` produces Studio's web assets. `build:plugins` and `build:dsbot` produce the plugin bundles. Python and C++ each have their own build configuration. [Build the plugin](../guide/agent.md#构建插件) · [Package a release](../guide/build.md#desktop-packaging)

## Server and Agent

- [TypeScript Server](server.md) explains resource ownership, generation and cancellation, downloads, and the API surface.
- [Agent](agent.md) explains provider routing, the Host RPC boundary, and the browser Client.

## Native runtime

- [Native runtime](runtime.md) covers transport, scheduling, tokenizer, sampling profiles, TQ, and model execution.
- [Native Host and Engine IPC design (中文)](native-host.md) describes hardware inspection before loading, process ownership, and concurrent control and inference.
- [CUDA runtime](cuda.md) covers KV memory, speculative decoding, expert residency, and continuous batching.

## Historical design

- [Torch reference computation migration plan](history/torch-plan.md)
