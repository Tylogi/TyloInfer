# TyloInfer documentation

TyloInfer provides TQ inference, CUDA/Metal runtimes, and local serving.

## Get started

- [Deploy a service and check performance (中文)](guide/deployment.zh-CN.md)
- [Build the C++ runtime](guide/build.md)
- [Run TyloInfer Server and Studio](guide/server.md)
- [Run the Agent Host or install the DS Bot plugin](guide/agent.md)
- [Complete the first API request](guide/server.md#api-access)
- [Measure inference performance](guide/benchmarking.md)
- [Create a self-contained release](guide/build.md#desktop-packaging)
- [Install optimization packages](guide/optimization-packages.md)
- [Check model and backend support](runtime/support.md)

## Models and runtimes

- [TQ format and execution](formats/tq.md)
- [Runtime sampling profiles](runtime/sampling-profiles.md)
- [Runtime support matrix](runtime/support.md)
- [Resident C++ Host and inference process communication](architecture/csrc/host/README.md)
- [Native runtime transport](runtime/transport.md)
- [CUDA KV memory policies](runtime/cuda-kv-memory.md)
- [CUDA Flash-Next continuous batching](runtime/cuda-continuous-batching.md)
- [Metal Flash-Next speculative decoding](architecture/csrc/engine/runtime.md#speculative-decoding)
- [MiniCPM-o 4.5 multimodal runtime](runtime/minicpmo45.md)

## Architecture

- [Architecture overview](architecture/README.md)
- [Native C++ architecture rules](architecture/csrc/README.md)
- [Native engine modules and contracts](architecture/csrc/engine/README.md)
- [Native runtime](architecture/csrc/engine/runtime.md)
- [Native Host and Engine IPC](architecture/csrc/host/README.md)
- [CUDA runtime](architecture/csrc/engine/backends/cuda/README.md)
- [TypeScript Server](architecture/app/server/README.md)
- [Agent](architecture/app/plugins/README.md)
- [Unified TS / C++ architecture lint](architecture/lint/README.md)

## APIs

TyloInfer provides OpenAI-compatible `/v1/models` and `/v1/chat/completions`,
Anthropic-compatible `/v1/messages`, and an HTTP control API under `/api`.
See [HTTP API](api/http.md).
Token and job updates stream over SSE; audio and realtime sessions use
WebSocket. Function tools are executed by the client and their results returned
through the inference API.

- [HTTP API](api/http.md)
- [WebSocket and realtime API](api/websocket.md)
- [Agent integration](api/agent.md)
