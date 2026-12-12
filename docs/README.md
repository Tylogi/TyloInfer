# TyloInfer documentation

TyloInfer provides TQ inference, CUDA/Metal runtimes, and local serving.

## Get started

- [Deploy a service and check performance (中文)](deployment.zh-CN.md)
- [Build the C++ runtime](guide/build.md)
- [Run TyloInfer Server and Studio](guide/server.md)
- [Run the Agent Host or install the DS Bot plugin (中文)](guide/agent.md)
- [Complete the first API request](guide/server.md#api-access)
- [Measure inference performance](benchmarking.md)
- [Create a self-contained release](guide/build.md#desktop-packaging)
- [Check model and backend support](runtime/support.md)
- [Native server migration baseline and remaining work](backend-plan.md)

## Models and runtimes

- [TQ format and execution](formats/tq.md)
- [Runtime sampling profiles](runtime/sampling-profiles.md)
- [Runtime support matrix](runtime/support.md)
- [常驻 C++ Host 与推理进程通信设计](architecture/native-host.md)
- [Python/C++ runtime transport](runtime/transport.md)
- [CUDA KV memory policies](runtime/cuda-kv-memory.md)
- [CUDA Flash-Next continuous batching](runtime/cuda-continuous-batching.md)
- [Metal Flash-Next speculative decoding](serve.md#metal-native-serving)
- [MiniCPM-o 4.5 multimodal runtime](runtime/minicpmo45.md)

## APIs

MFQ provides OpenAI-compatible `/v1/models` and `/v1/chat/completions`,
Anthropic-compatible `/v1/messages`, and an HTTP control API under `/api`.
That root is the native server contract documented in [HTTP API](api/http.md);
the Python legacy backend keeps the `/api/v1` prefix.
Token and job updates stream over SSE; audio and realtime sessions use
WebSocket. Function tools are executed by the client and their results returned
through the inference API.

- [HTTP API](api/http.md)
- [WebSocket and realtime API](api/websocket.md)
