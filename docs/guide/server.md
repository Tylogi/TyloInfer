# TypeScript Server

[Startup](#start-the-server) · [Authentication](#listener-and-authentication) · [API access](#api-access) · [Model and backend support](#model-and-backend-support) · [Benchmarking](#benchmarking)

## Start the server

Start the HTTP Server with [app/server/main.ts](../../app/server/main.ts). Use a Node.js version matching `engines.node` in [app/package.json](../../app/package.json). Run workspace commands from `app/`.

```sh
pnpm install --frozen-lockfile
node server/main.ts --help
```

For a local service:

```sh
node server/main.ts --models /absolute/models --runtime /absolute/path/to/tyloi-host
```

Keep the matching `tyloi-engine` worker next to `tyloi-host`. The server owns a local gRPC connection to the host. Model settings are sent as a typed load specification. Media decoding is built into the native engine. Realtime audio also uses [the voice component](../runtime/minicpmo45.md).

For local Studio after `make build`, `make serve` starts the built Server. A built process runs from `app/dist`:

```sh
node app/dist/server/main.js --runtime "$PWD/build/metal/tyloi-host" \
  --models /path/to/models --host 127.0.0.1 --port 11435 --web app/web/dist
```

Use `build/tyloi-host` on Linux and `build/tyloi-host.exe` on Windows. Omit `--web` for an API-only process. Use `--token-env NAME` to read a key from an environment variable.

The standalone server, Studio and Agent share `~/.tyloinfer/` by default. Use `--data-dir` to select another directory for the standalone server. Only one backend may open a directory at a time. Studio can connect to an existing server.

On upgrade, the server reuses an existing catalog in its original directory when the default directory has no catalog. If Studio and the CLI already have separate catalogs, each keeps its own.

Load plans estimate GPU, RAM, and SSD requirements. The native engine reports actual allocation failures. [Load planning design](../architecture/app/server/README.md#6-downloads-and-model-operations)

## Listener and authentication

Set `TYLOINFER_TOKEN` to configure an environment-managed root token. Without a token, the Server only listens on loopback. Send `{"enabled":true}` to `PUT /api/server/authentication` to enable authentication and generate a root token. Save the returned token immediately. To set or replace the root token, send `{"enabled":true,"apiKey":"<your-key>"}` with a strong key of 1–512 printable ASCII characters without spaces. Authenticate changes with the current admin credential. The server stores the digest and never returns a supplied key. OpenAI clients use `Authorization: Bearer <key>` and Anthropic clients can use `x-api-key: <key>`. `POST /api/keys` creates scoped credentials. Remote nodes use an environment variable for their credential. Tokens never appear in WebSocket URLs.

On the Service page, enable API key authentication and turn on **Allow access from other devices** beside the port settings to listen on all IPv4 interfaces (`0.0.0.0`). Turn it off to restore `127.0.0.1`. Restart the service manually after changing the host or port. Saving keeps the running listener and loaded models connected. Port conflicts are detected at startup.

For standalone servers, `PUT /api/server/listener` accepts `{"port":11436}`, `{"host":"0.0.0.0"}`, or both fields. Omitted fields retain their saved values. `GET /api/server` returns the active `listener` and the saved `configuredHost` and `configuredPort`. Explicit `--host` and `--port` arguments take precedence at startup.

The default address is `127.0.0.1:11435`. `--host`, `--port`, `--origin`, and `--web` configure listening, browser origins, and built Studio files. The desktop launcher supplies its own UUID, origin allowlist, data directory, and stdin ownership. `--exit-on-stdin-close` enables the same shutdown behavior for another local parent process. When Electron Studio connects to an independently managed server, allow its browser origin with `--origin tyloinfer://studio`. Sign in with your existing API key when upgrading from a Studio release that used the previous credential store.

## API access

Private clients use `/api/models`, `/api/sessions`, `/api/downloads`, and `/api/media`. Session generation requires `requestId`, `expectedRevision`, `model`, and `messages`. Download progress and retry belong to the Download resource.

Registration stores a compact model summary in SQLite. The Models page reads this summary from `GET /api/models?components=true`. Startup and explicit scans (`GET /api/models?refresh=true`) check file sizes, modification times and file identities to reuse unchanged summaries. Re-register a model after replacing its files to update its summary immediately. Use `GET /api/models/:id/analysis` for tensor and expert details.

Startup, explicit scans and directory registration remove missing directories and missing local models from the catalog, including their aliases and profiles. A scan keeps entries on permission or I/O errors and defers removing busy models until a scan after unload. Cleanup leaves model files on disk untouched.

The native inspector distinguishes standalone GGUF prediction heads and vision projectors from loadable models.
Use `GET /api/models?components=true` to include them in the catalog. A compatible, unambiguous projector
loads with its model by default. Set `companionPaths` to an empty array for text-only loading or supply explicit
companion paths. Select a separate prediction head with `mtpModelId` only when the model has no built-in head.

The OpenAI and Anthropic endpoints are `/v1/chat/completions` and `/v1/messages`. OpenAI requests ignore
unknown forward-compatible fields while rejecting unsupported semantics. Anthropic requests remain strict.
[API overview](../architecture/app/server/README.md#7-interfaces).

## Model and backend support

Model and feature support for CUDA, Metal, and ROCm (HIP).

### Status terms

- **Native C++** means the backend worker loads the model and performs prefill,
  decode, sampling, and serving without a Python model runtime.
- **Reference** means an explicit MFQ runtime exists for correctness and
  integration work, but the managed server does not select it automatically.
- **Optional** means a component is enabled only when the model graph declares
  it, its weights are present, the backend has an adapter, and the user has not
  disabled it.

### Model and backend matrix

| Architecture family | CUDA C++ | Metal C++ | HIP C++ | Current scope |
| --- | --- | --- | --- | --- |
| Qwen3.5–3.8 | Native C++ | Native C++ | Native C++ (dense) | Hybrid full/GDN attention; graph-declared MTP when predictor weights are present |
| Qwen Flash-Next / Qwen4-style | Native C++ | Native C++ | Partial | Routed MoE, PLE, sparse attention, and graph-declared MTP; bounded expert storage on Metal |
| DeepSeek V4 Flash Series | Native C++ | Native C++ | — | Compression, indexer, sparse attention, mHC, and routed MoE; Vision and DSpark availability depends on the artifact and backend |
| DeepSeek V4.1 Flash | Native C++ | Native C++ | — | Engram, routed MoE, mHC, and graph-declared DSpark; native Metal Vision and raw-HF loading |
| MiniCPM-o 4.5 | Native C++ | Native C++ | — | Text, image, video, audio input, audio output, and duplex serving |
| GLM5–5.3 | Native C++ | Reference | — | DSA/KDA and Flash-Next families; Metal production C++ worker integration remains open |
| Gemma 4 | Native C++ | Reference | — | Mixed full/sliding attention and MoE; Metal production C++ worker integration remains open |
| Nemotron-H | Native C++ (text) | — | — | Mamba-2, NoPE attention and latent relu² MoE with a dense expert bank; graph-declared MTP; RADIO vision is not implemented |

The HIP column reflects MI300X validation of the early HIP backend: dense
Qwen3.5–3.8 models (BF16 and quantized `S4` tiers) run end to end, Qwen
Flash-Next loads but generation is blocked by a known logits-dtype defect, and
the other families are not yet ported.

The top-level architecture family is not used to force optional features on or
off. Vision and MTP are resolved from the graph, declared weight roots, backend
adapters, and per-load settings. A missing optional component does not prevent
the backbone from loading.

### Model storage

- GGUF and TQ checkpoints are public model-file inputs; `.mfq` remains a
  recognized suffix for the shared `MFQ1` container. File recognition does not
  imply support for every tensor type or graph. Legacy NINT/NVQ/MFE/SQ operators
  require an explicit [compatibility build](build.md#native-format-profiles)
  and must not be assumed present in the default runtime.
- A backend-neutral model-source contract exposes direct TQ/MFQ-container and
  native HF Safetensors loading to CUDA and Metal. CUDA directly consumes native MXFP8
  and lossless `FP8-128SQ/SQ8` views of block-scaled HF `F8_E4M3` weights.
  The native Metal path is production-validated for DeepSeek V4/V4.1; other
  architecture/backend combinations still require exact-artifact validation.
- Model configuration, model graph, tokenizer data, chat templates,
  special-token metadata, and sampling profiles can be embedded as runtime
  assets. Numbered MFQ shards are loaded directly by C++ workers.

### Shared runtime capabilities

- Compatibility builds retain descriptor-driven NINTv2 and MFE execution for
  heterogeneous per-neuron, per-projection, and per-expert precision. These
  legacy operators are not included in the default build.
- The server provides OpenAI-compatible chat and completion APIs, streaming
  responses, model-pool lifecycle management, and per-model capability
  reporting.
- Prefix reuse and tiered RAM/SSD cache storage are shared serving features.
  Continuous Batching is active on supported native paths and is being expanded
  across the remaining model graphs.
- Metal supports bounded resident expert caches and SSD-streamed expert access
  for supported large-MoE runtimes.
- One backend-wide MTP engine owns sampling, verification, cache snapshots,
  adaptive depth, and accounting. Model modules provide only predictor math
  and model-specific state adapters.

### Backend notes

#### CUDA

The default CUDA worker is a native C++/CUDA runtime with no Python, PyTorch,
ATen, or LibTorch dependency during inference. It supports one-GPU execution
and explicit tensor/expert-parallel device groups; multi-rank deployments still
require physical validation. Supported GGUF, TQ, floating-point/FP8/MX,
dense, routed-MoE, attention, recurrent-state, and sampling kernels are selected
through the shared model graph and backend plan. Legacy NINTv2 and VQ-family
operators require the explicit compatibility build described above; they are
not part of the default worker.

#### Apple silicon and Metal

The native Metal worker uses C++ model graphs with MLX/Metal operations. Packed
GEMV and small-M paths consume MFQ storage directly; large-M paths can
temporarily dequantize for matrix multiplication without keeping a persistent
FP16 weight copy. DeepSeek V4/V4.1 and Qwen Flash-Next runtimes also support
bounded expert residency, while DeepSeek V4.1 can stream Engram storage from
the internal SSD.

The native Metal worker continuously batches eligible Flash-Next requests,
including ordinary decode, native MTP, and DFlash2. [Speculative decoding](../architecture/csrc/engine/runtime.md#speculative-decoding)

#### AMD GPUs and ROCm (HIP)

The HIP worker compiles the CUDA model graph and kernels through ROCm/HIP on
Linux. Dense Qwen3.5–3.8 models (BF16 and quantized `S4` tiers) are validated
end to end on MI300X.
Known gaps: multi-tile MFMA attention fails above 32 query tokens, so set
`TYLOINFER_DISABLE_MMA_ATTENTION=1` to route prefill through the flash FMA path;
quantized GEMM uses a scalar dot-product fallback ahead of native MFMA ports;
and several families (DeepSeek V4, GLM DSA sparse, MiniCPM-o 4.5) remain
stubbed.

MiniCPM-o setup and modality details are in the
[MiniCPM-o 4.5 runtime guide](../architecture/csrc/engine/runtime.md#minicpm-o-45-runtime).

[Build requirements and backend selection](build.md#backend-requirements)

## Benchmarking

### First-request baseline

Use the first inference request after loading the model. Send it as soon as
the model is ready, without an extra generation warm-up or an idle delay.
Use a fresh test prompt with no cached prefix. For comparison, use that same
prompt, output limit and sampling settings on every engine. Set input lengths
using token counts, not characters.

Start the TypeScript Server with one model and one request per worker. Run
this from the repository root after setup. [Server setup](#start-the-server)

```sh
node app/server/main.ts --models /absolute/models --runtime /absolute/native-engine \
  --max-models 1 --max-requests 1 --data-dir /absolute/benchmark-data
```

Get the model ID from `GET /api/models`. Replace `MODEL_ID` in the URL below
and load the model. The example uses an unauthenticated loopback listener.

```sh
curl --fail-with-body http://127.0.0.1:11435/api/models/MODEL_ID/load \
  -H 'Content-Type: application/json' --data '{"contextSize":32768,"prefixCache":false}'
```

Save a test prompt in `request.json`:

```json
{
  "messages": [{"role": "user", "content": "REPLACE_WITH_TEST_PROMPT"}],
  "options": {"maxTokens": 256, "temperature": 0, "seed": 42, "enableMtp": false},
  "stream": false
}
```

Send one request:

```sh
curl --fail-with-body http://127.0.0.1:11435/api/models/MODEL_ID/generate \
  -H 'Content-Type: application/json' --data-binary '@request.json'
```

In PowerShell, use `curl.exe` and put each command on one line. For native MTP
or DFlash2, load a compatible model and draft, set `"enableMtp": true` in
`options`, and set `mtpMaxDraftTokens` if you need a fixed draft-depth cap.
Run each mode in a fresh process and check the returned `metrics` for the mode
actually used. [Speculative decoding](../architecture/csrc/engine/runtime.md#speculative-decoding)

### Timing

- **Prompt processing:** input tokens divided by full prefill wall time.
- **TTFT:** elapsed time from sending the request to receiving its first token.
- **Generation comparisons:** exclude the first complete decode round's time
  and tokens together, then divide the remaining tokens by elapsed wall time
  after that round. Apply the same rule to ordinary decode, native MTP and
  DFlash2; count all later CPU, GPU, I/O and scheduling delays.

First-round exclusion needs a per-round timeline; it cannot be reconstructed
from aggregate `decode_tps` alone. Use `"stream": true` to measure the first
token as it arrives. Read usage and runtime metrics from their streamed events.

For repeated samples, reload in a fresh process with an empty prefix-cache
directory and measure its first request again. Keep later requests and
prefix-hit measurements separate. Preserve each
sample and use a consistent summary, such as the median. Match expert residency,
KV settings and concurrency across engines; measure
[continuous batching](../architecture/csrc/engine/backends/cuda/README.md#flash-next-continuous-batching) separately.
