# Native runtime architecture

[Transport and request lifecycle](#transport-and-request-lifecycle) · [Tokenizer](#native-tokenizer) · [Sampling profiles](#runtime-sampling-profiles) · [TQ](#tq-format-and-execution) · [Model execution](#native-model-execution-and-weight-placement) · [MiniCPM-o](#minicpm-o-45-runtime)

## Transport and request lifecycle

The TypeScript Server owns the public API. Studio and Agent use the
[resident native host](../host/README.md) on Metal and CUDA. The Host CLI also
supports standalone stdio and HTTP for tools and diagnostics. [Shared engine transport](../../../../app/inference/engine.ts)

```text
TypeScript Runtime -> dual IPC -> C++ Host -> dual IPC -> Engine transport -> Scheduler
```

The transport only speaks the private protocol; scheduling owns request
lifecycle and dispatches work to the backend inference engine.

Finite generation requests (text, prepared multimodal input, MTP and continuous
batches) all enter `MfqScheduler::submit` and advance through `Engine::step` and
one `RequestExecutor`. They share preparation, session transactions, output,
cancellation and terminal cleanup. Batching groups pending numerical operations;
each row uses the same prefill/decode sequence as single-request execution.
Internal batching yields never enter transport outboxes. Requests requiring
MTP, session reuse or multimodal preparation currently execute individually
through this same lifecycle. Duplex migration is deferred and retains its
existing control API.

Internal execution steps distinguish waiting, progress and completion; these
states are separate from public request events. Waiting does not count as an
advanced request. CUDA Grid-Vision and MiniCPM image/audio preparation yield between
encoder layers and preparation stages, so cancellation can release their
suspended tensors before text prefill. CUDA measures each preparation quantum
separately, excluding time spent between steps.

Metal uses the same engine interface, text processor and request executor.
Its existing asynchronous MLX generation pipeline runs on a device-owning
thread and publishes only owned token/timing values through a four-event
queue. The scheduler never runs a transport writer on that thread; a paused
consumer bounds native work without blocking health or cancellation controls.
Cancellation is observed at native prefill reports and token boundaries;
in-flight device work is drained and the worker is joined before a terminal
event, reload, shutdown or resource destruction. MTP, multimodal generation,
session controls and duplex adapters remain private to the Metal engine.

The generation flow owns serial model cleanup, and each batch row owns its
physical slot cleanup. The executor destroys the suspended flow, observes any
cleanup failure, and only then publishes a terminal event. Cleanup errors mark
the engine unhealthy, including errors encountered during explicit shutdown.

CUDA runtime tuning uses `TYLOINFER_RUNTIME_*` environment variables.

### stdio framing

stdin and stdout carry UTF-8 NDJSON protocol version 1. stderr carries all
runtime logs. Every request has a string `id`, an `op`, and an object `params`:

```jsonl
{"v":1,"id":"1","op":"health","params":{}}
{"v":1,"id":"2","op":"generate","params":{"model":"...","input":{"messages":[{"role":"user","content":"hi"}]},"sampling":{"max_new_tokens":128},"stream":true,"include_usage":true}}
```

Responses use the same ID:

```jsonl
{"v":1,"type":"ready"}
{"v":1,"id":"1","type":"result","data":{"status":"ok"}}
{"v":1,"id":"2","type":"event","data":{"event":"delta","request_id":"run-...","delta":{"content":"hello"}}}
{"v":1,"id":"2","type":"done"}
{"v":1,"id":"2","type":"error","error":{"code":"...","message":"...","status_code":500,"retryable":false}}
```

Supported operations are `generate`, `count_tokens`, `score`, `health`, `status`, `models`,
`session.fork`, `session.close`, `session.cancel`, `request.cancel`, `reload`,
`cache.clear`, `cache.trim`, `realtime.capabilities`, `realtime.open`,
`realtime.send`, `realtime.close`, and `shutdown`.

Writes are serialized and response frames are multiplexed by ID. EOF cancels
unfinished generation and closes realtime state. Large multimodal tensors stay
out of band in the existing controlled temporary files.

### Private HTTP

HTTP mode exposes the same runtime concepts under `/runtime/*`, including
`/runtime/generate`, `/runtime/count_tokens`, `/runtime/score`, `/runtime/health`, `/runtime/status`, `/runtime/models`,
cache/session controls, and `/runtime/realtime`. Select it with
`--transport http` when starting the native executable directly.

`count_tokens` (`POST /runtime/count_tokens`) accepts only a nonempty `prompt`
string of at most 262144 UTF-8 bytes. It returns `prompt_tokens`, the loaded
`context_size`, and `tokenization: "raw-no-special-tokens"`. It uses the same
raw tokenizer settings as probability scoring and performs no model inference.
Prompts longer than the loaded context can be counted so callers can shorten
them before scoring. MMLU uses this operation to reduce demonstrations until
the prompt fits both the loaded context and its official 2048-token limit.

## Native tokenizer

This is MFQ's minimal native text-processing runtime. It contains only the
components needed by `mfq-runtime-communication`:

- GGUF metadata parsing;
- tokenizer and detokenizer implementations;
- grammar-constrained token filtering;
- Jinja chat-template rendering and tool-call parsing;

It does not contain llama.cpp model inference, model architecture
implementations, command-line tools, servers, examples, or optional GGML
backends. GGML/GGUF support lives in the sibling `components/ggml` component.
This code is compiled as `mfq-tokenizer`; the old CMake target
`mfq-text-runtime` remains as a temporary alias. The stable tokenizer/chat C
ABI remains `include/mfq_text.h` and the `mfq_text_*` symbol family.

Portions are adapted from `ggml-org/llama.cpp` commit
`25a1d63f4346b472e508c6dbd9ab2ed1d81ace2e` and remain under the MIT license.
See the repository `NOTICE` and `LICENSES/llama.cpp-MIT.txt`.

## Runtime sampling profiles

MFQ runtime sampling profiles are versioned, partial JSON objects. Missing
fields are not serialized, so runtimes can add defaults without rewriting model
files.

The effective value of each field is resolved independently, from highest to
lowest priority:

1. An explicit API request field.
2. An explicit native runtime profile passed with `--sampling-profile PROFILE.json`.
3. A model sidecar.
4. The `runtime.sampling.v1` metadata embedded in the MFQ header.
5. An exact model registry entry.
6. An architecture registry entry.
7. The runtime's generic default.

An unsharded `model.mfq` accepts `model.runtime.json` and
`model.tyloinfer.runtime.json`.

A sharded model such as `model-00001-of-00008.mfq` accepts the family sidecar
`model.runtime.json` and an optional shard-specific sidecar. The shard-specific
file wins. Embedded global metadata lives in shard zero; both native loaders
find shard zero even when given another shard.

Example:

```json
{
  "schema": "mfq.runtime.sampling",
  "version": 1,
  "chat": {
    "temperature": 0.7,
    "top_k": 100,
    "top_p": 0.8,
    "repetition_penalty": 1.02
  },
  "duplex": {
    "system_prompt": "Streaming Omni Conversation.",
    "decode_mode": "sampling",
    "temperature": 0.7,
    "top_k": 100,
    "top_p": 0.8,
    "force_listen_count": 0
  },
  "tts": {
    "temperature": 0.8,
    "repetition_penalty": 1.05,
    "token2wav_steps": 10
  }
}
```

The native runtime reports resolved chat, duplex, and TTS defaults in its
status. The TypeScript Server exposes native status at
`GET /api/models/{id}/status` for loaded models.

## TQ format and execution

TQ uses a fixed procedural Gaussian codebook and independent 1–8 bit precision
for each output row. It applies no rotation. Each 256-weight ring uses a
16-bit Trellis state, with FP16 row scales and either 4-bit subgroup gains or
shared FP16 input-channel scales. The binary payload remains `RTRELL05`.

GEMV and SwiGLU FFN dispatch precision per row on the GPU, without sorting or
grouping rows. Inference reconstructs FP16 weights, accumulates in FP32, and
accepts FP16 or BF16 activations. FFN uses two kernels, including intermediate
activation rounding and memory traffic.

`SwiGLU(gate, up)` fuses Gate, Up and the activation.
`SwiGLUFFN(gate, up, down)` adds Down projection. Preallocated outputs and
workspace support allocation-free CUDA graph capture.

The native Metal backend uses `tyloi::metal::MlxTqWeight` for dense and routed
projections. It reads the same packed payload and fuses Gate and Up projections
without sorting rows by precision. The loader accepts the `TQ` record dtype.
`tq_shapes` in the MFQ header records logical `[output, input]` or
`[experts, output, input]` dimensions. Stored rows are expert-major. TQ execution
does not pass through MFE. The Metal expert cache for Flash-Next and DeepSeek-V4.1 keeps the three
TQ banks in shared compressed byte pools, with per-expert offsets and LRU
eviction. Expert reads use vectored file I/O; repeated routes share one load.
Small streamed batches with sufficient expert overlap also reuse decoded rows
across up to four routed inputs. This uses route IDs already available for I/O;
the fully resident path does not add a host synchronization to construct a plan.
Changing an active cache budget rebuilds only its compressed expert pools;
dense weights and request KV state remain loaded. Invalid budgets leave the
current pools unchanged. Resident TQ experts can switch to the same streaming
cache when the weight budget decreases, without replacing the model or request KV.
Pool allocations never exceed the complete compressed expert payload plus its
runtime metadata and alignment, even when the configured budget is larger.
For subgroup sizes of at least 256, Metal prepares FP32 group-scale metadata at
load time; encoded weights and their FP16 reconstruction remain unchanged.
Each MoE layer stores three TQ tensors: Gate, Up and Down, with logical
`[experts, output, input]` dimensions and independent row bit widths, scales and
codes. Gate/Up fusion reads the two original tensors together without repacking
them or creating precision cohorts. Ordinary projection batches share one Metal dispatch across
independent TQ tensors, including different output widths and scale layouts.
On M5, batched projections decode directly into NAX fragments; routed prefill
uses a TQ row-block plan to reuse each expert's weights across tokens.
Long dense prefill can decode once into a temporary matrix before GEMM,
with a 256 MiB staging limit. FP16 activation paths use FP16 temporary weights;
FP32 and BF16 paths promote the exact reconstructed FP16 values to FP32.
This does not require NAX, and the expanded matrix is not cached as a model
weight. Longer routed batches share decoded tiles in threadgroup memory.
Without NAX, sufficiently populated routed batches use SIMD-group matrix
multiply with the same compressed tiles and row-block plan.
Narrow-output, long-input projections split the input dimension into FP32
partials before their final reduction. These dispatches depend on geometry,
not row precision or model identity.
Short-input routed Down projections fuse the weighted expert reduction; longer
inputs keep the independently measured projection and reduction path.
PLE and Engram row stores gather the selected TQ rows without expanding their
complete tables. Selected rows with different subgroup sizes or column scales
share one decode dispatch; metadata is prepared only for those rows.
Tables larger than one payload can use ordered row shards without changing the
TQ binary format. The MFQ header's `tq_row_shards` object maps each logical table
name to an ordered array of physical TQ record names. These records concatenate
along the row axis and share the logical input width; each keeps its own row
precisions and scale layout. Physical names append `.tq_row_shard.00000`,
`.tq_row_shard.00001`, and so on to the logical name. The logical name must not
also be a physical record. Row stores resolve and cache only the requested rows
across shards; they do not concatenate or expand the full table in memory.

## Native model execution and weight placement

### Speculative decoding

Native MTP uses predictor weights compatible with the target graph. DFlash2
uses a separate draft checkpoint. In Studio, select a registered DFlash2 draft
in the target model's configuration. The TypeScript Server passes the selected
checkpoint to the native engine. Changing the draft for a loaded model
requires a reload, which clears active KV state. [Model loading](../../../../app/inference/models/model.ts)

The Metal Flash-Next worker can batch ordinary decode, native MTP with a
compatible single-layer predictor, and DFlash2. For direct diagnostics, set
`--dflash2-draft PATH` and `--continuous-batching N` on the native executable.
`TYLOINFER_METAL_DFLASH2_TREES=1` enables tree verification for eligible greedy
requests. The DFlash2 batch path requires text input, an output budget above
one token, zero presence and frequency penalties, and a repetition penalty of
one. Grammar, schema, and tool constraints can affect eligibility. [Metal Flash-Next implementation](../../../../csrc/backends/metal/models/flash_next/mlx_qwen4_causal_lm.cpp)

Use `enableMtp` and `mtpMaxDraftTokens` in TypeScript model generation requests.
Check the returned runtime metrics to see which path ran. [Performance measurements](../../../guide/server.md#benchmarking)

### Metal cache layout

SenseNova Loop-9B and Inkling 2 Mini save attention and recurrent state for
each pass through repeated layers in the prefix cache. SenseNova Loop-9B can
use the NextN predictor embedded in the GGUF.

Hy4 Flash reads Engram rows from its CPU-mapped second GGUF shard. Its
TurboQuant setting compresses the indexed MLA cache. Pooled IndexPool keys
are stored in FP16, and index scores and incomplete pooling groups use FP32.
Set `TYLOINFER_QSA_KV_BUDGET_BYTES` to enable the RAM/SSD store shared by the
IndexPool and latent KV. The native `--dfly2-draft` option accepts the official
BF16 draft shard with `config.json` in the same directory.

### CUDA Jev inputs and weight placement

The [decision endpoint](../../../api/http.md#33-generation-and-decide) uses the loaded Jev's
media profile. [D3](https://huggingface.co/vllm-sr/d3-edge/blob/main/d3_runtime.py)
uses the Qwen vision encoder and grid positions. [D1](https://huggingface.co/LiquidAI/d1-2B/blob/main/media.py)
uses the LFM3-VL vision tower and projector from the BF16 checkpoint. Both consume the
same ordered patch grids and sample complete video files at a target of two frames per
second. D3 selects up to 32 frames and D1 up to 768. Decoded size and context limits
can reduce the length of an accepted clip. Text-only checkpoints retain text decisions.

CUDA Jev decision models stream layer weights from RAM by default. Two GPU
buffers are each sized for the largest layer. Eligible embedding and output
tables use mapped RAM when available. Device fallback, output normalization,
any trained readout and D1 vision weights consume VRAM. The native `--jev-weights vram` option
keeps layer weights in VRAM and avoids streaming transfers. Execution
workspaces require a separate memory allowance. [CUDA runtime options](../../../../csrc/commands/runtime.cpp)

## MiniCPM-o 4.5 runtime

The native CUDA and Apple MLX runtimes implement the official
`OpenBMB/MiniCPM-o-4_5` composite graph. It includes SigLIP, the Resampler,
Whisper, the Qwen3-8B language backbone, TTS, attention masks, and streaming caches.

The native diagnostic examples below use MFQ weights. Check the required
[native compatibility build](../../../guide/build.md#native-format-profiles) for the
checkpoint's tensor formats.

### Native C++ composite graph

`mfq-runtime` has a CUDA-native tensor interface for SigLIP, the Resampler,
Whisper, the audio projector, Qwen3, and the TTS code decoder. The same graph is
available on Apple platforms through `MlxMiniCPMO45Runtime`; the Metal HTTP
server loads the full visual graph for MiniCPM-o models.

TyloInfer Server applies the MiniCPM-o image pipeline to HTTP input:

- optional 448-pixel slicing;
- bicubic resize and `[0, 1]` conversion;
- mean/std normalization;
- 14-pixel patch packing and contiguous patch masks;
- 64-query placeholders.

Video is decoded at one frame per second without per-frame slicing. CUDA and
Metal receive the same versioned `pixel_values`, `patch_mask`, and
`target_sizes`. The native server applies the chat template, tokenizes it,
derives `image_bounds` from `<image>` and `<slice>` spans, and injects Resampler
outputs into Qwen3 prefill.

The converter embeds the NumPy-generated Resampler position table as a
versioned BF16 runtime asset, avoiding platform-dependent sin/cos rounding in
cross-attention.

The CUDA diagnostic interface reads files with a shared prefix:

- `<prefix>.input_ids.pt` is required.
- `<prefix>.position_ids.pt` and `<prefix>.attention_mask.pt` are optional.
  Supplying them preserves per-batch RoPE positions and the padding mask;
  omitted position IDs use consecutive cache positions.
- Image input uses `pixel_values`, `patch_mask`, `target_sizes`, and
  `image_bounds` files. Bounds have rows `[batch, source, begin, end]`.
- Audio input uses `audio_features`, `audio_lengths`, and `audio_bounds` files
  with the same bound layout.
- TTS accepts `tts_inputs_embeds` directly, or derives the condition from LLM
  hidden states selected by the two-element `tts_bound` tensor.

The `.pt` suffix is kept for CLI compatibility. The self-contained CUDA runtime
uses MFQ's `MFQTNSR1` envelope, not Python pickle. Files written by `torch.save`
work only with the optional `mfq-runtime-torch` A/B runtime. Normal TyloInfer Server image,
audio, and video requests do not use this diagnostic interface.

```bash
mfq-runtime \
  --model /models/MiniCPM-o-4_5-Q4KM-table.mfq \
  --minicpmo-input-prefix /data/request \
  --minicpmo-output-prefix /data/result \
  --minicpmo-tts-steps 2
```

The output prefix contains component states, merged input embeddings, Qwen3
hidden states and logits, and—when enabled—TTS logits and generated codes.
Qwen3 and TTS keep the BF16 projection, SDPA, residual, and KV-cache boundaries.
TTS uses the model's default temperature, top-p, top-k, 16-token repetition
penalty, minimum length, and multinomial sampling. The graph produces S3 audio
codes; Token2wav renders them with assets from the official model directory.

### Native full-duplex session

The native CUDA runtime also accepts a sequence of processor-produced units in
one process. The Apple runtime exposes the equivalent state machine through
`prepare_duplex()` and `duplex_step()`. Both preserve the official streaming
Whisper, Qwen3, and TTS caches across units and follow the listen/speak,
chunk-end, and turn-end state transitions used by `MiniCPMODuplex`.

The session prefix contains:

- `<prefix>.special_ids.pt`: 15 token IDs in this order: unit start/end,
  image start/end, slice start/end, listen, speak, TTS BOS/EOS, chunk EOS,
  chunk TTS EOS, turn EOS, TTS pad, and audio BOS.
- `<prefix>.forbidden_ids.pt`: optional tokenizer `bad_token_ids`.
- `<prefix>.system_ids.pt`: optional tokenized system prompt.

Each zero-based unit uses `<prefix>.stepNNNN` and may contain image tensors
(`pixel_values`, `patch_mask`, `target_sizes`, and optional
`image_slice_counts`), `audio_features`, or `text_ids`. Streaming audio features
come from the official processor. Optional `audio_prefix_extra_frames`,
`audio_suffix_extra_frames`, and `force_listen` scalar tensors override their
official defaults. A `reset_session` scalar clears the Whisper, Qwen3, TTS,
sampling, and turn state before processing that unit.

```bash
mfq-runtime \
  --model models/MiniCPM-o-4_5-Q4KM-table.mfq \
  --minicpmo-duplex-input-prefix fixtures/session \
  --minicpmo-duplex-output-prefix outputs/result \
  --minicpmo-duplex-steps 4
```

Every output unit contains decision logits, generated text token IDs, S3 TTS
codes, and a state tensor. Audio units also contain the pooled Whisper
embeddings. The six state values are listen, end-of-turn, Qwen cache length,
Whisper cache length, TTS cache length, and the official streaming time index.
`--minicpmo-duplex-greedy` and `--minicpmo-duplex-seed` provide deterministic
validation modes.

On Apple, `MlxMiniCPMO45DuplexResult` reports all three cache positions and the
streaming audio index after every unit. TTS only returns codes that have already
advanced the TTS KV cache, so the next unit can verify its expected position
exactly. `reset()` destroys the duplex state and clears all modality caches.

### Realtime audio

Clients connect to the TypeScript Server at `/api/models/{id}/realtime`. The
C++ Host converts 16 kHz mono PCM into streaming Mel features. The model
produces text and S3 audio codes. The [TypeScript renderer](../../../../app/inference/token2wav.ts)
runs the [Token2Wav graphs](../../../runtime/minicpmo45.md) through ONNX Runtime to
produce 24 kHz mono PCM. The native runtime reports the resolved duplex and TTS
[sampling defaults](#runtime-sampling-profiles).
