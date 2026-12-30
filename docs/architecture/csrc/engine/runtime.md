# Native runtime architecture

[Transport and request lifecycle](#transport-and-request-lifecycle) · [Tokenizer](#native-tokenizer) · [Sampling profiles](#runtime-sampling-profiles) · [TQ](#tq-format-and-execution) · [Model execution](#native-model-execution-and-weight-placement) · [MiniCPM-o](#minicpm-o-45-runtime)

## Transport and request lifecycle

The TypeScript server, Studio and Agent share [InferenceService](../../../../app/inference/service.ts).
The [resident Host](../host/README.md) supervises one worker per loaded instance.
The [worker](../../../../csrc/engine/worker) translates gRPC messages into typed engine requests.
Scheduling, KV allocation and token generation live in the engine library.
Cancellation propagates through both gRPC calls to the active engine request.

## Native tokenizer

This is MFQ's minimal native text-processing runtime. It contains only the
components needed by the engine and CPU model inspector.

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

Use [LoadSpec](../../../../protocol/spec.proto) for model defaults and
[SamplingParams](../../../../protocol/inference.proto) for per-request overrides.
Optional fields preserve explicit zero and false values. The ready event
reports the effective load settings and any adjustments.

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
compatible single-layer predictor, and DFlash2. The DFlash2 batch path requires text input, an output budget above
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
Set QSA memory budgets in `LoadSpec.kv` and select a draft checkpoint
in `LoadSpec.speculative`.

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
any trained readout and D1 vision weights consume VRAM. The `paired_decision.full_vram` setting
keeps layer weights in VRAM and avoids streaming transfers. Execution
workspaces require a separate memory allowance. [CUDA runtime options](../../../../csrc/engine/worker/runtime.cpp)

## MiniCPM-o 4.5 runtime

The native CUDA and Apple MLX runtimes implement the official
`OpenBMB/MiniCPM-o-4_5` composite graph. It includes SigLIP, the Resampler,
Whisper, the Qwen3-8B language backbone, TTS, attention masks, and streaming caches.

### Native C++ composite graph

`mfq-runtime` has a CUDA-native tensor interface for SigLIP, the Resampler,
Whisper, the audio projector, Qwen3, and the TTS code decoder. The same graph is
available on Apple platforms through `MlxMiniCPMO45Runtime`; the Metal worker loads the full visual graph for MiniCPM-o models.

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

The server streams RGB24 frames or mono float PCM through `PrepareMedia`.
The worker selects frames, creates the processor-specific tensors in memory,
and returns a handle for the next generation or decision request.

### Native full-duplex session

A bidirectional `Realtime` stream starts with session settings and reference
audio. Each subsequent step can carry text or Mel features. The worker
preserves Whisper, Qwen3 and TTS caches across steps and reports listen,
speak, chunk-end and turn-end events. Closing the stream releases the session.

### Realtime audio

Clients connect to the TypeScript Server at `/api/models/{id}/realtime`. The
C++ worker converts 16 kHz mono PCM into streaming Mel features. The model
produces text and S3 audio codes. The [TypeScript renderer](../../../../app/inference/token2wav.ts)
runs the [Token2Wav graphs](../../../runtime/minicpmo45.md) through ONNX Runtime to
produce 24 kHz mono PCM. The native runtime reports the resolved duplex and TTS
[sampling defaults](#runtime-sampling-profiles).
