# Runtime support

Model and feature support for CUDA, Metal, and ROCm (HIP).

## Status terms

- **Native C++** means the backend worker loads the model and performs prefill,
  decode, sampling, and serving without a Python model runtime.
- **Reference** means an explicit MFQ runtime exists for correctness and
  integration work, but the managed server does not select it automatically.
- **Optional** means a component is enabled only when the model graph declares
  it, its weights are present, the backend has an adapter, and the user has not
  disabled it.

## Model and backend matrix

| Architecture family | CUDA C++ | Metal C++ | HIP C++ | Current scope |
| --- | --- | --- | --- | --- |
| Qwen3.5–3.8 | Native C++ | Native C++ | Native C++ (dense) | Hybrid full/GDN attention; graph-declared MTP when predictor weights are present |
| Qwen Flash-Next / Qwen4-style | Native C++ | Native C++ | Partial | Routed MoE, PLE, sparse attention, and graph-declared MTP; bounded expert storage on Metal. Qwen4 supports [one video per session](../architecture/qwen4-video.md) on CUDA with compatible vision weights |
| DeepSeek V4 Flash Series | Native C++ | Native C++ | — | Compression, indexer, sparse attention, mHC, and routed MoE; Vision and DSpark availability depends on the artifact and backend |
| DeepSeek V4.1 Flash | Native C++ | Native C++ | — | Engram, routed MoE, mHC, and graph-declared DSpark; native Metal Vision and raw-HF loading |
| MiniCPM-o 4.5 | Native C++ | Native C++ | — | Text, image, sampled video frames (up to 64), audio input, audio output, and duplex serving |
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

## Model storage

- GGUF and TQ checkpoints are public model-file inputs; `.mfq` remains a
  recognized suffix for the shared `MFQ1` container. File recognition does not
  imply support for every tensor type or graph. Legacy NINT/NVQ/MFE/SQ operators
  require an explicit [compatibility build](../guide/build.md#native-format-profiles)
  and must not be assumed present in the default runtime.
- A backend-neutral model-source contract exposes direct TQ/MFQ-container and
  native HF Safetensors loading to CUDA and Metal. CUDA directly consumes native MXFP8
  and lossless `FP8-128SQ/SQ8` views of block-scaled HF `F8_E4M3` weights.
  The native Metal path is production-validated for DeepSeek V4/V4.1; other
  architecture/backend combinations still require exact-artifact validation.
- Model configuration, model graph, tokenizer data, chat templates,
  special-token metadata, and sampling profiles can be embedded as runtime
  assets. C++ workers load numbered MFQ shards directly.

## Shared runtime capabilities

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

## Backend notes

### CUDA

The default CUDA worker is a native C++/CUDA runtime with no Python, PyTorch,
ATen, or LibTorch dependency during inference. It supports one-GPU execution
and explicit tensor/expert-parallel device groups; multi-rank deployments still
require physical validation. Supported GGUF, TQ, floating-point/FP8/MX,
dense, routed-MoE, attention, recurrent-state, and sampling kernels are selected
through the shared model graph and backend plan. Legacy NINTv2 and VQ-family
operators require the explicit compatibility build described above; they are
not part of the default worker.

### Apple silicon and Metal

The native Metal worker uses C++ model graphs with MLX/Metal operations. Packed
GEMV and small-M paths consume MFQ storage directly; large-M paths can
temporarily dequantize for matrix multiplication without keeping a persistent
FP16 weight copy. DeepSeek V4/V4.1 and Qwen Flash-Next runtimes also support
bounded expert residency, while DeepSeek V4.1 can stream Engram storage from
the internal SSD.

The native Metal worker continuously batches eligible Flash-Next requests,
including ordinary decode, native MTP, and DFlash2. See
[Metal native serving](../architecture/runtime.md#speculative-decoding) for the required
weights, setup, and request parameters.

### AMD GPUs and ROCm (HIP)

The HIP worker compiles the CUDA model graph and kernels through ROCm/HIP on
Linux. Dense Qwen3.5–3.8 models (BF16 and quantized `S4` tiers) are validated
end to end on MI300X.
Known gaps: multi-tile MFMA attention fails above 32 query tokens, so set
`TYLOINFER_DISABLE_MMA_ATTENTION=1` to route prefill through the flash FMA path;
quantized GEMM uses a scalar dot-product fallback ahead of native MFMA ports;
and several families (DeepSeek V4, GLM DSA sparse, MiniCPM-o 4.5) remain
stubbed.

MiniCPM-o setup and modality details are in the
[MiniCPM-o 4.5 runtime guide](minicpmo45.md).

Build requirements and backend selection: [build the C++ runtime](../guide/build.md).
Serving and model-pool configuration: [TypeScript Server](../guide/server.md).
