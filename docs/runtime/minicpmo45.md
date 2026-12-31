# MiniCPM-o 4.5 Runtime

Use [the Server](../guide/server.md) with a matching Host and Engine. Install FFmpeg with ffprobe for media decoding.

## Voice component

The app downloads the reference WAV, speaker model, speech tokenizer and two weight archives from the [pinned model revision](https://huggingface.co/openbmb/MiniCPM-o-4_5/tree/503e754207c94da6bb26850b4469f367c9ea3582/assets). [The manifest](../../app/shared/inference/voice.ts) pins sizes and SHA-256 digests.

The four [ONNX graphs](../../app/shared/inference/voice/) were exported locally. The encoder, estimator and HiFT graphs use ONNX external tensor data. Their offsets address raw tensor bytes in `flow.pt` and `hift.pt`. No pickle is evaluated. Replacing either archive requires exporting the graphs again and updating the hashes. The reference graph computes the speech tokenizer, speaker and acoustic input features. [Token2Wav](../../app/shared/inference/token2wav.ts) keeps per-session caches and overlaps eight Mel frames at chunk boundaries.

## Native C++ composite graph

The native CUDA model implements SigLIP, the Resampler, Whisper, the audio
projector, Qwen3, and the TTS code decoder. The same graph is
available on Apple platforms through `MlxMiniCPMO45Runtime`; the Metal worker
loads the full visual graph for MiniCPM-o models.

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

The native model source provides the BF16 Resampler position table.

Native requests enter the Host/Engine gRPC path. Model loading and inference
configuration are sent as typed load requests; modality tensors and prepared
media handles travel through the inference service.

## Native full-duplex session

The native CUDA Engine accepts processor-produced units through its MiniCPM
duplex controls. The Apple runtime exposes the equivalent state machine through
`prepare_duplex()` and `duplex_step()`. Both preserve the official streaming
Whisper, Qwen3, and TTS caches across units and follow the listen/speak,
chunk-end, and turn-end state transitions used by `MiniCPMODuplex`.

On Apple, `MlxMiniCPMO45DuplexResult` reports all three cache positions and the
streaming audio index after every unit. TTS only returns codes that have already
advanced the TTS KV cache, so the next unit can verify its expected position
exactly. `reset()` destroys the duplex state and clears all modality caches.

### Realtime service

Install the voice component and load the duplex model before opening `/api/models/:id/realtime`. Audio input uses 16 kHz mono float32 PCM. Generated speech uses 24 kHz.
