# CUDA concurrent requests

Supported CUDA models automatically accept up to four concurrent requests.
Set `maxConcurrentRequests` in the model's load settings or use `--max-requests N`
on the TypeScript server. Limits range from 1 to 32. The TypeScript server
returns HTTP 429 when all slots are occupied. Models without batched execution
run requests serially.

Each request owns its KV, recurrent state, token history and logical position.
The runtime combines eligible requests for shared projections, routing and
expert transfers. Cancellation releases the cancelled request without clearing
the other requests. Output backpressure pauses only the affected request.

Ordinary generation, native MTP and supported external draft models use CUDA
Graphs. Adaptive speculation measures the current request group's cost and
acceptance. Request arrivals, departures and verification widths can require
additional graphs; compatible graph allocations are reused.

## Deterministic mode

Enable **Deterministic mode** under **Residency and device** in Studio, set
`deterministic: true` in the model load options. Reload the model after changing
the setting. The default is off.

Deterministic mode computes routed experts on RAM cache misses and skips timing
trials used for adaptive projection and speculation choices. Single and batched
requests use their effective MTP draft limit instead of timing-based tuning.
These choices can reduce throughput.

For repeatable greedy generation, set `temperature=0` and keep the build, device,
model, input, KV state, batch composition and draft settings the same. Changing
MTP depth or batch shape can change rounding and the winning token. The mode
preserves sampling parameters, including the seed, and does not enable MTP.

## KV allocation

Set `kvAllocation` in the model's load settings:

- `streaming`: KV storage grows with actual context.
- `safe`: reserve KV capacity for the context limit and concurrent request limit
  during loading. Sparse attention reserves RAM KV and uses a shared VRAM cache;
  other attention reserves VRAM KV.

The request limit and context limit both affect the safe-mode reservation.
Loading fails with a capacity error if that reservation cannot fit. Streaming
mode admits growth against available memory; SSD KV remains a separate setting.
Neither mode changes the configured KV precision.

For compatible QSA layouts, automatic context sizing budgets the CUDA default
of Affine8 (INT8). An explicit `qsaMode` overrides that default.

For MoE models, the planner counts experts in the configured GPU cache once.
CUDA can read uncached experts from TQ or GGUF files on demand. These reads
use the original model files and require no extra KV spill space. The selected
residency policy determines how much RAM remains for uncached experts alongside
KV and the prefix cache.

The shared memory manager accounts for request state, KV and computation
workspaces. CUDA Graph scratch uses asynchronous device pools, and retiring a
graph releases unused pool pages. The runtime preserves surviving requests when
a request exceeds its memory allowance; unexpected CUDA failures can still
require unloading the model.

## Jev decisions

Set `jevModelId` to a different local Jev model when loading the primary model.
The CUDA worker streams Jev weights and shares execution with the primary model.
Set `jevPriority` to `primary` (default) or `jev` to choose which runs first when
both have work. Send decisions to `POST /api/models/<primary>/decide`.
The worker uses Jev's own saved context settings, including automatic sizing,
`maxContextSize` and YaRN. With no context size configured, Jev keeps its native default.
Configure the primary and Jev context settings in the model load options;
there is no native inference command-line mode for this configuration.

## Output budget

For `POST /v1/chat/completions`, use the `X-TyloInfer-Output-Budget` header
with `default` or a token count from 1 to 2147483647. The context limit still applies.
