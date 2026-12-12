# CUDA concurrent requests

Supported CUDA models automatically accept up to four concurrent requests.
Set `maxConcurrentRequests` in the model's load settings or use `--max-requests N`
on the TypeScript server. The native engine accepts `--max-concurrent-requests N`
and the Python CLI accepts `tyloinfer serve --max-requests-per-runtime N`.
Limits range from 1 to 32. The TypeScript server returns HTTP 429 when all
slots are occupied. Models without batched execution run requests serially.

Each request owns its KV, recurrent state, token history and logical position.
The runtime combines eligible requests for shared projections, routing and
expert transfers. Cancellation releases the cancelled request without clearing
the other requests. Output backpressure pauses only the affected request.

Ordinary generation, native MTP and supported external draft models use CUDA
Graphs. Adaptive speculation measures the current request group's cost and
acceptance. Request arrivals, departures and verification widths can require
additional graphs; compatible graph allocations are reused.

## KV allocation

Set `kvAllocation` in load settings or pass `--kv-allocation` to the native engine:

- `streaming`: KV storage grows with actual context.
- `safe`: reserve KV capacity for the context limit and concurrent request limit
  during loading. Sparse attention reserves RAM KV and uses a shared VRAM cache;
  other attention reserves VRAM KV.

The request limit and context limit both affect the safe-mode reservation.
Loading fails with a capacity error if that reservation cannot fit. Streaming
mode admits growth against available memory; SSD KV remains a separate setting.
Neither mode changes the configured KV precision.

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
The equivalent native options are `--transport stdio --jev-model PATH --jev-priority primary`.

## Output budget

For `POST /v1/chat/completions`, use the `X-TyloInfer-Output-Budget` header
with `default` or a token count from 1 to 2147483647. The context limit still applies.
