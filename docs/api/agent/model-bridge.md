# Agent product model management bridge

This is a restricted Connection RPC provided by the external Host plugin, not a new inference-core HTTP API. Only an authenticated owner is allowed; all calls use the separate `/tyloinfer` channel and do not occupy the official Gateway's `/api`.

## Read interfaces

```javascript
const result = await ctx.connection.rpc.call('/tyloinfer', 'core/read', { resource: 'loaded_models' }, signal);
```

| resource | Fixed core GET | Meaning |
|---|---|---|
| `models` | `/api/v1/models` | Registered model artifacts; not the same as loaded |
| `loaded_models` | `/api/v1/runtime/models` | List of loaded models, `value.data` |
| `instances` | `/api/v1/runtime/instances` | Running instance list, `value.data` |

`loaded_models` rows keep the `id`, `model`, `state`, and `instance_id` returned by the core. Unload uses `instance_id`; artifact IDs, model names, and running instance IDs must not be mixed. The existing `health/status/resources/capabilities` reads are unchanged.

## Explicit load and unload

```javascript
const accepted = await ctx.connection.rpc.call('/tyloinfer', 'models/load', {
  request: { model: selectedModel, context_size: selectedContext }
}, signal);

const acceptedUnload = await ctx.connection.rpc.call('/tyloinfer', 'models/unload', {
  request: { instance_id: selectedInstanceId, force: false }
}, signal);
```

The bridge calls the fixed `POST /api/v1/models/load` and `POST /api/v1/models/unload` respectively. `request` uses the core's existing `ModelLoadRequest`/`ModelUnloadRequest` fields; the bridge does not fill in defaults and does not change Auto/fixed precision, SSD, or memory policy. The request must be a JSON object with a 64 KiB size cap; full native field validation is still performed by the core.

Companion assets use top-level `companion_ids` or `companion_paths`. The former has the Host resolve registered GGUF artifacts against the core; the latter accepts absolute paths on the core's device that the user explicitly selected. The native loader validates files and compatibility. See [product boundaries](product-boundaries.md).

Success only means the core returned HTTP 202 and a real `{operation_id, status:'accepted'}`. This is not completion, not model ready, and must not be shown as load success. Load/unload can only be triggered by explicit user actions; page mount, refresh, reconnect, and state recovery must not trigger writes. Forced unload must be an explicit choice; `force` must not default to true.

## Operation state and cancellation

```javascript
const operation = await ctx.connection.rpc.call('/tyloinfer', 'operations/get', {
  operation_id: accepted.value.operation_id
}, signal);

const cancelRequest = await ctx.connection.rpc.call('/tyloinfer', 'operations/cancel', {
  operation_id: accepted.value.operation_id
}, signal);
```

- `operations/get` maps to the fixed `GET /api/v1/jobs/{operation_id}`.
- `operations/cancel` first reads the same operation, then calls the fixed `POST /api/v1/jobs/{operation_id}/cancel` when needed.
- Only `kind=model.load` or `model.unload` is exposed; this is not generic background-job management or a proxy.
- The full native `JobResource` is returned; running states are `queued/running/cancelling`, terminal states are `succeeded/failed/cancelled/interrupted`.
- When `queued/running` and cancellation has not been requested, a cancellation can be submitted; when cancellation was already requested, only the existing state is returned and no duplicate POST is made; new cancellations against terminal states are not accepted.
- `cancel_requested=true` or `cancelling` is still not cancellation completion; keep reading the native state. The HTTP request's `AbortSignal` only cancels that transfer and must not pass off the background operation as cancelled.
- After the operation `succeeded`, re-read the loaded models and instance list and update the page from the core's actual state.

## Return and failure semantics

Success is `{ok:true,value:<core JSON>}`; failure is `{ok:false,error:{code,message,details}}`.

- `tyloinfer/bad-request`: unsupported method, invalid wrapper, identifier, or transfer size.
- `tyloinfer/forbidden`: not the owner.
- `tyloinfer/core-incompatible`: core identity or protocol mismatch.
- `tyloinfer/core-unavailable`/`tyloinfer/cancelled`: connection or cancellation problem before the write was submitted.
- `tyloinfer/core-rejected`: the core explicitly rejected; `details.http_status` and `details.core_error` keep its structured error; write operations are not retried automatically.
- `tyloinfer/core-invalid-response`: invalid, oversized, or credential-protected read response.
- `tyloinfer/operation-not-supported`/`operation-not-cancellable`: not a model job, or no new cancellation can be submitted.
- `tyloinfer/outcome-unknown`: the write may already have been submitted, but transport, server error, or response validation cannot confirm the result. `details.retryable=false`, and `operation_id` may be absent. Do not fabricate a ticket, success, or cancellation; refresh state and verify manually first; do not resend automatically.

The Host does not retry write requests and does not follow HTTP redirects. The unary calls of the fixed official Web Connection are single-send by themselves; the Client likewise must not add write retries, reconnect replays, or duplicate click submissions. A Client-to-Host transport failure should also be conservatively treated as an unknown outcome rather than resent immediately.

The Host reads endpoints from the official provider settings and resolves credentials through the official credentials; credentials never enter Client parameters or return values. Only fixed resources and methods are accepted; no URL, HTTP method, arbitrary path, or raw query parameters. The whitelisted named filters and analysis entries added for page reads: see [inference page interfaces](inference-pages.md). Responses have a 4 MiB transfer cap. Call deadlines and caller cancellation cover the credential-wait and network phases. None of the above is an inference-performance limit or a model-shape limit.
