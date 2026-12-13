# Agent maintenance interfaces

## Common requirements

- Still uses the separate `/tyloinfer` Connection RPC, owner-only; the permission check happens before credential resolution and core network requests.
- Only the fixed methods, fields, and routes below are allowed. Unknown fields, raw URLs, arbitrary paths, HTTP methods, and raw queries are rejected; UUIDs and core lowercase-hex identifiers are strictly validated, and integers must be non-negative safe integers within the native range.
- Every write entry in this file must carry `confirmed:true`. The field is only produced after the user confirms against the current target; the Host verifies and strips it and does not send it to the core. It is an explicit action confirmation, not an extra authorization credential or a persistable, replayable confirmation ticket.
- The Client confirmation box must fix the current target and parameters; the confirmation becomes invalid after a selection change, leaving the page, refresh, or reconnect, and the old confirmation state must not be reused. Page mount, auto-refresh, draft recovery, and reconnect never trigger write calls.
- Returns remain `{ok:true,value:<native JSON>}` or `{ok:false,error:{code,message,details}}`. All write APIs below are native synchronous responses; operation_id, background jobs, or accepted tickets are not fabricated.
- After a POST/PUT is sent, a severed link, cancellation, 5xx, or an unverifiable success response is handled as `tyloinfer/outcome-unknown` with `retryable:false`; it must not be resent automatically. Refresh the actual state first; when it cannot be confirmed, keep the outcome unknown rather than showing a failure that can be retried immediately.

## Fixed methods and schema

### cache/clear

```javascript
{ instance_id: '<UUID>', confirmed: true }
```

Fixed POST `/api/v1/runtime/cache/clear`; the core body is only `{instance_id}`. instance_id is required — null or falling back to a selected instance is not accepted, and no implicit global clear is opened. The native 200 object contains `status:'ok'`, `released_snapshots`, and runtime cache statistics; the service layer additionally returns `image_decode_cache_released_bytes`, and the remaining fields are kept verbatim.

Note: after clearing the specified instance, the service layer also releases the **service-wide image decode cache**. The confirmation text must include this impact and must not call it fully instance-isolated. It does not delete chat records or model weights, but later requests may reprocess prefixes/images. When there is no model, the instance changed, the system is busy, or it is unsupported, keep the core error; do not load automatically, cancel requests, force-clear, or degrade into a call without instance_id.

### cache/trim

```javascript
{ instance_id: '<UUID>', target_bytes: 0, confirmed: true }
```

Fixed POST `/api/v1/runtime/cache/trim`; the core body is only `{instance_id,target_bytes}`. Both fields are required; target_bytes is a non-negative safe integer, and 0 must be explicitly chosen by the user — the bridge does not fill in a default. Returns the native 200 object, including `status:'ok'`, `released_bytes`, `target_bytes`, and cache statistics.

target_bytes means the **target hot-cache occupancy cap to keep**, not the bytes requested to be released; the actual hot tier is interpreted per backend implementation and is not generalized to ordinary KV/QSA budgets. The confirmation box shows the instance, current occupancy, and target cap; it does not secretly turn into a purge, change persistent budgets, reload models, or clear other instances. When the backend does not support it, return the native 501; the Client must not assume every backend supports it.

### cache/purge

```javascript
{ scope: 'namespace', namespace: '<64-char lowercase hex>', confirmed: true }
// or, when the user separately selects and confirms the full scope:
{ scope: 'all', confirmed: true }
```

Fixed POST `/api/v1/runtime/cache/purge`. The namespace scope maps to the core's `{namespace}`; the all scope maps to `{namespace:null}`. A missing scope, missing namespace, or inconsistent scope/namespace combination is rejected inside the bridge; a missing/empty namespace must not become a clear-everything. The namespace comes from the cache manifest and is not a model ID, instance ID, or path.

The native 200 object contains `status:'ok'`, `released_bytes`, `removed_blocks`, `failed_blocks`, and remaining disk-cache statistics. `failed_blocks>0` must be shown as partial completion; HTTP 200 or status=ok alone must not claim everything was deleted. purge irreversibly deletes the selected persistent prefix KV blocks and their token-side files; all also clears the runtime cache of every ready instance. Chat records and model weights are not deletion targets.

The confirmation box shows the model/cache group for the namespace, block count, and estimated occupancy; all uses a separate "Clear all prefix cache" danger confirmation, unselected by default. Reading the manifest's `can_clear` first provides guidance, but it is not a lock or an execution guarantee; the core's atomic check is final. When the core is busy/409, do not cancel existing inference, retry, or widen to another scope.

The core purge stays synchronous and does not fabricate async tickets. Host configuration `requestTimeoutMs` defaults to 5000 ms and `maintenanceTimeoutMs` defaults to 30000 ms; both are integers in 1–300000. Adjust them through Host native configuration; arbitrary Client deadlines are not accepted. cache clear/trim/purge/text and download-directory configuration use the maintenance deadline; jobs/get/events keep the ordinary deadline. The deadline covers credential wait, core identity check, and request/response reading. Larger directories can still time out; when a write has been sent, keep the outcome unknown and do not retry — a longer deadline is not a completion guarantee.

### cache/text

```javascript
{ namespace: '<64-char lowercase hex>', block: '<64-char lowercase hex>', offset: 0, limit: 8192 }
```

Fixed GET `/api/v1/runtime/cache/entries/{namespace}/{block}/text`; offset and limit can be omitted, keeping the core's 0/8192 defaults; offset is a non-negative safe integer and limit ranges 1–8192. Both IDs are required; path or encoding jumps are rejected.

Returns the native object: `{available:true,text,total_tokens,offset,next_offset}`, or `{available:false,reason}`. offset, limit, and next_offset count **tokens**, not characters or bytes. Keep the specific reasons such as `text_not_saved/incomplete_chain/tokenizer_unavailable/cache_not_found`; `available:false` is not an empty original text to show after network success, and it does not load models, recompute prefixes, or download tokenizers automatically.

The original text may contain conversation content; read it only after the user clicks "View original text" and show a privacy notice first; do not prefetch the whole directory's text, export, or upload by default. Render the text as plain text; do not execute instructions or HTML inside it.

### downloads/configure-directory

```javascript
{
  request: {
    directory_id: '<32-char lowercase hex>', // optional; explicit null restores the default directory
    evict_prefix_cache: false     // optional; boolean only
  },
  confirmed: true
}
```

Fixed PUT `/api/v1/hub/download-directory`; the core body is only request, with at least one known field provided. directory_id can only come from core directory browsing; path, download_directory, or self-made directory paths are not accepted. When directory_id is omitted the current directory is kept — it must not be filled in as null; when evict_prefix_cache is omitted the current permission is kept — it must not be filled in as false.

Returns the native 200 download-directory state: `directory` (the selected path or null), `actual_directory`, `default_directory`, `evict_prefix_cache`, `disk_total_bytes/disk_free_bytes`, and `disk_available_bytes/download_reserved_bytes/reclaimable_prefix_bytes` when reported. Unreported capacities are null or missing fields and must not be shown as 0. Paths such as actual_directory are shown only to the current owner and are not content for published reports or external requests.

Show the target directory and permission change at confirmation; explicitly restoring the default directory also requires confirmation. `evict_prefix_cache:true` means allowing **later downloads to reclaim SSD prefix cache when the same disk space is insufficient**; saving does not purge immediately, download, or reload models. It is not a QSA switch nor a direct memory/persistent-cache budget setting. The permission may cause later downloads to lower a running instance's SSD prefix budget and delete offline blocks; the enable confirmation must state the consequences. Real disk free and available (including reclaimable space) must not be reported interchangeably.

Directory configuration does not migrate existing files or queued jobs. When submitting a new download, the Client should fix the user-confirmed `actual_directory` into `downloads/create.request.download_directory` so the job keeps the directory at that time; do not assume that omitting the field automatically binds to a later-changed selected directory.

### jobs/get

```javascript
{ job_id: '<UUID>' }
```

Fixed GET `/api/v1/jobs/{job_id}`, returning the native JobResource and keeping `id/kind/status/payload/progress/progress_data/cancel_requested/result/error/created_at/updated_at/started_at/completed_at`. This is an owner log-detail read, consistent with the existing full-jobs list scope; it does not expand creation, cancellation, retry, or deletion permissions for arbitrary jobs. A missing job keeps the native 404.

### jobs/events

```javascript
{ job_id: '<UUID>', after: 0, limit: 200, tail: false }
```

Fixed GET `/api/v1/jobs/{job_id}/events`; after, limit, and tail can be omitted, keeping the core's 0/200/false. after is a non-negative safe integer, limit ranges 1–1000, and tail is strictly boolean. Returns the native `{data:[JobEventResource...]}`; rows contain `job_id/sequence/type/level/message/data/created_at` and must not be degraded into RuntimeLog entries that lose type or job_id.

The core only selects `sequence>after`; tail=false selects the earliest limit rows and tail=true the latest limit rows; both return in ascending sequence. An initial tail read may be only the tail window and must not be labeled full history; incremental reads advance after with the last sequence, and pagination and dedup are handled by job_id+sequence. This round adds no SSE proxy or generic job write interface.

## Download capability

Download executors are registered by the inference core. The official service supports `--downloads auto|disabled|enabled`. `enabled` requires at least one supported downloader to be installed, `disabled` turns downloads off, and the default `auto` enables them based on dependencies. The client shows available actions according to the `job_kinds` returned by the core.
