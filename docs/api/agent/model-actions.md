# Agent model and download supplementary actions

## Common boundaries

All go through the separate `/tyloinfer` Connection RPC and are owner-only. Success is `{ok:true,value}`; failure is `{ok:false,error:{code,message,details}}`. Unknown fields, client URLs, raw queries, HTTP methods, and arbitrary job kinds are rejected. Artifact IDs are 32-char lowercase hex; instance/job IDs are UUIDs; deletion tokens are 64-char lowercase hex.

Every state change in this batch must carry `confirmed:true`, which the Host validates and then strips. Confirmation fixes the target and the full parameters; refresh, reconnect, draft recovery, target switching, or repeated clicks must not resend automatically. A model-deletion confirmation must show the latest native plan's scope, file list, and total capacity; a context change must explicitly state that it will reload the target instance and clear active KV. Accepted must not be treated as completed.

Write requests include PATCH, DELETE, and POST; after sending, a severed link, caller cancellation, 5xx, or an invalid success response all become `tyloinfer/outcome-unknown` with `retryable:false`. An HTTP cancellation does not mean the core job is cancelled. The new Hub POSTs only perform reads/network probes; they create no jobs and change no settings, and their failures are not dressed up as "state write outcome unknown" — they are still not retried automatically. Reads and writes both keep native errors and are bound by redirect prohibition, response caps, and credential-echo protection.

## Hub reads and explicit network actions

All three entries may access an external Hub; they must be triggered by the user clicking to view a model card, probe, check, or reuse — not on page mount, polling, or reconnect. Keys and custom domains are not accepted. provider is only `huggingface|modelscope`; repo_id is only a valid `owner/name` — URLs or redirect segments are not accepted. revision is a 1–255 character string without control characters.

| RPC | Exact payload | Fixed core call and value |
|---|---|---|
| `hub/readme` | `{provider,repo_id,revision}` | GET `/api/v1/hub/models/{provider}/{owner}/{name}/readme?revision=...`; `{content:string|null}`. The original text is untrusted external content; the Client must render it safely and never execute it as instructions. |
| `hub/probe-sources` | `{sources:[{provider,repo_id,revision?}]}` | POST `/api/v1/hub/download-sources/probe`; sources is 1–2 items, revision may be omitted or null; value is the native `{data:[{provider,repo_id,bytes_per_second,route?}]}` with route direct/proxy. 0 stays native 0; no fake success speeds. |
| `hub/download-reuse` | `{request:{provider,repo_id,destination,revision?,download_directory?}}` | POST `/api/v1/hub/download-reuse`; value is the native `{reusable_files:{filename:bytes}}`. revision may be omitted or null. Only checks existing files; starts no download and creates no directory. |

reuse's destination must be a 1–1024 character relative path; absolute paths, drive letters, URLs, colons, control characters, and `.`/`..` path segments are rejected. download_directory may be omitted or null, keeping the core's original interpretation; an explicit string must exactly match the `actual_directory` currently returned by the core's `/api/v1/hub/download-directory` — the Host reads and checks it first, then sends the Hub POST. It cannot be used to choose an arbitrary directory; changing the selected directory still goes through the implemented directory-ID configuration interface. The core keeps enforcing registered roots, directory existence, and subpath constraints; final path safety such as symlinks is not judged by the Client.

The reuse check follows the core's actual implementation: it currently matches by known file type, existence, and byte count, and does not constitute a content hash or weight-integrity attestation. Identical byte counts must not be advertised directly as the same model.

## Instance policy and context

| RPC | Exact payload | Fixed core call and value |
|---|---|---|
| `instances/configure` | `{instance_id,request:{pinned?,idle_ttl_seconds?},confirmed:true}` | PATCH `/api/v1/runtime/instances/{instance_id}`; request has at least one item, pinned is a boolean, idle_ttl_seconds is a non-negative safe integer or null. Returns the full native `RuntimeInstanceResource`; the ID must match the target. This is not a reload operation. |
| `instances/yarn` | `{instance_id}` | GET `/api/v1/runtime/yarn/{instance_id}`; returns the native `YarnContextInfo`, keeping supported, native_context, maximum_context, maximum_factor, enabled, effective_factor. |
| `context/configure` | `{request:{instance_id,context_size,yarn_enabled?,qsa_kv_offload?,kv_quantization?,kv_memory?},confirmed:true}` | POST `/api/v1/runtime/context`; explicit single instance only, returns the native 202 `JobResource` whose kind must be `runtime.context.configure`. |
| `context/get` | `{operation_id}` | GET `/api/v1/jobs/{operation_id}`; only kind `runtime.context.configure` is allowed. |

context_size is required and is null or an integer 512–2147483647. null keeps the core's auto-configuration semantics; a missing instance must not become a global reload. `apply_global_cap`, model paths, arbitrary job fields, or another reload entry are not accepted. yarn_enabled may be omitted, null, or boolean.

The three nested settings may be omitted or null; omission/null is sent to the core as-is and the Host fills in no defaults. Non-null objects only allow the following native fields:

- qsa_kv_offload: `enabled?` boolean; `budget_bytes?` integer 1–2^50; `ram_budget_bytes?` null or integer 0–2^50.
- kv_quantization: `enabled?` boolean; `bits?` one of 2, 2.5, 3, 3.5, 4, 6, 8; `algorithm?` turboquant only.
- kv_memory: `qsa_mode?` auto/fp16/affine8/tq4/legacy; `placement?` auto/auto_ssd/vram/ram; `allocation?` preallocated/dynamic; `gpu_budget_bytes?` null or integer 1–2^50; `ram_preallocated?` boolean; `ram_budget_bytes?` null or integer 0–2^50. When ram_preallocated is explicitly false, placement must be explicitly auto_ssd, matching the core's validation.

Auto and fixed precision are not mixed or substituted; the generic bridge hard-codes no development-device capacity and does not change the native meaning of QSA versus ordinary KV.

**There is no `context/cancel` RPC.** The core explicitly returns 409 `context_reload_in_progress` for queued/running/cancelling context reloads; once submitted, they cannot be cancelled. The Client should keep tracking the real job to a terminal state, must not show an available cancel button, and must not treat an HTTP disconnect as a revocation. Generic jobs/get is usable for read-only logs and does not expand cancel, retry, or deletion permissions because of it.

## Artifact deletion

| RPC | Exact payload | Fixed core call and value |
|---|---|---|
| `models/deletion-plan` | `{model_id}` | GET `/api/v1/models/{model_id}/deletion`; the full native `ModelDeletionPlan`: model_id, name, files, total_bytes, token. |
| `models/delete` | `{model_id,token,confirmed:true}` | POST `/api/v1/models/{model_id}/delete` with body `{token}` only; native 200 `{files,total_bytes}`. |

The plan's model_id must match the request target; the Client only allows a plan token that was shown this time and explicitly confirmed. The token is not an authentication key, but it must not be used as a cross-target, persistent, or auto-retry ticket. The core validates content changes, loading state, running references, download conflicts, and file scope; a 409 is not forced and does not auto-unload or cancel other jobs. Deletion may complete partially and fail; there is no rollback promise and no "no files were deleted" display. When the outcome is unknown, refresh the directory and model list first, then let the user decide.

## Download retry and record removal

| RPC | Exact payload | Fixed core call and value |
|---|---|---|
| `downloads/retry` | `{operation_id,confirmed:true}` | First GET `/api/v1/jobs/{id}` to check kind and state; only failed/cancelled/interrupted allow POST `/retry` on the same ID. Returns the native 202 `JobResource`; use the actually returned id — do not assume a new one or the same one. |
| `downloads/delete` | `{operation_id,confirmed:true}` | First GET `/api/v1/jobs/{id}` to check kind and terminal state; DELETE the same ID, native 204 maps to `{ok:true,value:null}`. The Client must accept a null success value for this entry. |

Only `download.huggingface|download.modelscope` is allowed; generic jobs/retry, jobs/delete, or clear-completed are not opened. delete only allows succeeded/failed/cancelled/interrupted; running, queued, and cancelling jobs are not auto-cancelled or force-deleted. Deletion archives the queue record; it does not delete downloaded model files or reclaim disk space. File deletion must go through the artifact plan-and-token closed loop.

retry must re-verify that an executor for that download kind is available; with no executor, send no POST. The core may reuse another active download ticket with the same target; the Host keeps returning the original value. The user interface tracks the real id automatically and does not ask the user to fill in a ticket. Read-then-write is not a lock; final state conflicts are still decided by the core's atomic validation.
