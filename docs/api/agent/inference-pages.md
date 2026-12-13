# Agent inference page interfaces

The seven inference pages use the external Host plugin's separate `/tyloinfer` Connection RPC. The native `/api` remains owned by the DSH Gateway.

## Pages and data

| Page | Restricted reads | Explicit operations and acceptance boundaries |
|---|---|---|
| Overview | `health/status/loaded_models/instances/resources/serving` | Shows core connection, models, request statistics, and resources; when no model is loaded it offers the model page entry and does not load automatically. |
| Models | `models/loaded_models/instances`, `models/analysis` | Registered artifacts and running instances are kept separate; existing load, unload, ticket, and cancellation: see [model bridge](model-bridge.md). |
| Service | `listener/memory_policy/inference_policy/context_policy/model_aliases/authentication_policy` | Edits listener, authentication, and inference policy, manages remote nodes, and reloads instances by the global context cap. The Host stores connections and credentials. |
| Resources | `resources/status/metrics/prefix_cache/memory_policy` | Does not treat unreported null as zero; a cache read failure keeps the error and does not pass off an empty cache. Clearing, trimming, and disk deletion are not reads. |
| Downloads | `download_directory/job_kinds/jobs` | The queue only treats `download.huggingface` and `download.modelscope` as model downloads; when no matching executor exists it says so explicitly and does not trigger network probes or automatic downloads. |
| Analysis | `models`, `models/analysis` | Reads model metadata with the core artifact ID without loading weights; when no artifact exists it guides model registration and must not show fabricated analysis. |
| Logs | `logs/metrics/jobs` | Keeps native time, level, sequence, and pagination; empty records differ from disconnection. Reading the job list does not open arbitrary job creation, retry, deletion, or cancellation. |

## Calls

```javascript
const result = await ctx.connection.rpc.call('/tyloinfer', 'core/read', {
  resource: 'logs',
  params: { limit: 100, level: 'warning', after: 0 }
}, signal);

const analysis = await ctx.connection.rpc.call('/tyloinfer', 'models/analysis', {
  model_id: selectedArtifact.id
}, signal);
```

`params` can be omitted. Only the named fields for that resource in the table are allowed; no URL, arbitrary path, HTTP method, raw query, or other fields. The Host constructs the fixed GET routes and query encoding.

| resource | Fixed core GET | Optional params |
|---|---|---|
| `health` | `/health` | none |
| `status` | `/api/v1/runtime/status` | `instance_id`: UUID |
| `instances` | `/api/v1/runtime/instances` | none |
| `models` | `/api/v1/models` | `refresh/include_components`: boolean |
| `loaded_models` | `/api/v1/runtime/models` | none |
| `resources` | `/api/v1/runtime/resources` | none |
| `capabilities` | `/api/v1/runtime/capabilities` | `instance_id`: UUID |
| `listener` | `/api/v1/runtime/listener` | none |
| `memory_policy` | `/api/v1/runtime/memory-policy` | none |
| `inference_policy` | `/api/v1/runtime/inference-policy` | none |
| `context_policy` | `/api/v1/runtime/context-policy` | none |
| `model_aliases` | `/api/v1/runtime/model-aliases` | none |
| `authentication_policy` | `/api/v1/auth/policy` | none; only the authentication policy state, no keys are read |
| `serving` | `/api/v1/runtime/serving` | `scope`: session/alltime; `model`: at most 255 characters |
| `metrics` | `/api/v1/runtime/metrics` | `instance_id`: UUID; `since`: ISO time with time zone; `limit`: 1–2000 |
| `logs` | `/api/v1/runtime/logs` | `instance_id`: UUID; `level`: debug/info/warning/error; `after`: non-negative safe integer; `limit`: 1–2000 |
| `jobs` | `/api/v1/jobs` | `status`: native job state; `kind`: native job type identifier; `limit`: 1–200; `offset`: non-negative safe integer |
| `job_kinds` | `/api/v1/jobs/kinds` | none |
| `download_directory` | `/api/v1/hub/download-directory` | none |
| `model_directories` | `/api/v1/models/directories` | `directory_id`: 32-char lowercase hex; arbitrary local paths are not accepted |
| `prefix_cache` | `/api/v1/runtime/cache/entries` | `namespace`: 64-char lowercase hex; `offset`: non-negative safe integer; `limit`: 1–200; `query`: at most 200 characters; `search_in`: all/text/id; `text_filter`: all/saved/missing; `chain_filter`: all/complete/incomplete; `sort`: recent/oldest/length/size |

`models/analysis` only accepts `{model_id}`, mapping to the fixed `/api/v1/models/{model_id}/analysis`; the ID must be a 32-char lowercase hex from the core artifact protocol — model names, instance UUIDs, and file paths are not accepted. Core errors such as 404, 422, and 501 are kept through `tyloinfer/core-rejected`'s `details.http_status/core_error` and do not become successful empty data.

### Supplementary read-only model component interfaces

| endpoint | payload | Fixed core GET and native success value |
|---|---|---|
| `models/cache-profile` | `{model_id,include_recurrent?}` | `/api/v1/models/{model_id}/cache-profile`; `include_recurrent=true/false` is encoded only when explicitly carried as a boolean; omission keeps the core's false default. Returns `ModelCacheProfile` or null, keeping `max_context/fixed_bytes/fixed_components/components` and the full native fields. |
| `models/directory` | `{model_id}` | `/api/v1/models/{model_id}/directory`; returns the full `ModelDirectoryList`, including `current_id/current_name/current_path/parent_id/model_file_count/files/can_open_directory/can_open_in_finder/data`. |

Both remain owner-readable only; model_id is required and must be a 32-char lowercase hex artifact ID. Unknown fields, model names, instance UUIDs, and arbitrary paths/URLs/queries/HTTP methods are rejected. The directory is determined by the core from the registered artifact; HF uses the checkpoint directory and other artifacts use the directory containing the file. It does not launch the system file manager, open files, register directories, delete files, or load models. The returned directory ID can be used for the existing restricted directory browsing; `current_path` must not be turned backwards into an authorization to submit arbitrary paths.

The success envelope stays `{ok:true,value:<native JSON>}`; a null cache-profile means the current metadata has no usable budget description and must not be shown as zero capacity or a fabricated default budget. Core 404 (artifact does not exist), 422 (cache metadata unreadable), and 501 (directory/catalog capability unavailable) are still kept through `tyloinfer/core-rejected`'s `details.http_status/core_error`. Both reads reuse the ordinary request deadline, cancellation, response cap, and credential protection, and do not trigger external Hub, download, or inference.

## Local snapshot of the official catalog

`hub/official-local` has the exact payload `{}` and is owner-only; it maps to the fixed `GET /api/v1/hub/official/local` with no query or body. Success is `{ok:true,value:{system,data,refreshing}}`, reusing the native `OfficialModelList`: system is the current core's `HubSystemProfile`, data is the full `OfficialModelInfo[]`, and refreshing is a boolean.

This read only projects the official spec the core currently knows and cache metadata already loaded into memory. It does not call discovery, official refresh, detail backfill, or cache reload; it does not update official cache content, timestamps, or files; it does not create/cancel background tasks; it does not load or download models. The current core has no hard-coded four-model list; the official spec comes from discovered repositories and caches loaded at startup. On a first run with no cache, data can be empty — it must not be faked with the local model artifact list, and cards are not fabricated.

refreshing only reflects refresh tasks that already exist at read time; true does not mean this read started a task, and it does not authorize the Client to send separate network requests. It can be used to read the local snapshot on first entry/re-entry to the page; later refreshes must be moderate, must not override user selections or forms, and must not implicitly call `hub/info/search/readme/probe` by auto-selecting the first item. A background refresh explicitly started by the user is not stopped by this read, and its later cache changes are not writes produced by the snapshot request.

When an old core lacks the fixed route, it returns `tyloinfer/operation-not-supported` with `retryable:false`; it never falls back to the old `hub/official` or passes off an unrecognized `local_only` query as a guarantee. When the core-configured directory implementation does not support snapshots, it keeps the native 501 and `local_official_catalog_unavailable`. Request cancellation, deadlines, redirect prohibition, response caps, and credential protection follow the existing read contract. The existing user-explicit `hub/official {refresh?}` semantics are unchanged.

## Explicit user actions

The following calls must come from explicit user actions; mount, refresh, reconnect, and draft recovery must not trigger them. Hub reads may access external model sites; first page entry only reads the local directory, execution capability, and queue — the network is only used after the user clicks search/view/refresh for the official catalog.

| endpoint | payload | Fixed core call and return |
|---|---|---|
| `hub/search` | `{provider,query,formats?,sort?,direction?,cursor?,limit?}` | GET `/api/v1/hub/models`; fixed `browse=true`. provider is only huggingface/modelscope; formats is a tq/gguf/mlx array, empty arrays omitted; sort is relevance/downloads/likes/updated; direction is asc/desc; limit 1–100; query at most 255 characters; cursor is a native 16–64 character identifier. Returns the native search page. |
| `hub/info` | `{provider,repo_id,revision?}` | GET `/api/v1/hub/models/{provider}/{owner}/{name}`; repo_id is only owner/name — URLs, relative paths, or other sites are not accepted. Returns native metadata. |
| `hub/official` | `{refresh?}` | GET `/api/v1/hub/official`; refresh is boolean only. Omission or false is not local-only: first/stale runs start a background online refresh, and even a fresh one may backfill missing details. There is currently no parameter guaranteeing a read-only local official catalog; it must not be used for mount/polling auto-reads. Returns the native catalog, including `refreshing`; an empty catalog still refreshing must not be treated as finally nonexistent. |
| `models/browse-directory` | `{path}` | When manually jumping in the folder picker, GETs `/api/v1/models/directories` with the user-entered server absolute path. Returns directory info and the core directory ID for later selection. |
| `models/register` | `{directory_id,file_name?}` | POST `/api/v1/models/directories/register?allow_empty=true`. Can import a single model file in the directory; shards are recognized as a complete model. Omitting the file name imports the directory; an empty directory returns an empty list. |
| `models/open-directory` | `{directory_id}` | POST `/api/v1/models/directories/open`. Opens the browsed directory in the file manager on the core's device. |
| `downloads/create` | `{provider,request:{repo_id,destination,revision?,include?,expected_bytes?,max_workers?,download_directory?}}` | First reads the core `job_kinds` to confirm the executor; POSTs only `/api/v1/jobs`, with kind fixed to `download.huggingface` or `download.modelscope` and the payload as the native request. A core 202 returns the native `JobResource`; `id` is the real ticket and is not faked as `OperationAccepted`. |
| `downloads/get` / `downloads/cancel` | `{operation_id}` | GET `/api/v1/jobs/{id}`; cancellation reads first, then POSTs `/api/v1/jobs/{id}/cancel` per native state, accepting only the two download kinds above. |
| `service/configure` | `{resource,request}` | Fixed PUT to the matching policy route; whitelist in the table below. For synchronous policies only a native 200 with valid policy fields counts as saved; for memory_policy only a native 202 accepted counts as submitted. |
| `service/configure-listener` | `{protocol,port}` | Changes the OpenAI port or enables/changes the Anthropic port. When the OpenAI port changes, the Host synchronously updates the direct-connect address. |
| `service/configure-authentication` | `{enabled,api_key?}` | Changes core authentication. A new key is written to the Host credential store; returns the enabled state and whether a key is set. |
| `service/remote-nodes` / `service/add-remote-node` / `service/delete-remote-node` | `{refresh}` / `{name,url,api_key_env?,enabled}` / `{id}` | Correspond to the core node list, creation, and deletion. Users can actively refresh node status. |
| `context/configure` | `{request:{apply_global_cap:true},confirmed:true}` | Submits the core context reload job; track with `context/get`. |
| `service/get` / `service/cancel` | `{operation_id}` | Fixed job read/cancel, only `runtime.memory.configure`; model reload, speed tests, or arbitrary jobs are not opened. |

Download requests keep the caller's fields and do not fill in download concurrency, revision, or file selection. destination must be a relative path; parent traversal is forbidden. include is the native file-selection array; expected_bytes can be null or a non-negative safe integer; max_workers is the native 1–16. The optional download_directory is still verified by the core download directory manager; API keys, arbitrary job kinds, dataset/space types, or custom download URLs are not accepted. When no download executor is installed it fails before sending the POST; an empty job must not be created to show success.

| service/configure resource | request whitelist | Completion semantics |
|---|---|---|
| `inference_policy` | required `mtp_enabled` boolean | Returns the native synchronous policy. |
| `model_aliases` | required `aliases`, a string object from model name to alias, at most 128 entries | Returns the native synchronous mapping; model existence and conflicts are validated by the core. |
| `context_policy` | required `max_context_size`, null or an integer 512–2147483647 | Only saves the policy; it does not implicitly reload existing models or rewrite Auto/fixed precision. |
| `memory_policy` | at least one of `total_limit_bytes/model_limit_bytes/prefix_limit_bytes/prefix_disk_limit_bytes/prefix_ram_limit_bytes`; null resets, total/model are positive integers, prefix can be 0 | Returns the real `OperationAccepted`; track completion with `service/get`; do not treat accepted as applied. prefix_directory or any path field is not accepted. |

Write requests are capped at 64 KiB and are not retried; after a POST or PUT is sent, a severed link, cancellation, 5xx, or invalid success response conservatively returns `tyloinfer/outcome-unknown`. Cancelling a job is not cancelling the HTTP transfer; a cancelled request, cancelling state, and final cancelled are distinguished by native state. The tracking/cancellation entries for model jobs, download jobs, and memory-policy jobs are isolated from each other; reading the full job list in logs does not expand write permissions.

## Product boundary interfaces

Cache, download directories, and job events: see [maintenance interfaces](maintenance-bridge.md). Model loading, artifact deletion, and download retry: see [model and download supplementary actions](model-actions.md). Connection and artifact selection: see [product boundaries](product-boundaries.md).
