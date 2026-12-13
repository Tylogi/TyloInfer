# Agent product decoupling and remaining restricted interfaces

## Mounted fixed interfaces

All still go through `/tyloinfer`, owner-only. Unknown fields and URL/path/method pass-through are rejected. After a write request is sent, a severed link, cancellation, 5xx, or an invalid success response all keep `tyloinfer/outcome-unknown` and `retryable:false`, with no automatic replay.

| RPC | Exact payload | Return and boundaries |
|---|---|---|
| `connection/info` | `{}` | Fixed read of the configured TyloInfer core's health and listener; returns `{base_url,openai_base_url,anthropic_base_url,anthropic_port,protocol_version}`. Addresses come from the core provider and do not use the Agent origin; userinfo, query, fragment, and addresses containing resolved credential values are rejected. When Anthropic is not listening, the two related fields are null; default ports are not guessed. No keys or credential references are returned. When the core is incompatible or unreachable it fails; no fake usable address is produced. |
| `models/load` | `{request,companion_ids?,companion_paths?}` | Companion input is one of the two. `companion_ids` are resolved by the core's `/api/v1/models/{id}/companion-reference`. `companion_paths` accepts 0–16 unique server-side absolute paths. The Host fills the selected companion files into the native `gguf_companions` and submits the load. The core validates files and compatibility. |
| `jobs/delete` | `{job_id,confirmed:true}` | First fixes the GET of the job and checks identity and terminal state, then DELETEs the same ID. Records of any kind with succeeded/failed/cancelled/interrupted are allowed; active states are not cancelled and not forced. Native 204 maps to `{ok:true,value:null}`. Only the record is archived; model or download files are not deleted. |
| `jobs/clear-completed` | `{scope:'all-completed',confirmed:true}` | Fixed DELETE of `/api/v1/jobs/completed`; the native database atomically filters terminal states. Native 204 maps to null; no cleanup count is invented. Omitting scope or generalizing to all is not accepted; the active queue is not cleaned; no job is run, retried, or cancelled. Confirmation must explicitly cover all terminal-state records except download jobs. |
| `cache/configure-directory` | `{directory_id,scope:'all-loaded-models',confirmed:true}` | The directory ID must be a 32-char lowercase hex already provided by the core. The Host fixes GET `/api/v1/models/directories?directory_id=...`, checks current_id and current_path, then PUTs only `{prefix_directory:<core path>}` to `/api/v1/runtime/memory-policy`. Returns the native 202 OperationAccepted; track the native memory job through the existing service/get and service/cancel. A raw path cannot be passed directly; this entry does not support null to restore the default. |

companion-reference is resolved by the core from its current catalog and returns only complete, actually existing registered GGUF artifacts: `{model_id,format:'gguf',path}`. Registered table components may be included; final compatibility with the main model, architecture, and backend is still validated by the native loader. Missing, incomplete, or non-GGUF returns an explicit 404 or 422; when an old core lacks this route it fails explicitly, and the Host does not guess paths.

A cache directory change is not a harmless path save: the native global memory plan may unload and then reload all loaded instances, clearing active KV. When busy it returns the real job failure and does not cancel requests on the user's behalf. Confirmation must show the global scope and the reload impact; it must not hide inside auto-save, polling, or draft recovery. The PUT keeps the core's partial-update merge over the existing budget; the Host does not write default capacities. Directory existence, writability, and model restore are finally validated by the core; a failure must not claim atomic completion or complete absence of side effects.

Remote routes, listener and auth changes, and global context reload: see [inference page interfaces](inference-pages.md).

## Standalone product and legacy facade

- The actual runtime package and dependency manifest live under dsh/, and the official DSH version is pinned to 0.2.2-rc.2 by dsh/package.json. The official source is not distributed with this repository, and byte-for-bit source reproduction of the binary is not claimed.
- The core no longer imports, mounts, or shuts down the old Python Agent task/settings facade by default. The related source moved to the non-distributed legacy-python compatibility test directory under the Host plugin; no old database, configuration, or credential was deleted.
- The core Python package removed the old SDK extra. The lockfile was updated offline and the public OpenAPI regenerated; protocol regression passed. Old facade tests explicitly load the compatibility factory and are not re-mounted into the official core. Core isolation tests explicitly block DSH/old-facade imports; the default app has no old Agent state or routes.
- Studio's display settings and pure inference entry are kept independently by the frontend; the Agent edition uses native DSH settings and does not require Studio to depend on DSH.

## Download enablement

The official core provides `--downloads auto|disabled|enabled`; the default auto keeps the existing dependency-probe semantics. disabled explicitly does not register either Hub download handler; enabled requires at least one SDK or external program to already exist, otherwise startup fails explicitly and no dependency is installed.

The development preview disables downloads by default. The client shows available download sources according to the `job_kinds` returned by the core. Registering download capability does not automatically go online, download, or load models.

## Versions and recovery

The launcher reads the actual version from the selected official CLI, requires CLI/base/Web to belong to the same version, then checks compatibility against the explicit engines declarations of the two product plugins. It no longer blocks independent runtime selection with a version hard-coded in the Python launcher. The current plugin still declares only the verified 0.2.2-rc.2; untested new versions are not automatically allowed, and it does not pretend that upgrading to any version works.

Version rejection happens before profile preparation/writing. Existing configuration, sessions, and plugin links are kept; returning to the originally supported runtime can start again. The launcher hands the verified runtime version to the Host, and the Host reports the actual runtime version and plugin package version. When run outside the product launcher, an unknown runtime version should be null rather than a fabricated label.
