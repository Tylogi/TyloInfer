# TyloInfer Server HTTP API

The TyloInfer TypeScript Server uses Fastify to provide a persistent HTTP interface for Studio, scripts, and SDKs.
This document is the interface contract itself: fields, constraints, response shapes, and lifecycle semantics are all specified here.
The server does not publish a machine-readable schema, and there is no `/openapi.json` or Swagger entry point.

Example address:

```text
http://127.0.0.1:11435
```

The control interface root is `/api`; paths carry no version segment. `/health` and the `/v1` compatibility entries are not under this root. Startup parameters: see the [run guide](../guide/server.md).

## 1. Common conventions

### 1.1 Authentication and scopes

The Server has two kinds of credentials: the root token and access keys. The root token comes from the
environment variable named by `--token-env` (default `TYLOINFER_TOKEN`), or is generated and stored by
`PUT /api/server/authentication`; only its hash is persisted. When no root token is configured, authentication
is disabled and every request runs as a local `admin` principal without a credential.

With authentication enabled, every `/api/` and `/v1` request must carry:

```http
Authorization: Bearer <token>
```

Anthropic-style requests (`/v1/messages*`) may also place the credential in `X-Api-Key` (only under `/v1`).
`/v1/models` uses the Anthropic response shape only when `Anthropic-Version` is present. The root token holds `admin`. Access keys are
created by `POST /api/keys` with an explicit scope list; the `admin` scope covers everything. An invalid,
expired, or missing token returns `401 unauthorized`; a valid token without the required scope returns
`403 forbidden`. `/health` never requires credentials.

Scopes:

| Scope | Grants |
|---|---|
| `models:read` | Read model catalog, aliases, profiles, resources, metrics, hardware, and service identity |
| `models:write` | Model registration, aliases, profiles, load/unload, and other non-generating model writes |
| `generate` | Inference: `/v1/chat/completions`, `/v1/messages`, `/v1/systemone`, model `generate`/`decide`, session `generate`, realtime WebSocket |
| `sessions` | Sessions, messages, requests, and presets |
| `media` | Media upload/retrieval and document extraction |
| `downloads` | Downloads and Hub access |
| `admin` | Everything, including keys, listener, authentication, nodes, and optimizations |

| Route area | Required scope |
|---|---|
| `GET /v1/models`, `GET /v1/models/{id}`, `GET /api/server`, `GET /api/hardware`, `GET /api/voice`, `GET /api/resources`, `GET /api/metrics` | `models:read` |
| `POST /v1/chat/completions`, `POST /v1/messages`, `POST /v1/systemone`, `POST /v1/decisions`, realtime WebSocket | `generate` |
| `/api/models` | `models:read` for GET; `generate` for `generate`/`decide`; `models:write` for other writes |
| `/api/aliases`, `/api/profiles` | `models:read` for GET; `models:write` for writes |
| `/api/sessions`, `/api/presets` | `sessions`; `POST /api/sessions/{id}/generate` requires `generate` |
| `/api/media`, `/api/documents` | `media` |
| `/api/downloads`, `/api/hub` | `downloads` |
| `/api/keys`, `/api/optimizations`, `/api/nodes`, `PUT /api/server/authentication`, `PUT /api/server/listener` | `admin` |

Listening outside loopback requires authentication: `listen` rejects a non-loopback host without a root token
(`400 authentication_required`), and `PUT /api/server/authentication` refuses to disable it
(`409 authentication_required`).

A request may carry `X-TyloInfer-Server`; if the value does not match the current Server identity, the Server
returns `409 server_changed` and the client must reconnect before sending another request.

### 1.2 Types and strict validation

| Notation | Meaning |
|---|---|
| JSON body | `Content-Type` must end with `/json`, otherwise `415 content_type` |
| Body cap | 8 MiB by default, `413 body_too_large`; exceptions: Jev and model `decide` 16 MiB, session import 768 MiB, media raw stream 512 MiB |
| String | Non-empty after trim, at most 4096 characters by default (per-field caps noted below), no NUL; violation `400 invalid_field` |
| Integer | JavaScript safe integer within the stated range; violation `400 invalid_field` |
| UUID | Standard UUID string; generated server-side for sessions, keys, downloads, and presets |

Route-level JSON validation is strict: when a request declares allowed fields, unknown fields return
`400 unknown_field`, and a non-object body returns `400 invalid_object`. The OpenAI
`/v1/chat/completions` route is the explicit forward-compatible exception described in 6.2.

Message validation (applies to every `messages` array): at most 10000 entries. `role` is `system`|`user`|
`developer`|`assistant`|`tool`; assistant `content` may be omitted; content otherwise is a string, parts array,
or `null`.
Optional fields may be `null`. OpenAI-only response fields such as `refusal`, `annotations`, `audio`, and
`tool_calls[].index` are ignored on input. Use `/api/*` for stored `mediaId` parts. `/v1/chat/completions` accepts
inline media parts. Accepted content parts:

| Part | Fields |
|---|---|
| `text` | `text` (string) |
| `image`, `video`, `audio`, `document` | `mediaId` (64 lowercase hex characters, a stored media digest) |
| `image_url` | `url` (inline `data:` base64 URL), optional `detail` (`auto`\|`low`\|`high`) |
| `video_url` | `url` (inline `data:` base64 URL) |
| `input_audio` | `data` (base64), `format` (at most 32 characters) |

`tool_calls` holds at most 256 calls; each is `{id, type: "function", function: {name, arguments}}` with
`arguments` a JSON string. The serialized message array is capped at 10 MiB (`413 data_too_large`); non-finite
numbers are rejected with `400 invalid_json`.

### 1.3 Error envelopes

Management and `/v1` errors share one shape:

```json
{"error": {"code": "invalid_field", "message": "topP must be from 0 to 1"}}
```

OpenAI errors add `type` and `param`. For example, requesting two choices returns HTTP 400.

```json
{"error":{"code":"invalid_request_error","message":"Only n=1 is supported","type":"invalid_request_error","param":"n"}}
```

Anthropic-shaped requests (`/v1/messages*`, or `/v1/models` with `Anthropic-Version`) receive:

```json
{"type": "error", "error": {"type": "invalid_request_error", "message": "..."}}
```

`error.type` maps by status: `401` → `authentication_error`, `403` → `permission_error`, `404` →
`not_found_error`, `413` → `request_too_large`, `429` → `rate_limit_error`, status ≥ 500 → `api_error`,
other 4xx → `invalid_request_error`.

Non-`ServerError` failures return `500 internal_error` with a generic message; the stack is written to the
server's stderr. If an OpenAI stream has already started when an error occurs, it sends a plain
`data: {"error": ...}` frame instead of an HTTP status. Anthropic streams retain their event-shaped error frame.

Common stable error codes:

| Status | `code` | Trigger |
|---|---|---|
| `400` | `invalid_object`, `unknown_field`, `invalid_field`, `invalid_json`, `invalid_messages`, `invalid_message`, `invalid_revision`, `invalid_input`, `empty_messages`, `invalid_output`, `invalid_archive`, `invalid_request_error` | Request body or message validation |
| `400` | `invalid_stream`, `invalid_stream_options`, `model_adapter`, `conflicting_tokens`, `invalid_sampling`, `invalid_reasoning_effort` | Generation request validation |
| `400` | `invalid_content`, `invalid_role`, `invalid_image`, `invalid_thinking`, `unsupported_content`, `unsupported_thinking`, `invalid_tools`, `invalid_tool_choice` | Anthropic request validation |
| `400` | `invalid_provider`, `invalid_filter`, `invalid_paths`, `model_cursor`, `invalid_limit`, `invalid_cache_action`, `invalid_path`, `invalid_filename` | Domain and query validation |
| `400` | `invalid_scopes`, `invalid_key`, `invalid_expiry`, `invalid_authentication`, `invalid_force` | Auth and admin validation |
| `400` | `invalid_media_id`, `invalid_media_name`, `invalid_media_type`, `invalid_media_url`, `invalid_media` | Media validation |
| `401` | `unauthorized` | Missing, invalid, or expired bearer token |
| `403` | `forbidden`, `host_denied`, `origin_denied` | Scope missing; Host or Origin rejected |
| `404` | `not_found`, `media_not_found`, `key_not_found`, `preset_not_found` | Object or route does not exist |
| `409` | `revision_conflict`, `session_archived`, `session_busy`, `generation_cancelled` | Session state conflict |
| `409` | `model_busy`, `model_deleted`, `model_unloaded`, `model_path_changed`, `remote_model`, `media_corrupt` | Model and media state conflict |
| `409` | `auth_environment`, `auth_disabled`, `authentication_required`, `server_changed` | Auth configuration and identity |
| `413` | `body_too_large`, `media_too_large`, `data_too_large`, `archive_too_large` | Size cap exceeded |
| `415` | `content_type` | `Content-Type` is not JSON |
| `499` | `generation_cancelled` | In-flight generation aborted by cancellation |
| `502` | `incomplete_generation`, `invalid_tool_arguments` | Native ended without `complete`; tool arguments not JSON |
| `503` | `server_stopping`, `hardware_unavailable`, `voice_unavailable` | Shutting down; optional probe not wired |
| `500` | `internal_error` | Unexpected failure |

### 1.4 Lists, deletion, and async acceptance

List endpoints return an object keyed by the plural resource name: `{"models": [...]}`, `{"sessions": [...]}`,
`{"messages": [...]}`, `{"requests": [...]}`, `{"downloads": [...]}`, `{"events": [...]}`, `{"keys": [...]}`,
`{"profiles": [...]}`, `{"presets": [...]}`, `{"aliases": [...]}`, `{"nodes": [...]}`, `{"files": [...]}`,
`{"logs": [...]}`, `{"metrics": [...]}`.

Deletion returns `200 {"deleted": "<id>"}`; the server never returns `204`.

Downloads are the only asynchronous resource: `POST /api/downloads` returns `202` with the download snapshot.
Progress is observed through `GET /api/downloads/{id}/events` (SSE, event name `download`, frame `id` equal to
the event `sequence`) or by polling with `?after=<sequence>`.

Session generation is idempotent by `requestId`: a replay of a finished request returns the stored record
without regenerating.

### 1.5 Origin checks and shutdown

A server bound to a loopback host rejects requests whose `Host` header is not loopback (`403 host_denied`).
An `Origin` header must equal the `Host` or appear in the `--origin` allowlist, otherwise `403 origin_denied`.
`OPTIONS` preflight returns `204` with `access-control-allow-headers: authorization, content-type,
x-file-name, x-tyloinfer-server, last-event-id, x-api-key, anthropic-version`.

On `SIGINT`, `SIGTERM`, or `--exit-on-stdin-close` the server closes: every in-flight request and generation is
aborted (running session records finish as `interrupted`, and an aborted generation surfaces `503
server_stopping` or `499 generation_cancelled`), realtime WebSockets are terminated, and the listener closes.
Interrupted generations are not automatically rerun.

The realtime WebSocket upgrade (`/api/models/{id}/realtime`) requires the `tyloinfer` subprotocol (`400
realtime_protocol` otherwise), checks the origin, and authenticates either through the `Authorization` header or
an `auth.<base64url(token)>` subprotocol; it requires the `generate` scope.

## 2. Endpoint overview

An em dash means no JSON request body. Field tables and semantic points are in the following sections.

### 2.1 Server authentication, keys, and listener (`admin`)

| Method | Path | Request | Success |
|---|---|---|---|
| `PUT` | `/api/server/authentication` | `{"enabled":bool}` | `200 {"enabled":bool,"token"?:string}` |
| `PUT` | `/api/server/listener` | `{"host":string,"port":int}` | `200 {host,port}` |
| `GET` | `/api/keys` | — | `200 {"keys":[AccessKey]}` |
| `POST` | `/api/keys` | `{"name":string,"scopes":String[],"expiresAt":DateTime?}` | `201 {"id":string,"token":string}` |
| `DELETE` | `/api/keys/{key_id}` | — | `200 {"deleted":string}` |
| `POST` | `/api/keys/{key_id}/rotate` | — | `200 {"id":string,"token":string}` |

`AccessKey` fields: `id`, `name`, `scopes`, `expiresAt`, `createdAt`. Enabling authentication generates a root
token and returns it once; the Server stores only its hash. An environment-managed root token cannot be
reconfigured (`409 auth_environment`); issuing keys requires authentication to be enabled (`409 auth_disabled`);
disabling outside loopback is rejected (`409 authentication_required`); a non-loopback listener without a root
token is rejected at listen time (`400 authentication_required`). Key names are non-empty after trim and at most
128 characters; `scopes` must be a non-empty array of valid scopes (`400 invalid_key`, `400 invalid_scopes`);
`expiresAt` must parse and lie in the future (`400 invalid_expiry`); unknown key IDs return `404 key_not_found`.
A key token is shown only in its create or rotate response.

### 2.2 Models

| Method | Path | Request | Success | scope |
|---|---|---|---|---|
| `GET` | `/api/models` | `?refresh=true\|false` | `200 {"models":[ModelDescription]}` | `models:read` |
| `POST` | `/api/models` | `{"path":string}` | `201 ModelDescription` | `models:write` |
| `POST` | `/api/models/discover` | `{"directory":string}` | `200 {"models":[ModelDescription]}` | `models:write` |
| `GET` | `/api/models/configuration` | — | `200 ModelsConfiguration` | `models:read` |
| `PUT` | `/api/models/configuration` | Object | `200 ModelsConfiguration` | `models:write` |
| `POST` | `/api/models/{id}/generate` | `{"messages","options","stream"}` | SSE or `GenerationResult` | `generate` |
| `GET` | `/api/models/{id}` | — | `200 ModelDescription` | `models:read` |
| `GET` | `/api/models/{id}/status` | — | `200 ModelStatus` | `models:read` |
| `POST` | `/api/models/{id}/load` | LoadOptions | `200 ModelDescription` | `models:write` |
| `POST` | `/api/models/{id}/unload` | `{"force"?:bool}` | `200 ModelDescription` | `models:write` |
| `PUT` | `/api/models/{id}/configuration` | LoadOptions | `200 ModelDescription` | `models:write` |
| `GET` | `/api/models/{id}/analysis` | — | `200 ModelAnalysis` | `models:read` |
| `POST` | `/api/models/{id}/load-plan` | LoadOptions | `200 LoadPlan` | `models:write` |
| `GET` | `/api/models/{id}/files` | — | `200 {"files":[FileEntry]}` | `models:read` |
| `GET` | `/api/models/{id}/capabilities` | — | `200 Object` | `models:read` |
| `GET` | `/api/models/{id}/logs` | — | `200 {"logs":[...]}` | `models:read` |
| `GET` | `/api/models/{id}/deletion` | — | `200 {token,files,bytes}` | `models:read` |
| `DELETE` | `/api/models/{id}` | `{"token":string}` | `200 {"deleted":string}` | `models:write` |
| `POST` | `/api/models/{id}/cache` | `{"action","parameters"}` | `200 Object` | `models:write` |
| `GET` | `/api/models/{id}/cache/entries` | CacheQuery params | `200 CacheInventory` | `models:read` |
| `DELETE` | `/api/models/{id}/cache/entries` | `?namespace` | `200 Object` | `models:write` |
| `GET` | `/api/models/{id}/cache/text` | `?namespace&id&offset&limit` | `200` text | `models:read` |
| `POST` | `/api/models/{id}/decide` | Object (≤16 MiB) | `200 Object` | `generate` |

`{id}` is a registered model ID or an alias. Load and unload are synchronous: the response is the model
description after the operation, not a job handle.

### 2.3 Aliases, nodes, profiles, resources, and metrics

| Method | Path | Request | Success | scope |
|---|---|---|---|---|
| `GET` | `/api/aliases` | — | `200 {"aliases":[{alias,modelId}]}` | `models:read` |
| `PUT` | `/api/aliases/{alias}` | `{"model":string}` | `200 {alias,model}` | `models:write` |
| `DELETE` | `/api/aliases/{alias}` | — | `200 {"deleted":string}` | `models:write` |
| `GET` | `/api/nodes` | `?refresh=true\|false` | `200 {"nodes":[RemoteNode]}` | `admin` |
| `PUT` | `/api/nodes/{id}` | `{"name","url","enabled","keyEnvironment"?, "models"?}` | `200 RemoteNode` | `admin` |
| `DELETE` | `/api/nodes/{id}` | — | `200 {"deleted":string}` | `admin` |
| `GET` | `/api/profiles` | — | `200 {"profiles":[Profile]}` | `models:read` |
| `POST` | `/api/profiles` | `{"name","modelId","options"}` | `201 {"id":string}` | `models:write` |
| `PUT` | `/api/profiles/{id}` | `{"name","modelId","options"}` | `200 {"id":string}` | `models:write` |
| `DELETE` | `/api/profiles/{id}` | — | `200 {"deleted":string}` | `models:write` |
| `GET` | `/api/resources` | — | `200 ModelResources` | `models:read` |
| `GET` | `/api/metrics` | `?model&limit` | `200 {"metrics":[...]}` | `models:read` |

Aliases map a public name to a model ID; the alias must match `^[\w][\w./:-]{0,127}$`. Nodes are remote
server nodes (`RemoteNode`: `id`, `name`, `url`, `enabled`, `keyEnvironment`, `models`); their credentials are
read from the named environment variable, never stored. Profiles are named load configurations
(`Profile`: `id`, `name`, `modelId`, `options`).

### 2.4 Downloads

| Method | Path | Request | Success | scope |
|---|---|---|---|---|
| `GET` | `/api/downloads` | `?limit&offset` | `200 {"downloads":[DownloadSnapshot]}` | `downloads` |
| `POST` | `/api/downloads` | DownloadInput | `202 DownloadSnapshot` | `downloads` |
| `POST` | `/api/downloads/reuse` | DownloadInput | `200 {"files":[...]}` | `downloads` |
| `GET` | `/api/downloads/directory` | — | `200 {"directory":string}` | `downloads` |
| `PUT` | `/api/downloads/directory` | `{"path":string}` | `200 {"directory":string}` | `downloads` |
| `GET` | `/api/downloads/{id}` | — | `200 DownloadSnapshot` | `downloads` |
| `DELETE` | `/api/downloads/{id}` | — | `200 {"deleted":string}` | `downloads` |
| `POST` | `/api/downloads/{id}/cancel` | — | `200 DownloadSnapshot` | `downloads` |
| `POST` | `/api/downloads/{id}/retry` | — | `200 DownloadSnapshot` | `downloads` |
| `GET` | `/api/downloads/{id}/events` | `?after` + `Last-Event-ID` | `200 {"events":[...]}` or SSE | `downloads` |

DownloadInput: `{"provider":"huggingface"\|"modelscope","repository":string,"revision"?:string,
"directory":string,"files"?:String[]}`. See section 4.

### 2.5 Hub

| Method | Path | Request | Success | scope |
|---|---|---|---|---|
| `POST` | `/api/hub/resolve` | `{"reference":string,"provider"?:string}` | `200 HubReference` | `downloads` |
| `GET` | `/api/hub/official` | `?refresh=true\|false` | `200 OfficialModels` | `downloads` |
| `GET` | `/api/hub/official/local` | — | `200 OfficialModels` | `downloads` |
| `POST` | `/api/hub/probe` | `{"provider","repository","revision"?, "paths"?}` | `200 {"files":[ProbeFile]}` | `downloads` |
| `GET` | `/api/hub/{provider}` | `?q&limit&cursor&format&sort` | `200 {models,next}` | `downloads` |
| `GET` | `/api/hub/{provider}/{repository}` | `?revision` | `200 HubModel` | `downloads` |
| `GET` | `/api/hub/{provider}/{repository}/readme` | `?revision` | `200 {"text":string\|null}` | `downloads` |

`provider` is `huggingface` or `modelscope` (`400 invalid_provider` otherwise). Search `format` is
`tq`|`gguf`|`hf`|`mlx`, `sort` is `downloads`|`likes`|`updated` (`400 invalid_filter` otherwise); `limit`
defaults to 20 and `cursor` pages the result; the response is `{"models":[HubSummary],"next":string|null}`.
Probe `paths` holds at most 20 repository paths (`400 invalid_paths`); each `ProbeFile` is
`{path, reachable, status, size, ranges}`. Repository details return `HubModel`; the README returns
`{"text": string|null}` (`null` when the repository has no README). See section 4.

### 2.6 Sessions and generation

| Method | Path | Request | Success | scope |
|---|---|---|---|---|
| `GET` | `/api/sessions` | `?limit&offset&archived` | `200 {"sessions":[SessionSummary]}` | `sessions` |
| `POST` | `/api/sessions` | `{"title"?, "metadata"?}` | `201 SessionSummary` | `sessions` |
| `POST` | `/api/sessions/import` | SessionArchive (≤768 MiB) | `201 SessionSummary` | `sessions` |
| `GET` | `/api/sessions/{id}` | — | `200 SessionSummary` | `sessions` |
| `PATCH` | `/api/sessions/{id}` | `{"title"?, "metadata"?}` | `200 SessionSummary` | `sessions` |
| `DELETE` | `/api/sessions/{id}` | — | `200 {"deleted":string}` | `sessions` |
| `GET` | `/api/sessions/{id}/messages` | — | `200 {"messages":[StoredMessage]}` | `sessions` |
| `POST` | `/api/sessions/{id}/messages` | `{"messages","expectedRevision"}` | `200 {session,messages}` | `sessions` |
| `GET` | `/api/sessions/{id}/requests` | — | `200 {"requests":[GenerationRecord]}` | `sessions` |
| `GET` | `/api/sessions/{id}/requests/{rid}` | — | `200 GenerationRecord` | `sessions` |
| `POST` | `/api/sessions/{id}/requests/{rid}/cancel` | — | `200 GenerationRecord` | `sessions` |
| `POST` | `/api/sessions/{id}/generate` | GenerateRequest | SSE or output | `generate` |
| `POST` | `/api/sessions/{id}/fork` | `{"messageId","title"?, "expectedRevision"?}` | `201 SessionSummary` | `sessions` |
| `POST` | `/api/sessions/{id}/rewind` | `{"messageId"\|null,"expectedRevision"}` | `200 SessionSummary` | `sessions` |
| `POST` | `/api/sessions/{id}/archive` | — | `200 SessionSummary` | `sessions` |
| `GET` | `/api/sessions/{id}/export` | — | `200 SessionArchive` | `sessions` |

### 2.7 Presets

| Method | Path | Request | Success | scope |
|---|---|---|---|---|
| `GET` | `/api/presets` | — | `200 {"presets":[Preset]}` | `sessions` |
| `POST` | `/api/presets` | PresetInput | `201 Preset` | `sessions` |
| `PUT` | `/api/presets/{id}` | `{"name","model"?, "systemPrompt"?, "options"?, "metadata"?}` | `200 Preset` | `sessions` |
| `DELETE` | `/api/presets/{id}` | — | `200 {"deleted":string}` | `sessions` |

`Preset`: `id`, `name`, `model`, `systemPrompt`, `options`, `metadata`, `createdAt`, `updatedAt`.

### 2.8 Media and documents

| Method | Path | Request | Success | scope |
|---|---|---|---|---|
| `POST` | `/api/media` | Raw bytes; `X-File-Name`?, `Content-Type` | `201 MediaRecord` | `media` |
| `GET` | `/api/media/{id}` | — | `200` raw bytes | `media` |
| `GET` | `/api/media/{id}/metadata` | — | `200 MediaRecord` | `media` |
| `POST` | `/api/documents` | `{"mediaId":string}` | `201 DocumentRecord` | `media` |
| `GET` | `/api/documents/{id}` | — | `200 DocumentRecord` | `media` |

`MediaRecord`: `id` (SHA-256 hex digest), `name`, `mimeType`, `size`, `createdAt`. `DocumentRecord`:
`mediaId`, `text`, `pages`, `extractor` (`text`|`docx`|`pdf`). See section 5.5.

### 2.9 System and health

| Method | Path | Request | Success | scope |
|---|---|---|---|---|
| `GET` | `/health` | — | `200` | none |
| `GET` | `/api/server` | — | `200` | `models:read` |
| `GET` | `/api/hardware` | — | `200` | `models:read` |
| `GET` | `/api/voice` | — | `200` | `models:read` |
| `POST` | `/api/voice/download` | `{}` | `202` | `downloads` |
| `GET` | `/api/optimizations` | `?refresh=true\|false` | `200` | `admin` |
| `POST` | `/api/optimizations/{id}` | `{"version":string}` | `202` | `admin` |
| `PUT` | `/api/optimizations/{id}` | `{"enabled":bool}` | `200` | `admin` |

`GET /health` returns `{"status":"ok","server":<service ID>,"version":<version>,"pid":<process ID>}`.
`GET /api/server` returns the service identity: `id`, `version`, `listener`, `authentication`,
`authenticationEnvironment`. Hardware and voice probes return `503 hardware_unavailable` /
`503 voice_unavailable` when the option is not wired.

## 3. Models

### 3.1 Registration, discovery, and descriptions

`ModelDescription` is the common representation of a model:

| Field | Meaning |
|---|---|
| `id` | Registered model ID |
| `name` | Model name |
| `source` | `local` or `remote` (remote models live on a node) |
| `format` | Model format, when known |
| `bytes` | Weight size in bytes |
| `state` | `unloaded`\|`loading`\|`loaded`\|`unloading`\|`failed`\|`deleted` |
| `activeRequests` | Number of in-flight generations |
| `loadProgress` | `{completed,total}` while loading |
| `settings` | Effective `LoadOptions` (empty for deleted or remote models) |
| `error` | Failure reason when `state` is `failed` |

`GET /api/models` lists registered models; `?refresh=true` rescans the model directories first.
`POST /api/models` registers one directory path (`{"path":string}`). `POST /api/models/discover` scans a
directory for models without registering them. `GET /api/models/{id}` accepts a model ID or an alias and
returns the description; an unknown ID returns `404 not_found`.

### 3.2 Load, unload, and configuration

`POST /api/models/{id}/load` accepts a `LoadOptions` object and loads the model synchronously; the response is
the `ModelDescription` after loading. Recognized options include `contextSize`, `maxConcurrentRequests`,
`prefillChunkSize`, `yarn`, `deviceIds`, `moeGpuCacheGb`, `kvQuantizationBits`, `kvPlacement`
(`auto`|`vram`|`ram`|`auto_ssd`), `kvGpuBudgetBytes`, `kvRamBudgetBytes`, `prefixCache`,
`prefixCacheRamBytes`, `prefixCacheDiskBytes`, `qsaKvBudgetBytes`, `qsaKvRamBudgetBytes`, `draftModelId`,
`jevModelId`, `jevPriority`, `pinned`, `idleTimeoutSeconds`, `residentMemoryBytes`, `kvAllocation`
(`dynamic`|`preallocated`|`safe`|`streaming`), `kvRamPreallocated`, `qsaMode`, `automaticContext`,
`maxContextSize`, `reservePercent`, `kvVramPreallocated`, `companionPaths`. Unrecognized fields return
`400 unknown_field`.

`POST /api/models/{id}/unload` accepts `{"force"?:bool}` (`400 invalid_force` when not boolean).
`PUT /api/models/{id}/configuration` reconfigures a loaded model and returns the new description. A model
being configured or unloaded returns `409 model_busy`; a deleted model returns `409 model_deleted`.

`GET /api/models/{id}/status` returns the description plus, when loaded, a `runtime` object from the native
engine (`model`, `status`, `max_context`, `active_requests`, `started_at`, `activity`, `requests`,
`sampling_defaults`, `thinking` (`levels` and `default_level`), `vision_available`, `mtp_available`,
`duplex_available`, and engine-specific fields).

`GET /api/models/{id}/capabilities` returns the native engine health object, or `{"loaded":false}` when the
model is not loaded. `GET /api/models/{id}/logs` returns buffered engine logs.

`POST /api/models/{id}/load-plan` validates the options and returns a `LoadPlan` without loading:
`contextSize`, `maxContext`, `precision`, `weightsBytes`, `expertRamBytes`, `expertSsdBytes`, `kvBytes`,
`gpuBudgetBytes`, `ramRequiredBytes`, `ramWorkingSetBytes`, `ramBudgetBytes`, `ssdCapacityBytes`,
`ssdRequiredBytes`, `ssdAvailableBytes`, `cacheMode` (`legacy`|`auto`|`fp16`|`affine8`|`tq4`),
`residentBytes`, `availableBytes`, `usable`, optional `reason`, `components[]{name,bytes}`, and the effective
`settings`.

### 3.3 Generation and decide

`POST /api/models/{id}/generate` requires the `generate` scope:

```json
{"messages": [Message], "options": GenerationOptions, "stream": true}
```

`options` accepts `systemPrompt`, `includeReasoningHistory`, `maxTokens` (1 to 2147483647), `temperature` (0 to 10),
`topP` (greater than 0 and at most 1), `topK` (0 to 1024), `presencePenalty` and `frequencyPenalty` (-2 to 2),
`repetitionPenalty` (greater than 0 and at most 10), `seed` (non-negative integer),
`tools` (function tools only, `{type:"function",function:{name≤256,description,parameters,strict}}`),
`stop` (a non-empty string or up to 16 non-empty strings), `toolChoice`, `parallelToolCalls` (boolean), `responseFormat`, `reasoningEffort`, `enableVision`, `enableMtp`,
`mtpMaxDraftTokens` (1 to 7), `prefixCache`. When sampling with `temperature > 0` and `topP < 1`, use
`topK > 0`. Invalid sampling parameters return `400 invalid_sampling`.

For native requests, `reasoningEffort: "on"` enables thinking. On a multi-level model it selects
the default level, or the first level other than `none` if the default is `none`.

With `stream: true` the response is SSE. Native generation events are forwarded as event frames; `event` is
`delta`, `usage`, or `complete`. A `delta` carries `delta.content`, `delta.reasoning_content`, and/or
`delta.tool_calls[]` increments. With `stream: false` (or omitted) the response is a `GenerationResult`:

```json
{"message": {"role": "assistant", "content": "..."}, "finishReason": "stop",
 "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, "metrics": {}}
```

If the native engine ends without a `complete` event, the result is `502 incomplete_generation`.
Disconnecting the stream aborts the generation.

`POST /api/models/{id}/decide` takes a state and named questions and returns one decision object.
For a vision-enabled D3 or D1 checkpoint, the optional `media` array uses the same image and video
parts as message content. All questions see the same attachments in the order given.

```json
{
  "state": "The first attachment is a reference photo.",
  "media": [
    {"type": "image", "mediaId": "<image upload id>"},
    {"type": "video", "mediaId": "<video upload id>"}
  ],
  "questions": {
    "match": {"type": "noul", "instructions": "Does the object in the photo appear in the video?"}
  }
}
```

Use the IDs returned by `POST /api/media`, or supply inline base64 data URLs in `image_url` and
`video_url` parts. The JSON body limit is 16 MiB. For remote decisions, inline parts stay inline.
Stored files are sent to the remote node through `POST /api/media` and referenced by their
SHA-256 IDs. The configured key needs media upload access for stored files.
The server processes complete files. The loaded decision model must include the vision weights.

### 3.4 Analysis, files, and deletion

`GET /api/models/{id}/analysis` returns a `ModelAnalysis`: `architecture`, `config`, `tensors` (a map from
tensor name to `{dtype?, encoding?, nbytes?, shape, canonicalName?, layer, projection, category, parameters,
bitsPerWeight, family?}`), `experts[]` (`{tensor, layer, expert, projection, parameters, storedBytes,
bitsPerWeight, granularity}`), `graph` (architecture graph, topology, optional components, capabilities,
component list), and `warnings`.

`GET /api/models/{id}/files` returns `{files: [{path, bytes, modified, inode}]}`; a remote model returns
`409 remote_model`.

`GET /api/models/{id}/deletion` returns the deletion plan `{token, files, bytes}`, where `token` binds the
current file state. A changed path returns `409 model_path_changed`; a model root directory cannot be
deleted. `DELETE /api/models/{id}` takes only `{"token": string}`; a model with active requests, still
loading, or with a live engine returns `409 model_busy`. After success the server rescans and the model
disappears from the list.

### 3.5 Cache management

`POST /api/models/{id}/cache` takes `{"action": "clear"|"trim"|"budget"|"refresh", "parameters"?: Object}` and
forwards to the native engine. An unknown action returns `400 cache_action`; an unloaded model returns
`409 model_unloaded`; `clear`/`trim` with active requests return `409 model_busy`.

`GET /api/models/{id}/cache/entries` queries the engine's prefix-cache inventory with `namespace`, `offset`,
`limit`, `query`, `searchIn` (`all`|`id`|`text`), `text` (`all`|`saved`|`missing`), `chain`
(`all`|`complete`|`incomplete`), and `sort` (`recent`|`oldest`|`size`|`length`). The response is a
`CacheInventory`: `bytes`, `count`, `namespaces`, `entries[]` (`namespace`, `id`, `parent`, `tokens`,
`prefixTokens`, `completeChain`, `payloadBytes`, `bytes`, `textAvailable`, `lastUsedAt`), `matched`, `offset`,
`limit`, `textSearchUnavailable`.

`DELETE /api/models/{id}/cache/entries` purges entries, optionally filtered by `?namespace`.
`GET /api/models/{id}/cache/text` reads cached text with `?namespace`, `id`, `offset`, `limit`.

### 3.6 Resources, metrics, profiles, and nodes

`GET /api/resources` returns `ModelResources`: `loadedModels`, `maxModels`, `reservedMemoryBytes`,
`unbudgetedModels`, `memoryBudgetBytes`.

`GET /api/metrics` returns persisted per-generation usage and metrics, newest first; `?model` filters by model
ID and `?limit` is 1..1000 (default 100, `400 invalid_limit` otherwise).

Profiles are named load configurations: `POST`/`PUT` take `{"name", "modelId", "options"}`; `GET` lists them;
`DELETE` removes one. `RemoteNode` management (`/api/nodes`) is `admin`-only: `GET` lists nodes
(`?refresh=true` re-probes), `PUT /api/nodes/{id}` saves `{name, url, enabled, keyEnvironment, models}`, and
`DELETE` removes one. Node credentials are read from the environment variable named by `keyEnvironment`.

### 3.7 Server configuration

`GET /api/models/configuration` returns `ModelsConfiguration`: `defaults` (LoadOptions), `maxModels`,
`maxRequests`, `memoryBudgetBytes`, `preferRemote`, `localFallback`. `PUT /api/models/configuration` accepts a
free-form object and returns the updated configuration.

## 4. Downloads

`POST /api/downloads` starts a download and returns `202` with the snapshot. DownloadInput:

| Field | Type | Constraint |
|---|---|---|
| `provider` | String | `huggingface` or `modelscope` (`400 invalid_provider`) |
| `repository` | String | Required, e.g. `owner/name` |
| `revision` | String | Optional pinned revision |
| `directory` | String | Required; destination under the download directory |
| `files` | String[] | Optional repository file filter |

`DownloadSnapshot`:

| Field | Meaning |
|---|---|
| `id` | Download ID |
| `directory` | Destination directory |
| `source` | `{provider, repository, revision?}` when resolved |
| `status` | `queued`\|`downloading`\|`completed`\|`canceled`\|`failed` |
| `createdAt`, `updatedAt` | Timestamps |
| `bytesDownloaded`, `totalBytes` | Progress; `totalBytes` is `null` when unknown |
| `bytesPerSecond` | Current rate |
| `files[]` | `{path, size?, downloaded, complete, sha256?}` |
| `error` | Failure message, otherwise `null` |

Events: `GET /api/downloads/{id}/events?after=<sequence>` (or the `Last-Event-ID` header). With
`Accept: text/event-stream` the server streams SSE frames with event name `download` and frame `id` equal to
the event `sequence`; otherwise it returns `{"events": [...]}`. A `DownloadEvent` is
`{sequence, type, time, download}`, where `type` is `created`|`started`|`queued`|`progress`|`completed`|
`canceled`|`failed` and `download` is the snapshot at that moment.

`POST /api/downloads/{id}/cancel` cancels and returns the snapshot; `POST /api/downloads/{id}/retry` retries a
finished download and returns a new snapshot; `DELETE /api/downloads/{id}` removes the record.
`POST /api/downloads/reuse` reports which input files already exist complete on disk, without starting a
download. `GET`/`PUT /api/downloads/directory` reads and sets the download root (`{"path": string}`).

## 5. Sessions and generation

### 5.1 Sessions and messages

`SessionSummary`: `id`, `title`, `metadata`, `revision`, `archived`, `createdAt`, `updatedAt`.

`POST /api/sessions` accepts `{"title"?, "metadata"?}`; the default title is `New session`, at most 1000
characters; metadata is JSON capped at 64 KiB. `PATCH` updates title and/or metadata and bumps `revision`.
`DELETE` removes the session and closes its model contexts. An archived session cannot be changed
(`409 session_archived`); a session with an active generation cannot be changed (`409 session_busy`).

`StoredMessage` is a `Message` plus `id` and `createdAt`. `POST /api/sessions/{id}/messages` takes
`{"messages": Message[], "expectedRevision": int}` and returns `{"session", "messages"}`. Media references in
the messages must point to stored media (`404 media_not_found` otherwise). A revision mismatch returns
`409 revision_conflict`. Every committed change bumps `revision`.

### 5.2 Generation and idempotency

`POST /api/sessions/{id}/generate` requires the `generate` scope:

| Field | Type | Constraint |
|---|---|---|
| `requestId` | String | Required, at most 128 characters; the idempotency key |
| `expectedRevision` | Integer | Required, ≥0 |
| `model` | String | Required; model ID or alias |
| `messages` | Message[] | Required; validated as in 1.2; appended to the session |
| `options` | GenerationOptions | Optional; as in 3.3 |
| `stream` | Boolean | Optional; `400 invalid_stream` when not boolean |

A session holds at most one active generation (`409 session_busy`). The request first validates the revision
and records the input; if `requestId` was already used, the stored record is returned without regenerating.
Otherwise a `GenerationRecord` starts in state `running`.

With `stream: true` the response is SSE: an `accepted` frame (`{requestId, session}`), then the native
`delta`/`usage` event frames, and finally a `complete` frame carrying
`{request, session, messages, result}`, where `request` is the finished `GenerationRecord` and `result` is the
`GenerationResult` from 3.3. With `stream: false` the same output is returned as one JSON object.

Commit semantics: the output is committed only after the native generation completes; if the request was
cancelled in the meantime, the response is `409 generation_cancelled`. A client disconnect or a cancel aborts
the generation and the record finishes as `cancelled` (the aborted stream surfaces `499
generation_cancelled`); an engine failure finishes the record as `failed` with the error message; server
shutdown finishes it as `interrupted`.

`GenerationRecord`: `requestId`, `model`, `state` (`running`|`completed`|`failed`|`cancelled`|`interrupted`),
`inputMessageIds`, `outputMessageIds`, optional `error`, `metrics`, `createdAt`, `finishedAt`. Requests are
listed by `GET /api/sessions/{id}/requests`, read individually by `GET .../requests/{rid}`, and cancelled by
`POST .../requests/{rid}/cancel` (which returns the record).

### 5.3 Fork, rewind, archive, export, and import

`POST /api/sessions/{id}/fork` takes `{"messageId", "title"?, "expectedRevision"?}` and creates a new session
containing the history up to (and optionally including) that message; the response is `201` with the new
`SessionSummary`.

`POST /api/sessions/{id}/rewind` takes `{"messageId": string|null, "expectedRevision"}`; `null` rewinds to an
empty session. The response is the updated `SessionSummary`.

`POST /api/sessions/{id}/archive` marks the session archived (or restores it) and returns the snapshot; it
requires an idle session.

`GET /api/sessions/{id}/export` returns a `SessionArchive`:

```json
{"format": "tyloinfer.session", "version": 1,
 "session": {"title": "...", "metadata": {}},
 "messages": [Message],
 "media": [{"id": "<sha256>", "name": "...", "mimeType": "...", "data": "<base64>"}]}
```

`POST /api/sessions/import` (body cap 768 MiB) accepts the same archive: the format and version must match;
the title is at most 1000 characters; metadata is JSON capped at 64 KiB; messages are validated as in 1.2;
media holds at most 1024 base64 entries totaling at most 512 MiB (`413 archive_too_large`), each entry's
digest must match its `id`, duplicate IDs are rejected (`400 invalid_archive`), and every media ID referenced
by the messages must be present. Media is re-uploaded content-addressed, then the session and messages are
created atomically; the response is `201` with the new `SessionSummary`.

### 5.4 Presets

A preset stores a reusable generation configuration: `name` (required), optional `model` and `systemPrompt`,
`options` (a GenerationOptions-shaped object), and `metadata`. `POST` creates, `PUT` replaces (all listed
fields are sent), `DELETE` removes, and `GET` lists them ordered by creation. Unknown preset IDs return
`404 preset_not_found`.

### 5.5 Media and documents

`POST /api/media` reads a raw request body (not JSON). Optional `X-File-Name` header (URL-encoded; at most
1024 characters, no control characters, `400 invalid_media_name`/`400 invalid_filename` otherwise; default
`upload`); the `Content-Type` header becomes the stored MIME type (default `application/octet-stream`; a MIME
type with parameters or an invalid syntax returns `400 invalid_media_type`). The body is capped at 512 MiB
(`413 media_too_large`).

The server computes the SHA-256 digest itself; the media `id` is that digest. Objects are content-addressed
and deduplicated: re-uploading the same bytes returns the existing record. The response is `201 MediaRecord`.

`GET /api/media/{id}` returns the raw bytes with the stored `Content-Type`, a `Content-Disposition:
attachment` header, and a restrictive `Content-Security-Policy`. The stored size and digest are verified on
every read: a mismatch returns `409 media_corrupt`; a missing record returns `404 media_not_found`; an
unreadable file returns `404 media_unavailable`. A malformed ID (not 64 hex characters) returns
`400 invalid_media_id`. `GET /api/media/{id}/metadata` returns the `MediaRecord` as JSON.

`POST /api/documents` extracts text from an uploaded media item (`{"mediaId": string}`) and returns `201
DocumentRecord`; the extractor is `text` (plain text), `docx` (Word), or `pdf`. `GET /api/documents/{id}`
returns the stored extraction. Message parts reference media through `mediaId`; appending messages and
generations verify that every referenced media item exists.

## 6. The `/v1` compatibility layer

`/v1` serves OpenAI, Anthropic and Jev clients directly. `/v1/messages` is always Anthropic; `/v1/models` and
`/v1/models/{id}` return the Anthropic shape when the request carries an `Anthropic-Version`
header, and the OpenAI shape otherwise. `/v1/chat/completions` is always OpenAI. There is no
`/v1/messages/count_tokens` endpoint and no service-advertisement root; unknown `/v1` paths return
`404 not_found`.

### 6.1 Model list and detail

`GET /v1/models` lists registered models without loading them. The public `id` is the registered model name.
Use a unique name or a configured alias for inference. Responses and stream events always use the registered name.
The internal IDs from `/api/models` are for management only. The `/v1` endpoints reject them as model names and pagination cursors.

OpenAI shape:

```json
{"object": "list",
 "data": [{"id": "Qwen4-35B-A3B-Q8_0", "object": "model", "created": 0, "owned_by": "tyloinfer"}]}
```

`created` is an epoch sentinel, not a load time.

Anthropic shape: `{"data": [{"id", "type": "model", "display_name", "created_at"}], "has_more", "first_id",
"last_id"}`, supporting `limit` (1..1000, default 20), `after_id`, and `before_id`. Use the returned names
as cursors. An unknown or ambiguous cursor returns `400 invalid_request_error`.

`GET /v1/models/{id}` returns the corresponding shape for one model. Unknown names return HTTP 404.
If multiple models have the same name, requesting that name returns HTTP 409. Assign a distinct alias to select one.

### 6.2 `POST /v1/chat/completions`

Accepted fields include `model`, `messages`, `stream`, `stream_options`, `max_tokens`, `max_completion_tokens`,
`temperature`, `top_p`, `top_k`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `seed`, `stop`,
`tools`, `tool_choice`, `parallel_tool_calls`, `response_format`, `reasoning_effort`, `n`, `logprobs`,
`top_logprobs`, `logit_bias`, and `modalities`. Unknown client fields are ignored for forward compatibility.
All optional fields accept `null` as omission. Use `/api/models/{id}/generate` for runtime controls
such as MTP and vision. They have no effect on this endpoint.

| Field | Constraint |
|---|---|
| `model` | Registered model name or alias |
| `messages` | A non-empty array as in 1.2. The server accepts `name` but does not send it to the model. |
| `n` | Only `1` or `null`. Other values return `400 invalid_request_error`. |
| `max_tokens`, `max_completion_tokens` | Integer ≥1; `null` is omission; both non-null together return `400 conflicting_tokens` |
| `temperature` | 0 to 10 |
| `top_p` | Greater than 0 and at most 1 |
| `top_k` | Integer 0 to 1024. Use a positive value when sampling with `top_p < 1`. |
| `seed` | Non-negative integer |
| `presence_penalty`, `frequency_penalty` | -2 to 2 |
| `repetition_penalty` | Greater than 0 and at most 10 |
| `stop` | A non-empty string or up to 16 non-empty strings. Matching text is excluded from the answer. |
| `tools` | Up to 128 function tools. Optional `description`, `parameters` and `strict` may be `null`. |
| `reasoning_effort` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or `null`. The internal value `on` returns `400 invalid_reasoning_effort`. |
| `logprobs` | `false` or `null` is accepted; `true` returns `400 invalid_request_error` |
| `top_logprobs` | Must be `null` or omitted |
| `logit_bias` | `null`, `{}`, or omitted is accepted; non-empty values return `400 invalid_request_error` |
| `modalities` | Omitted, `null`, or `["text"]`; other values return `400 invalid_request_error` |
| `stream_options.include_usage` | Boolean; `null` is omission; otherwise `400 invalid_stream_options` |

The loaded model advertises its levels in `runtime.thinking.levels`. Omitting `reasoning_effort`
or sending `null` uses `runtime.thinking.default_level`. Use `none` to disable thinking.
Models with only `none` and `on` map all other valid efforts to `on`. An empty list means the model
has no thinking mode and accepts only omission, `null` or `none`. Unsupported model levels return
`400 unsupported_reasoning_effort`.

**Video input.** Check the loaded model’s `video_available` flag before sending a video in a user message.
CUDA Qwen4 and Qwen4 Exp allow multiple videos, images and text in any order when
`model_capabilities.features.interleaved_vision` is true. You can send them together or add new
attachments on later turns. MiniCPM-o 4.5 allows a single video with text across the entire conversation.
This endpoint accepts the SGLang `video_url` extension. A part with `video_url: null` is skipped.
Replace the model alias and base64 payload below with your own values.

```json
{
  "model": "qwen4",
  "messages": [{"role": "user", "content": [
    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,<BASE64>"}},
    {"type": "text", "text": "What happens first?"}
  ]}],
  "max_tokens": 256
}
```

- The request body limit is 8 MiB and `/v1` accepts inline data URLs only. For stored files and
  persistent history, use `/api/sessions/{id}/generate`.
- Video cannot be combined with separate audio or document attachments. When the server knows that the
  loaded model rejects a combination, it rejects the turn before saving it. An execution error or cancellation
  after the input is committed keeps that input. Rewind to remove it before sending a replacement.
- Install FFmpeg and ffprobe on the inference node. Both models ignore the soundtrack.
  Qwen4 samples uniformly at a target of two frames per second, with 4–768 frames limited by the
  source length. A video needs at least two source frames. An unpaired last frame is repeated.
  MiniCPM samples about once per second from the start and stops at 64 frames.
- In a native Qwen4 session, a matching KV prefix lets the server skip decoding earlier videos. If the
  prefix is missing or incomplete, the server retries with the original media before streaming any
  output. The full history must then fit the decoded limit.

The following example shows the first SSE frame with usage reporting enabled.

```text
data: {"id":"chatcmpl-<uuid>","created":1750000000,"model":"qwen4","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"},"logprobs":null,"finish_reason":null}],"usage":null}

```

The first chunk carries `delta.role: "assistant"` and may also contain output. All choices have
`logprobs: null`. Deltas may include `content`, `reasoning_content`, and `tool_calls`. The final choice
has an empty `delta` and a `finish_reason`. With `stream_options.include_usage: true`, ordinary chunks have
`usage: null` and an extra chunk with `choices: []` reports usage before `data: [DONE]`.

Group tool fragments by `index`. Keep the ID and concatenate function name and argument fragments.
Only execute calls after `finish_reason: "tool_calls"` and a successful stream end. Discard fragments
on `length`, cancellation or error. After streaming starts, errors use a plain `data: {"error": ...}`
frame and end the stream without `[DONE]`.

Non-streaming response:

```json
{"id": "chatcmpl-<uuid>", "created": 1750000000, "model": "Qwen4-35B-A3B-Q8_0",
 "object": "chat.completion",
 "choices": [{"index": 0,
              "message": {"role": "assistant", "content": "...", "refusal": null},
              "logprobs": null,
              "finish_reason": "stop"}],
 "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
```

`message` additionally carries `reasoning_content` and `tool_calls[]` (`{id, type: "function",
function: {name, arguments}}`) when the model produces them. For a tool-only response, `content` is `null`.

### 6.3 `POST /v1/messages`

An Anthropic `2023-06-01` subset, strictly validated. Accepted fields: `model`, `messages`, `system`,
`max_tokens`, `stream`, `temperature`, `top_p`, `top_k`, `tools`, `tool_choice`, `thinking`, `metadata`
(accepted but currently unused). Unknown fields return `400 unknown_field`.

| Field | Constraint |
|---|---|
| `model` | Required |
| `max_tokens` | Required, integer ≥1 |
| `messages` | Required, non-empty; `role` is `user`\|`assistant` (`400 invalid_role`) |
| `system` | String or an array of `{type:"text", text}` blocks (joined with newlines) |
| `temperature`, `top_p`, `top_k` | As in 6.2 |
| `thinking` | `{type: "adaptive"\|"enabled"\|"disabled"}`. The engine resolves `adaptive` and `enabled` as native `on`. An optional positive integer `budget_tokens` does not limit generation. `disabled` maps to `none` and rejects `budget_tokens` with HTTP 400. |
| `tools` | Array of `{name, description, input_schema}`, mapped to native function tools |
| `tool_choice` | `{type:"tool", name}` or `{type: "auto"\|"none"\|"any"}` (`any` maps to `required`); otherwise `400 invalid_tool_choice` |
| `tool_choice.disable_parallel_tool_use` | Set to `true` to allow at most one tool call per response. |

Message content is a string or an array of blocks:

| Block | Role | Handling |
|---|---|---|
| `text` `{text}` | both | Kept as text |
| `image` `{source: {type:"base64", media_type, data}}` | `user` only | `media_type` must be `image/png`\|`jpeg`\|`gif`\|`webp`; `data` at most 32 MiB; converted to an OpenAI `image_url` data URL (`400 invalid_image` otherwise) |
| `tool_use` `{id, name, input}` | `assistant` only | Converted to a `tool_calls` entry (`arguments` is the JSON encoding of `input`) |
| `tool_result` `{tool_use_id, content}` | `user` only | Converted to a `tool` message |
| `thinking` `{thinking}` | `assistant` only | Accumulated as `reasoning_content` (`400 invalid_thinking` when not text) |

Any other block returns `400 unsupported_content`.

Non-streaming response:

```json
{"id": "msg_<uuid>", "type": "message", "role": "assistant", "model": "Qwen4-35B-A3B-Q8_0",
 "content": [{"type": "thinking", "thinking": "...", "signature": ""},
             {"type": "text", "text": "..."},
             {"type": "tool_use", "id": "...", "name": "...", "input": {}}],
 "stop_reason": "end_turn", "stop_sequence": null,
 "usage": {"input_tokens": 0, "output_tokens": 0}}
```

`stop_reason` is `tool_use` when the model produced tool calls, `max_tokens` on length, otherwise `end_turn`.
`signature` is always an empty string. Tool arguments that are not valid JSON return `502
invalid_tool_arguments`.

Streaming events: `message_start` (initial `usage` is 0), then per content block `content_block_start`,
`content_block_delta` (`thinking_delta`, `text_delta`, or `input_json_delta`), and `content_block_stop`
(a thinking block is closed with an empty `signature_delta`); `tool_use` blocks are emitted after the text
stream, as `content_block_start` + `input_json_delta` + `content_block_stop`; then `message_delta` (final
`usage` and `stop_reason`) and `message_stop`.

### 6.4 `POST /v1/systemone`

The Jev endpoint and its alias `POST /v1/decisions` use the same listener and `generate` scope
as chat. Set `model` to a unique model name or alias. For a paired Jev model,
use the primary model's name. The response contains one `answers` object keyed by question ID.

```json
{
  "model": "d3",
  "state": "The traffic light is red.",
  "questions": {
    "stop": {"type": "noul", "instructions": "Should the driver stop?"}
  }
}
```

D1 and D3 accept `images` and `videos` as arrays of base64 data URLs, with images first.
For uploaded files or interleaved input, use the ordered `media` array described in section 3.3
instead. You may omit `state` when including media. Each request carries complete files or
references and returns one JSON response. The JSON limit is 16 MiB.

### 6.5 Error envelopes

See [error envelopes](#13-error-envelopes) for HTTP errors and streaming errors.
OpenAI validation errors identify the offending field in `error.param` when available.
