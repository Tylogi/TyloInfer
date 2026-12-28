# TypeScript Server architecture

The TypeScript Server uses the database and model code in `shared/inference` and calls the [C++ Host](../../csrc/host/README.md) over local sockets. [Server entry](../../../../app/server/main.ts) · [Native transport](../../csrc/engine/runtime.md#transport-and-request-lifecycle) · [Startup guide](../../../guide/server.md)

## 1. Design decisions

- Business flows use instance methods on objects.
- All ordinary generation calls `model.generate(messages, options)` uniformly.
- `Models` manages the collection and object identity. Obtaining an object does not start inference.
- `Session` manages messages and generation records. It does not generate content.
- `Download` represents file acquisition only. Loading, configuration, and generation do not create a Download.
- Private resource interfaces use `/api`.
- OpenAI and Anthropic are the external inference protocols.

The reason for this design is that the state semantics differ. A download can resume from a byte position. Generation cannot
resume from a generic progress percentage. A model configuration counts as successful only after it actually takes effect.
Putting these operations into the same Job would hide their respective recovery rules.

## 2. Objects

| Object | Information owned | Instance methods |
| --- | --- | --- |
| Models | Model registration, object identity per model, aliases, remote nodes, global configuration, and resource reservations | `get`, `list`, `register`, `discover`, `configure` |
| Model | Model files, load configuration, running state, and resources for the current request | `generate`, `decide`, `realtime`, `load`, `unload`, `configure`, `delete` |
| Sessions | Session collection, presets, imports | `get`, `list`, `create`, `import` |
| Session | Ordered message references, revision, generation records, active cancellation controller | `append`, `begin`, `complete`, `cancel`, `fail`, `fork`, `rewind` |
| Message | Role, body, thinking, tool calls, media references | Persistent data; does not run generation |
| Downloads | Download object identity, queue, concurrency limit, disk reservation | `create`, `get`, `list`, `start`, `close` |
| Download | Source, fixed version, file progress, download state, event sequence numbers | `cancel`, `retry`, `watch`, `snapshot` |
| Media | Media index, content hash, file and document text | `put`, `get`, `read`, `extractDocument` |
| Voice | Fixed voice component manifest and its Download | `download`, `status`, `assets` |

The same Model manages file information and running state. Session stores session messages and generation records.

```mermaid
flowchart LR
    client["Client"] -->|"sends requests to"| api["API"]
    api -->|"gets a model from"| models["Models"]
    models -->|"returns"| model["Model"]
    api -->|"calls generate on"| model
    api -->|"reads and updates"| session["Session"]
    session -->|"orders"| message["Message"]
    message -->|"references"| media["Media"]
    model -->|"controls"| serverEngine["TypeScript Engine"]
    serverEngine -->|"dual-channel NDJSON"| nativeHost["C++ Host"]
    nativeHost -->|"dual-channel NDJSON"| engine["C++ Engine"]
    model -->|"prepares input with"| processor["C++ media::Processor"]
    model -->|"sends HTTP requests to"| remote["Remote Server"]
    api -->|"creates and queries"| download["Download"]
    voice["Voice"] -->|"obtains files through"| download
```

## 3. Module boundaries

| Directory | Responsibility | State not owned |
| --- | --- | --- |
| `api/` | Routing, protocol conversion, input validation, authentication, listening, static files | Model processes and session business tables |
| `models/` | Model collection, generation, loading, files, downloads, Hub, cache, and runtime resources | Session message order |
| `sessions/` | Messages, revision checks, request duplication checks, generation terminal states, forks, presets | Engine processes |
| `media/` | Upload, hash verification, file reading, document extraction | Model tensors for images or audio |
| `db/` | SQLite connection, transactions, catalog exclusive lock | Generic task executor |

`Models` internally handles cross-model budgets and remote selection. No separate Router, Resources, or generic operation
center is added for now. `Model` decides when to load and unload models; the [Native Host](../../csrc/host/README.md) manages local
child processes and resource reservations. The TS-layer `Engine` handles message dispatch and cancellation acknowledgement.
`ModelCache` hides cache file formats. `LoadPlanner` computes load estimates.

Each module writes its own business tables. SQLite transactions can nest. Async network requests must not run inside a transaction.

## 4. Generation and cancellation

Requests without a persistent session:

```ts
const model = await models.get(modelId);
for await (const event of model.generate(messages, options)) {
  // The API writes events into the protocol chosen by the client.
}
```

Requests with a persistent session:

1. The API calls `session.begin()`, checking the revision and requestId.
2. Session atomically stores the input and generation record and registers the cancellation controller.
3. A finished duplicate request is replayed directly. A running duplicate request returns a conflict.
4. The new request obtains the Model and calls `model.generate()`.
5. The API collects the output.
6. `session.complete()` commits the assistant message and completed state in the same transaction.
7. The API sends the completion event after the commit succeeds.

When cancellation commits first, later output must not become the assistant message. When completion commits first, cancellation
must not overwrite the completed state. Failure and cancellation keep the input message. A Server restart marks leftover generation
records as `interrupted` and does not replay them automatically.

Each model request stores its input, cancellation signal, and temporary files independently. There is no shared
`currentRequest`. A request slot is held until the engine confirms completion or the child process exits. Stopping SSE output alone
does not cancel computation.

After a session is rewound or deleted, the API cleans the execution cache of the related models. A cache cleanup failure does not
revoke committed session changes. Later generation still uses the full history as input. Forks share history Messages but use a new
session identity.

## 5. Local, remote, and numeric adaptation

Local communication is **UTF-8 NDJSON v1 over stdin/stdout**. One JSON per line. Request IDs distinguish concurrent requests.
`result` is a query result; `event` is an increment; `done` is the end; `error` is an error. Logs go to stderr separately.
Protocol frames and event queues both have caps.

The C++ engine is responsible for model computation, thread scheduling, and cache.

Remote calls target the Server's `/api/models/:id/generate`. The request carries a full message snapshot. Controlled media is
converted into inline content. A persistent Session is managed by the Server that received the original request. Node credentials
are read from the designated environment variable.

After a remote failure, local fallback may be chosen only when no increment has been sent to the client yet. Body, thinking, and
tool calls all count as increments. When a remote model has no local files, local deletion or load operations are rejected explicitly.

[Model.generate](../../../../app/shared/inference/models/model.ts) checks media references and the loaded model's capabilities.
The model selects a [media processor](../../../../csrc/engine/requests/media/prepare.h) through
`model_capabilities.media_processor`. Node passes that selection to the native Host for both frame
planning and tensor preparation. The processor defines sampling, resize geometry, placeholders and
supported inputs. Node runs FFmpeg and removes temporary files after completion, cancellation or failure.
For a loaded local model, the session checks the entire history against a snapshot of the model’s media
capabilities before committing a new turn. The execution node checks again before decoding. For a cold
or remote model the execution node determines which combinations it supports.
CUDA Qwen4 and Qwen4 Exp advertise `features.interleaved_vision` when both inputs are available.
Each video uses its own frame plan. The [Qwen4 video configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/video_preprocessor_config.json)
uses 16-pixel patches, pairs of frames and a 2 × 2 spatial merge. The video processor aligns height and
width to 32 and uses a budget of 4,096 to 25,165,824 pixels across the paired frames. Each time marker
uses the midpoint of its pair. MiniCPM-o 4.5 accepts one video with text per conversation.

Qwen caches visual features by media content and grid geometry. Each occurrence has its own position
in the prompt. Live state and in-memory checkpoints match both the token prefix and the media spans it
covers. Appending a video can reuse earlier KV. Replacing a video with one of the same shape invalidates
checkpoints that include any part of the changed video. Qwen visual checkpoints stay out of the paged
text cache.

For processors that return video digests, each loaded model keeps up to 64 recent plans keyed by session
and media content. An earlier video can reuse its grid, timestamps and normalized pixel digest without
reading the file or running FFprobe, FFmpeg or the vision encoder. The engine still reconstructs all
positions and validates the restored KV through the last omitted video span. A missing or partial
prefix raises `prefix_cache_miss` before output. The server retries once with pixels, keeping the original
session and cache policy. Unloading the model discards the plans.

Realtime voice uses the `/api/models/:id/realtime` WebSocket connection. Authentication uses a subprotocol and does not put keys
in the URL. Model wraps the native channel; C++ computes Mel features, and TypeScript converts audio tokens to PCM through ONNX
Runtime.

## 6. Downloads and model operations

Download stores byte progress and its own events. Chunks are kept after cancellation. An explicit retry keeps the download ID.
Restart resumes queued or interrupted downloads but not user-cancelled ones. When Range is unavailable, the file is downloaded
again; the full response is not appended to chunks.

Downloads first check the path and disk reservation. A complete file is published only after size and SHA-256 checks. An unknown
existing file must not be overwritten. Different downloads may share a directory but must not write the same file at the same
time. Credentials are not forwarded across sources.

Model load, unload, and configuration wait for the object method result and do not return a generic operation ID. Configuration and
deletion of a busy model have mutual-exclusion checks. A failed configuration must not publish an ineffective value as running
fact. File deletion requires re-validating the deletion token and file identity.

After authentication, HTTP generation and decision routes reserve body bytes before JSON parsing.
The server counts the declared length or the route limit for chunked uploads against the shared input
budget. Up to 64 bodies can be read at once. Completing or aborting an upload releases the reservation.
Model preparation accounts for parsed inputs and attached media separately.

Global configuration includes default load options, model count, request count, memory budget, and remote selection. Load estimates
return real probe results; when information is missing, they return the unavailability reason. Model file size must not be treated
directly as resident memory size.

`ModelPolicy` excludes direct cache and memory budget writes during a global update, including rollback.
Direct writes on different models can proceed concurrently. A failed restore blocks the affected worker
until a retry succeeds or the worker is replaced.

CUDA hosts report `cudaWorkspace` through `hardware.status`. Packed KV and raw QSA use the managed KV
reserve. Encoded QSA and ordinary models use the staging floor. An explicit
`TYLOINFER_CUDA_WORKSPACE_RESERVE_GIB` overrides both defaults. The planner also accounts for larger
transient attention requirements. Older hosts retain the 1 GiB estimate.

`LoadPlanner` checks GPU, RAM, and SSD capacity separately. The private `KvBudget` computes layered budgets for ordinary KV and QSA.
Automatic context selection uses the same budget formula at every step. QSA depends on the engine's `qsa_cache_layout` output; when
the layout is missing or invalid, the planner rejects the estimate. SSD capacity comes
from the free space of the volume holding the cache directory.

Numeric regression tests compare TS budget results with fixed reference results item by item. Formula agreement does not mean a real
device can load that context. Actual allocation and failure outcomes remain decided by the native engine.

Voice records the Download IDs for the six voice files. After downloads complete, the voice adapter opens the download directory
directly. When loading files fails, voice requests return an error.

## 7. Interfaces

| Function | Entry points |
| --- | --- |
| Standard inference | `/v1/chat/completions`, `/v1/messages`, `/v1/models` |
| Service identity | `/health`, `/api/server` |
| Model collection and global configuration | `/api/models`, `/api/models/discover`, `/api/models/configuration` |
| Single model | `/generate`, `/decide`, `/realtime`, `/load`, `/unload`, `/configuration` under `/api/models/:id` |
| Model files and analysis | `/files`, `/analysis`, `/load-plan`, `/deletion` under the model |
| Cache | `/cache`, `/cache/entries`, `/cache/text` under the model |
| Sessions | `/api/sessions`; `/messages`, `/generate`, `/requests`, `/fork`, `/rewind`, `/archive`, `/export` under a session |
| Presets | `/api/presets` |
| Downloads | `/api/downloads`; `/cancel`, `/retry`, `/events` under a download |
| Source queries | Source, official catalog, resolution, and probe entries under `/api/hub` |
| Media and documents | `/api/media`, `/api/documents` |
| Voice files | `/api/voice`, `/api/voice/download` |
| Runtime queries | `/api/resources`, `/api/hardware`, `/api/metrics`; `/status`, `/capabilities`, `/logs` under the model |
| Configuration | `/api/aliases`, `/api/nodes`, `/api/profiles` |
| Authentication and listener | `/api/keys`, `/api/server/authentication`, `/api/server/listener` |

## 8. Runtime and delivery

The TS Server uses the Node.js versions listed in [app/package.json](../../../../app/package.json). SQLite uses `node:sqlite`. The runtime keeps only the necessary WebSocket,
PDF, and DOCX dependencies.

The desktop process starts Node. The package includes Node, compiled TS, dependencies, and the native host. The desktop
verifies the process it started through the service UUID and PID. Closing stdin triggers a normal exit.

The standalone server, Studio and Agent share `~/.tyloinfer/` by default. The root contains `server.sqlite`, `models/`,
`media/` and `cache/`. SQLite releases the exclusive lock on `owner.sqlite` when the backend exits.
Studio and Agent keep their Electron profiles in `studio/` and `agent/` respectively. Desktop Agent uses `dsh/` for DSH state.
Studio saves settings and encrypted credentials at the root and downloads updates into `updates/`.

Studio manages sessions and voice components through the Server's resource interfaces. The Agent plugin calls the model and download
code in `shared/inference` directly, without going through the Server.

Verification is recorded separately: automated tests for the new Server cover protocol, transactions, cancellation, paths, recovery,
and permissions; browser tests cover the existing management pages; Electron Node.js tests cover desktop process wiring. Real GPU
inference, real voice weights, and cross-platform release packages still need acceptance in the corresponding environments. A passing
simulated engine does not replace hardware acceptance.
