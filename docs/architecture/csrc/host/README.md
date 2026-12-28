# Resident C++ Host and inference process communication

**Local process communication design and acceptance plan.** The `tyloi-host` and `tyloi-engine` shipped with the desktop application are used together.
The Metal and CUDA command-line entry points have moved to `tyloi-host`. The `tyloi-engine` in the same directory is an internal worker process.
HIP uses the separate legacy backend. Custom executables can still connect through the [stdio interface](../engine/runtime.md#transport-and-request-lifecycle).

## Build and usage

Run the following commands from a configured build directory. On macOS the two files are in `build/metal/`, and for CUDA they are usually in `build/`.
Replace the executable in your original command with `tyloi-host` to keep using standalone modes such as `--transport stdio` or `--transport http`.

```sh
cmake --build build --target tyloi-host --parallel
build/metal/tyloi-host --hardware-json
build/metal/tyloi-host --model /path/to/model --inspect-model-json
node app/server/main.ts --runtime "$PWD/build/metal/tyloi-host" --models /path/to/models
```

The desktop application locates the Host automatically. Only [NativeHost](../../../../app/shared/inference/native-host.ts) uses the internal
`--serve` mode. Running one-shot commands standalone does not connect to an already open Studio or Agent.

When a user opens Studio, they should see machine configuration, available memory, and model information even with no model loaded.
After a model is loaded, another session should be able to query status, start inference, or cancel requests even while one session is generating long text.
Hardware inspection remains available after the last model is unloaded.

## 1. Who starts whom

Each local TypeScript `InferenceService` starts one lightweight `tyloi-host`. The Host stays resident with the InferenceService and
starts and reclaims `tyloi-engine` child processes on demand. This Host is a native process, separate from the
[DSH Host](../../app/plugins/README.md) that runs the Agent plugin. Remote models continue to use the existing remote interfaces.

```mermaid
flowchart TD
    Studio["Studio → TypeScript Server"] --> InferenceService["Shared code app/shared/inference"]
    Agent["Agent → DSH plugin"] --> InferenceService
    InferenceService <-->|"control channel"| Host["tyloi-host"]
    InferenceService <-->|"inference channel"| Host
    Host --> Inspector["hardware sampling and model inspection"]
    Host <-->|"separate control and inference channels"| A["tyloi-engine instance A"]
    Host <-->|"separate control and inference channels"| B["tyloi-engine instance B"]
```

The two entry points in the diagram reuse the same InferenceService code; each InferenceService they open owns its own Host.
The first version does not introduce a machine-wide shared daemon. Two Hosts may observe the free memory of the same card,
but each reservation ledger only covers the Engines it started. Other processes may take device memory at any time;
the device's actual allocation result is authoritative.

| Module | Decision and state ownership |
| --- | --- |
| TypeScript InferenceService | Authentication, model catalog, downloads, sessions, user settings, remote routing, and load policy. Decides when to request load/unload and the resource limits to allow. |
| C++ Host | Reads machine and model information, verifies and reserves budgets per device, creates, monitors, and reclaims Engines, forwards requests, and aggregates status. |
| C++ Engine | Owns weights, device context, KV cache, and request scheduling. Completes template rendering, tokenization, prefill, decode, and sampling in-process. |

The Host does not load weights at startup and does not preallocate device memory for inference. Static device information
is cached on demand, and dynamic memory data is updated in the background. Model inspection reuses the native model reading
code and reads only configuration, indexes, and tensor descriptions. Time-consuming disk reads run in background tasks with a
concurrency limit. An ordinary load corresponds to one Engine process by default. Main models and Jev that need to share a GPU
execution group can run in the same process.

## 2. A load and unload cycle

1. **Start**. The InferenceService starts the Host after holding the data directory lock. The InferenceService passes startup information over
   stdin, and the Host declares its role and capabilities on both connections.
   The InferenceService only allows local requests after both channels complete the handshake. Zero Engines are allowed when the Host is ready.
2. **Inspect**. TypeScript can query hardware and models directly. The Host returns facts such as device identity, available
   memory, model context limits, and KV layout.
   TypeScript's `LoadPlanner` estimates the cost of different configurations from these. Missing data is marked with a reason;
   zero must not stand in for an unknown value.
3. **Load**. TypeScript sends the model identity, approved local files, and load parameters. The Host verifies and reserves the
   budget in the same operation, generates a unique `instance_id`, and starts the Engine asynchronously. The Host forwards load
   progress while continuing to accept queries and cancellation requests.
4. **Ready**. After receiving `ready` from the Engine, the Host checks the model identity and capabilities returned by `health`
   and returns load success only after confirming a match.
   After a load fails or times out, the Host reclaims the child process first, then releases the reservation. Repeated loads of the
   same configuration reuse the in-flight operation; conflicting configurations return a conflict error.
5. **Unload**. An ordinary unload returns busy when it meets active requests. A forced unload first stops accepting new requests,
   cancels and waits for existing requests to finish,
   then shuts down the Engine. After confirming the child process has exited, it releases the reservation and invalidates the old
   instance. The Host continues to accept inspection and load requests.

[Models](../../../../app/shared/inference/models/models.ts) owns policy and estimation. The budget for a managed instance is
verified collectively by the [Host](../../../../csrc/host/host.cpp) before starting the Engine, and TypeScript reads the `reservations`
snapshot pushed by the Host. When a load plan exists, the Host also verifies the estimate per device and subtracts the memory
needed by other instances that are loading. For multiple cards, the estimate is divided evenly across the selected cards.
CUDA queries free device memory through NVML and returns `null` when it cannot be obtained. Without an estimate or a free amount,
admission can only use the configuration budget. A model ID corresponds to a catalog record, and an instance ID corresponds to one
load. Reloading the same model still allocates a new instance ID,
so that late progress, cancellation, or exit notices from the old process cannot affect the new one.

## 3. Serving inference, queries and cancellation concurrently

**Request IDs solve message attribution, separate channels solve mutual blocking, and snapshots solve queries waiting on the GPU.** Each plays its own role.

### 3.1 How messages are paired

The existing UTF-8 NDJSON is kept, one JSON object per line. Readers accumulate bytes until a newline before parsing;
a single read may contain only half a line or multiple lines. Each channel has a single write queue, and the next frame is
written only after one frame is fully written. Logs go to stderr only. TypeScript continues to use the
[Engine request dispatch table](../../../../app/shared/inference/engine.ts).

| Field | Convention |
| --- | --- |
| `id` | Allocated by TypeScript and unique across all channels of that Host connection. All responses return the original ID. |
| `params.instance_id` | The operation target. Machine-level queries do not need this field. The Host verifies instance ownership and state before forwarding. |
| `params.target_id` | The original request a cancellation points to. The cancellation command itself also has an independent ID. |
| `type` | Ordinary queries end with `result` or `error`. Streaming generation returns zero or more `event` frames in order and ends with `done` or `error`. |

The Host records forwarding relationships by connection, instance, and request ID. The existing Engine's `ready` and
`load_progress` have no request ID; the Host attributes them to the corresponding load operation by child process identity.
The `data.request_id` in generated content is for business records; transport dispatch always looks at the outer `id`.

The following is an example of the target protocol. The model instance is `e7`; TypeScript first starts generation, then queries machine status.

```jsonl
{"id":"g1","op":"generate","params":{"instance_id":"e7","input":{"messages":[{"role":"user","content":"你好"}]},"stream":true}}
{"id":"h1","op":"hardware.status","params":{}}
```

TypeScript may receive responses in the following order. The example omits business fields unrelated to dispatch.

```jsonl
{"id":"g1","type":"event","data":{"event":"delta","delta":{"content":"你"}}}
{"id":"h1","type":"result","data":{"available_bytes":8589934592,"sample_age_ms":42,"stale":false}}
{"id":"g1","type":"event","data":{"event":"delta","delta":{"content":"好"}}}
{"id":"g1","type":"event","data":{"event":"complete","finish_reason":"stop"}}
{"id":"g1","type":"done"}
```

The query `h1` completes first; the two fragments of `g1` are still concatenated in their original order.
No ordering is promised between different requests. Only one terminal state is allowed per request.
Business frames after the terminal state and frames from old instances must not be handed to the business layer again.
Resource release notices on the control channel are handled separately; see the cancellation flow below.

### 3.2 How the two channels divide work

| Channel | Representative operations | Handling |
| --- | --- | --- |
| Control | `hardware.status`, `model.inspect`, `model.decode_tokens`, `model.plan_media`, `model.prepare`, `engine.load`, `engine.status`, `engine.unload`, `request.cancel` | Fast queries read snapshots. Long operations run asynchronously and return progress by request ID. Model inspection returns a summary by default. Paginate with `offset` and `limit`, at most 1024 items per page. Load planning uses `include_tensors: true`, capped at 16 MiB. |
| Inference | `generate`, `decide`, realtime audio data | Forwarded per instance. Each request queues independently, preserves event order, and is written out with fair rotation across requests. |

From the first phase onward, managed mode uses two channels. A single pipe can have a large frame half-written that blocks
subsequent responses. Use Unix domain sockets on macOS and Linux,
and named pipes on Windows. The two connections are read and written independently; isolation is required from TypeScript to Host
and from Host to each Engine. Splitting only the first hop still lets cancellation get stuck behind Engine output.

The InferenceService creates two private connections per start, passes endpoints and one-time credentials over stdin, and checks
the credential, channel role and capabilities on each connection. After the handshake completes, it closes the listening endpoints; stdin is used
only to detect parent process exit. When the Host creates an Engine, it passes a pair of connected bidirectional endpoints
directly; the child process takes over the handles and redirects ordinary output to stderr. Neither hop listens on a TCP port.
Credentials are not placed on the command line or in logs. Public HTTP clients cannot specify executables,
arbitrary environment variables, or unauthorized local file paths.

### 3.3 Slow consumers and cancellation

- **Limit backlog**. Limit queued bytes and event count per request and per connection at the same time. When the limit is
  reached, pause output production for that request;
  if it cannot continue, terminate only that request and report `runtime_backpressure`. Tokens must not be silently dropped or buffered without limit.
  Large media continues to use [controlled binary temporary files](../../../../csrc/components/protocol/multimodal.cpp), cleaned up by the creator after the consumer finishes or exits.
- **Cancellation does not block reads**. [Managed mode](../../../../csrc/transport/src/stdio.cpp) registers the cancellation intent first,
  lets the submitting task check before and after enqueueing, and asynchronously notifies the scheduler if already enqueued. The control
  read thread does not wait for the GPU, thread exit, or child process startup.
- **Handle cross-channel reordering**. Each hop registers the ID before writing out a generation request. The receiver registers
  the request after receiving it, then sends a `request.registered` notice over the control channel, and submits asynchronously afterward.
  Already-cancelled requests return immediately before they start. If cancellation happens while writing out, the sender records the
  cancellation intent and issues the cancellation as soon as the registration confirmation arrives. This rule applies to both
  TypeScript → Host and Host → Engine. A registration timeout is treated as a channel fault; it must not be assumed that the request
  never ran.
- **Separate acknowledgement from completion**. The `result` of a cancellation command only acknowledges acceptance. After the Engine
  finishes cleanup, it sends a `request.released` notice over the control channel,
  carrying the instance and original request IDs. The Host forwards the notice to TypeScript after confirming the request resources are
  no longer in use. Even if the inference channel is blocked, TypeScript can release slots and temporary files based on this.
  Equivalent cleanup can run once the process exit is confirmed.
  Notices only change resource occupancy; the generation stream still ends with `done` or `error`. Resource release and stream end are
  each handled once, in either order.

In another independent session, if the user clicks stop before the first token, the control channel may see the following messages.
The first line is sent by the Host, the second by TypeScript, and the last two by the Host. The cancellation command `c1` and the
original generation request `g1` are tracked separately.

```jsonl
{"id":"g1","type":"event","data":{"event":"request.registered","instance_id":"e7"}}
{"id":"c1","op":"request.cancel","params":{"target_id":"g1","instance_id":"e7"}}
{"id":"c1","type":"result","data":{"accepted":true}}
{"id":"g1","type":"event","data":{"event":"request.released","instance_id":"e7"}}
```

TypeScript consumes the above control notices internally and must not turn them into chat content. Normal generation waits for both
the terminal state and the release notice. When a consumer exits early, it can clean up upon receiving the release notice; late business
frames are discarded. The dual-channel handshake must declare support for these two notices. The single-path stdio of a standalone CLI
still follows the rule of releasing resources after receiving the original request's terminal state or confirming child process exit.

## 4. Freshness of status queries

The Engine continues to use the [Scheduler snapshot](../../../../csrc/engine/scheduler/scheduler.cpp).
The Host receives the latest snapshot of each instance in the background, and samples machine memory separately. Queries only read
the cache; they do not trigger GPU synchronization or wait for child processes one by one. Multiple queries can share the same result.

| Data | Suggested initial sampling interval |
| --- | --- |
| CPU model, GPU identity, total memory | Collected at startup, refreshed on device change |
| Request progress, prefill and decode speed | 250 ms |
| Available memory, device memory, KV usage | 500 ms |
| Expert heatmap | Updated every 1000 ms while subscribed; fetch large details separately |

Snapshots include the instance ID, a monotonically increasing sequence number, and the sampling age. The Host adds the local
monotonic clock dwell time to the sampling age reported by the Engine.
Values older than two sampling periods are marked `stale: true`; unknown is shown before the first sample. When an instance exits,
a notice with the exit code is sent and its active metrics are cleared.
For busy devices, old values are fine for display, but available resources must be re-verified before approving a new load.

## 5. Failure and recovery

| Scenario | Handling convention |
| --- | --- |
| One Engine crashes | The Host only ends the in-flight requests of that instance, records the exit reason, and reclaims resources. Other instances and machine queries continue to run. |
| Engine does not confirm cancellation in time | First mark the instance as abnormal and stop accepting new requests. After the exit grace period passes, reclaim the process and explicitly notify other affected requests on the same instance. |
| Host exits or any main channel disconnects | TypeScript invalidates that session and ends waiting requests. After confirming the old process tree has been reclaimed, establish a new Host; do not automatically replay generation requests that have already produced output. |
| TypeScript shuts down normally or exits unexpectedly | After receiving the shutdown command or parent process pipe EOF, the Host stops accepting work, cancels tasks, and reclaims Engines. The Engine also watches the parent process liveness signal to prevent orphaned device memory use after a Host crash. |

The existing structured error fields `code`, `message`, `status_code`, and `retryable` are kept.
After a timeout, first verify whether the load or unload took effect to avoid retries creating a second instance. Process lifecycle
is managed separately from model session history.

## 6. Migration order

Phases 1 to 4 are wired into the Metal and CUDA builds; cross-platform on-device acceptance is still in progress. Phase 5 is
follow-up independent work; the current desktop package still needs the model adapter.

| Phase | Changes | Completion criteria |
| --- | --- | --- |
| 1. Local dual channels | TypeScript and the Host establish separate control and inference connections, reusing NDJSON and request IDs. | Both connections complete the handshake, and disconnecting either connection cleans up the session. |
| 2. Resident inspection | The Host reuses the metadata reading logic of the [existing inspection commands](../../../../csrc/commands/runtime.cpp) and samples hardware. | With zero Engines, both Studio and Agent can inspect the local machine and models. |
| 3. Process management | The Host takes over Engine startup, budget, and reclamation; child processes use dual channels. | Progress, identity verification, unload, and fault isolation are verifiable; the Host CLI can run directly. |
| 4. Concurrency and failure | Wire in snapshots, queue limits, non-blocking cancellation, and resource release notices. | Pass the concurrency and failure tests in the table below and record query latency across platforms. |
| 5. Native model preparation | The Host inspects models, decodes caches, and prepares media in the background. Model loading and template rendering are performed by the Engine. | Test Host, Studio, and Agent with the external interpreter disabled. |

`model.inspect` with `analysis: true` returns analysis data. `model.decode_tokens` uses a model path and a token array to browse the
cache of an unloaded model, preserving control tokens. The loaded model's `media_processor` selects the
implementation for both media operations. `model.plan_media` checks roles and reserved tokens and returns
the separator and any requested frame indices. `model.prepare` reads only the private directory created
by TypeScript and returns placeholders, tensor descriptions and optional per-video digests. A cached
video carries its original sampling metadata and digest in place of raw frames. The worker requires a
matching KV prefix before it can use such a reference.

The Host migration does not change the public HTTP, DSH RPC, or session data formats.
When migrating each feature, compare the old adapter and the new implementation with the same set of inputs, checking especially
templates, token sequences, and tool-call fragments.

## 7. Acceptance scenarios

| Test | Result that must be observed |
| --- | --- |
| Start with zero models, query hardware repeatedly, and inspect models | No Engine child processes; queries return sampling times; inspection does not load weights. |
| Two concurrent generation requests, interleaved status queries, randomly split UTF-8 bytes and merge multiple frames | Each request's text and usage correspond to its input; queries may return first; each request has exactly one terminal state. |
| Block the reader of the inference connection while continuously querying and sending cancellations | The control channel still returns status, cancellation acknowledgements, and cleanup completion notices. Record p50, p95, p99, and queue peaks when idle and congested. After reading resumes, no successful output is lost or duplicated. |
| Cancel before submission, during prefill, during decode, and at natural end | No missed cancellations, no duplicate slot releases. Concurrent requests that were not cancelled continue to completion. |
| Stop one instance from reporting, then terminate the process and reload the same model | Old snapshots show stale; other instances are normal. The reload gets a new instance ID; late old frames are discarded. |
| Two concurrent loads, each fitting in device memory individually but exceeding the budget combined | The Host approves only the load within budget. After failure or unload, reservations recover; repeated submissions do not occupy twice. |
| Terminate TypeScript, Host, and Engine separately | No orphaned Engines, leaked reservations, or temporary files; no duplicate generation. |

After building, run `node --test app/server/tests/native-host.test.ts`. The test creates a single-layer synthetic model and checks
the real InferenceService, Host, and Engine, including concurrent cancellation, reload, crash, and recovery. For a non-default build directory,
set `TYLOINFER_TEST_HOST` to the absolute path of the Host. It is skipped by default when there are no build artifacts.
Sampling intervals are initial configuration; control latency metrics should be measured on real devices before being finalized.
