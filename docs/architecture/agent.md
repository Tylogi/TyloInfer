# Agent architecture

## Host

The Agent runs the official DSH Host with one TyloInfer plugin containing the Host code and browser Client. DSH owns conversations, settings, permissions and credentials. The plugin uses the native engine through the same model code as the standalone Server. The desktop launcher starts DSH; the plugin owns engine startup and shutdown. [Plugin](../../app/plugins/host/index.ts) · [Desktop launcher](../../app/desktop/agent/main.mts)

```text
Plugin → shared/inference → tyloi-host → tyloi-engine (dual IPC channels)
Server → shared/inference → tyloi-host → tyloi-engine (dual IPC channels)
Web    → Server
```

`shared/inference` contains the engine process protocol, model catalog, loading, cache, downloads, media and cache sizing. Its `InferenceService` opens one catalog and holds its directory lock until workers and downloads close. Server-only HTTP, authentication and sessions stay in `app/server`; common browser controls and contracts stay in `app/shared`. [Shared inference service](../../app/shared/inference/service.ts)

### DSH engine adapter

[`host/engine.ts`](../../app/plugins/host/engine.ts) registers `tyloinfer-engine` with DSH's LLM interface. It translates DSH messages, attachments, tools and streamed results into the existing shared model interface. Generation, cancellation and output limits reach the native engine without an HTTP request to TyloInfer Server. Loaded models and configured model nodes appear in the DSH model selector.

### Client RPC

The browser Client uses DSH's `/tyloinfer` RPC channel. [`host/rpc.ts`](../../app/plugins/host/rpc.ts) validates a fixed set of model, cache, download and Hub requests, checks the owner principal, and calls the shared model code directly. It enforces request and result size limits and operation deadlines. Model writes return the updated model; downloads retain their own IDs and progress.

If a submitted write times out, the RPC returns `tyloinfer/outcome-unknown`. The Client requires the user to review refreshed state before repeating it. It never retries that write automatically. [Model review state](../../app/plugins/client/model-manager.ts)

### Status and storage

`GET /tyloinfer/status` reports plugin readiness, model count, DSH settings namespaces and active Loader entries. The optional `connectionFile` stores the authenticated DSH browser entry URL for private local use.

Agent, Studio and the standalone server use `~/.tyloinfer/` by default. Only one backend may open it at a time. The CLI plugin can use a separate directory through `TYLOINFER_DATA_DIR`. Agent does not start or package TyloInfer Server. Its package contains DSH's Node runtime, the plugin with shared model code, the native engine, the frozen numerical adapter and platform libraries.

## Browser Client

The plugin adds seven inference pages to the DSH main slot. It preserves the native conversation, settings, navigation and React root. Product styles are scoped to the inference panel. React is provided by the Host.

The Client sends validated management requests to the plugin through DSH RPC. It does not start an HTTP inference service.

| Page | Resources and actions |
| --- | --- |
| Overview | Engine version, model state and request metrics. |
| Models | One model object owns files, status and configuration. Registration and directory discovery add models. Load, unload and configuration wait for completion. Load planning estimates memory from the model. Deletion displays the deletion plan before using its token. |
| Service | Model aliases, profiles, global model configuration and model nodes. Node credentials stay in the Host environment. |
| Resources | Available resources, native model status, runtime cache maintenance, filtered disk cache inventory and confirmed cache text reads. Disk cache removal is scoped to the selected model and namespace. |
| Downloads | Shared official/community repository browser, file/precision selection, documentation, source probing, verified reuse, directory settings and a dedicated Download queue. Cancel, retry and history removal target a Download. |
| Analysis | Shared model component, expert precision and layer projection views; searchable tensor details. Precision averages are weighted by parameter counts. Missing metadata is not estimated or invented. |
| Logs | Selected-model logs, request metrics, filtering, details, export and pausing updates. |

One model identifier is used for its lifecycle, configuration, status and logs. A Download is the persistent resource for background file transfer.

A transport failure after a write can leave its outcome unknown. Model writes stay blocked until the user reviews refreshed state. The review flag persists in browser session storage when available. [Host RPC architecture](#host)

The official catalog starts from its local snapshot in the plugin. Refreshing remote metadata and downloading files require user actions. Repository documentation is sanitized. Removing download history does not delete downloaded files.

The build reads the product version from `app/package.json` and emits one lazy `window.__ModuleLoader__.load` factory. The Client takes common presentation controls and styles from `@shared` and sends requests through the Host. [Client source](../../app/plugins/client/) · [Build the plugin](../guide/agent.md#build-the-plugin)

The app TypeScript configuration checks the Client TSX views, Host, Server, desktop launchers and tests. The Client derives page and RPC result types from the page hook and Host handlers. Vite bundles the Client without importing Host code. [TypeScript configuration](../../app/tsconfig.json) · [Plugin build](../../app/plugins/build.ts)

Host/client tests cover request validation, owner checks, direct stdio generation, cancellation, attachments, tool calls, uncertain writes, catalog locks, dedicated downloads and native shell mounting. These tests do not establish real-model inference, external Hub availability or visual acceptance in a running DSH/DS Bot installation.
