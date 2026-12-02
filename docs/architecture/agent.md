# Agent architecture

## Host

The Agent runs the official DSH Host with one TyloInfer bundle that contains the Host plugin and the browser Client. DSH owns conversations, settings, permissions, providers, and credentials. The TyloInfer Host connects to the TypeScript Server for inference management. The desktop launcher can start its own local Server. [Host source](../../app/plugins/host/index.ts) · [Desktop launcher](../../app/electron/agent/main.mts) · [Launch guide](../guide/agent.md)

### Provider routing

The TyloInfer provider starts with an empty model list. The Host periodically reads `/api/models` and registers loaded model IDs or their serving aliases. Settings for matching IDs are preserved. Users load models explicitly. [Model registration and output budgets](../guide/agent.md#模型登记和输出预算)

### Client RPC

The [browser Client](#browser-client) uses the `/tyloinfer` DSH Connection RPC channel. The Host registers `core/read` and a fixed set of model, cache, download, Hub, and service actions. Only the owner principal can call these actions. The DSH Gateway owns native `/api` routing. [Bridge dispatch and validation](../../app/plugins/host/core-bridge.ts)

The Host takes the endpoint from provider settings and resolves its credential through DSH. It constructs each request from its allowlist, rejects redirects, enforces response limits, and checks replies for credential material. Model load, unload, and configuration return the updated Model. Downloads have their own IDs, state, and progress. [Model actions](../../app/plugins/host/model-actions.ts) · [Download actions](../../app/plugins/host/download-routes.ts)

If a write has been submitted and its result cannot be confirmed, the bridge returns `tyloinfer/outcome-unknown`. The Client asks the user to review the current state before trying the write again. [Model review state](../../app/plugins/client/model-manager.ts)

### Status

`GET /tyloinfer/status` reports whether the Server responds with an identity, the configured model count, DSH settings namespaces, and active Loader entries. The optional `connectionFile` stores the authenticated browser entry URL for private local use. [Host setup](../guide/agent.md#使用)

## Browser Client

The plugin adds seven inference pages to the DSH main slot. It preserves the native conversation, settings, navigation and React root. Product styles are scoped to the inference panel. React is provided by the Host.

The Client uses the TypeScript Server resource API through a fixed Host RPC whitelist. It has no direct server credential or arbitrary HTTP transport.

| Page | Resources and actions |
| --- | --- |
| Overview | Server identity, model state, request metrics and validated OpenAI/Anthropic endpoint addresses. |
| Models | One model object owns files, status and configuration. Registration and directory discovery add models. Load, unload and configuration wait for the server result. Load planning estimates memory from the model. Deletion displays the server plan before using its token. |
| Service | Listener, scoped-key metadata, model aliases, profiles, global model configuration and remote nodes. Credentials stay in the Host or server environment. |
| Resources | Server capacity, native model status, runtime cache maintenance, filtered disk cache inventory and confirmed cache text reads. Disk cache removal is scoped to the selected model and namespace. |
| Downloads | Shared official/community repository browser, file/precision selection, documentation, source probing, verified reuse, directory settings and a dedicated Download queue. Cancel, retry and history removal target a Download. |
| Analysis | Shared model component, expert precision and layer projection views; searchable tensor details. Precision averages are weighted by parameter counts. Missing metadata is not estimated or invented. |
| Logs | Selected-model logs, request metrics, filtering, details, export and pausing updates. |

One model identifier is used for its lifecycle, configuration, status and logs. A Download is the persistent resource for background file transfer.

A transport failure after a write can leave its outcome unknown. Model writes stay blocked until the user reviews refreshed state. The review flag persists in browser session storage when available. [Host RPC architecture](#host)

The official catalog starts from its local snapshot in the plugin. Refreshing remote metadata and downloading files require user actions. Repository documentation is sanitized. Removing download history does not delete downloaded files.

The build reads the product version from `app/package.json` and emits one lazy `window.__ModuleLoader__.load` factory. The Client takes common presentation controls and styles from `@shared` and sends requests through the Host. [Client source](../../app/plugins/client/) · [Build the plugin](../guide/agent.md#构建插件)

The app TypeScript configuration checks the Client logic and tests, and compiles the Host and Server. Vite builds the Client TSX views. [TypeScript configuration](../../app/tsconfig.json) · [Plugin build](../../app/plugins/build.mts)

Host/client tests cover route validation, owner checks, credential isolation, direct model results, uncertain writes, dedicated downloads and native shell mounting. These tests do not establish real-model inference, external Hub availability or visual acceptance in a running DSH/DS Bot installation.
