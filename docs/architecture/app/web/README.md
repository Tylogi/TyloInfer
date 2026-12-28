# Studio 单页应用架构（`app/web/`）

本文档定义 `app/web/`（TyloInfer Studio 浏览器前端）的职责边界、目录文件布局、依赖黑白名单、传输层到 [`app/contracts/services.ts`](../../../../app/contracts/services.ts) 的收敛契约、共享管理页与 Studio 专属功能的切分边界、状态与错误/取消语义，以及机器可校验门禁。Studio 可在独立浏览器中直连 `app/server/`，也可嵌入 Electron Studio 窗口通过 `window.tyloinferStudio` 桥接本地服务托管与自动更新。

---

## 1. 职责边界

| 明确拥有 | 明确不拥有 |
| --- | --- |
| Studio 单页应用入口、双路由模式（独立浏览器 `BrowserRouter` / Electron `HashRouter`）与应用外壳（`app/`） | 独立后端推理逻辑、本地进程托管与 SQLite 元数据（归 `app/inference/` 与 `app/server/`） |
| 面向 `app/server/` 的 HTTP / SSE / WebSocket 客户端、连接代次隔离及 [`app/contracts/services.ts`](../../../../app/contracts/services.ts) 传输适配器（`api/`） | 跨端 DTO、错误模型与领域纯规则（归 [`app/contracts/`](../contracts/README.md)） |
| 共享管理页的 Studio 路由容器装配（Overview / Models / Connections / Resources / ModelHub / Analysis / Logs） | 共享视觉令牌、基础交互原语与传输无关业务视图（归 [`app/ui/`](../ui/README.md)） |
| Studio 专属产品功能：持久化多轮对话与安全 Markdown 渲染（`features/chat/`）、全双工实时语音与本地片段回放（`features/voice/`）、外观/预设/版本与桌面更新（`features/settings/`） | DSH 插件代码、RPC 客户端与插件单元测试（归 [`app/plugins/`](../plugins/README.md)） |
| 跨路由前端状态存储（`stores/`：`jobStore`、`downloadStore`、`toastStore`、`uiStore`）与运行态上下文（`RuntimeProvider`） | Electron 主进程窗口管理、子进程拉起与原生更新器实现（归 `app/desktop/studio/`） |
| Electron Preload 桥接唯一封装与外链可信白名单校验（`platform/studio.ts`） | 任何 `node:*` 内置模块或直接访问 `electron` API |
| Studio 外壳及专属页面样式（`styles/`）、Studio 单元测试（`tests/` 与就近 `*.test.{ts,tsx}`）及 Playwright E2E 套件（`e2e/`） | 在 `tests/` 中测试非 Studio 模块（严禁跨目录导入 `app/plugins/`） |

---

## 2. 目录与文件布局

```text
app/web/
  index.html                 # Vite 单页 HTML 宿主
  main.tsx                   # 根挂载（StrictMode / SettingsProvider / DesktopWindowFrame / AppErrorBoundary / RouterProvider）
  App.tsx                    # 懒加载路由表与全局 Provider 组合（StudioUpdateProvider / RuntimeProvider / ChatProvider）
  navigation.ts              # STUDIO_PATHS 路由常量与路径解析纯函数
  styles.css                 # 样式导入总入口（先导入 app/ui 设计令牌与共享样式，再叠加 Studio 外壳与专属页样式）
  public/                    # 静态运行资产（pcm-capture-worklet.js 等）
  app/                       # Studio 应用壳与全局连接生命周期
    StudioShell.tsx          # 主壳（Sidebar / Alerts / PageErrorBoundary / Outlet / 登录态拦截）
    StudioSidebar.tsx        # 导航侧栏与工作区切换
    LabLayout.tsx            # Analysis / ModelHub 子布局
    DesktopWindowFrame.tsx   # Electron 自定义标题栏与窗口控制壳
    RuntimeProvider.tsx      # 服务端连接初始化、运行态快照、模型选择、活跃任务流协同
    shared-display.tsx       # 向 app/ui 注入 PresentationProvider（tr / useJobStore / readLoadContext / Dialog / Tooltip）
    useConnectionScope.ts    # 绑定当前 connectionRevision 的异步防串台作用域钩子
    LoginPage.tsx            # API Key 鉴权登录页
    ServerConnectionPage.tsx # 桌面端已有服务冲突确认 / 版本不兼容处理页
    LoadingPage.tsx / FailurePage.tsx / NotFoundPage.tsx / RuntimeAlerts.tsx / ToastContainer.tsx / AppearanceControls.tsx
    assetRecovery.ts         # 懒加载分包失效检测与单次自动重载恢复
  api/                       # HTTP / SSE / WS 传输底座与 contracts/services.ts 适配器
    client.ts                # 连接态（baseUrl / token / serverInstance / connectionRevision）、request/requestResponse、401 与实例变更广播、WS URL/协议构造
    eventStream.ts           # SSE 流解析器（支持 AbortSignal 与不完整帧校验）
    responseProtocol.ts      # 流式响应事件规范化
    responses.ts             # Chat / Responses API 生成流客户端
    state.ts                 # 连接作用域短窗读缓存（按 connectionRevision 自动失效，合并并发分析与硬件探测）
    operations.ts            # 前端异步维护操作跟踪（随 connectionRevision 隔离，上限 100 条已结束记录）
    models.ts                # SharedModelsApi / AnalysisServices / DownloadServices 的 HTTP 适配器
    runtime.ts               # SharedRuntimeApi / AliasServices / MemoryPolicyServices 的 HTTP 适配器
    connections.ts           # RemoteNodeServices / OptimizationServices 的 HTTP 适配器
    jobs.ts                  # 统一后台任务与下载任务查询/事件流/取消/重试适配器
    sessions.ts              # 持久化会话、消息、预设 CRUD 适配器
    media.ts                 # 多模态附件与文档提取上传/查询适配器
    voice.ts                 # 实时语音组件状态与下载适配器
  features/                  # 按业务域组织的页面容器与 Studio 专属功能
    runtime/                 # [共享管理页薄容器] OverviewPage / CachePage / LogsPage + 端点格式化与 HTTP 日志/统计数据适配
    models/                  # [共享管理页薄容器] ModelsPage / ModelHubPage + 目录偏好与默认加载上下文
    connections/             # [共享管理页薄容器] ConnectionsPage（监听/鉴权、别名、策略、内存预算、前缀缓存、远端节点、优化包）
    analysis/                # [共享管理页薄容器] AnalysisPage（薄包装 AnalysisWorkspaceView）
    jobs/                    # 后台任务事件日志钩子与记录操作辅助
    chat/                    # [Studio 专属] ChatPage、ChatProvider、ChatAttachmentsProvider、state/（conversationStore / draftStore / generationController）、hooks/、components/、markdown/
    voice/                   # [Studio 专属] RealtimeAudioController、AudioDevices、audioCodec、clipStorage、强类型 history.ts、useVoiceConversation、voiceLevelStore
    settings/                # [Studio 专属] SettingsProvider、configuration、presets、fontPreferences、StudioSettingsPanel、VersionsPage、UpdateManager、releases
  stores/                    # 跨路由共享 Zustand Store
    jobStore.ts              # 任务列表、活跃任务 ID 集、按任务唯一 AbortController 的事件流管理
    downloadStore.ts         # 下载队列状态（按 updatedAt 单调合并）
    toastStore.ts            # 全局 Toast 通知队列与命令式 toast API
    uiStore.ts               # 侧栏开合等纯 UI 壳状态
  platform/
    studio.ts                # window.tyloinferStudio 唯一访问门面、Web 回退与外链可信白名单校验
  styles/                    # 仅限 Studio 外壳与覆盖样式（shell.css / overrides.css / responsive.css）
  tests/                     # Studio 集成与契约单测（零导入 app/plugins/）
  e2e/                       # Playwright 端到端测试、mockServer.ts 与场景 fixtures
```

---

## 3. 依赖白名单与黑名单

由 [lint/ts/layers.ts](../../../../lint/ts/layers.ts) 静态强制（`web` 层）：

| 允许导入（白名单） | 明确禁止（黑名单） |
| --- | --- |
| `app/contracts/`、`app/ui/`、`#manifest`（`package.json`）、浏览器渲染白名单（`react`、`react-dom`、`@radix-ui/*`、`@phosphor-icons/react`、`dompurify`、`katex`、`marked`、`prismjs`）、Studio Web 专属白名单（`react-router`、`zustand`、`fflate`、`pdfjs-dist`、`saxes`） | `app/inference/`、`app/server/`、`app/plugins/`、`app/desktop/`、`packaging/`、`scripts/`、`node:*`、`electron`、`react-dom/server`、Node 全局对象（`process`、`Buffer`、`__dirname`、`require` 等） |

### 内部子目录单向依赖规则
```text
main.tsx ─► App.tsx ─► app/ ─► features/ ─► stores/ ─► api/
                                  │            │         │
                                  └──────► platform/ ◄───┘
                                              │
                                              ▼
                                   app/ui/ & app/contracts/
```
1. `api/`、`stores/`、`platform/` 严禁反向导入 `app/` 或 `features/`。
2. 仅 `platform/studio.ts` 及其专属测试 `platform/studio.test.ts` 允许访问 `window.tyloinferStudio`；其余模块一律调用 `platform/studio.ts` 导出的受控函数。
3. 业务代码与测试代码均禁止从 `app/plugins/` 导入任何源码或测试夹具。

---

## 4. 对外契约、服务注入与核心数据结构

### 4.1 `api/` 收敛为 `app/contracts/services.ts` 的单一传输适配层
`api/` 对上层 `features/` 与 `app/ui/` 只暴露满足 [`app/contracts/services.ts`](../../../../app/contracts/services.ts) 形状的强类型领域适配器，屏蔽底层 REST 路径组合、短窗去重缓存与前端异步操作包装：

| 服务契约（`app/contracts/services.ts`） | `app/web/api/` 适配实现 | 传输方式与职责 |
| --- | --- | --- |
| `SharedModelsApi<AbortSignal>` / `AnalysisServices<AbortSignal>` / `DownloadServices<AbortSignal>` | `api/models.ts` | 模型资产、目录浏览、加载规划、加载/卸载/配置、删除计划、分析、缓存剖面、Hub 检索/测速/复用与下载目录管理 |
| `SharedRuntimeApi<AbortSignal>` / `AliasServices` / `MemoryPolicyServices` | `api/runtime.ts` | 运行状态、实例与策略配置、资源/服务统计、日志/指标读取、上下文与 KV 量化/QSA 配置、前缀缓存盘存与清理、鉴权与监听端口配置 |
| `RemoteNodeServices` / `OptimizationServices<AbortSignal>` | `api/connections.ts` | 远端节点 CRUD 与可选优化包查询/安装/开关 |
| `ModelBrowserServices<AbortSignal>` | `api/models.ts` + `api/jobs.ts` + `platform/studio.ts` | 组合 `RepositoryMetadata` 缓存、下载任务创建、复用检测与安全外链打开 |
| Studio 专属 API（会话 / 生成流 / 媒体 / 语音） | `api/sessions.ts`、`api/responses.ts`、`api/media.ts`、`api/voice.ts` | 持久化对话 CRUD、SSE 生成流、多模态上传、WS 全双工语音与语音组件下载 |

`api/` 内部不再并存碎片化的 `native*` 与 `resources/*` 双轨导出；所有格式映射与规则判定统一调用 `app/contracts/format/*` 与 `app/contracts/rules/*`。

### 4.2 共享管理页与 Studio 专属功能的切分边界

| 路由 / 功能域 | 归属类别 | 视图来源 | 与 `app/plugins/client/` 的收口关系 |
| --- | --- | --- | --- |
| `/inference`（Overview）、`/resources`（Resources）、`/logs`（Logs） | **共享管理页** | [`app/ui/features/runtime/`](../ui/README.md) | 仅做 Studio 路由挂载、HTTP 数据读取适配与 `RuntimeProvider` 联动；不自建重复统计/监控/日志详情组件 |
| `/models`（Models）、`/model-hub`（Downloads） | **共享管理页** | [`app/ui/features/models/`](../ui/README.md) | 复用全部目录、加载上下文、内存压力、下载队列与仓库浏览视图；通过 `SharedDisplay` 注入 Radix `Dialog`/`Tooltip` 与 `useJobStore` |
| `/runtime`（Connections / Service） | **共享管理页** | [`app/ui/features/connections/`](../ui/README.md) | 复用监听/鉴权、别名、推理策略、内存预算、前缀缓存、远端节点与优化包视图；仅叠加 Studio 本地/远端连接模式切换 |
| `/analysis`（Analysis） | **共享管理页** | [`app/ui/features/analysis/`](../ui/README.md) | 薄包装 `AnalysisWorkspaceView`，零自有展示逻辑 |
| `/chat`（Chat） | **Studio 专属** | `app/web/features/chat/` | 独立拥有持久化会话、草稿、附件上传、流式生成控制器与 DOMPurify 净化 Markdown/KaTeX/Prism 渲染 |
| Voice（实时语音） | **Studio 专属** | `app/web/features/voice/` | 独立拥有 WS 全双工语音状态机、AudioWorklet 采集、设备切换与本地历史存储 |
| `/versions` & Settings | **Studio 专属** | `app/web/features/settings/` | 独立拥有主题/语言/字体/采样预设及 Electron 版本下载/安装管理 |

> **消除平行重复原则**：日志拉取/聚合模型（`requestRecords`、日志详情展示、暂停控制）与基础原语样式单一收口在 `app/ui/` 与 `app/contracts/`；`app/web/` 仅保留针对 HTTP 增量游标（`after` / `since`）与 `RuntimeProvider` 联动的薄数据钩子，不再与 `app/plugins/client/` 维护平行的展示状态机或第二套管理页样式。

### 4.3 状态管理四层边界

| 状态层 | 载体 | 所有权范围 | 禁止事项 |
| --- | --- | --- | --- |
| **连接与运行态快照** | `app/RuntimeProvider.tsx` | `studio` 状态、`runtime`、`instances`、`models`、`capabilities`、`realtime`、`voiceComponent`、`selectedModel`、`connectionRevision`、鉴权与连接错误 | 不直接存储聊天消息、草稿或表单局部状态 |
| **用户偏好与本地化** | `features/settings/SettingsProvider.tsx` | 语言（`tr`）、主题、字体偏好、采样预设 | 不发起运行态轮询或修改服务连接态 |
| **跨路由共享 Store** | `stores/{jobStore,downloadStore,toastStore,uiStore}.ts` | 后台任务与活跃事件流、下载队列、全局 Toast、侧栏开合态 | 不反向依赖 React Context 或路由状态；单调时间戳防旧快照回退 |
| **功能私有状态** | `features/chat/state/*`、`features/voice/voiceLevelStore.ts`、组件局部 state | 对话会话树、输入草稿、流式生成控制器、音频电平 | 不泄露到全局 `stores/` 或跨功能直接读写 |

### 4.4 Electron Preload 桥接契约（`platform/studio.ts`）
- 桥接接口 `StudioBridge` 唯一定义在 [app/contracts/desktop/studio.ts](../../../../app/contracts/desktop/studio.ts)。
- **双环境行为契约**：
  - `isStudio()` 通过 `window.tyloinferStudio !== undefined` 判定当前运行形态。
  - 只读探针与通用交互（`studioCustomTitlebar`、`studioStatus`、`studioCredential`、`studioConfirm`、`studioUpdateStatus`、`studioUpdateProgress`）在普通浏览器中提供确定性回退（返回 `false`/`null`/`''` 或调用 `window.confirm`）。
  - 仅桌面端可用的写操作（`configureStudio`、`startLocalStudio`、`connectExistingStudio`、`selectLocalModelDirectory`、更新下载/安装/删除）通过 `requireStudio()` 显式报错，绝不静默吞错。
- **外链安全白名单**：`openStudioExternal(url)` 强制校验 `https:` 协议、无内嵌用户名/密码、端口为空或 `443`，且主机名命中受信任域名白名单（GitHub、Hugging Face、ModelScope、DeepSeek、OpenCode、Claude、OpenClaw）；Electron 下交主进程打开，浏览器下以 `noopener,noreferrer` 打开。

---

## 5. 状态机、并发/取消与错误边界

### 5.1 连接、鉴权与代次隔离状态机

```mermaid
stateDiagram-v2
    [*] --> Initializing: 挂载 RuntimeProvider / reloadService
    Initializing --> Incompatible: desktop 报告版本不兼容
    Initializing --> ConfirmationRequired: desktop 检测到已有本地服务待确认
    Initializing --> AuthRequired: HTTP 401
    Initializing --> ConnectionError: 服务不可达或初始化异常
    Initializing --> Ready: 连接就绪且首次运行态刷新成功
    ConfirmationRequired --> Initializing: 用户确认接入现有服务 connectExistingStudio
    AuthRequired --> Initializing: 提交并校验 API Key 成功
    ConnectionError --> Initializing: 用户重试 reloadService
    Ready --> AuthRequired: 任意请求返回 401（中止全部活跃任务流）
    Ready --> Initializing: 收到 server_instance_changed / server_changed（递增 connectionRevision）
```

核心不变量：
1. **单调连接代次（`connectionRevision`）**：`apiBaseUrl`、`apiToken` 或 `apiServerInstance` 任一变更即递增 `connectionRevision`；所有多步异步流程通过 `assertApiConnection(revision, signal)` 与 `useConnectionScope()` 校验，连接切换瞬间中止旧连接下的缓存写入、操作推进与流订阅，杜绝跨服务器状态污染。
2. **实例防串台请求头**：存在 `apiServerInstance` 时所有请求携带 `X-TyloInfer-Server`，存在 `apiToken` 时携带 `Authorization: Bearer <token>`；WebSocket 实时语音经子协议 `['tyloinfer', 'auth.<base64url>']` 传递鉴权，不将令牌放入 URL 查询串。

### 5.2 流式取消与轮询生命周期
- **SSE 取消（`api/eventStream.ts`）**：`readEventStream` 监听 `AbortSignal`，取消时立即调用 `reader.cancel()` 并在 `finally` 中释放流锁；流结束时若残留未闭合 `data:` 缓冲则显式报错，拒绝静默截断。
- **后台任务流（`stores/jobStore.ts`）**：同一 `jobId` 最多存在一个活跃流（由 `activeStreams` Map 持有 `AbortController`），按 `event.sequence` 单调去重；进入终态（`succeeded`/`failed`/`cancelled`/`interrupted`）、取消监听或 `connectionRevision` 变化时立即中止并清理序列号。
- **生成与语音取消**：`generationController` 与 `RealtimeAudioController` 在用户停止、切换会话、卸载组件或连接切换时中止在途请求/WS 并释放麦克风与 AudioWorklet 资源。
- **可见性退避**：运行态与日志轮询监听 `document.visibilitychange`，页面不可见时停止高频请求，恢复可见后立即同步最新状态。

### 5.3 错误边界与外部数据校验
- **两级 React 错误边界**：
  - 根级 `AppErrorBoundary`（`main.tsx`）：兜底全局渲染崩溃，提供重新载入与返回工作台入口；配合 `installAssetRecovery()` 在动态分包 404/加载失败时安全恢复一次。
  - 路由级 `PageErrorBoundary`（`StudioShell.tsx`）：以 `${location.pathname}:${connectionRevision}` 为 `key`，单页异常不摧毁侧栏与全局连接态，切换路由或重连自动复位。
- **结构化错误**：HTTP 非 2xx 统一经 `errorFromResponse` 转为 [`ApiError`](../../../../app/contracts/api/error.ts) 并通过 `errorMessage(cause, tr)` 渲染；禁止向用户透出未处理异常栈。
- **本地存储入站校验**：凡从 `localStorage`（如 `loadVoiceHistory`、浏览器服务地址、字体与设置持久化）或 `window.tyloinferStudio` 读取的外部值，必须先经类型守卫窄化再进入强类型状态，严禁直接返回 `JSON.parse` 产生的 `any`。

### 5.4 单元测试与 E2E 职责边界
- **单元测试（`app/web/tests/` 与就近 `*.test.{ts,tsx}`）**：由 Vitest `web` 项目（jsdom + Testing Library）执行，覆盖 `api/` 传输与协议解析、`stores/` 状态迁移、`app/` 外壳与路由、`features/` 交互逻辑与安全边界；**零导入 `app/plugins/`**。
- **端到端测试（`app/web/e2e/`）**：由 Playwright 执行，覆盖核心用户流、Mock/Live Server 集成、Electron 窗口桥接仿真与视觉/主题/无障碍回归；测试代码与辅助夹具同样服从全量 ESLint 强类型规则（零 `any`、零 `no-unsafe-*`、零冗余 `async`）。

---

## 6. 机器可校验门禁

| 门禁项 | 校验标准 | 执行入口 |
| --- | --- | --- |
| **W1. 分层与零跨导门禁** | `architecture/layers` 零错误；`app/web/**` 零导入 `app/plugins/`、`app/inference/`、`app/server/`、`app/desktop/`、`node:*` 与 Node 全局符号 | `pnpm lint`（`make check ts`） |
| **W2. 严格类型与零 `any` 门禁** | `tsc --noEmit` 零错误；ESLint 在 `app/web/**`（含 `tests/`、`features/**/*.test.*` 与 `e2e/`）下 `@typescript-eslint/no-explicit-any`、`no-unsafe-*`、`no-floating-promises`、`require-await` 全量零错误 | `pnpm typecheck && pnpm lint` |
| **W3. React、无障碍与安全门禁** | `react-hooks/*`、`react-dom/*`（禁 `dangerouslySetInnerHTML`、禁缺 `type` 按钮）、`jsx-a11y-x/*` 全量零错误；Markdown 输出经 DOMPurify 净化；外链经 `platform/studio.ts` 白名单校验 | `pnpm lint` |
| **W4. 构建与测试门禁** | Vite 生产构建零警告；Vitest `web` 与 `ui` 项目全量通过；Playwright 核心端到端套件通过 | `pnpm build:studio && pnpm test:studio && pnpm test:e2e:studio` |
