# DSH / DS Bot 插件架构（`app/plugins/`）

本文档定义 `app/plugins/` 的职责边界、双环境目录布局、依赖黑白名单、LLM 适配与强类型 `/tyloinfer` RPC 契约、不确定写复核状态机及机器可校验门禁。`app/plugins/` 将本地与远端推理能力作为插件集成进官方 DSH（及 DS Bot）宿主：宿主负责对话历史、设置持久化、权限主体与凭证管理，插件负责原生推理托管与嵌入式管理界面。

---

## 1. 职责边界

`app/plugins/` 横跨 **Node.js 宿主插件（`host/`）**、**浏览器插槽前端（`client/`）** 与 **根级打包脚本（`build.ts`）** 三个隔离层：

| 子域 | 运行环境 | 明确拥有 | 明确不拥有 |
| --- | --- | --- | --- |
| `app/plugins/host/` | Node.js（DSH Host） | DSH LLM 适配器（`EngineAdapter`，provider `tyloinfer-engine`）、重复工具调用循环检测与单轮提示、强类型 `/tyloinfer` RPC 鉴权/校验/超时与限额拦截、`core/read` 与 `studio/read` 读聚合、有界维护操作历史（`Operations`）、`GET /tyloinfer/status` 状态接口、可选 `connectionFile` 交接、DSH 生命周期挂接与释放、`host/tests/` 单测 | 对话数据库、用户设置持久化与凭证存储（由 DSH 拥有）、底层模型/下载/原生宿主实现（归 `app/inference/`）、独立 HTTP API 路由实现（`HttpListener` 仅在打包入口注入）、任何 React/DOM 代码 |
| `app/plugins/client/` | 浏览器（DSH Web Client） | DSH / DS Bot 插槽注册（侧边栏入口、主插槽推理面板、模型提供方配置卡、主题切换与产品壳品牌覆盖）、7 个推理管理页面容器、将 `/tyloinfer` RPC 适配为 [`app/contracts/services.ts`](../../../../app/contracts/services.ts) 服务接口并驱动 [`app/ui/`](../ui/README.md) 共享视图、不确定写（`tyloinfer/outcome-unknown`）复核状态机与单写锁、宿主样式作用域与主题桥接、`client/tests/` 单测 | 独立 HTTP 推理服务、独立 React 运行时副本或 React 根节点、重复基础 UI 原语（归 `app/ui/primitives/`）、重复共享业务展示面板（归 `app/ui/features/`）、任何 Node 模块或 `app/plugins/host/` 代码 |
| `app/plugins/` 根级 | Node.js（构建期） | DSH / DS Bot 双目标插件包构建（`build.ts`）、共享 CSS PostCSS 作用域重编译、DSH 隐私与 Cordis 补丁（`dsh-privacy.ts`、`*.patch.yml`）、运行时依赖白名单扫描与单一懒加载前端工厂生成 | 产品运行时业务逻辑、桌面端安装器打包（归 `packaging/`） |

---

## 2. 目录与文件布局

```text
app/plugins/
  build.ts                   # DSH / DS Bot 插件构建器（输出 dist/{dsh,dsbot}/）
  dsh-privacy.ts             # DSH 隐私配置补丁定义
  cordis.patch.yml           # DSH Cordis 运行时补丁
  dsbot.patch.yml            # DS Bot 宿主补丁
  host/                      # [Node.js] DSH 插件服务端
    index.ts                 # 插件入口（name / inject / Config / startHost）、状态端点与连接文件交接
    engine.ts                # EngineAdapter（LlmAdapter 实现：模型解析、消息/附件/工具流式翻译、取消）
    rpc.ts                   # /tyloinfer RPC 入口（owner 权限、schema 校验、尺寸限额、超时分级、错误归类）
    operations.ts            # 有界维护操作记录器（最多保留 100 条已结束记录，不存储提示词或凭证）
    page-reads.ts            # core/read 资源读取分派表（受 contracts/rpc/schema.ts 约束）
    studio-reads.ts          # studio/read 聚合读取（硬件 1s 缓存、SharedRead 合并检查、能力缓存）
    loop-notice.ts           # 重复工具调用环检测与单轮一次性提醒（强类型 DSH 事件上下文）
    types.ts                 # Host 内部依赖注入接口（Listener / RpcPeer / RpcHandler）
    locale/{en,zh}.json      # Host 配置表单多语言词条
    tests/                   # Host 与打包产物 Node 单元测试（RPC 校验、权限、EngineAdapter、路由）
  client/                    # [浏览器] DSH 插槽前端
    client.tsx               # 插件入口（apply / inject）、插槽注册、7 页容器编排与样式注入
    types.ts                 # 客户端最小连接接口（RpcConnection）
    build-globals.d.ts       # 构建期编译常量声明（版本、插件名、DSBot 标志）
    model-api.ts             # 强类型 /tyloinfer RPC 调用封装、响应守卫与 RpcError
    model-manager.ts         # 模型列表轮询与不确定写复核状态机（sessionStorage 持久化）
    page-api.ts              # 7 页读缓存/失效与全量管理动作 RPC 封装
    page-kit.tsx             # usePageRead 轮询钩子、useWrite 写锁/复核钩子、WriteStatus 与 CoreError
    shared-presenters.tsx    # PresentationProvider 装配（注入 tr、loadContext、EmbeddedDialog、InlineTooltip）
    download-services.ts     # 将 PageApi 适配为 contracts/services.ts 的 ModelBrowserServices
    model-presentation.ts    # 模型加载上下文与加载任务视图映射辅助
    branding.tsx             # DSH 产品壳品牌标识、图标与标题（仅非 DSBot 生效）
    provider-settings.tsx    # DSH 设置页中的 TyloInfer 生成默认参数表单卡
    models-page.tsx          # Models 页面容器（复用 app/ui/features/models/）
    service-page.tsx         # Service 页面容器（复用 app/ui/features/connections/）
    runtime-pages.tsx        # Overview 与 Resources 页面容器（复用 app/ui/features/runtime/）
    cache-inventory.tsx      # 前缀缓存盘存与确认读取容器（复用 PrefixCacheInventoryView）
    download-page.tsx        # Downloads 页面容器（复用 ModelBrowserView / DownloadQueueView）
    analysis-page.tsx        # Analysis 页面容器（薄包装 AnalysisWorkspaceView）
    logs-page.tsx            # Logs 页面容器（复用 app/ui/features/runtime/ 日志与指标视图）
    use-log-history.tsx      # 面向 RPC 的日志/请求指标/操作历史轮询适配器
    *.css                    # 仅限插槽外壳与嵌入适配的局部样式（共享组件样式由 build.ts 注入）
    tests/                   # 插件客户端专属单测（插件装载、7 页容器、RPC 适配、不确定写状态机）
```

> **测试归属硬约束**：插件相关单元测试必须归属在 `app/plugins/host/tests/`（Node / 产物测试）与 `app/plugins/client/tests/`（浏览器 DOM / 页面容器 / 状态机测试），严禁将插件测试挂在 `app/web/tests/` 下跨目录导入 `app/plugins/client/*`。

---

## 3. 依赖白名单与黑名单

由 [lint/ts/layers.ts](../../../../lint/ts/layers.ts) 在静态检查阶段按子层独立强制（详见 [lint/README.md](../../lint/README.md#4-typescript-静态检验体系lintts)）：

| 源子层 | 允许导入（白名单） | 明确禁止（黑名单） |
| --- | --- | --- |
| `app/plugins/host/`（`host` 层） | `app/contracts/`、`app/inference/`、`#manifest`（`package.json`）、`node:*`、`@deepseek-ai/dsh`、`@deepseek-ai/dsh-llm`、`@deepseek-ai/schemastery` | `app/ui/`、`app/server/`、`app/plugins/client/`、`app/web/`、`app/desktop/`、`packaging/`、`scripts/`、React、DOM 全局对象及 `lib.dom` 专属符号 |
| `app/plugins/client/`（`client` 层） | `app/contracts/`、`app/ui/`、虚拟模块 `tyloinfer:studio-styles`、浏览器渲染白名单（`react`、`react-dom` 仅限 DSBot portal、`@phosphor-icons/react`、`dompurify`、`katex`、`marked`、`prismjs`）、DSH Client SDK（`@deepseek-ai/dsh-client-*`、`@deepseek-ai/dsh-api-session-controller`、`@deepseek-ai/dsh-typert-protocol`） | `app/inference/`、`app/server/`、`app/plugins/host/`、`app/web/`、`app/desktop/`、`packaging/`、`scripts/`、`node:*`、Node 全局对象、`react-router`、`zustand`、`react-dom/server` |
| `app/plugins/` 根构建脚本（`plugins` 层） | `#manifest`、`node:*`、`vite`、`postcss`、`typescript` | 任何业务运行时代码层（构建产物通过文件拷贝与生成入口组合） |

### 关键隔离边界
1. **`host/` 与 `client/` 零互导**：两者物理隔离在不同运行环境；所有共享协议类型与运行时校验器统一从 [app/contracts/rpc/schema.ts](../../../../app/contracts/rpc/schema.ts) 和 [app/contracts/rpc/outcomes.ts](../../../../app/contracts/rpc/outcomes.ts) 引入。
2. **`host/` 不直接依赖 `app/server/`**：`startHost(LocalListener, ctx, config)` 以构造函数注入 `Listener` 接口；仅在构建输出产物 `dist/{dsh,dsbot}/lib/index.js` 中将 `HttpListener` 绑定到 `startHost`，保持源码层单向依赖干净。
3. **构建期强校验（`build.ts`）**：
   - 客户端打包禁止解析任何 Node 内置模块；非 DSBot 目标额外禁止打包 `react-dom` 与 `@radix-ui/*`（避免与 DSH 宿主 React/DOM 边界冲突）。
   - `app/ui/` 源码在打包期间若引用 Studio 应用服务（`SettingsProvider`、`RuntimeProvider`、`stores/*`、`react-router`、`/api/client` 等）立即构建失败。
   - 扫描全部编译后服务端产物，所有非相对/非内置第三方包必须在根 `package.json` 的 `dependencies` 中显式声明。

---

## 4. 对外契约、服务注入与核心数据结构

### 4.1 DSH LLM 适配器契约（`host/engine.ts`）
- **提供方注册**：以 `PROVIDER = 'tyloinfer-engine'` 注册到 `ctx.llm.registerAdapter` 与 `ctx.llm.registerConfigurableProviders`，配置命名空间为 `tyloinfer-host`，路径为 `['generation']`。
- **模型目录同步**：仅暴露 `state === 'loaded'` 的本地模型与已配置的 `source === 'remote'` 节点；通过定时探测 + 写 RPC 成功后的即时触发（`models/*`、`aliases/*`、`nodes/*`）发送 `llm/models-updated`。
- **模型能力解析（`resolveModel`）**：依据 `model.status().runtime` 推导思考开关与 `reasoning_effort` 选项、输入模态（`['text']` 或 `['text', 'image']`）、上下文窗口与默认最大输出长度；缺失字段不猜测、不填零。
- **流式生成与作用域安全（`stream`）**：
  - 使用 `using scope = model.generationScope(options.signal)` 保证无论正常结束、异常还是取消都释放推理槽位。
  - `options.stop !== undefined` 显式抛出 `LlmError(..., 'UNSUPPORTED_OPTION')`。
  - `options.purpose === 'session-title'` 时等待对应会话空闲（`whenIdle`）并设置 `prefixCache: false`，防止标题生成驱逐主对话前缀缓存。
  - 图像附件通过宿主 `attachments.readImage` 读取并转码为内联 `image_url`；已卸载图片按 `offloadedImageText` 降级为文本占位。
  - `ServerError(499)` 与 `finish === 'cancelled'` 统一转换为 `AbortError`。
- **重复工具调用提醒（`host/loop-notice.ts`）**：按 `Agent` 实例使用 `WeakMap` 跟踪当前轮次工具调用指纹（SHA-256），检测连续周期重复或交替死循环后仅在紧邻下一次推理前注入一次性提示（最多 2 次），不写回持久化对话历史；宿主上下文必须声明精确接口类型，禁止使用 `any`。

### 4.2 强类型 `/tyloinfer` RPC 契约（`host/rpc.ts` ↔ `client/model-api.ts`）
全部 RPC 方法由 [app/contracts/rpc/schema.ts](../../../../app/contracts/rpc/schema.ts) 作为单一真相源定义，`host/rpc.ts` 与 `client/model-api.ts` 均直接由 `rpcSchema` 推导 `RpcInputs` 与 `RpcValues`，严禁使用 `Record<string, any>` 或无校验强转：

| 约束维度 | 强约束规则 |
| --- | --- |
| **权限主体** | 仅允许 `peer?.principal?.kind === 'owner'`，其余调用直接返回 `tyloinfer/forbidden` |
| **入参校验与限额** | 校验方法名在 `rpcSchema` 白名单内；载荷必须为可序列化纯 JSON（拒绝 `NaN`/`Infinity`/`bigint`/`function`/`symbol`）且字节数 `<= 64 KiB`；通过 `resolveRpc(method, raw)` 窄化为强类型入参，失败返回 `tyloinfer/bad-request` |
| **出参校验与限额** | 返回值必须通过 `spec.result(value, payload)` 双向校验（Host 出站 + Client 入站）；常规响应 JSON 字节数 `<= 4 MiB`，模型结构分析（`models/analysis` 与 `studio/read[analysis]`）上限 `<= 32 MiB` |
| **操作分类与超时** | 每项方法声明 `kind: 'read' | 'query' | 'write'` 与 `maintenance: boolean | ((input) => boolean)`；常规超时默认 `5000 ms`，维护类超时默认 `300000 ms`；`models/load` 与 `models/configure` 挂载 `watchLoadProgress(timer)` 随真实加载进度续期 |
| **错误归类** | `ServerError` 映射为 `tyloinfer/core-rejected`（附 `core_error`）；未提交写前的异常映射为 `tyloinfer/core-unavailable`；**已提交 `kind === 'write'` 后的超时/断连/非法响应统一映射为 `tyloinfer/outcome-unknown`** |

### 4.3 Host 状态与数据目录契约（`host/index.ts`）
- **`GET /tyloinfer/status`**：仅受理 `GET`（其他方法返回 `405`），响应 `cache-control: no-store`，返回插件版本、DSH 兼容性与版本、已配置模型数、已脱敏设置命名空间列表及活跃 Loader 项。
- **可选 `connectionFile`**：在 `loader.await()` 就绪后以 `0o600` 权限写入认证后的本地浏览器入口 URL、origin 与 profile 名，供本地桌面启动器交接。
- **数据目录单写者**：默认打开 `~/.tyloinfer/`（或 `TYLOINFER_DATA_DIR`），由 `InferenceService` 持有 `owner.sqlite` 独占锁直至监听服务与推理工作进程全部关闭（通过 `ctx.effect` 逆序释放：`service.close()` → `inference.close()`）。

### 4.4 Client 7 个管理页面与 `app/ui/` 收敛方式

插件在 DSH `main` 插槽挂载单一 `InferencePanel`（`key: 'tyloinfer.inference'`），通过 `SharedPresenters` 向 [`app/ui/`](../ui/README.md) 注入 `PresentationProvider`（`tr`、`readLoadContext`、`useJobStore`、无 Portal 依赖的 `EmbeddedDialog` 与 `InlineTooltip`），并通过 `page-api.ts` 与 `download-services.ts` 将 `/tyloinfer` RPC 适配为 [`app/contracts/services.ts`](../../../../app/contracts/services.ts) 契约：

| 页面视图 | 订阅资源（`pageResources`） | 复用的 `app/ui/` 共享视图与契约适配 | 插件容器专属职责 |
| --- | --- | --- | --- |
| **Overview** | `status`、`instances`、`service` | `RuntimeHeroView`、`OverviewModels`、`OverviewEndpoints`、`MemoryHierarchy`、`ServingTotalsPanel`、`ServingStatisticsPanel`、`useServingFeed` | 选中模型切换、5s 轮询与进入模型/下载页导航 |
| **Models** | `catalog`、`status`、`instances` | `ModelLibrarySummary`、`LocalCheckpoints`、`ModelDirectoryDialog`、`ModelLoadContextView`、`ModelLoadMemoryEstimateView`、`ModelSettingsDialogView`、`ModelUnloadDialogView`、`ModelLoadProgress`、`MtpAccelerationControls` | 通过 `ModelManager` 执行加载/卸载/配置单写锁、删除计划二次确认与令牌提交 |
| **Service** | `policy`、`status`、`service` | `ApiListenerControls`、`ModelAliasMappingView`、`InferencePolicyView`、`MemoryBudgetControlsView`、`PrefixCacheControlsView`、`RemoteRoutingView`、`OptimizationPackagesView` | 适配 `RemoteNodeServices` / `MemoryPolicyServices` / `OptimizationServices`；远端节点凭证仅保留在 Host 环境变量名 |
| **Resources** | `resources`、`status`、`instances` | `ResourceMonitorView`、`ResourceAllocationView`、`PrefixCacheOverview`、`PrefixCacheInventoryView` | 选中模型作用域的运行时缓存清理/修剪与磁盘缓存确认读取/按命名空间清理 |
| **Downloads** | `download_directory`、`downloads` | `ModelBrowserView`、`DownloadDirectoryView`、`DownloadQueueView`、`useDownloadReuseView`、`RepositoryMetadata` | 通过 `downloadServices()` 实现 `ModelBrowserServices<AbortSignal>`；官方目录优先本地快照，远端刷新与下载均需显式触发 |
| **Analysis** | `catalog`、`analysis` | `AnalysisWorkspaceView` | 自动选中首个本地模型并透传分析结果与刷新动作 |
| **Logs** | 独立轮询（`useLogHistory`） | `LogDetailsView`、`RequestMetricsView`、`LogUpdateControl` | 聚合按模型日志、请求指标（最近 500 条）与维护/下载任务，提供暂停、筛选、确认导出与已完成任务归档 |

> **收口原则**：所有基础展示、交互原语、KV/内存/网络规则与确认对话框统一消费 `app/ui/primitives/`、`app/ui/features/` 与 `app/contracts/`，不得在 `app/plugins/client/` 复制第二套业务计算逻辑或独立原语。

### 4.5 样式与 React 宿主隔离
- **React 单实例共享**：Vite 以 IIFE 格式打包，将 `react` 标记为 `external`，输出单一 `window.__ModuleLoader__.load({ id, factory(require) { const React = require('react'); ... } })` 懒加载工厂，严格复用 DSH 宿主 React 实例与根节点。
- **CSS 作用域隔离**：`build.ts` 校验 `STYLE_PATHS` 覆盖 `app/ui/**/*.css` 全部文件，经 PostCSS 移除 `@import` 并将选择器重写至 `.tylo-studio-inference`（`:root` → `.tylo-studio-inference`，`data-theme` → `data-studio-theme`），导出为虚拟模块 `tyloinfer:studio-styles`；运行时通过 `ctx.effect` 挂载和卸载 `<style data-tyloinfer-studio>`，绝不污染 DSH 原生对话、导航与设置页。
- **DSH 与 DS Bot 目标差异**：非 DSBot 模式注入产品品牌壳（`applyProductShell`）、提供方生成默认参数卡（`ProviderSettings`）与悬浮主题开关（`ThemeControls`）；DSBot 模式仅挂载侧边栏底部的 `DSBotEngineLauncher`（经 `createDSBotPortal` 挂载）与 `InferencePanel`，不覆盖宿主品牌与设置系统。

---

## 5. 状态机、并发/取消与错误边界

### 5.1 不确定写（`tyloinfer/outcome-unknown`）复核状态机

模型生命周期写操作（`ModelManager`：`load`/`unload`/`configure`）与页面管理写操作（`useWrite`：删除、缓存清理、监听/认证/策略/别名/节点/下载操作）共同遵循**永不自动重试 + 刷新复核解锁**状态机：

```mermaid
stateDiagram-v2
    [*] --> Idle: 无待复核标记
    [*] --> UnknownUnreviewed: sessionStorage 存在未复核标记
    Idle --> Pending: 发起写操作（加单写锁，写入 sessionStorage，中止在途列表读）
    Pending --> Idle: 收到明确成功结果（清除标记，失效读缓存并刷新）
    Pending --> Idle: 收到明确业务拒绝 core-rejected / bad-request（清除标记，展示错误）
    Pending --> UnknownUnreviewed: 超时 / 断连 / 非法响应 -> outcome-unknown（保留标记，阻塞全部后续写）
    UnknownUnreviewed --> UnknownReviewed: 完成一次发生于失败之后的全新无错刷新
    UnknownReviewed --> Idle: 用户显式点击「已核实状态」acknowledge（清除标记与错误）
```

核心不变量：
1. **单写互斥**：`Pending` 或 `Unknown*` 状态下，所有写入口直接短路，拒绝并发写或重复提交。
2. **零自动重试**：客户端与 Host 均禁止对已提交的 `kind === 'write'` 自动重试。
3. **因果刷新栅栏**：仅当某次完整刷新发生在写失败**之后**（`refreshKey > reviewAfter` 且全部页面资源与模型列表无错误）才允许进入 `UnknownReviewed`；刷新失败或部分资源报错不能解除锁定。
4. **跨重载持久化与降级**：进入 `Pending` 时即写入 `sessionStorage`（`tyloinfer.models.review` / `tyloinfer.write-review`），收到明确结果时清除；若嵌入式环境禁用 `sessionStorage`，状态降级为内存态而不阻断正常写流程。
5. **读缓存代次隔离**：写操作完成或手动刷新前调用 `pageApi.invalidate()` 替换底层缓存 `Map`，阻断写前发出的迟到读响应回填新缓存。

### 5.2 并发、轮询与取消语义
- **Host 端读并发合并（`studio-reads.ts`）**：同一模型的 checkpoint 检查通过 `SharedRead` 合并并发调用，结果最多保留最近单个模型 60 秒滑窗（定时自动清理且 `unref()`），不常驻持有全量张量表；硬件探测在无常驻 `host` 时最多复用 1 秒缓存。
- **Host 端取消与超时**：客户端 `AbortSignal` 与服务端 `deadline.signal` 经 `AbortSignal.any` 合并；读/查询直接透传组合信号，已提交的写操作不因超时中断底层原子落盘，而是让 RPC 调用侧收到 `outcome-unknown` 交由用户刷新核实。
- **Client 端轮询退避与卸载排空**：
  - `usePageRead` 仅对 `overview`、`resources`、`downloads` 开启 5 秒轮询，在 `document.hidden` 时跳过请求、恢复可见时立即拉取；切换页面、变更参数或卸载时 `AbortController.abort()` 并清理定时器。
  - `ModelManager.watch()` 使用引用计数控制 5 秒轮询启停，写操作期间跳过轮询；`dispose()` 中止 `lifetime` 信号并清空全部监听器。
  - `useLogHistory` 在非 `logs` 页或用户开启暂停时停止 4 秒轮询，失败时保留上次成功快照并展示告警。

---

## 6. 机器可校验门禁

| 门禁项 | 校验标准 | 执行入口 |
| --- | --- | --- |
| **P1. 分层与运行环境门禁** | `architecture/layers` 零错误：`host/` 仅依赖 `contracts/` + `inference/` + 允许的 Node/DSH 包，`client/` 仅依赖 `contracts/` + `ui/` + 允许的浏览器/DSH Client 包；`host/` 与 `client/` 零互导；`client/` 零 `node:*` 与 Node 全局符号 | `pnpm lint`（`make check ts`） |
| **P2. 严格类型与零 `any` 门禁** | `tsc --noEmit` 零错误；ESLint 在 `app/plugins/host/**`、`app/plugins/client/**`（含全部 `tests/`）下 `@typescript-eslint/no-explicit-any`、`no-unsafe-*`、`no-floating-promises`、`require-await`、`react-hooks/*`、`react-dom/*`、`jsx-a11y-x/*` 全量零错误 | `pnpm typecheck && pnpm lint` |
| **P3. 构建与宿主隔离门禁** | `pnpm build:plugins` 与 `pnpm build:dsbot` 零报错通过：输出单一懒加载客户端工厂（`external_react=true factory_count=1`）、全量 `app/ui/**/*.css` 已作用域化且无遗漏、服务端依赖白名单校验通过 | `pnpm build:plugins && pnpm build:dsbot` |
| **P4. 插件专属单测门禁** | `app/plugins/host/tests/` 与 `app/plugins/client/tests/` 全量通过（覆盖 RPC schema 校验、owner 权限、EngineAdapter 流式/取消/附件/工具/循环提醒、7 页容器、`outcome-unknown` 复核、下载与缓存操作）；`app/web/tests/` 中插件测试数 = `0` | `pnpm test:plugins` / Vitest `plugins-client` 项目 |

> **验收边界说明**：`P1–P4` 自动化门禁不替代真实模型推理数值正确性、外部模型仓库可达性或真实 DSH / DS Bot 宿主桌面环境中的视觉与交互验收。
