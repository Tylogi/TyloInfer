# 跨端纯契约层架构（`app/contracts/`）

本文档定义 `app/contracts/` 的职责边界、目录组织、单一契约源（SSOT）范围与机器门禁。`app/contracts/` 是 TypeScript 侧依赖图的最底层，同时被浏览器端（`ui/`、`web/`、`plugins/client/`）、Node 端（`inference/`、`server/`、`plugins/host/`）与 Electron 端（`desktop/`）共同消费。

---

## 1. 职责边界

| 拥有 | 不拥有 |
| --- | --- |
| HTTP / WebSocket / OpenAI / Anthropic 与内部 `/api` 的请求/响应/事件类型及错误模型（`api/`） | 任何 `fetch` / HTTP 路由实现、Fastify 或 WebSocket 代码 |
| DSH `/tyloinfer` RPC 的强类型请求、响应、错误码与不确定写结果契约（`rpc/`） | DSH Host RPC 处理器或 Client 调用封装 |
| Electron Studio Preload / IPC 桥接类型契约（`desktop/`） | Electron `ipcMain` / `ipcRenderer` 运行时实现 |
| 跨前后端共享的单一真相源规则与纯计算：默认端口、loopback 判定、后端 KV 精度与 QSA 支持矩阵、加载内存与上下文估算、能力判定（`rules/`） | 磁盘/网络探测、SQLite 查询或进程状态 |
| 官方与社区推荐模型目录元数据、仓库文件分组与下载展示数据模型（`catalog/`） | 文件下载器、Hub HTTP 请求或本地缓存扫盘 |
| 跨端纯格式化函数与展示视图数据结构（`format/`、`services.ts`） | React 组件、CSS、DOM API、`node:*` 内置模块 |

---

## 2. 目录与文件布局

```text
app/contracts/
  api/
    error.ts             # 统一结构化错误模型（ApiError：code / message / statusCode / retryable）
    models.ts            # 模型资产、配置、加载计划、分析、删除计划、缓存与优化包 DTO
    runtime.ts           # 硬件状态、资源占用、原生运行指标、日志、前缀缓存盘存 DTO
    sessions.ts          # 持久化会话、消息、预设、生成记录 DTO
    downloads.ts         # 下载队列、进度、事件与 Hub 源查询 DTO
    connections.ts       # 别名、远端节点、认证监听与全局策略 DTO
    media.ts             # 媒体、文档提取与语音资产 DTO
    protocol.ts          # OpenAI / Anthropic / SSE / WS 流式事件协议类型
    capabilities.ts      # 服务端与模型能力声明（ServerCapabilities / ModelCapabilities）
  rpc/
    schema.ts            # DSH /tyloinfer RPC 方法名、强类型入参/出参映射表与边界校验器
    outcomes.ts          # 不确定写（tyloinfer/outcome-unknown）与管理动作结果契约
  desktop/
    studio.ts            # Studio Electron 主进程与渲染进程之间的 IPC 类型契约
  rules/
    network.ts           # 默认服务端口（Studio / Agent）、loopback 地址判定与 URL 校验纯规则
    kv.ts                # 按后端（CUDA / Metal / HIP）区分的 KV 精度、QSA 模式、placement 支持矩阵与合法性校验
    memory.ts            # 上下文/KV 缓存估算与内存压力分级纯计算规则
    load-context.ts      # 模型加载上下文与默认参数边界常量
  catalog/
    recommended.ts       # 官方推荐模型快照与展示元数据
    repository.ts        # 仓库元数据解析、文件分组与精度展示纯模型
  format/
    numbers.ts           # 字节、吞吐、延迟、百分比、时间格式化纯函数
    views.ts             # 原生运行态/缓存/策略/遥测数据到展示视图模型的纯转换
  services/              # 跨端异步编排，调用方注入读取、写入和取消能力
  services.ts            # 注入给 app/ui/ 的传输无关前端服务接口定义（Model / Download / Runtime / Service / Analysis）
```

---

## 3. 依赖白名单与黑名单

| 允许导入 | 明确禁止（黑名单） |
| --- | --- |
| TypeScript 标准库（仅 ES 标准，**不含 DOM**）、纯无副作用运行时无关工具库 | `app/ui/`、`app/inference/`、`app/server/`、`app/plugins/`、`app/web/`、`app/desktop/`、`packaging/`、`scripts/`、React、`dom` 全局对象（`window`/`document`）、`node:*`、任何 IO/网络/数据库包 |

---

## 4. 核心契约不变量

1. **零重复规则定义**：
   - 后端校验（`app/inference/`、`app/server/`、`app/plugins/host/`）与前端控件禁用/默认值逻辑（`app/ui/`、`app/web/`、`app/plugins/client/`）必须调用 `app/contracts/rules/` 中的同一组纯函数与常量表。
   - KV 精度 `0` 表示显式关闭量化。未指定新 QSA 模式时，清除保存的编码并在规划和启动时禁用 CUDA 自动压缩。
   - 严禁在 UI 组件或服务端路由里各自硬编码端口、loopback 列表或某后端支持的 KV 精度集合。
2. **强类型 RPC 边界**：
   - `app/contracts/rpc/schema.ts` 以「方法名 → 入参类型 + 出参类型 + 运行时校验器」的单一映射表定义全部 DSH RPC 方法；严禁使用 `Record<string, any>` 或 `unknown` 透传业务对象。
   - `plugins/host/rpc.ts` 与 `plugins/client/` 必须直接消费同一映射表推导类型，确保编译期与运行期双向一致。
3. **纯函数与确定性**：
   - `rules/`、`catalog/`、`format/` 下所有导出函数均为纯函数（同输入必得同输出），不读取 `process.env`、系统时钟（除非显式传参）、文件系统或全局变量。
4. **传输无关的服务接口（`services.ts`）**：
   - `services/` 统一前缀缓存分页与归属、别名更新、加载归一化及仓库元数据缓存。仅使用 ES 类型，取消控制器由调用端注入。HTTP 和 RPC 共用 `api/native.ts` 的删除计划和别名类型。
   - `app/ui/` 业务面板所需的全部读写操作统一抽象在 `app/contracts/services.ts` 中，仅表达业务动作与返回契约，不包含 HTTP URL、状态码或 DSH RPC 通道细节。

---

## 5. 机器可校验门禁

| 门禁项 | 校验标准 |
| --- | --- |
| **CT1. 零反向与零平台依赖** | `lint/ts/layers.ts` 校验 `app/contracts/` 对其他所有目录导入数 = `0`，对 `node:*` / `react` / `electron` 导入数 = `0` |
| **CT2. 零 `any` 强类型约束** | `app/contracts/` 下 ESLint `@typescript-eslint/no-explicit-any` 违规数 = `0` |
| **CT3. 规则一致性单测** | `rules/kv.ts`、`rules/network.ts`、`rules/memory.ts`、`rpc/schema.ts`、`format/` 具备独立纯单元测试，并在后端与前端集成测试中共享同一校验口径 |
