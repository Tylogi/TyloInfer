# TypeScript 应用与服务侧架构总纲（`app/`）

本文档定义 `app/` 目录的整体分层、运行环境隔离规则、依赖黑白名单、数据目录契约与质量门禁。仓库根目录为统一 JS/TS 工作区，`app/` 收口全部在用户侧运行的产品 TypeScript/React 代码，与原生侧 `csrc/` 形成对称结构。

---

## 1. 目录布局与职责边界

`app/` 严格按**职责与运行环境**划分为 **3 个共享底座 + 4 个产品运行入口**（不设语义模糊的 `shared/` 兜底目录）：

```text
app/
  contracts/         # [纯 TS：0 React / 0 DOM / 0 Node] 跨端单一契约源、Schema、错误码与领域常量/纯规则
  ui/                # [浏览器：React + CSS] 专供 web/ 与 plugins/client/ 复用的共享原语与业务视图库
  inference/         # [Node.js] 专供 server/ 与 plugins/host/ 复用的本地/远端推理核心服务层
  server/            # [Node.js] Studio 与独立 API 服务端（HTTP/WS/OpenAI/Anthropic/Auth + 持久化 sessions/）
  plugins/           # [双环境：host/ Node + client/ 浏览器] DSH 插件
  web/               # [浏览器] Studio 单页前端应用（api/、features/、stores/、platform/、styles/）
  desktop/           # [Electron 主进程 & Preload] Studio 与 Agent 桌面运行时宿主（studio/、agent/、common/）
```

| 目录 | 运行环境 | 明确拥有 | 明确不拥有 |
| --- | --- | --- | --- |
| `app/contracts/` | 环境无关（纯 TS） | API/RPC/IPC DTO 与 Schema、错误类型、能力声明、默认端口/loopback 规则、KV 精度支持矩阵、推荐目录元数据、纯格式化与纯视图映射 | 任何 `node:*`、React/DOM、HTTP/RPC 网络调用、磁盘或进程操作 |
| `app/ui/` | 浏览器 | 品牌静态资源、CSS 设计系统与隔离样式、基础交互原语（`Dialog`/`Switch`/`Toast`/`Tooltip`/`Select` 等）、传输无关的共享业务面板（`analysis`/`models`/`runtime`/`connections`/`jobs`） | `fetch`/HTTP 客户端、DSH RPC 客户端、全局应用路由、任何 Node 模块 |
| `app/inference/` | Node.js | `InferenceService`、数据目录独占锁、SQLite 元数据、模型目录/运行实例管理、LoadPlanner/KvBudget、Downloads、Media、Voice（Token2Wav）、`NativeHost` 客户端、远端节点路由与本地监听工具 | HTTP 路由与鉴权、持久化对话会话表、React/CSS UI |
| `app/server/` | Node.js | 公开 HTTP/SSE/WebSocket 路由（`/api`、`/v1`）、API Key 鉴权、请求体输入配额、持久化会话（`sessions/`）与进程入口 | 底层模型文件/缓存实现、前端组件、Electron 主进程 |
| `app/plugins/` | `host/` Node + `client/` 浏览器 | `host/`：DSH LLM 适配、强类型 `/tyloinfer` RPC 校验与权限检查；`client/`：嵌入 DSH 插槽的 7 个管理页面与不确定写复核态 | 独立 HTTP 推理服务、会话数据库（由 DSH 拥有）、桌面打包脚本 |
| `app/web/` | 浏览器 | Studio 路由与布局、HTTP/SSE/WS 客户端（`api/`）、前端状态管理（`stores/`）、Chat/Settings/Voice 等 Studio 专属页面、Electron preload 调用封装（`platform/`） | 后端业务实现、DSH 插件代码、Node 模块 |
| `app/desktop/` | Electron（Node 主进程 + Preload） | `BrowserWindow`、CSP、自定义协议、安全凭证存储、本地 Server/DSH 子进程拉起与存活校验、应用自动更新、桌面通用运行时辅助（`common/`）。沙箱脚本 `studio-preload.cjs` 仅加载 `electron`，独立执行且不依赖外部 CommonJS 导出对象 | HTTP 业务路由、模型推理逻辑、发行包构建脚本（归 `packaging/`） |

---

## 2. 依赖白名单与黑名单

### 2.1 单向依赖拓扑

```text
                    app/contracts/  (纯 TS：0 React / 0 DOM / 0 Node)
                    ▲      ▲      ▲
           ┌────────┘      │      └────────┐
           │               │               │
     [浏览器环境]      [Node 环境]     [Electron 环境]
       app/ui/       app/inference/     app/desktop/
       ▲     ▲         ▲        ▲      (studio / agent)
       │     │         │        │
    app/web/ │    app/server/   │
          app/plugins/client/  app/plugins/host/
```

### 2.2 精确目录依赖矩阵

| 源目录 | 允许导入（白名单） | 明确禁止（黑名单） |
| --- | --- | --- |
| `app/contracts/` | 纯 TS 标准库与纯算法依赖 | `app/ui/`、`app/inference/`、`app/server/`、`app/plugins/`、`app/web/`、`app/desktop/`、`packaging/`、`scripts/`、React、DOM、`node:*` |
| `app/ui/` | `app/contracts/`、React、浏览器安全 UI/样式/图标依赖 | `app/inference/`、`app/server/`、`app/plugins/`、`app/web/`、`app/desktop/`、`packaging/`、`scripts/`、`node:*`、Node 专属包 |
| `app/inference/` | `app/contracts/`、`node:*`、服务端/SQLite/ONNX/媒体依赖 | `app/ui/`、`app/server/`、`app/plugins/`、`app/web/`、`app/desktop/`、`packaging/`、`scripts/`、React、DOM |
| `app/server/` | `app/contracts/`、`app/inference/`、`node:*`、Fastify/WS 依赖 | `app/ui/`、`app/plugins/`、`app/web/`、`app/desktop/`、`packaging/`、React、DOM |
| `app/plugins/host/` | `app/contracts/`、`app/inference/`、`node:*`、DSH Host SDK | `app/ui/`、`app/server/`、`app/plugins/client/`、`app/web/`、`app/desktop/`、`packaging/`、React、DOM |
| `app/plugins/client/` | `app/contracts/`、`app/ui/`、React、DSH Client SDK | `react-dom`、`@radix-ui/*`、`app/inference/`、`app/server/`、`app/plugins/host/`、`app/web/`、`app/desktop/`、`packaging/`、`node:*` |
| `app/web/` | `app/contracts/`、`app/ui/`（`web/api/` 除外）、React、浏览器端依赖 | `app/inference/`、`app/server/`（运行时值与类型均改由 `app/contracts/` 提供）、`app/plugins/`、`app/desktop/`、`packaging/`、`node:*` |
| `app/desktop/` | `app/contracts/`、`app/inference/data-dir`（仅路径约定）、`electron`、`node:*` | `app/ui/`、`app/plugins/`、`app/web/`、`packaging/`、React、DOM |

---

## 3. 核心架构不变量

1. **运行环境物理隔离**：浏览器侧代码（`ui/`、`web/`、`plugins/client/`）与 Node 侧代码（`inference/`、`server/`、`plugins/host/`）之间**零跨环境运行时导入**；跨进程数据交换只能经由 `app/contracts/` 定义的强类型 HTTP / WebSocket / DSH RPC / Electron IPC 契约。
2. **单一契约源（SSOT）**：端口默认值、loopback 判定、后端 KV 精度与 QSA 支持矩阵、加载上下文上限、RPC/API payload schema 与错误码只在 `app/contracts/` 中定义一次，服务端校验与前端展示共同消费同一份定义。
3. **UI 与传输彻底解耦**：`app/ui/` 不感知调用发生在 Studio HTTP 还是 Agent DSH RPC；所有数据读取与写操作通过 `app/contracts/` 声明的纯服务接口由 `app/web/` 或 `app/plugins/client/` 注入。
4. **本地数据目录单写者**：Studio、Agent 与独立 Server 默认共享 `~/.tyloinfer/`（根下含 `server.sqlite`、`owner.sqlite`、`models/`、`media/`、`cache/`；桌面配置与更新分别位于 `studio/`、`agent/`、`dsh/`、`updates/`），由 `app/inference/` 持有 `owner.sqlite` 独占锁直至全部工作进程与下载任务彻底退出。
5. **零 `any` 与边界显式校验**：禁止在外部边界（HTTP body、DSH RPC payload、Electron IPC、Native Host NDJSON 帧）使用 `any` 或无校验强转；所有入站载荷必须在入口层完成 schema 校验并窄化为 `app/contracts/` 类型。

---

## 4. 子目录架构索引

| 子目录文档 | 覆盖内容 | 状态 |
| --- | --- | --- |
| [contracts/README.md](contracts/README.md) | 纯 TS 契约层：API/RPC/Desktop IPC DTO、单一领域规则常量、目录元数据与纯视图模型 | 已定稿 |
| [ui/README.md](ui/README.md) | 浏览器共享 UI 库：设计系统样式、基础原语、传输无关业务面板与注入接口契约 | 已定稿 |
| `inference/README.md` | Node 共享推理核心：`InferenceService`、资产与运行实例分离、预算规划、下载、媒体、语音与 NativeHost | 待编写 |
| [server/README.md](server/README.md) | TypeScript API 服务、鉴权、输入配额与持久化会话事务 | 已归位（待按新规范重修） |
| [plugins/README.md](plugins/README.md) | DSH 插件 `host/` 与 `client/` 边界、强类型 `/tyloinfer` RPC、不确定写复核与宿主隔离 | 已定稿 |
| [web/README.md](web/README.md) | Studio 前端架构：`app/`、`api/`、`features/`、`stores/`、`platform/`、`styles/` 与 `tests/`/`e2e/` 边界 | 已定稿 |
| `desktop/README.md` | Studio 与 Agent Electron 主进程、preload 桥、子进程监控与自动更新 | 待编写 |

---

## 5. 机器可校验门禁

| 门禁项 | 校验内容 | 执行入口 |
| --- | --- | --- |
| **A1. 分层与运行环境门禁** | 校验 §2.2 全部目录依赖黑白名单及浏览器侧零 `node:*` / 零 Node 专属包导入 | [lint/ts/layers.ts](../lint/README.md#4-typescript-静态检验体系lintts)（`make check ts`） |
| **A2. 严格类型与格式门禁** | `tsc --noEmit`、ESLint 严格规则（禁 `any`、禁悬空 Promise、强制 `consistent-type-imports`）、Prettier 校验 | `make check ts` |
| **A3. 分层与合约单测** | 覆盖 `contracts/` 纯规则、`ui/` 展示组件、`inference/`、`server/`、`plugins/`、`desktop/` 自动化测试 | `pnpm test` |
