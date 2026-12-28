# TyloInfer 架构设计总览

本文档是 TyloInfer 整套架构设计的顶层入口。

**`docs/architecture/` 按代码目录结构排布**：每层目录的 `README.md` 定义该层的职责边界、依赖规则、跨模块不变量与子目录索引；各子目录文档定义可落地的具体类型契约、状态机、资源所有权与验收门禁。

---

## 1. 阅读路径

| 目标 | 推荐路径 |
| --- | --- |
| **理解系统全貌** | 本页 §2–§4 → [csrc/README.md](csrc/README.md) → `app/README.md` |
| **原生引擎核心（Tensor / Ops / Memory / Weights / State / Scheduler / Generation）** | [csrc/README.md](csrc/README.md) → `csrc/engine/README.md` → 对应子目录 |
| **模型装配、算子与后端（CUDA / Metal / CPU / HIP / 优化包）** | `csrc/engine/README.md` → `csrc/engine/models/` → `csrc/engine/backends/` → `csrc/plugins/` |
| **常驻 Host、双通道 IPC 与请求协议** | `csrc/host/` → [csrc/transport/README.md](csrc/transport/README.md) → [csrc/engine/requests/README.md](csrc/engine/requests/README.md) |
| **Studio / Agent / Server API / 会话 / 下载 / 桌面端** | [app/README.md](app/README.md) → [app/contracts/README.md](app/contracts/README.md) / [app/ui/README.md](app/ui/README.md) / `app/inference/README.md` → 对应产品入口 |

---

## 2. 系统全景与进程拓扑

TyloInfer 提供两种本地产品入口（**Studio** 与 **Agent**）及独立的原生 CLI/HTTP 模式。Studio 的 TypeScript Server 与 Agent 的 DSH 插件共用同一套 `app/inference/` 推理服务层，Web 与插件前端共用 `app/ui/`，全端共用 `app/contracts/`；本地推理统一由常驻原生进程 `tyloi-host` 托管按模型隔离的 `tyloi-engine` 工作进程。

```mermaid
flowchart TB
    subgraph clients["用户与外部调用方"]
        studioWeb["Studio Web UI (app/web)"]
        apiClients["OpenAI / Anthropic / HTTP / WS 客户端"]
        agentClient["Agent 浏览器插件 Client (app/plugins/client)"]
    end

    subgraph desktop["桌面宿主 (Electron)"]
        studioDesktop["Studio Desktop (app/desktop/studio)"]
        agentDesktop["Agent Desktop (app/desktop/agent)"]
    end

    subgraph ts["TypeScript 服务与共享层 (Node.js)"]
        tsServer["TyloInfer Server (app/server)"]
        dshHost["DSH Host + TyloInfer Plugin Host (app/plugins/host)"]
        sharedInf["Shared InferenceService (app/inference)"]
        remoteNode["远端 TyloInfer Server 节点"]
    end

    subgraph native["原生进程层 (C++)"]
        nativeHost["tyloi-host (csrc/host): 常驻检查 / 预算 / 进程托管"]
        engineA["tyloi-engine 实例 A (csrc/engine)"]
        engineB["tyloi-engine 实例 B (csrc/engine)"]
        optPkg["可选优化包 DLL/SO (csrc/optimizations)"]
    end

    studioDesktop -.->|"拉起并监控"| tsServer
    studioWeb -->|"HTTP / SSE / WS"| tsServer
    apiClients -->|"HTTP / SSE / WS"| tsServer
    tsServer --> sharedInf

    agentDesktop -.->|"拉起 DSH"| dshHost
    agentClient -->|"DSH RPC (/tyloinfer)"| dshHost
    dshHost --> sharedInf

    sharedInf -->|"HTTPS (/api/models/:id/generate)"| remoteNode
    sharedInf <-->|"双通道本地 Socket / Pipe (Control + Inference)"| nativeHost
    nativeHost <-->|"双通道 IPC (Control + Inference)"| engineA
    nativeHost <-->|"双通道 IPC (Control + Inference)"| engineB
    engineA -.->|"版本化 C ABI 动态加载"| optPkg
```

### 运行单元与所有权边界

| 运行单元 | 所在目录 | 拥有 | 不拥有 |
| --- | --- | --- | --- |
| **Web / Plugin Client** | `app/web/`、`app/plugins/client/` | 页面交互、状态展示、客户端请求与不确定写操作的复核态 | 本地进程、模型文件、推理调度、持久化数据库 |
| **Desktop Launchers** | `app/desktop/{studio,agent}/` | Electron 窗口、preload 桥、子进程拉起与存活校验、应用更新 | HTTP 业务路由、推理协议、模型权重 |
| **TypeScript Server** | `app/server/` | 公开 HTTP/WS 路由（`/api`、`/v1`）、鉴权、持久化会话（`Session` / `Message` / 取消事务） | 本地模型计算、原生进程内部协议、GPU 内存分配 |
| **Plugin Host** | `app/plugins/host/` | DSH LLM 适配、`/tyloinfer` RPC 校验与权限边界、DSH 生命周期挂接 | 独立 HTTP 推理服务、会话数据库（由 DSH 拥有） |
| **Shared InferenceService** | `app/inference/` | 数据目录独占锁、SQLite 元数据、模型目录/运行实例/下载/媒体/语音、LoadPlanner 与预算估算、远端路由、`tyloi-host` 托管 | GPU 真实分配裁决、分词与模板执行、推理缓存文件内部格式、前端 UI |
| **Native Host (`tyloi-host`)** | `csrc/host/` | 零模型常驻运行、硬件采样、模型元数据检查/分析、跨实例预算账本与预留、`tyloi-engine` 拉起/监控/回收、双通道转发与状态快照聚合 | 模型权重常驻加载、逐 token 推理计算、产品数据库与下载 |
| **Native Engine (`tyloi-engine`)** | `csrc/engine/`、`csrc/transport/` | 权重加载与驻留缓存、设备上下文与执行器、KV/Recurrent/Prefix 状态、调度与连续批处理、分词/模板/采样/投机解码、算子与后端 kernel | 认证鉴权、模型下载、持久化对话历史、跨进程目录管理 |
| **Optimization Packages** | `csrc/plugins/`、`csrc/optimizations/` | 面向特定模型/硬件的可选数值 kernel 与规划器覆盖（独立动态库） | 内存分配器、Stream/Graph 生命周期、独立运行时管理器 |

---

## 3. 仓库顶层目录结构

仓库根目录即为统一的 **JS/TS 工作区根目录**（持有 `package.json`、`pnpm-lock.yaml`、`pnpm-workspace.yaml`、`tsconfig.json`、`eslint.config.mjs`、`.prettierrc.json`、`vite.config.ts`、`vitest.config.ts`、`playwright.config.ts` 及分层 lint 规则），使 `app/`、`packaging/` 与 `scripts/` 直接共享根依赖、类型检查与代码规范；全部 TS 业务代码收口于 `app/`，与原生代码目录 `csrc/` 形成对称结构：

```text
TyloInfer/
  package.json / pnpm-lock.yaml / pnpm-workspace.yaml
  tsconfig.json / eslint.config.mjs / .prettierrc.json / vite|vitest|playwright.config.ts
  app/               # 全部 TypeScript 产品代码（contracts / ui / inference / server / plugins / web / desktop）
  csrc/              # 全部原生 C++/CUDA/Metal/HIP 代码（cmake / engine / host / transport / apps / commands / plugins / optimizations / tools / tests）
  lint/              # 统一 TS / C++ 架构门禁与静态依赖检验系统（ts/ 分层规则 + cpp/ 依赖与头文件检验）
  packaging/         # 发行包构建脚本（归属根 TS 工作区）
  scripts/           # 工程与构建辅助脚本（归属根 TS 工作区）
  docs/              # 架构与使用文档
  tests/numerics/    # 独立离线数值验证套件
  bench/             # 性能基准
  Makefile
```

| 顶层目录 | 职责定位 | 构建/校验入口 |
| --- | --- | --- |
| `app/contracts/` | 纯 TS 契约与跨端单一真相源（API/RPC/IPC DTO、错误模型、KV/网络/内存纯规则、目录元数据与格式化） | `make check ts` |
| `app/ui/` | 浏览器共享 UI 库（视觉令牌、基础原语与传输无关业务面板，专供 `web/` 与 `plugins/client/` 复用） | `make check ts` / `pnpm test:studio` |
| `app/inference/` | Node.js 共享推理服务层（`InferenceService`、SQLite、模型管理、下载、媒体、语音与 `NativeHost`） | `make check ts` / `pnpm test:server` |
| `app/server/` | 独立 TypeScript API 服务、认证监听与持久化会话 | `make build server` / `pnpm test:server` |
| `app/plugins/` | DSH / DS Bot 插件（`host/` 与 `client/`） | `pnpm build:plugins` / `pnpm test:plugins` |
| `app/web/` | Studio 浏览器端单页应用 | `make build ui` / `pnpm test:studio` |
| `app/desktop/` | Studio 与 Agent 的 Electron 桌面启动器 | `pnpm test:electron` |
| `lint/` | 跨 TS / C++ 统一架构门禁（`lint/ts/` 分层与运行环境隔离、`lint/cpp/` 依赖矩阵、环检测、头文件泄漏与扇出预算检验） | `pnpm test:lint` / `make check` |
| `packaging/` | Studio / Agent 桌面端与便携发行包拼装脚本（直接使用根 TS 工作区依赖） | `make package studio\|agent` |
| `scripts/` | 工程构建与发布辅助脚本（直接使用根 TS 工作区依赖） | `make check ts` |
| `csrc/cmake/` | 原生构建脚本与未修改源码上游依赖的 `FetchContent` 拉取定义（不入仓第三方源码） | `make configure` |
| `csrc/engine/` | 原生推理核心库及各设备后端实现 | `make build engine` / `make test engine` |
| `csrc/host/` | 常驻原生宿主进程 `tyloi-host` | `make build engine`（默认目标 `tyloi-host`） |
| `csrc/transport/` | 私有 NDJSON stdio / HTTP 传输层与协议编解码（`protocol/`） | 随 `csrc/` 构建 |
| `csrc/apps/`、`csrc/commands/` | 可执行程序入口、CLI 参数解析与运行时装配 | 随 `csrc/` 构建 |
| `csrc/plugins/`、`csrc/optimizations/` | 版本化插件 C ABI 与可选模型优化包动态库 | `-DTYLOINFER_MODEL_OPTIMIZATIONS=...` |
| `csrc/tools/`、`csrc/tests/` | 独立原生离线工具与原生单元测试 | `make test engine` |
| `tests/numerics/` | 独立离线数值参考生成脚本、固定样本与比对报告（隔离 PyTorch 等外部框架） | 独立验证环境执行 |

> **源码归属原则**：未修改源码的外部 C++ 库全部通过 `csrc/cmake/` 在配置期拉取，源码不入仓；经过修改、裁剪或接口改造的代码直接归属于消费它的第一方模块目录，上游出处与许可证登记在根目录 `NOTICE` 与 `LICENSES/`，不设独立的 `dependencies/` / `components/` / `third_party/` 目录。

---

## 4. 全局依赖规则与跨系统不变量

### 4.1 TypeScript 层依赖矩阵

由 [lint/ts/](lint/README.md#4-typescript-静态检验体系lintts) 静态强制：

| 源目录 | 禁止导入 | 补充约束 |
| --- | --- | --- |
| `app/contracts/` | `ui`、`inference`、`server`、`plugins`、`web`、`desktop`、`packaging`、`scripts` | 纯 TS 环境无关（禁 React、DOM、`node:*`） |
| `app/ui/` | `inference`、`server`、`plugins`、`web`、`desktop`、`packaging`、`scripts` | 浏览器环境专属（禁 `node:*` 及传输实现） |
| `app/inference/` | `ui`、`server`、`plugins`、`web`、`desktop`、`packaging`、`scripts` | Node 环境专属（禁 React/DOM） |
| `app/server/` | `ui`、`plugins`、`web`、`desktop`、`packaging` | 仅可依赖 `contracts/`、`inference/` 与服务端依赖 |
| `app/desktop/` | `ui`、`plugins`、`web`、`packaging` | Electron 主进程/Preload，仅依赖 `contracts/` 与受控路径约定 |
| `app/web/` | `inference`、`server`、`plugins`、`desktop`、`packaging` | 仅依赖 `contracts/` 与 `ui/`（禁 `node:*`） |
| `app/plugins/` | `server`、`web`、`desktop`、`packaging` | `plugins/host/` 仅消费 `contracts/` + `inference/`；`plugins/client/` 仅消费 `contracts/` + `ui/`，两者严禁互导 |

### 4.2 原生 C++ 层依赖方向

```text
apps/ & commands/
    │
    ├──► host/ ──► transport/ ──► engine/
    │                                │
    │    ┌───────────────────────────┴───────────────────────────┐
    │    ▼                                                       ▼
    │  engine 核心层                                          engine/plugins/
    │  requests ─► scheduler ─► generation ─► models             │ (版本化 C ABI)
    │                              │            │                ▼
    │                              ▼            ▼          csrc/plugins/ ◄── optimizations/<pkg>
    │                            state        ops / weights
    │                              │            │
    │                              └─────┬──────┘
    │                                    ▼
    │                         tensor / memory / io
    │                                    │
    │                                    ▼
    └──────────────────────────► engine/backends/<device>/ (executor / ops / kernels / native)
```

详细目录级黑白名单、外部库隔离边界与头文件卫生规则见 [csrc/README.md](csrc/README.md)。

### 4.3 跨系统核心不变量

1. **数据目录单写者**：Studio、Agent 与独立 Server 默认共享 `~/.tyloinfer/`（包含 `server.sqlite`、`models/`、`media/`、`cache/` 等），通过 `owner.sqlite` 独占锁保证同一时间只有一个本地后端打开目录；仅在所有工作进程与下载任务彻底关闭后释放。
2. **内存与资源的三层裁决权**：
   - `app/inference/`（`LoadPlanner` / `KvBudget`）：基于探测事实做加载前估算与策略选择；缺失信息必须显式标记原因，不得用 `0` 冒充未知。
   - `tyloi-host`：维护本宿主托管实例的跨设备预留账本，在拉起 `tyloi-engine` 前原子校验并扣减预算。
   - `tyloi-engine` 与设备驱动：**最终权威**。引擎按实际分配结果与 `Budget` 准入显式失败，绝不静默降级精度或越界分配。
3. **双通道隔离与非阻塞取消**：`InferenceService ↔ tyloi-host` 与 `tyloi-host ↔ tyloi-engine` 两跳均使用独立的 **Control 通道**与 **Inference 通道**（Unix Domain Socket / Windows Named Pipe）。查询读后台快照、不阻塞 GPU；取消指令走控制通道，并解耦「取消受理（`result`）」「资源释放完成（`request.released`）」「流结束（`done`/`error`）」。
4. **唯一终态与异步寿命安全**：每个请求只发布一次终态；取消、失败、重载与关闭必须先排空（drain）全部在途 CPU/GPU 异步消费者，再释放存储或回收槽位。作用域退出不等于设备执行完成。
5. **概念身份严格隔离**：
   - `Model ID`（目录记录） ≠ `Instance ID`（单次加载实例，重载必换新 ID，阻断旧进程迟到帧）。
   - `Session`（Server 持久化对话） ≠ 引擎 `Session/Prefix Snapshot`（推理状态快照）。
   - `Download`（可断点续传的文件获取） ≠ 模型加载/配置/生成操作（恢复语义不同，不合并为通用 Job）。
6. **正确性与性能分离验收**：编译通过或模拟引擎通过均不等于硬件与数值验收；功能正确性、数值精度与性能指标分账验证。

---

## 5. 架构文档索引

### 5.1 原生侧（`docs/architecture/csrc/`）

| 文档路径 | 覆盖内容 | 状态 |
| --- | --- | --- |
| [csrc/README.md](csrc/README.md) | 原生整体分层、目录依赖黑白名单、外部拉取依赖与头文件卫生规则、构建/宏隔离、校验规范、离线数值验证与门禁 | 已定稿 |
| [csrc/host/README.md](csrc/host/README.md) | `tyloi-host` 进程模型、硬件采样、模型检查、预算账本、双通道代理与故障恢复 | 已归位（旧版待按新规范重修） |
| [csrc/transport/README.md](csrc/transport/README.md) | 私有 NDJSON stdio / HTTP 传输、统一 `protocol/` 契约、双通道取消握手、背压与退出顺序 | 已定稿 |
| `csrc/apps-and-commands.md` | 可执行入口、CLI 参数装配、standalone 与 managed 模式边界 | 待编写 |
| `csrc/plugins/README.md` | 版本化 C ABI、动态加载/生命周期、可选优化包（`qwen4` / `dflash2` 等）契约 | 待编写 |
| [csrc/engine/README.md](csrc/engine/README.md) | `Engine` 实例所有权、load/reload/shutdown 协议与引擎内部子目录依赖矩阵 | 已归位（旧版待按新规范重修） |
| [csrc/engine/runtime.md](csrc/engine/runtime.md) | 运行时细节合集（TQ、采样配置、Metal 投机/缓存、CUDA Jev、MiniCPM-o 4.5） | 已归位（待拆分到对应子目录） |
| [csrc/engine/tensor/README.md](csrc/engine/tensor/README.md) | 极薄 `types.h` ABI、`Tensor` 值与生命周期契约、纯编码层 `encoding/`（含 `ggml`/`gyro`/`tq`/`qsa`） | 已定稿 |
| [csrc/engine/requests/README.md](csrc/engine/requests/README.md) | 零重依赖公共契约（`chat.h`/`request.h`/`result.h`/`output.h`）、`text/`（分词/模板/PEG）与 `media/` 子系统 | 已定稿 |
| [csrc/engine/ops/README.md](csrc/engine/ops/README.md) | 公开数学算子契约（按 `tensor`/`linear`/`attention`/`decode` 聚堆）与后端单次分发 | 已定稿 |
| [csrc/engine/memory/README.md](csrc/engine/memory/README.md) | 精简 4 模块底座（`host`/`pool`/`parallel`/`policy`）与引擎顶层 `Budget` 协调边界 | 已定稿 |
| [csrc/engine/io/README.md](csrc/engine/io/README.md) | 精简 3 模块物理文件 IO（`path`/`reader`/`temp`）与并发范围读取生命周期 | 已定稿 |
| [csrc/engine/weights/README.md](csrc/engine/weights/README.md) | 静态权重与纯策略层（`layout`/`source`/`moe`/`tables` 聚堆，零设备运行时） | 已定稿 |
| `csrc/engine/scheduler/README.md` | 准入控制、队列、取消、背压、连续批处理编排、快照发布与终态清理 | 待编写 |
| `csrc/engine/generation/README.md` | prefill、decode、sampling、batch、MTP/DFlash2 投机解码与 decision | 待编写 |
| `csrc/engine/state/README.md` | `kv/`（含 QSA 策略与 RAM/SSD 分层）、`recurrent/`、`session/`（前缀存储与恢复事务） | 待编写 |
| `csrc/engine/models/README.md` | `source/`（ModelGraph）、`common/`、纯值 Config 规则、家族组合/变体装配、Vision 与 Duplex | 待编写 |
| [csrc/engine/backends/README.md](csrc/engine/backends/README.md) | 后端统一 4 层骨架（禁设 `weights`/`models`）、`Executor` 统一拥有 `Residency`/`Graph` 与跨后端零横向依赖 | 已定稿 |
| [csrc/engine/backends/cuda/README.md](csrc/engine/backends/cuda/README.md) | CUDA Executor、CUDA Graph、QSA/Raw KV、Prefill 借用、MoE 驻留交换、连续批处理与分配器 | 已归位（旧版待按新规范重修） |
| `csrc/engine/backends/metal/` | MLX Executor、异步生成管线、TQ/NAX 与 GGUF 算子、MFE/NINT 内存计量、缓存与投机解码 | 待编写 |
| `csrc/engine/backends/cpu/` | CPU Executor、编码权重与异构 MoE 协同算子 | 待编写 |
| `csrc/engine/backends/hip/` | HIP 后端契约与能力边界 | 待编写 |

### 5.2 TypeScript 应用、工程门禁与交付侧（`app/`、`lint/`、`packaging/`）

| 文档路径 | 覆盖内容 | 状态 |
| --- | --- | --- |
| [lint/README.md](lint/README.md) | 统一 TS/C++ 静态检验系统：TS 分层与运行环境隔离、C++ 依赖矩阵/SCC 环检测/头文件传递泄漏/卫生/CMake 哈希/扇出预算 | 已定稿 |
| [app/README.md](app/README.md) | TS 业务目录总览、7 目录分层矩阵、运行环境隔离、共享数据目录与门禁 | 已定稿 |
| [app/contracts/README.md](app/contracts/README.md) | 跨端纯 TS 契约层：API/RPC/IPC DTO、单一领域规则（KV/网络/内存）、目录元数据与注入服务接口 | 已定稿 |
| [app/ui/README.md](app/ui/README.md) | 浏览器共享 UI 库：视觉令牌、统一基础原语、传输无关共享业务面板与样式隔离 | 已定稿 |
| `app/inference/README.md` | Node 共享推理核心：`InferenceService`、资产与运行态边界、`LoadPlanner`/`KvBudget`、`Downloads`、`Media`、`Voice`、`db/`、远端节点与 `NativeHost` | 待编写 |
| [app/server/README.md](app/server/README.md) | `api/`（HTTP/WS/OpenAI/Anthropic/Auth/输入预算）与 `sessions/`（持久化会话、取消与回滚事务） | 已归位（旧版待按新规范重修） |
| [app/plugins/README.md](app/plugins/README.md) | DSH / DS Bot 插件 `host/`（LLM 适配、强类型 RPC、循环提醒与权限边界）与 `client/`（7 个管理页面、`app/ui/` 收敛、不确定写复核与宿主隔离） | 已定稿 |
| [app/web/README.md](app/web/README.md) | Studio 单页应用架构：`app/`、`api/`（`contracts/services.ts` 适配）、共享管理页与专属功能切分、`stores/`、`platform/`、错误/取消语义与 `tests/`/`e2e/` 边界 | 已定稿 |
| `app/desktop/README.md` | `studio/` 与 `agent/` Electron 启动器、进程存活校验、preload 与更新机制 | 待编写 |
| `packaging/README.md` | 桌面版/便携版/插件包/优化包的构建拼装与平台运行时依赖布局 | 待编写 |

---

## 6. 架构文档编写规范

1. **只定义“是什么”，不写“怎么做”**：架构文档只描述目标结构、职责边界、依赖规则、类型/协议契约、不变量与验收门禁；分期重构步骤、临时过渡方案与代码迁移记录不写进架构文档。
2. **单一事实来源**：一项契约只在其 owner 目录下定义一次；其他文档通过链接引用，不重复抄写规则。
3. **目录 `README.md` 固定骨架**：
   - 职责边界（拥有 / 不拥有）
   - 目录内文件布局与各文件职责
   - 依赖白名单与黑名单（目录级 + 关键头文件级）
   - 对外契约、核心数据结构与所有权/生命周期
   - 状态机、并发/异步排空与错误边界（如适用）
   - 机器可校验门禁
4. **面向可判定约束编写**：用明确的依赖矩阵、类型边界、行/扇出预算和状态转移条件替代模糊散文，使人与 Agent 对同一份文档不存在二义性理解。
