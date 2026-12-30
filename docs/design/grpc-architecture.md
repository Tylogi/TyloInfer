# TyloInfer gRPC 通信、进程入口与配置治理目标架构设计（Phase 0 定稿）

> **文档定位**：本文档沉淀 `app/*` 与 `csrc/host`、`csrc/engine` 之间的全量 gRPC 通信、进程拓扑、生命周期、`.proto` 契约，以及**零业务 CLI / 零测试环境变量**的入口治理规范；与引擎内部目标架构 `engine-architecture.md` 在 `protocol/` 与 `engine.* / plan.*` 接缝处无缝对接，暂与现有中间态文档 [docs/architecture/](../architecture/README.md) 隔离存放。

---

## 1. 第一原则：纯 gRPC，零手写传输层

旧通信链路复杂度失控的根因在于**用进程标准流模拟 RPC、用 CLI/环境变量模拟配置对象**：

1. **三轨配置割裂**：模型加载参数被拆散在 CLI flag、TS 侧注入的 ~25 个环境变量与加载后的状态探针之间，无法单点校验与复现；
2. **`stdio` 劫持脆弱**：通过 `dup2` 劫持 `fd 0/1` 跑手搓 NDJSON 帧，与三方库 stdout 日志冲突、取消语义靠 `stdin` 轮询、`std::_Exit(0)` 强退导致显存/句柄状态不可控；
3. **规划逻辑双写**：重构前，TS 和 C++ 分别计算显存、KV 精度、QSA 与上下文预算，两套规则容易产生偏差；
4. **大载荷与流控缺失**：图像/音频通过 JSON Base64 膨胀传输或落盘中转临时文件，大帧易造成单管道队头阻塞。

新架构确立六条原则。

- **100% 直接调用 gRPC 生成接口**：零手写 Socket 读写、零帧边界解析、零手动心跳/重连循环、零 `stdin/stdout` 流劫持；序列化、背压、超时、流取消全交由 gRPC 负责；
- **单一契约真相源（`protocol/*.proto`）**：TS 侧通过 `ts-proto`、C++ 侧通过 `protoc` 从同一套 `.proto` 生成强类型契约，彻底消灭手工同步的类型与规则；
- **唯一配置对象 `LoadSpec`**：模型加载、多卡切分、KV/QSA、Draft/MTP、配对决策模型等一切参数全部收敛为结构化 Protobuf `LoadSpec`；
- **零业务 CLI、零测试环境变量**：彻底废除产品级与常驻开发级 C++ CLI（全仓 C++ 产品产物只留 `tyloi-host` 与 `tyloi-engine` 两个极简引导进程），彻底清空散落于引擎的测试/验证类 `TYLOINFER_*` 环境变量，验证一律改走测试代码显式传参或 gRPC；
- **纯 CPU 规划权收口 C++**：显存、KV 曲线、QSA 与上下文可行性规划由 `csrc/engine/plan.*` 唯一裁定，由 `tyloi-host` 通过 gRPC 暴露，TS 侧只消费结果；
- **头文件零污染**：只有 `csrc/transport/rpc/` 和独立进程入口 `csrc/engine/worker/` 可以包含 gRPC、Protobuf、Abseil 或生成的头文件。`mfq-engine` 核心库不依赖这些库。

---

## 2. 统一词汇表

| 术语 | 唯一语义 | 明确不指代 |
| --- | --- | --- |
| **`Host`（`tyloi-host`）** | 单机常驻推理控制守护进程：对外提供 gRPC 控制与推理服务，对内管理 Worker 进程与跨实例硬件资源账本 | HTTP 网关或单个模型计算进程 |
| **`Worker`（`tyloi-engine`）** | 由 `Host` 拉起的隔离计算子进程，承载单个 `Instance`（或协同 `ExecutionGroup`）的 GPU/CPU 推理，仅暴露内部 gRPC | 面向终端用户的命令行工具 |
| **`Instance`** | `Host` 中可独立加载、重载、卸载与路由的逻辑模型运行实例，由全局唯一 `instance_id` 标识 | 单个底层权重文件 |
| **`ExecutionGroup`** | 同进程内共享显存/调度的协同模型集合（如主模型 + DFlash2 Draft，或主模型 + 配对 Jev/D1 决策模型） | 跨机器分布式集群 |
| **`LoadSpec` / `EffectiveLoadSpec`** | `LoadSpec` 为调用方期望加载配置（全量 `optional`）；`EffectiveLoadSpec` 为引擎补齐默认/自动降级后的实际生效快照及调整原因 | 命令行参数字符串 |
| **`Channel`** | gRPC 客户端底层连接对象。本文的“控制/推理双 Channel”指使用 gRPC 官方参数创建两条独立底层连接，而非自定义多路复用协议 | 手写 Socket 管道 |
| **`Lease`** | 父子进程间用于生命周期绑定的长连接 gRPC 双向/服务端流，断流即表明持有方已死亡 | 手动轮询的 `stdin` EOF 线程 |

---

## 3. 三层进程拓扑与职责矩阵

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 上层接入（纯 gRPC Client）                                               │
│  · TS Server（HTTP/SSE/WS /v1/* /api/* · Auth · SQLite · Hub · 文档提取）│
│  · DSH Agent（Node/Cordis 插件宿主，直连 Host，按需开 HTTP 网关）        │
└──────────────────┬───────────────────────────────────┬──────────────────┘
                   │ ControlChannel                    │ InferenceChannel
                   │ (HostControlService)              │ (HostInferenceService)
                   ▼                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 中层控制面：tyloi-host（常驻单机控制守护进程，零 GPU 上下文）            │
│  · 硬件探测 · 模型 Inspect · 纯 CPU Plan（直调 csrc/engine/plan.*）      │
│  · 跨实例逐设备 VRAM / RAM 原子预留账本 · Worker 生命周期与隔离监督       │
│  · 推理请求两跳路由（零重拼装转发）· 静动分离遥测推送                    │
└──────────────────┬───────────────────────────────────┬──────────────────┘
                   │ WorkerControlService              │ WorkerInferenceService
                   │ (per-worker ControlChannel)       │ (per-worker InferenceChannel)
                   ▼                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 底层计算面：tyloi-engine × N（隔离计算 Worker，按 Instance / 协同组拉起）│
│  · 仅通过 Initialize(LoadSpec) 接收配置，零业务 CLI flag / 零业务 env    │
│  · 独占 CUDA / Metal / HIP 上下文 · 崩溃/OOM 严格隔离在单进程内          │
│  · 直调 csrc/engine/engine.*（与 engine-architecture.md L0–L4 对接）    │
└─────────────────────────────────────────────────────────────────────────┘
```

### 职责边界矩阵

| 职责 | 上层（TS Server / Agent） | `tyloi-host`（C++） | `tyloi-engine`（C++） |
| --- | :---: | :---: | :---: |
| 公网/局域网 HTTP/SSE/WS（OpenAI / Anthropic / Studio API） | **唯一负责** | 不涉及 | 不涉及 |
| 鉴权、SQLite 会话/历史、模型下载/Hub、PDF/DOCX 提取、远程节点转发 | **唯一负责** | 不涉及 | 不涉及 |
| 硬件拓扑、显存实时采样、模型结构 Inspect | 消费 RPC | **唯一负责** | 不涉及 |
| 显存/KV/QSA/最大上下文可行性规划（`PlanModel`） | 消费 RPC | **唯一负责**（调 `plan.*`） | 不涉及 |
| 跨实例逐卡显存原子预留与准入仲裁 | 不涉及 | **唯一负责** | 上报实际占用 |
| 多模型崩溃隔离与 Worker 拉起/回收 | 不涉及 | **唯一负责** | 接收 `Shutdown` 排空退出 |
| 模型权重加载、KV/Prefix Cache、推理、决策、全双工语音、Mel 计算 | 发起 RPC | 路由与取消级联 | **唯一负责** |

> **关键收益**：`tyloi-host` 自身**绝不初始化 CUDA / HIP / Metal 计算上下文**，常驻内存占用极低（仅几十 MB），且不受任何单模型驱动异常或 OOM 拖累。

---

## 4. 纯 gRPC 传输层、安全接入与零 `stdio` 生命周期

### 4.1 跨平台本地端点与安全鉴权

由于 gRPC C++ 与 `@grpc/grpc-js` 均不原生支持 Windows Named Pipe，本机传输按平台采用最标准、零 hack 的端点机制：

| 平台 | 监听地址 | 安全隔离方式 |
| --- | --- | --- |
| **Linux / macOS** | Unix Domain Socket：<br/>`unix://<run_dir>/host.sock`<br/>`unix://<run_dir>/worker-<instance_id>.sock` | 文件权限 `0600`（父目录 `0700`），OS 内核级同用户隔离；绕过 TCP 协议栈 |
| **Windows** | 回环动态端口：`127.0.0.1:0`（OS 自动分配空闲端口） | 服务端启动时用 CSPRNG 生成一次性 **256-bit Bearer Token**，所有 RPC 经 gRPC `ServerInterceptor` 校验 `authorization: Bearer <token>` Metadata，缺失或错误直接返回 `UNAUTHENTICATED` |

### 4.2 零 `stdout` 握手的进程引导与发现

彻底取消解析子进程 `stdout` 第一行 JSON 的脆弱做法，`stdout` 与 `stderr` 100% 回归纯净控制台/文件日志：

1. **Linux / macOS（`Host ↔ Worker` 与 `App ↔ Host`）**：
   - 启动方预先决定唯一 UDS 路径并传入 `--listen unix://<path>`（启动前清理残留死 socket）；
   - 拉起进程后**直接创建 gRPC Client 并对首条 RPC 设置 `waitForReady: true` 与 Deadline**——gRPC 底层自动完成连接重试与就绪等待，无需任何 `stdout` 信标。
2. **Windows（以及跨客户端发现已运行 `Host`）**：
   - 服务端监听绑定完成后，将 `{"endpoint":"127.0.0.1:<port>","token":"<hex>","pid":<pid>,"protocol_version":1}` 通过**临时文件 + 原子重命名**写入 `<run_dir>/host.endpoint.json`（或 `worker-<id>.endpoint.json`，ACL 仅限当前用户）；
   - 父进程读取该发现文件即可直连；进程正常退出时清理文件，异常残留文件在下次启动通过 PID + 探活自动覆盖。

### 4.3 零 `stdin` 轮询的防孤儿与确定性退出

彻底取消“开独立线程阻塞读 `stdin` 等 EOF”及 `kill(pid, 0)` 轮询：

1. **gRPC 租约流（跨平台主机制）**：
   - `Host` 连上 `Worker` 后立即打开一条长驻 RPC：`WorkerControlService.AttachLease(stream LeasePing) returns (stream LeasePong)`。首条消息确认租约，后续由 gRPC 维持流和检测断链，不安排应用层定时心跳。
   - 一旦 `Host` 崩溃或被 `SIGKILL`，OS 内核**立即关闭全部 Socket FD**，`Worker` 侧 gRPC 服务端瞬间收到 `OnCancel` 回调，立即触发**优雅排空退出**（停止接收新请求 → 等待当前 GPU kernel/stream 同步完成 → 释放显存 → 进程返回 0）。
   - 对于由桌面端（Studio / Agent）托管启动的 `tyloi-host`（非独立后台模式），同理通过 `HostControlService.AttachOwnerLease` 绑定父进程生命周期。
2. **操作系统内核硬兜底（双保险，零 IO 线程）**：
   - **Windows**：父进程在 `CreateProcess` 时将子进程加入 `Job Object`（`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`），父进程异常死亡时内核原子清理整棵子进程树；
   - **Linux**：子进程启动早期调用 `prctl(PR_SET_PDEATHSIG, SIGTERM)`，父进程意外退出时收到 `SIGTERM` 走同一优雅排空路径。
3. **废除 `std::_Exit(0)`**：Worker 收到 `Shutdown` RPC 或 Lease 断裂后，必须在确认 GPU Stream 排空、临时映射与文件锁关闭后再正常退出；仅在超过强杀宽限期（如 10 秒）后才由父进程发 `SIGKILL` / `TerminateProcess`。

### 4.4 控制面 / 推理面双 Channel 隔离（仅一行 gRPC 配置）

业务层不自建任何连接池或通道抽象，仅在初始化 gRPC Client 时通过官方参数将控制服务与推理服务分离到两条独立的 HTTP/2 底层连接，避免数十 MB 的图像/音频/视频帧打满内核 Socket 发送缓冲区时阻塞 `UnloadInstance`、`UpdateMemoryBudget` 与 `WatchTelemetry`：

- **TypeScript（`@grpc/grpc-js`）**：创建 `HostControlServiceClient` 与 `HostInferenceServiceClient` 时传入 `{'grpc.use_local_subchannel_pool': 1}`；
- **C++（`gRPC C++`）**：创建 `WorkerControlService` 与 `WorkerInferenceService` Stub 时通过 `grpc::ChannelArguments::SetInt(GRPC_ARG_USE_LOCAL_SUBCHANNEL_POOL, 1)` 独立建连。

### 4.5 大载荷与原生二进制传输策略

- **消灭 Base64 与磁盘临时文件**：图片编码字节、PCM 音频、Mel 频谱等全部采用 Protobuf 原生 `bytes` 字段直传（彻底移除原 `token2wav` 音频写盘中转）；
- **消息上限**：所有 Channel 统一将 `grpc.max_receive_message_length` 与 `grpc.max_send_message_length` 设为 **64 MiB**（覆盖高分图片、长上下文 Prompt 与单次语音帧）；
- **超大载荷（多帧高清视频预处理张量）**：采用 `PrepareMedia` Client-Streaming 分块上传至 `Host` / `Worker`，客户端结束发送即表示上传完成，服务端返回逻辑 `media_handle` 供后续 `Generate` 引用；同机后续可按需在 `PrepareMediaChunk` 中透明增加 `oneof { bytes data; ShmSlice shm; }`，不破坏上层 RPC 语义。

---

## 5. 单一契约真相源（`protocol/*.proto`）

### 5.1 文件组织与演进规范

`protocol/` 下的六个 proto3 文件统一使用 `package tyloi;`。文件名和包名均不带版本号。C++ 的生成类型位于 `tyloi`，转换时用 `tyloi::engine::ChatInput`、`tyloi::media::PlanResult` 等限定名区分引擎内部类型。HTTP 的 `/v1/*` 路由不受影响。

- `common.proto` 不导入其他文件。`spec.proto` 和 `inference.proto` 只依赖 common，`plan.proto` 依赖 common 和 spec。`host.proto` 与 `worker.proto` 只导入这四个文件，彼此独立。
- 以下六段代码逐字对应契约文件，补齐了控制面 RPC 原先引用但未定义的 26 个消息及其辅助类型。先改 `.proto`，再同步对应段落并运行 `pnpm run proto:gen`。已发布的字段号不得复用。
- `protocol/buf.yaml` 启用 STANDARD 和 FILE 破坏性变更检查。扁平目录和无版本包名需要排除 `PACKAGE_DIRECTORY_MATCH` 与 `PACKAGE_VERSION_SUFFIX`。Host 和 Worker 直接复用请求及响应体，因此排除 `RPC_REQUEST_STANDARD_NAME`、`RPC_RESPONSE_STANDARD_NAME` 和 `RPC_REQUEST_RESPONSE_UNIQUE`。同目录同包规则继续生效。
- `LoadSpec` 及其子配置、`SamplingParams` 的可缺省标量均使用 `optional`。缺失时由引擎选择默认值，显式传入的 `0`、`false` 或空字符串保持原样。TS 将 int64 和 uint64 映射为 `bigint`。
- RPC 失败时以 gRPC Status 为准，trailing metadata 中的 `tyloi-error-bin` 携带序列化的 `ErrorDetail`。例如规划缺少加载配置时返回 `INVALID_ARGUMENT` 和 `ERROR_CODE_INVALID_SPEC`，并在 `metadata.field_path` 中标明字段。流中的错误事件用于报告业务状态。请求级取消使用 gRPC 原生取消，`ManageSession` 的取消操作只作用于会话。

### 5.2 `common.proto` 设备、错误、租约与共享控制消息

租约流使用 `LeasePing` 和 `LeasePong`。预算以字节为单位，缺省的更新字段维持原值。

```protobuf
syntax = "proto3";

package tyloi;

enum BackendKind {
  BACKEND_KIND_UNSPECIFIED = 0;
  BACKEND_KIND_CPU = 1;
  BACKEND_KIND_CUDA = 2;
  BACKEND_KIND_METAL = 3;
  BACKEND_KIND_HIP = 4;
}

message DeviceId {
  optional BackendKind backend = 1;
  optional int32 index = 2;
  optional string uuid = 3;
}

enum ErrorCode {
  ERROR_CODE_UNSPECIFIED = 0;
  ERROR_CODE_INVALID_SPEC = 1;
  ERROR_CODE_MODEL_NOT_FOUND = 2;
  ERROR_CODE_MODEL_UNSUPPORTED = 3;
  ERROR_CODE_VRAM_INSUFFICIENT = 4;
  ERROR_CODE_RAM_INSUFFICIENT = 5;
  ERROR_CODE_CONTEXT_EXCEEDED = 6;
  ERROR_CODE_PREFIX_CACHE_MISS = 7;
  ERROR_CODE_INSTANCE_NOT_FOUND = 8;
  ERROR_CODE_INSTANCE_BUSY = 9;
  ERROR_CODE_WORKER_CRASHED = 10;
  ERROR_CODE_CANCELLED = 11;
}

message ErrorDetail {
  ErrorCode code = 1;
  string message = 2;
  map<string, string> metadata = 3;
}

message AdjustmentReason {
  string field_path = 1;
  string requested = 2;
  string effective = 3;
  string reason = 4;
}

message LeasePing {
  int64 sequence = 1;
  int64 sent_at_unix_ms = 2;
}

message LeasePong {
  int64 sequence = 1;
  int64 acknowledged_at_unix_ms = 2;
}

message LoadProgress {
  int32 completed = 1;
  int32 total = 2;
  string stage = 3;
  string message = 4;
}

message LogLine {
  string level = 1;
  string message = 2;
  int64 emitted_at_unix_ms = 3;
}

message UpdateMemoryBudgetRequest {
  string instance_id = 1;
  optional uint64 gpu_budget_bytes = 2;
  optional uint64 ram_budget_bytes = 3;
  optional uint64 resident_budget_bytes = 4;
}

message MemoryBudgetResponse {
  string instance_id = 1;
  uint64 gpu_budget_bytes = 2;
  uint64 ram_budget_bytes = 3;
  uint64 resident_budget_bytes = 4;
}

enum CacheOperation {
  CACHE_OPERATION_UNSPECIFIED = 0;
  CACHE_OPERATION_CLEAR = 1;
  CACHE_OPERATION_TRIM = 2;
  CACHE_OPERATION_REFRESH = 3;
  CACHE_OPERATION_SET_BUDGET = 4;
}

message ManageCacheRequest {
  string instance_id = 1;
  CacheOperation operation = 2;
  optional uint64 budget_bytes = 3;
  optional uint64 ram_budget_bytes = 4;
  optional uint64 disk_budget_bytes = 5;
}

message ManageCacheResponse {
  string instance_id = 1;
  uint64 affected_bytes = 2;
  uint64 remaining_bytes = 3;
}

enum SessionOperation {
  SESSION_OPERATION_UNSPECIFIED = 0;
  SESSION_OPERATION_FORK = 1;
  SESSION_OPERATION_CLOSE = 2;
  SESSION_OPERATION_CANCEL = 3;
}

message ManageSessionRequest {
  string instance_id = 1;
  string session_id = 2;
  SessionOperation operation = 3;
  optional string parent_session_id = 4;
}

message ManageSessionResponse {
  string instance_id = 1;
  string session_id = 2;
  string state = 3;
}

message WatchTelemetryRequest {
  repeated string instance_ids = 1;
  optional int32 interval_ms = 2;
}

message DynamicMetrics {
  int64 sampled_at_unix_ms = 1;
  repeated DeviceMetrics devices = 2;
  repeated InstanceMetrics instances = 3;
}

message DeviceMetrics {
  DeviceId device = 1;
  uint64 used_vram_bytes = 2;
  uint64 kv_cache_bytes = 3;
  uint64 prefix_cache_bytes = 4;
  double utilization_percent = 5;
}

message InstanceMetrics {
  string instance_id = 1;
  int32 active_requests = 2;
  double tokens_per_second = 3;
  uint64 kv_cache_bytes = 4;
  uint64 prefix_cache_bytes = 5;
}

message WorkerTelemetryRequest {
  optional bool include_static = 1;
}

message ShutdownRequest {
  optional int32 grace_ms = 1;
}

message ShutdownResponse {
  bool drained = 1;
}
```

### 5.3 `spec.proto` 加载配置与实例生命周期

加载成功后，`LoadEvent.ready.effective_load_spec` 同时提供原始请求、生效配置和调整原因。多卡比例与设备顺序对齐，显存预算以字节为单位。

```protobuf
syntax = "proto3";

package tyloi;

import "common.proto";

message ModelSourceSpec {
  optional string model_path = 1;
  repeated string companion_paths = 2;
  optional string tokenizer_path = 3;
  repeated string plugin_paths = 4;
  optional string config_path = 5;
}

message PlacementSpec {
  repeated DeviceId devices = 1;
  repeated double split_ratios = 2;
  optional bool tensor_parallel = 3;
  optional bool expert_parallel = 4;
  optional int32 n_gpu_layers = 5;
  repeated string cpu_offload_layers = 6;
  optional int32 cpu_threads = 7;
  optional uint64 moe_gpu_cache_bytes = 8;
  optional string moe_cache_profile = 9;
  optional bool ssd_streaming = 10;
  optional bool stream_layer_weights = 11;
  optional uint64 moe_host_cache_bytes = 12;
}

message ContextSpec {
  optional int32 max_tokens = 1;
  optional bool enable_yarn = 2;
  optional double yarn_factor = 3;
  optional int32 yarn_original_max_tokens = 4;
  optional bool automatic = 5;
  optional int32 max_context_size = 6;
}

enum KvPrecisionMode {
  KV_PRECISION_MODE_UNSPECIFIED = 0;
  KV_PRECISION_MODE_AUTO = 1;
  KV_PRECISION_MODE_FP16 = 2;
  KV_PRECISION_MODE_INT8 = 3;
  KV_PRECISION_MODE_TURBOQUANT = 4;
}

enum KvPlacementMode {
  KV_PLACEMENT_MODE_UNSPECIFIED = 0;
  KV_PLACEMENT_MODE_AUTO = 1;
  KV_PLACEMENT_MODE_VRAM = 2;
  KV_PLACEMENT_MODE_RAM = 3;
  KV_PLACEMENT_MODE_AUTO_SSD = 4;
}

enum QsaMode {
  QSA_MODE_UNSPECIFIED = 0;
  QSA_MODE_AUTOMATIC = 1;
  QSA_MODE_LEGACY = 2;
  QSA_MODE_FP16 = 3;
  QSA_MODE_AFFINE8 = 4;
  QSA_MODE_TQ4 = 5;
  QSA_MODE_ADAPTIVE = 6;
}

enum KvAllocationMode {
  KV_ALLOCATION_MODE_UNSPECIFIED = 0;
  KV_ALLOCATION_MODE_DYNAMIC = 1;
  KV_ALLOCATION_MODE_PREALLOCATED = 2;
  KV_ALLOCATION_MODE_SAFE = 3;
  KV_ALLOCATION_MODE_STREAMING = 4;
}

message KvCacheSpec {
  optional KvPrecisionMode precision = 1;
  optional double key_bits = 2;
  optional double value_bits = 3;
  optional KvPlacementMode placement = 4;
  optional bool preallocate = 5;
  optional uint64 gpu_budget_bytes = 6;
  optional uint64 ram_budget_bytes = 7;
  optional QsaMode qsa_mode = 8;
  optional string qsa_ssd_directory = 9;
  optional KvAllocationMode allocation = 10;
  optional bool vram_preallocated = 11;
  optional uint64 qsa_gpu_budget_bytes = 12;
  optional uint64 qsa_ram_budget_bytes = 13;
}

message PrefixCacheSpec {
  optional bool enabled = 1;
  optional string directory = 2;
  optional uint64 block_tokens = 3;
  optional uint64 hot_bytes = 4;
  optional uint64 ram_bytes = 5;
  optional uint64 disk_bytes = 6;
}

message BatchingSpec {
  optional int32 max_concurrent_requests = 1;
  optional int64 prefill_chunk_tokens = 2;
  optional bool cuda_graph = 3;
  optional bool packed_prefill = 4;
  optional uint64 resident_budget_bytes = 5;
  optional bool online_budget = 6;
  optional uint32 reserve_percent = 7;
  optional uint64 workspace_bytes = 8;
}

message SpeculativeSpec {
  optional bool enable_mtp = 1;
  optional int32 mtp_max_draft_tokens = 2;
  optional ModelSourceSpec draft_model = 3;
}

message PairedDecisionSpec {
  optional ModelSourceSpec source = 1;
  optional ContextSpec context = 2;
  optional bool full_vram = 3;
  optional int32 priority = 4;
}

message LoadSpec {
  optional string instance_id = 1;
  optional ModelSourceSpec source = 2;
  optional PlacementSpec placement = 3;
  optional ContextSpec context = 4;
  optional KvCacheSpec kv = 5;
  optional PrefixCacheSpec prefix_cache = 6;
  optional BatchingSpec batching = 7;
  optional SpeculativeSpec speculative = 8;
  optional PairedDecisionSpec paired_decision = 9;
  optional bool deterministic = 10;
  map<string, string> labels = 11;
}

message EffectiveLoadSpec {
  LoadSpec requested = 1;
  LoadSpec effective = 2;
  repeated AdjustmentReason adjustments = 3;
}

message RuntimeCapabilities {
  string family = 1;
  bool text = 2;
  bool image_input = 3;
  bool video_input = 4;
  bool audio_input = 5;
  bool audio_output = 6;
  bool full_duplex = 7;
  bool mtp = 8;
  string source = 9;
  bool interleaved_vision = 10;
  string media_processor = 11;
}

message RuntimeInfo {
  string model_type = 1;
  int64 max_context = 2;
  uint32 max_requests = 3;
  int32 vocab_size = 4;
  RuntimeCapabilities capabilities = 5;
  RuntimeCapabilities decision_capabilities = 6;
  bool thinking = 7;
  repeated string reasoning_effort_values = 8;
  bool mtp_available = 9;
  bool duplex = 10;
  bool probability = 11;
  map<string, double> metrics = 12;
}

message InstanceSnapshot {
  string instance_id = 1;
  string state = 2;
  string model_path = 3;
  int64 loaded_at_unix_ms = 4;
  uint64 reserved_vram_bytes = 5;
  uint64 reserved_ram_bytes = 6;
  EffectiveLoadSpec effective_load_spec = 7;
  RuntimeInfo runtime = 8;
}

message LoadEvent {
  oneof event {
    LoadProgress progress = 1;
    LogLine log = 2;
    InstanceSnapshot ready = 3;
    ErrorDetail error = 4;
  }
}

message ListInstancesRequest {
  optional string page_token = 1;
  optional int32 page_size = 2;
}

message ListInstancesResponse {
  repeated InstanceSnapshot instances = 1;
  string next_page_token = 2;
}

message UnloadInstanceRequest {
  string instance_id = 1;
  optional int32 grace_ms = 2;
}

message UnloadInstanceResponse {
  InstanceSnapshot instance = 1;
}
```

### 5.4 `plan.proto` 硬件、模型检查与纯 CPU 规划

`GetHardware` 返回的 `backend`、`plugin_abi` 和 `cuda_runtime_major` 等字段替代 `--runtime-info-json`。`DecodeTokens` 用模型路径定位分词器，无需先加载实例。遥测首帧传输静态快照，后续传输动态指标或错误事件。

```protobuf
syntax = "proto3";

package tyloi;

import "common.proto";
import "spec.proto";

message DeviceInfo {
  DeviceId id = 1;
  string name = 2;
  string architecture = 3;
  uint64 total_vram_bytes = 4;
  optional uint64 free_vram_bytes = 5;
  uint64 reserved_by_host_bytes = 6;
  double utilization_percent = 7;
  optional double temperature_celsius = 8;
  bool unified_memory = 9;
}

message HardwareSnapshot {
  string os = 1;
  string cpu_model = 2;
  int32 cpu_physical_cores = 3;
  int32 cpu_logical_cores = 4;
  uint64 total_ram_bytes = 5;
  optional uint64 available_ram_bytes = 6;
  repeated DeviceInfo devices = 7;
  int64 sampled_at_unix_ms = 8;
  string backend = 9;
  uint32 plugin_abi = 10;
  int32 cuda_runtime_major = 11;
  int32 cuda_runtime_minor = 12;
  string driver_version = 13;
  string metal_feature_set = 14;
  string hip_runtime_version = 15;
  optional uint64 commit_limit_bytes = 16;
  optional uint64 commit_available_bytes = 17;
  optional uint64 cuda_managed_kv_bytes = 18;
  optional uint64 cuda_staging_bytes = 19;
  string memory_architecture = 20;
  optional bool stale = 21;
}

message StaticSnapshot {
  string host_version = 1;
  HardwareSnapshot hardware = 2;
  repeated InstanceSnapshot instances = 3;
}

message TelemetryEvent {
  oneof event {
    StaticSnapshot static_snapshot = 1;
    DynamicMetrics dynamic_metrics = 2;
    ErrorDetail error = 3;
  }
}

message GetHardwareRequest {
  optional bool refresh = 1;
}

message TensorEntry {
  string name = 1;
  string dtype = 2;
  repeated int64 shape = 3;
  uint64 nbytes = 4;
  repeated double expert_bytes = 5;
  string granularity = 6;
}

message InspectModelRequest {
  string model_path = 1;
  optional int32 page_size = 2;
  optional string page_token = 3;
  repeated string companion_paths = 4;
  optional string config_path = 5;
  optional bool analysis = 6;
}

message ModelCapabilities {
  bool chat = 1;
  bool tools = 2;
  bool thinking = 3;
  bool vision = 4;
  bool video = 5;
  bool audio_in = 6;
  bool audio_duplex = 7;
  bool decision = 8;
  bool mtp = 9;
  bool prefix_cache = 10;
}

message CacheFixedComponent {
  string group = 1;
  string name = 2;
  uint64 layers = 3;
  uint64 bytes = 4;
  optional uint64 int8_bytes = 5;
  optional uint64 max_rows = 6;
}

message CacheComponent {
  string group = 1;
  string name = 2;
  uint64 layers = 3;
  uint64 bytes_per_row = 4;
  uint64 tokens_per_row = 5;
  string allocation = 6;
  uint64 minimum_rows = 7;
  string row_rounding = 8;
  uint64 active_after = 9;
  string subgroup = 10;
  optional uint64 head_dimension = 11;
  optional uint64 kv_heads = 12;
  optional uint64 max_read_rows_per_token = 13;
  optional uint64 int8_bytes_per_row = 14;
}

message WeightMemory {
  uint64 stream_vram_bytes = 1;
  uint64 stream_ram_bytes = 2;
  uint64 resident_vram_bytes = 3;
}

message TransientAttention {
  uint64 projection = 1;
  uint64 score = 2;
  uint64 tile = 3;
  uint64 ffn = 4;
  uint64 output = 5;
}

message CacheProfile {
  int32 max_context = 1;
  uint64 fixed_bytes = 2;
  repeated CacheFixedComponent fixed_components = 3;
  repeated CacheComponent components = 4;
  optional uint64 packed_kv_group = 5;
  TransientAttention transient_attention = 6;
  WeightMemory weight_memory = 7;
}

message YarnLimits {
  bool supported = 1;
  optional int32 native = 2;
  optional int32 maximum = 3;
  double factor = 4;
}

message ModelInspection {
  string architecture = 1;
  string format = 2;
  uint64 total_weight_bytes = 3;
  int32 num_layers = 4;
  int32 hidden_size = 5;
  int32 vocab_size = 6;
  int32 native_context_length = 7;
  ModelCapabilities capabilities = 8;
  string graph_json = 9;
  repeated TensorEntry tensors = 10;
  string next_page_token = 11;
  map<string, string> metadata = 12;
  repeated string paths = 13;
  repeated string warnings = 14;
  uint64 tensor_count = 15;
  string config_json = 16;
  int32 default_context_size = 17;
  bool sparse_attention = 18;
  optional bool decision_vocabulary_readout = 19;
  optional bool vision_resident = 20;
  map<string, uint64> qsa_cache_layout = 21;
  CacheProfile cache_profile = 22;
  YarnLimits yarn = 23;
}

message PlanModelRequest {
  LoadSpec load_spec = 1;
  optional bool include_breakdown = 2;
  ModelInspection model = 3;
  ModelInspection draft = 4;
  ModelInspection paired = 5;
  HardwareSnapshot hardware = 6;
  optional uint64 ssd_available_bytes = 7;
  optional uint64 reserved_ram_bytes = 8;
  optional uint64 reserved_ssd_bytes = 9;
  optional bool raw_int8 = 10;
}

message DecodeTokensRequest {
  string model_path = 1;
  repeated int64 token_ids = 2;
}

message DecodeTokensResponse {
  string text = 1;
}

message DevicePlanBreakdown {
  DeviceId device = 1;
  uint64 weight_bytes = 2;
  uint64 kv_bytes = 3;
  uint64 workspace_bytes = 4;
  uint64 overhead_bytes = 5;
  uint64 total_required_bytes = 6;
  uint64 available_bytes = 7;
  uint64 qsa_bytes = 8;
}

message PlanComponent {
  string name = 1;
  uint64 bytes = 2;
}

message KvTierBudget {
  uint64 indexer_bytes = 1;
  uint64 raw_bytes = 2;
  uint64 gpu_budget_bytes = 3;
  uint64 ram_required_bytes = 4;
  double fraction = 5;
  uint64 ram_working_set_bytes = 6;
  uint64 ssd_capacity_bytes = 7;
}

message PlanResult {
  bool feasible = 1;
  repeated string blocking_reasons = 2;
  repeated string warnings = 3;
  EffectiveLoadSpec projected_spec = 4;
  repeated DevicePlanBreakdown per_device = 5;
  uint64 required_ram_bytes = 6;
  optional uint64 required_ssd_bytes = 7;
  optional int32 max_feasible_context = 8;
  double bytes_per_kv_token = 9;
  CacheProfile cache_profile = 10;
  YarnLimits yarn = 11;
  optional int32 context_size = 12;
  double precision = 13;
  QsaMode cache_mode = 14;
  optional uint64 weights_bytes = 15;
  optional uint64 expert_ram_bytes = 16;
  optional uint64 expert_ssd_bytes = 17;
  optional uint64 kv_bytes = 18;
  optional uint64 ram_budget_bytes = 19;
  optional uint64 ssd_available_bytes = 20;
  optional uint64 resident_bytes = 21;
  optional uint64 available_bytes = 22;
  repeated PlanComponent components = 23;
  KvTierBudget tier = 24;
  bool relative = 25;
}
```

### 5.5 `inference.proto` 两跳复用的推理消息

`CountTokens` 接收原始文本 `raw_prompt`，不自动补特殊 token，返回 token 数与 `context_size`。`Score` 按 `continuations` 顺序为每个候选返回 token ID、逐 token 自然对数概率与总对数似然。`next_token` 缺省时计算完整续写。PCM 与 Mel 使用小端 float32 字节。

```protobuf
syntax = "proto3";

package tyloi;

import "common.proto";

message SamplingParams {
  optional int32 max_tokens = 1;
  optional double temperature = 2;
  optional int32 top_k = 3;
  optional double top_p = 4;
  optional double presence_penalty = 5;
  optional double frequency_penalty = 6;
  optional double repetition_penalty = 7;
  optional bool enable_thinking = 8;
  optional bool enable_vision = 9;
  optional bool enable_mtp = 10;
  optional int32 mtp_max_draft_tokens = 11;
  optional uint64 seed = 12;
  repeated string stop_sequences = 13;
  repeated int64 stop_token_ids = 14;
}

message ChatMessage {
  string role = 1;
  string content = 2;
  optional string reasoning_content = 3;
  optional string tool_call_id = 4;
  repeated ToolCall tool_calls = 5;
}

message ToolCall {
  string id = 1;
  string name = 2;
  string arguments_json = 3;
}

message ChatInput {
  repeated ChatMessage messages = 1;
  string tools_json = 2;
  string tool_choice_json = 3;
  optional bool parallel_tool_calls = 4;
  optional string grammar_gbnf = 5;
  optional string json_schema = 6;
  optional string reasoning_format = 7;
  optional bool continuation = 8;
  map<string, string> chat_template_kwargs = 9;
}

// Tensor data uses contiguous little-endian values with no padding.
message MediaTensor {
  string dtype = 1;
  repeated int64 shape = 2;
  bytes data = 3;
}

// Inline and streamed tensor attachments carry the same serialized payload.
message MediaPayload {
  string processor = 1;
  map<string, MediaTensor> tensors = 2;
  repeated string cached_video_hashes = 3;
}

message MediaAttachment {
  string mime_type = 1;
  oneof payload {
    bytes inline_bytes = 2;
    string prepared_media_handle = 3;
    string cached_video_hash = 4;
  }
}

message PromptCachePlan {
  optional string session_id = 1;
  optional string cache_salt = 2;
  optional bool read_prefix_cache = 3;
  optional bool write_prefix_cache = 4;
}

message GenerateRequest {
  string instance_id = 1;
  string request_id = 2;
  oneof input {
    ChatInput chat = 3;
    string raw_prompt = 4;
    TokenSequence token_ids = 5;
  }
  SamplingParams sampling = 6;
  PromptCachePlan cache_plan = 7;
  repeated MediaAttachment media = 8;
}

message TokenSequence {
  repeated int64 ids = 1;
}

message PrefillProgress {
  int32 processed_tokens = 1;
  int32 total_tokens = 2;
  int32 cached_tokens = 3;
}

message ToolCallDelta {
  int32 index = 1;
  optional string id = 2;
  optional string name = 3;
  optional string arguments_delta = 4;
}

message MessageDelta {
  string content_delta = 1;
  string reasoning_delta = 2;
  repeated ToolCallDelta tool_call_deltas = 3;
}

message InferenceMetrics {
  int32 prompt_tokens = 1;
  int32 cached_tokens = 2;
  int32 completion_tokens = 3;
  double prefill_ms = 4;
  double decode_ms = 5;
  double tokens_per_second = 6;
  int32 mtp_accepted_tokens = 7;
  int32 mtp_proposed_tokens = 8;
}

message GenerateCompleted {
  string finish_reason = 1;
  InferenceMetrics metrics = 2;
  repeated string grid_pixel_hashes = 3;
}

message GenerateEvent {
  oneof event {
    PrefillProgress prefill = 1;
    MessageDelta delta = 2;
    GenerateCompleted completed = 3;
    ErrorDetail error = 4;
  }
}

message DecisionTextRead {
  string prompt = 1;
  string state = 2;
  string instructions = 3;
  string type = 4;
  repeated string labels = 5;
  repeated string option_texts = 6;
  bool binary = 7;
}

message DecideRequest {
  string instance_id = 1;
  bool target_paired_decision = 2;
  repeated DecisionTextRead reads = 3;
  map<string, string> chat_template_kwargs = 4;
  string cache_salt = 5;
  bool prefix_cache = 6;
  bool full_vocabulary = 7;
  repeated MediaAttachment media = 8;
  string media_prompt = 9;
}

message DecisionReadResult {
  repeated double probabilities = 1;
  uint64 prompt_tokens = 2;
  uint64 cached_tokens = 3;
  double prefill_ms = 4;
  double confidence = 5;
  optional double label_mass = 6;
  optional bool argmax_is_label = 7;
  optional double score = 8;
}

message DecideResponse {
  repeated DecisionReadResult results = 1;
}

message DuplexSessionInit {
  string instance_id = 1;
  repeated int64 system_prefix = 2;
  repeated int64 system_suffix = 3;
  bytes reference_audio_mel_f32 = 4;
  int32 reference_audio_frames = 5;
  repeated int64 special_ids = 6;
  repeated int64 forbidden_ids = 7;
  optional bool greedy = 8;
  optional double temperature = 9;
  optional int32 top_k = 10;
  optional double top_p = 11;
  optional double listen_probability_scale = 12;
  optional double repetition_penalty = 13;
  optional int32 repetition_window = 14;
  optional double tts_temperature = 15;
  optional double tts_repetition_penalty = 16;
  optional uint64 seed = 17;
  optional string system_prompt = 18;
}

message DuplexStepInput {
  bytes audio_mel_f32 = 1;
  int32 audio_frames = 2;
  repeated int64 text_tokens = 3;
  int32 max_new_speak_tokens = 4;
  bool force_listen = 5;
  bool force_speak = 6;
  optional string text = 7;
  uint32 audio_prefix_extra_frames = 8;
  uint32 audio_suffix_extra_frames = 9;
}

message RealtimeClientEvent {
  oneof event {
    DuplexSessionInit init = 1;
    DuplexStepInput step = 2;
  }
}

message DuplexStepResult {
  string mode = 1;
  string text_delta = 2;
  repeated int64 audio_tokens = 3;
  bool chunk_eos = 4;
  bool turn_eos = 5;
}

message RealtimeServerEvent {
  oneof event {
    bool ready = 1;
    DuplexStepResult step = 2;
    ErrorDetail error = 3;
  }
}

message CountTokensRequest {
  string instance_id = 1;
  oneof input {
    ChatInput chat = 2;
    // Count raw text without inserting special tokens.
    string raw_prompt = 3;
  }
}

message CountTokensResponse {
  int32 token_count = 1;
  int64 context_size = 2;
}

message ScoreRequest {
  string instance_id = 1;
  string prompt = 2;
  repeated string continuations = 3;
  optional bool next_token = 4;
}

message ContinuationScore {
  // Each log probability corresponds to the token ID at the same index.
  repeated double token_logprobs = 1;
  double log_likelihood = 2;
  repeated int64 token_ids = 3;
}

message ScoreResponse {
  // Natural logarithms, in the order of the requested continuations.
  repeated ContinuationScore scores = 1;
  uint64 prompt_tokens = 2;
}

message ComputeMelRequest {
  string instance_id = 1;
  bytes pcm_f32 = 2;
  int32 sample_rate = 3;
  optional bool fixed_floor = 4;
}

message ComputeMelResponse {
  bytes mel_f32 = 1;
  int32 frames = 2;
  int32 bins = 3;
}

// RGB24 frames or 16 kHz mono f32le, in stream order. Cached videos send no bytes.
message MediaItem {
  string type = 1;
  string role = 2;
  uint32 size = 3;
  int32 width = 4;
  int32 height = 5;
  double fps = 6;
  double duration = 7;
  repeated int32 indices = 8;
  repeated double timestamps = 9;
  optional string cached_hash = 10;
}

message MediaInput {
  string processor = 1;
  repeated string texts = 2;
  repeated MediaItem items = 3;
  bool plan_only = 4;
  optional uint32 video_index = 5;
  repeated double times = 6;
  double fps = 7;
}

message PrepareMediaChunk {
  string instance_id = 1;
  string mime_type = 2;
  bytes data = 3;
  // Only the first chunk can describe decoded input. Otherwise data encodes MediaPayload.
  MediaInput input = 4;
}

message PrepareMediaResponse {
  string media_handle = 1;
  string sha256 = 2;
  string separator = 3;
  repeated int32 indices = 4;
  repeated string placeholders = 5;
  repeated string video_hashes = 6;
}
```

### 5.6 `host.proto` TS Server / Agent 与 Host

Host 面向客户端，加载和重载直接返回进度流。

```protobuf
syntax = "proto3";

package tyloi;

import "common.proto";
import "inference.proto";
import "plan.proto";
import "spec.proto";

message ReloadInstanceRequest {
  string instance_id = 1;
  LoadSpec replacement = 2;
}

service HostControlService {
  rpc AttachOwnerLease(stream LeasePing) returns (stream LeasePong);
  rpc GetHardware(GetHardwareRequest) returns (HardwareSnapshot);
  rpc InspectModel(InspectModelRequest) returns (ModelInspection);
  rpc PlanModel(PlanModelRequest) returns (PlanResult);
  rpc DecodeTokens(DecodeTokensRequest) returns (DecodeTokensResponse);
  rpc ListInstances(ListInstancesRequest) returns (ListInstancesResponse);
  rpc LoadInstance(LoadSpec) returns (stream LoadEvent);
  rpc UnloadInstance(UnloadInstanceRequest) returns (UnloadInstanceResponse);
  rpc ReloadInstance(ReloadInstanceRequest) returns (stream LoadEvent);
  rpc UpdateMemoryBudget(UpdateMemoryBudgetRequest) returns (MemoryBudgetResponse);
  rpc ManageCache(ManageCacheRequest) returns (ManageCacheResponse);
  rpc ManageSession(ManageSessionRequest) returns (ManageSessionResponse);
  rpc WatchTelemetry(WatchTelemetryRequest) returns (stream TelemetryEvent);
}

service HostInferenceService {
  rpc Generate(GenerateRequest) returns (stream GenerateEvent);
  rpc Decide(DecideRequest) returns (DecideResponse);
  rpc Realtime(stream RealtimeClientEvent) returns (stream RealtimeServerEvent);
  rpc CountTokens(CountTokensRequest) returns (CountTokensResponse);
  rpc Score(ScoreRequest) returns (ScoreResponse);
  rpc PrepareMedia(stream PrepareMediaChunk) returns (PrepareMediaResponse);
  rpc ComputeMel(ComputeMelRequest) returns (ComputeMelResponse);
}
```

### 5.7 `worker.proto` Host 与独立 Worker

Worker 通过 `Initialize` 接收加载配置，`Shutdown` 在 GPU 排空后确认。推理服务与 Host 共用请求和响应类型。

```protobuf
syntax = "proto3";

package tyloi;

import "common.proto";
import "inference.proto";
import "plan.proto";
import "spec.proto";

message ReloadWorkerRequest {
  LoadSpec replacement = 1;
}

message WorkerTelemetrySnapshot {
  StaticSnapshot static_snapshot = 1;
  DynamicMetrics dynamic_metrics = 2;
}

service WorkerControlService {
  rpc AttachLease(stream LeasePing) returns (stream LeasePong);
  rpc Initialize(LoadSpec) returns (stream LoadEvent);
  rpc Reload(ReloadWorkerRequest) returns (stream LoadEvent);
  rpc UpdateMemoryBudget(UpdateMemoryBudgetRequest) returns (MemoryBudgetResponse);
  rpc ManageCache(ManageCacheRequest) returns (ManageCacheResponse);
  rpc ManageSession(ManageSessionRequest) returns (ManageSessionResponse);
  rpc GetTelemetry(WorkerTelemetryRequest) returns (WorkerTelemetrySnapshot);
  rpc Shutdown(ShutdownRequest) returns (ShutdownResponse);
}

service WorkerInferenceService {
  rpc Generate(GenerateRequest) returns (stream GenerateEvent);
  rpc Decide(DecideRequest) returns (DecideResponse);
  rpc Realtime(stream RealtimeClientEvent) returns (stream RealtimeServerEvent);
  rpc CountTokens(CountTokensRequest) returns (CountTokensResponse);
  rpc Score(ScoreRequest) returns (ScoreResponse);
  rpc PrepareMedia(stream PrepareMediaChunk) returns (PrepareMediaResponse);
  rpc ComputeMel(ComputeMelRequest) returns (ComputeMelResponse);
}
```

---

## 6. 核心状态机与并发不变量

### 6.1 实例加载与逐卡显存原子预留状态机

```text
[IDLE]
  │ LoadInstance(LoadSpec)
  ▼
[PLANNING] ──(纯 CPU plan.* 校验 + 原子扣减 Host 逐卡显存预留账本)──► 失败则直接返回 ERROR
  │ 预留成功
  ▼
[SPAWNING] ──(拉起 tyloi-engine + AttachLease + Initialize 流)
  │                                  │
  │ 全部权重与 KV 就绪                 │ 客户端 Cancel / Worker 崩溃 / OOM
  ▼                                  ▼
[ACTIVE] ◄──(用实测显存校准账本)     [ROLLING_BACK] ──(Shutdown/回收 + 释放预留账本)──► [REMOVED]
  │
  ├─ ReloadInstance ──► [RELOADING] (排空在途请求 → 原地重建上下文 → 回 [ACTIVE])
  └─ UnloadInstance ──► [UNLOADING] (调用 Worker.Shutdown 等待 GPU 排空 → 释放账本 → [REMOVED])
```

**必须守住的不变量**：
1. **并发加载不超卖**：两个并发 `LoadInstance` 请求在 `PLANNING` 阶段经同一把账本互斥锁顺序预留逐卡显存；后到的请求若剩余预留空间不足，立刻在纯 CPU 阶段拒绝，绝不放任两个 Worker 同时冲进 GPU 引发 CUDA OOM；
2. **加载可随时取消**：前端或用户点击取消加载时，TS 侧仅需触发 gRPC Call Cancel，`Host` 感知 `ServerContext::IsCancelled()` 后立即取消对 `Worker` 的 `Initialize` 流并回滚预留账本；
3. **崩溃零泄漏**：`Worker` 意外退出（如驱动重置或段错误）时，`Host` 通过 `AttachLease` 断流与进程退出事件在毫秒级回收其占用的账本条目，并向所有 `WatchTelemetry` 订阅方推送 `TelemetryEvent.error`（`ERROR_CODE_WORKER_CRASHED`，metadata 携带 `instance_id`）。

### 6.2 两跳流取消与确定性 GPU 排空

- **请求级取消**：客户端中止 HTTP/SSE 或主动 Cancel `Generate` 流 → TS 调用 `call.cancel()` → `Host` 收到 `ServerContext::IsCancelled()` 后同步取消下游 `WorkerInferenceService.Generate` 的 `ClientContext::TryCancel()` → `Worker` 在 `StepRunner` 层间/token 边界检测到取消，释放本请求 KV 页并正常结束流。
- **实例级排空**：`UnloadInstance` 调用 `Worker.Shutdown(grace_ms)` → `Worker` 拒绝新请求、对在途请求触发取消并等待最后一个计算批完成 `device_synchronize()` 后才向 `Host` 返回 `OK` → `Host` 确认 `Worker` 进程退出后再释放预留账本并返回给调用方。

---

## 7. 进程入口与环境变量彻底治理（零业务 CLI / 清空 `TYLOINFER_*`）

过去“入口崩毁”的本质是把 **CLI 参数**与 **全局环境变量**同时当成了“跨进程传参渠道”和“研发临时 verify 开关”，最终留下大量死分支和不可复现状态。切到 gRPC + `LoadSpec` 后，这两类入口一并彻底收口。

### 7.1 彻底废除 C++ 业务 CLI 与常驻开发 CLI

- **产品产物只留 2 个纯守护/Worker 二进制**：整目录删除原 [csrc/commands/](../../csrc/commands/) 及引擎侧 HTTP 服务入口（`csrc/transport/src/http.cpp`），不再维护面向用户的独立 C++ CLI，也不维护单独打包或常驻的 `tyloi-dev` / `tyloi-bench` CLI 工具。
- **仅允许极简进程引导参数（绝不承接任何模型/推理业务选项）**：

| 二进制 | 允许保留的引导参数 | 说明 |
| --- | --- | --- |
| **`tyloi-host`** | `--listen <addr>`、`--endpoint-file <path>`、`--worker-bin <path>`、`--log-level <level>` | 仅用于绑定本机监听地址、写出 Windows 发现文件、定位同目录 `tyloi-engine` 与控制日志级别 |
| **`tyloi-engine`** | `--listen <addr>`、`--endpoint-file <path>`、`--log-level <level>` | 仅由 `tyloi-host` 拉起；所有模型与推理配置 100% 来自 `WorkerControlService.Initialize(LoadSpec)` |

- **研发与 Agent 验证替代路径（不再靠 CLI + env var 人工核验）**：
  - **算子 / 单层 / 整模 / Graph / 快照正确性验证**：一律在 `csrc/tests/` 中直接构造 `EngineOptions` / `ComputeContext` / `ModelState` 跑自动化断言（与 `engine-architecture.md` 第 6 节对齐），验证完直接沉淀为长期回归护栏；
  - **端到端与真实大模型验证**：直接通过 gRPC 向 `tyloi-host` 发送 `LoadSpec`（走 100% 线上真实路径）；
  - **单进程 GPU Profiling（`gdb` / `ncu` / `nsys` / Metal Trace）**：直接运行对应的 C++ 测试或基准目标，不为此另造一套命令行解析器。

### 7.2 清空 601 个 `TYLOINFER_*` 环境变量与硬门禁

迁移前 `csrc/` 非测试代码中累计存在 **601 个独立 `"TYLOINFER_*"` 环境变量**（1,056 处引用），绝大多数为历史临时调试、禁用某优化或单模型微调留下的 verify 开关（如 `TYLOINFER_MOE_*` 85 个、`TYLOINFER_GR_*` 75 个、`TYLOINFER_METAL_*` 39 个、`TYLOINFER_QSA_*` 35 个、`TYLOINFER_DISABLE_*` 32 个、`TYLOINFER_GDN_*` 28 个、`TYLOINFER_MTP_*` 26 个、`TYLOINFER_TRACE_*` 25 个、`TYLOINFER_QWEN4_*` 23 个）。

治理规则（零例外）：

1. **产品真实可配项 → 100% 进 `LoadSpec` → `EngineOptions`**：删除对应环境变量读取；
2. **所有历史测试 / verify / disable / trace / 单模型微调类 `TYLOINFER_*` 环境变量 → 直接删除**：清理关联死分支，禁止再往生产代码中插入 `getenv` 做临时对比验证；
3. **删除全局 env 读取辅助函数**：移除 [csrc/engine/config.h](../../csrc/engine/config.h) 中的 `environment_value` / `environment_uint64` / `environment_enabled`；
4. **全仓环境变量极短白名单（仅限进程外壳层读取/设置）**：
   - `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`：仅允许 `tyloi-host` 在 `spawn` Worker 时根据 `LoadSpec.placement` 受控注入；
   - 标准系统路径变量（`HOME`、`USERPROFILE`、`LOCALAPPDATA`、`XDG_RUNTIME_DIR`、`TMPDIR`）；
   - `TYLOINFER_LOG_LEVEL`（可选兜底，优先级低于 `--log-level`）。
   - 运行时与插件 ABI 信息由 `HardwareSnapshot` 返回，不占用环境变量。
5. **静态架构门禁锁死**：在 [lint/cpp](../../lint/cpp) 中强制禁止 `csrc/engine/**` 出现任何 `std::getenv`、`getenv`、`_dupenv_s` 调用及 `"TYLOINFER_*"` 环境变量字面量，从机制上杜绝垃圾开关回流。

---

## 8. 代码隔离、依赖选型与三端打包

### 8.1 目录边界与旧代码清理对照

```text
TyloInfer/
  protocol/*.proto                  # [新增] 唯一跨语言契约真相源
  csrc/
    engine/
      worker/                       # tyloi-engine 进程入口，独立目标
      engine.h / .cpp               # [对齐 engine-architecture.md] 零 RPC/Protobuf/getenv 依赖
      plan.h / .cpp                 # [新增/收口] 纯 CPU 规划与显存预算库（零 GPU 后端依赖）
    transport/
      rpc/                          # [重构] gRPC 适配和协议转换
        CMakeLists.txt              # PRIVATE 链接 grpc++ / protobuf / absl
        server.h / server.cpp       # Pimpl 封装，对外仅暴露纯 C++ 接口
        client.h / client.cpp       # Pimpl 封装（双 Channel 配置收口于此）
        auth.h / auth.cpp           # Windows Bearer Token Interceptor & endpoint.json 原子读写
        convert.h / convert.cpp     # LoadSpec / Request ↔ csrc/engine 原生结构互转
    host/                           # [重构] 常驻控制面（仅依赖 transport/rpc + engine/plan）
  app/
    contracts/
      generated/                    # [新增] ts-proto 编译期生成的强类型 TS 契约
    inference/
      rpc/                          # [新增] @grpc/grpc-js 客户端与双 Channel 配置
        generated/                  # gRPC 服务定义、客户端和二进制编解码器
      service.ts                    # [瘦身] 仅保留产品编排与会话/下载衔接
```

`csrc/engine/worker/` 是 lint/cpp 标记的最外层单向入口模块，单独编译为 `tyloi-engine`，不得并入 `mfq-engine` 核心库。该目录可以依赖 `transport/rpc` 与 `csrc/engine/**`，而 `csrc/engine/**` 其余模块不得反向引用它，也不得包含 gRPC、Protobuf 或 Abseil 头文件。`csrc/host/` 只通过 `transport/rpc` 的公开 C++ 头文件使用 RPC。

旧的 C++ CLI、stdio/HTTP 传输、手写协议、TS 子进程命令行拼接和帧解析均已移除。宿主入口统一由 `InferenceService` 管理。

### 8.2 依赖选型与三端打包约束

- TS 使用 `ts-proto` 生成两套输出。`app/contracts/generated/` 导出类型与纯 ES 枚举常量，不导入 Node 或外部运行库。`app/inference/rpc/generated/` 仅供 inference 层导入，使用 `@grpc/grpc-js` 和 `@bufbuild/protobuf/wire`。两者均为直接运行时依赖，由根目录 `build-node.ts` 编译，插件和打包流程扫描产出的 JavaScript。
- 仓库根 `vcpkg.json` 声明依赖，`vcpkg-configuration.json` 锁定 registry baseline。gRPC 的 OpenSSL 依赖通过 `csrc/cmake/ports/openssl` 选择 BoringSSL，避免同时安装两套 SSL 实现。gRPC、Protobuf、Abseil 和 BoringSSL 静态链接，生成头文件和依赖只在 RPC 目标内部使用。
- Windows x64 使用 `x64-windows-tyloinfer` triplet，动态 CRT、静态库，编译 BoringSSL 时设置 `OPENSSL_NO_ASM=ON`。上游 port 仍可能下载 NASM。macOS 使用静态依赖，避免新增待签名的动态库。
- `lint/ts` 限制只有 `app/inference/` 可以导入 gRPC 客户端。`lint/cpp` 阻止引擎核心包含 RPC 头文件或反向引用 `engine/worker`。引擎、后端与优化包的环境变量访问由 C4 直接拒绝，不能写入基线。

### 8.3 Phase 0 构建与验证

首次使用时，检出 `vcpkg-configuration.json` 指定的 vcpkg baseline，运行其 bootstrap 脚本，并将 `VCPKG_ROOT` 指向该目录。Linux x64 还需要 Clang、CMake、Ninja、NASM、Perl 和 pkg-config。优先使用已有的 `VCPKG_DEFAULT_BINARY_CACHE`。未设置时，CMake 使用 `TYLOINFER_DEPS_CACHE_DIR/vcpkg-binaries`，两者均未指定则采用 vcpkg 默认缓存。

在仓库根目录运行以下 Linux x64 示例。Phase 0 通过 `TYLOINFER_BUILD_RPC=ON` 显式启用，关闭 transport 时无需 vcpkg。C++ 生成物位于构建目录的 `transport/rpc/proto_gen/`，只进入静态库 `mfq-transport-rpc`。

```sh
pnpm install --frozen-lockfile
pnpm run proto:lint
pnpm run proto:check
export CC=clang CXX=clang++
export TYLOINFER_DEPS_CACHE_DIR="$HOME/.cache/tyloinfer/deps"
cmake -S csrc -B build/phase0 -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DTYLOINFER_BUILD_CUDA_ENGINE=OFF -DTYLOINFER_BUILD_HIP_RUNTIME=OFF \
  -DTYLOINFER_BUILD_METAL_RUNTIME=OFF -DTYLOINFER_BUILD_TRANSPORT=ON \
  -DTYLOINFER_BUILD_RPC=ON -DVCPKG_TARGET_TRIPLET=x64-linux-release \
  -DVCPKG_HOST_TRIPLET=x64-linux-release
cmake --build build/phase0 --target tyloinfer-rpc-test --parallel 8
ctest --test-dir build/phase0 -R '^tyloinfer-rpc-' --output-on-failure --no-tests=error
```

---

### 8.4 Phase 1 控制面与过渡期

启用 RPC 时，`tyloi-host --listen` 只链接 CPU 模型读取、分词器、硬件采样与 RPC 所需的静态库。CUDA 构建通过 NVML 按需读取设备指标，QSA 布局只使用描述符大小与进程配置。设备布局由原生规划器读取，TS 只消费能力和预算结果。

`InferenceService` 启动时建立所有者租约，硬件查询、模型检查、解码及插件 ABI 查询均使用该连接。HTTP 与插件共用一条 `WatchTelemetry` 流。没有配置二进制时保留 OS 采样。阶段 3 起，Host 与 Worker 均只接受本地 gRPC 引导参数。Windows 由 `tyloi-engine.exe` 调用 `tyloi-runtime.dll` 的 `tyloi_engine_main` 导出入口。

构建上述 RPC 配置后，可运行 `ctest --test-dir build/phase0 -R '^tyloinfer-rpc-' --output-on-failure` 验证权限、鉴权、模型分页、流取消与断租退出。单独运行 TS 集成测试时可用 `TYLOINFER_TEST_HOST` 指定可执行文件。

### 8.5 Phase 2 加载规划

`HostControlService.PlanModel` 调用纯 CPU 静态库 `mfq-plan`。加载时，TS 发送 `LoadSpec`、硬件快照、在途预留和目标卷可用字节。Host 直接读取主模型、草稿和配对模型的元数据，跳过分词器和计算后端。未传硬件快照时由 Host 采样。离线对拍可以传入完整的 `ModelInspection`，带有下一页标记或张量数不匹配的分页结果会被拒绝。

`PlanResult` 返回各设备权重、KV、QSA、工作区和额外开销，统一内存只计一次。总 RAM 需求包含常驻开销，`tier` 单独列出 KV 的 RAM 工作集与 SSD 容量。`ram_budget_bytes` 是 KV 总预算，编码 QSA 的生效 `kv.ram_budget_bytes` 扣除工作集后交给运行时。请求配置和生效配置分别保存在 `projected_spec.requested` 和 `projected_spec.effective`，每项调整记录字段路径和原因。模型或资源不满足要求时返回 `feasible = false` 和 `blocking_reasons`，参数格式和读取错误使用 gRPC 状态及二进制错误详情。模型检查首帧也返回缓存结构和 YaRN 上限，客户端据此展示可用选项。

`tyloinfer-kv-plan-test` 逐条核对 KV 参考数据，`tyloinfer-rpc-plan` 通过真实 Host 复验加载边界和可直接作为请求的预算样本。也可运行 `node app/inference/tests/models-load-plan.test.ts <tyloi-host>` 独立对拍。

### 8.6 Phase 3 实例监管与推理转发

`LoadInstance` 和 `ReloadInstance` 由 Host 获取本机模型元数据，在账本锁内重新采样并复核预算。通过后预留每张卡、RAM 与 SSD 的在途用量。初始化完成时按 Worker 的进程内存指标校准，系统空闲量中已扣除的常驻分配只计算一次。进程退出后，Host 回收预留并向订阅方报告异常退出。每个实例的加载、重载、卸载、调预算、缓存与会话变更串行执行。

每个 Worker 由独立监管线程启动并等待退出，Linux 父线程与子进程寿命一致。Unix 使用独立的私有运行目录和 `worker.sock`，Windows 使用 Job Object 和带进程 ID 的私有发现文件。Host 保持双向租约，使用独立的控制与推理 Channel。下游 RPC 从上游的 `ServerContext` 派生，继承截止时间和取消通知。

`Decide` 接管独立 D1 进程的推理入口。上传解码后的媒体时，首包 `input` 描述各项的顺序、字节长度和帧信息，后续分块发送 RGB24 或 16 kHz 单声道 f32le。设置 `plan_only` 可仅验证输入及查询抽帧下标。Worker 在内存内预处理并返回占位符、分隔符、视频摘要和句柄。对于已预处理的多模态张量，`inline_bytes` 或按发送顺序拼接的 `PrepareMediaChunk.data` 均编码一个 `MediaPayload`，各张量直接携带二进制数据、类型和形状。句柄仅对当前已加载的实例有效。每个实例最多保留 256 个句柄和 1 GiB 的已上传数据，超限按上传顺序淘汰，已有请求持有的数据保留到请求结束。

## 9. 验证面与分阶段落地路线图

### 9.1 核心验证面

| 验证面 | 验收标准 |
| --- | --- |
| **契约与跨语言一致性** | `buf lint` & `buf breaking` 全过；TS `ts-proto` 与 C++ `protoc` 互发全字段 `LoadSpec`（含显式 `0/false` vs 缺省 `optional`）回环零丢失 |
| **并发预留与 OOM 隔离** | 并发发起两个超显存 `LoadInstance`：第二个在 `PLANNING` 阶段即被确定性拒绝；人为注入 Worker `SIGKILL` 后 Host 毫秒级回收账本且不影响同机其他 `ACTIVE` 实例 |
| **防孤儿与排空** | 强杀父进程（`SIGKILL` / 任务管理器结束）：Linux/macOS/Windows 三端 Worker 在宽限期内全部自动退出且零残留显存占用 |
| **双 Channel 抗阻塞** | `InferenceChannel` 持续发送 32–64 MiB 媒体帧期间，`ControlChannel` 的 `WatchTelemetry` / `GetHardware` P99 延迟保持毫秒级 |
| **零 CLI / 零 env 门禁** | [lint/cpp](../../lint/cpp) 校验引擎核心零 `getenv`、零 `TYLOINFER_*` 字面量、零 gRPC/Protobuf 头文件泄漏；`tyloi-host` / `tyloi-engine` 仅接受极简引导参数 |
| **三端打包冒烟** | Linux / macOS arm64 / Windows x64 构建出可运行包，验证 Studio 与 DSH Agent 启动、加载、流式生成、取消、卸载全闭环 |

Phase 0 使用独立的 C++ 测试进程监听随机本机回环端口。TS 用生成的客户端调用 `PlanModel`，核对 `projected_spec.requested` 的字段存在性和整数边界，再用缺少 `load_spec` 的请求验证状态码和二进制错误详情。该测试不加载模型。

### 9.2 分阶段渐进落地顺序

0. **阶段 0 — 定稿契约并验证构建链**：建立静态依赖缓存、两端生成、往返测试和 lint 门禁。
1. **阶段 1 — 最小通路冒烟**：跑通 TS ↔ C++ 最小 `GetHardware` + `WatchTelemetry` 端到端 gRPC 调用（覆盖 Linux UDS、macOS UDS、Windows Loopback + Bearer Token）。
2. **阶段 2 — 纯 CPU `plan.*` 收口**：将 TS 侧显存/KV/QSA/上下文规划逻辑迁入 `csrc/engine/plan.*` 并通过 `HostControlService.PlanModel` 暴露，用现有测试套件做新旧规划结果对照验证。
3. **阶段 3 — 新 `tyloi-engine` Worker 与 `tyloi-host` 重建**：基于 `csrc/transport/rpc/` 落地 `WorkerControlService` / `WorkerInferenceService`、`AttachLease` 生命周期绑定、逐卡显存原子预留账本及两跳取消转发。
4. **阶段 4 — TS 侧切流与旧通信/CLI 退场**：`app/inference/` 切换至 `app/inference/rpc/` 客户端，全量通过现有端到端与桌面端测试后，整块删除旧 `stdio`/`http` 传输、断链的旧 HIP `commands/`、命令行与环境变量拼接代码。macOS 打包时，在暂存目录和挂载后的应用包中检查 `tyloi-host`、`tyloi-engine`、动态库和 Metal 资源。使用 `--listen unix://<path>` 启动 Host，建立 `AttachOwnerLease`，确认 `GetHardware` 返回 Metal 后端，并验证断租后进程以退出码 0 结束。
5. **阶段 5 — 清空 `TYLOINFER_*` 环境变量与门禁锁死**：删除 `csrc/engine/` 中全部测试/临时 verify 类 `TYLOINFER_*` 环境变量与 `environment_*` 入口，将确有产品价值的项全部纳入 `LoadSpec` → `EngineOptions`，开启 [lint/cpp](../../lint/cpp) 静态禁令彻底防回流。
