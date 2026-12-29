# 私有传输与协议层架构（`csrc/transport/`）

本文档定义 `csrc/transport/` 的目录结构、依赖边界、单一协议契约（`protocol/`）、双通道并发与取消状态机、背压及退出不变量。

---

## 1. 职责边界

| 拥有 | 不拥有 |
| --- | --- |
| 面向 `tyloi-host` 与独立 CLI 的私有传输监听：UTF-8 NDJSON v1（stdio / 双通道本地 Socket/Pipe）与 Private HTTP（`/runtime/*`、SSE、`/runtime/realtime` WebSocket） | 公开产品 API（`/v1/*`、`/api/*`）、鉴权密钥存储与持久化会话（归 `app/server/`） |
| 外部请求/结果/错误/指标/采样配置与 `engine/requests/` 纯 DTO 之间的**单一协议转换层（`protocol/`）** | 聊天模板渲染、Jinja/PEG 解析、分词（归 `engine/requests/text/`） |
| 按请求 ID 多路复用、连接级与请求级出队背压、非阻塞取消握手与资源释放通知（`request.registered` / `request.released`） | 模型调度、连续批处理、权重/KV 缓存管理（归 `engine/`） |
| 大体积多模态载荷的受控二进制临时文件读取与生命周期管理 | 进程托管与跨实例预算预留（归 `csrc/host/`） |

---

## 2. 目录与文件布局

```text
csrc/transport/
  include/
    transport.h          # 对外最小入口：MfqTransport、MfqIpcSession、make_mfq_{stdio,http}_transport、进度上报函数
  protocol/
    profile.h            # 运行时采样配置与传输配置纯值结构（MfqRuntimeProfile / MfqRuntimeTransportConfig）
    protocol.h           # 协议错误类型（ApiError）、指标汇总值结构与跨传输共享的纯 C++ 协议操作接口
    decision.h/.cpp      # Decision 请求/结果协议编解码
    multimodal.h/.cpp    # 受控多模态二进制临时文件读写与安全路径校验
    profile.cpp          # 7 级优先级的采样配置解析（请求 > CLI > sidecar > 内嵌 > 模型注册表 > 架构注册表 > 通用默认）
    metrics.cpp          # 运行时请求指标统计与快照生成
    timing.cpp           # TTFT / prefill / decode 计时归因
    codec.cpp            # 统一的请求校验、DTO ↔ JSON 编解码与错误映射（stdio 与 http 共用单一真相源）
  src/
    stdio.cpp            # 单通道 standalone stdio 与双通道 managed IPC（Control + Inference）传输实现
    http.cpp             # Private HTTP + SSE + /runtime/realtime WebSocket 传输实现（全仓唯一使用 mfq::http 的文件）
```

---

## 3. 依赖白名单与黑名单

| 文件集合 | 允许 `#include` / 链接 | 明确禁止（黑名单） |
| --- | --- | --- |
| **`transport/include/transport.h`** | C++ 标准库、`protocol/profile.h`、前向声明 `tyloi::engine::ScheduledEngine` | `engine/engine.h`、`nlohmann/json*.hpp`、`httplib.h`、`requests/text/` 私有头 |
| **`transport/protocol/*.h`** | C++ 标准库、`engine/requests/{chat,capabilities,sampling,media,decision,request,result}.h` | **`engine/engine.h`、`engine/requests/processor.h`、`nlohmann/json.hpp`、`requests/text/` 私有头（Jinja/PEG）、`httplib.h`**、`engine/models/*`、`engine/weights/*`、`engine/backends/*` |
| **`transport/protocol/*.cpp`** | `transport/protocol/*.h`、`engine/engine.h`（仅需操作引擎门面的 `.cpp`）、`mfq::json`（`PRIVATE`） | `engine/requests/text/` 私有头、`httplib.h`、`engine/backends/*`、`engine/models/*`、`engine/weights/*` |
| **`transport/src/stdio.cpp`** | `transport/include/transport.h`、`transport/protocol/*.h`、`engine/engine.h`、`mfq::json`（`PRIVATE`） | `httplib.h`、`requests/text/` 私有头、`engine/backends/*`、`engine/models/*` |
| **`transport/src/http.cpp`** | `transport/include/transport.h`、`transport/protocol/*.h`、`engine/engine.h`、`mfq::json`（`PRIVATE`）、`mfq::http`（`PRIVATE`） | `requests/text/` 私有头、`engine/backends/*`、`engine/models/*` |

> **关键断环约束**：`protocol/profile.h` 仅依赖极薄的 `engine/requests/{capabilities,sampling}.h`，不再 `#include "engine/engine.h"`；`engine/` 任何文件严禁 `#include` `transport/`。

---

## 4. 协议与传输契约

### 4.1 单一协议真相源（`stdio` 与 `http` 零漂移）

`stdio.cpp` 与 `http.cpp` **只负责传输层帧收发、连接管理与背压**；以下全部语义统一收口在 `transport/protocol/` 中实现并共用，禁止在两条传输实现里各写一份：
- 操作集定义与参数校验（`generate`、`count_tokens`、`score`、`health`、`status`、`models`、`session.{fork,close,cancel}`、`request.cancel`、`reload`、`cache.{clear,trim}`、`realtime.{capabilities,open,send,close}`、`shutdown`）
- `InferenceInput` / `ChatInput` / `MfqSamplingParams` / `DecisionText` / `MfqDuplex*` 的 JSON ↔ 第一方 DTO 双向映射（含 `parallel_tool_calls: null`、`seed` 范围、`count_tokens` 262,144 UTF-8 字节上限等边界校验）
- `engine::Failed` 与 `InferenceInputError` → 结构化错误响应 `{code, message, status_code, retryable}` 的统一映射
- 采样配置 7 级优先级合并与计时/用量指标计算

### 4.2 NDJSON v1 帧契约与双通道隔离

- **行帧规则**：每行一个完整 UTF-8 JSON 对象；读端按 `\n` 累积完整行后再解析，正确处理半行与粘包；每条连接拥有唯一串行写队列，确保单帧完整写出后再发下一帧；全部日志仅输出到 `stderr`（`MfqIpcSession` 在加载前完成 stdout 管道保留与日志重定向）。
- **消息归属**：外层 `id` 由调用方分配且在同一连接内唯一，所有响应帧（`result`、`event`、`done`、`error`）原样回传外层 `id`；业务载荷中的 `data.request_id` 仅作业务记录，不参与传输路由。
- **双通道职责划分（managed 模式）**：
  - **Control 通道**：快速状态快照查询（`health`、`status`、`models`）、控制命令（`request.cancel`、`reload`、`cache.*`、`session.*`、`shutdown`）、以及内部生命周期通知（`request.registered`、`request.released`）。
  - **Inference 通道**：`generate`、`score`/`decide`、realtime 音频流；每请求独立排队、保序输出，请求间公平轮转写出。

### 4.3 Private HTTP 契约

- 在 `--transport http` 模式下暴露等价的 `/runtime/*` 端点，支持 SSE 流式增量（`generate`）与 WebSocket（`/runtime/realtime`）。
- 全部管理与缓存修改端点（含 `cache/*`、`reload`、`shutdown`）统一经过同一鉴权中间件，不存在漏鉴权路由。

---

## 5. 状态机、并发与生命周期不变量

### 5.1 跨通道取消与释放状态机

```mermaid
stateDiagram-v2
    [*] --> Accepted: Inference 通道收到请求并登记 ID
    Accepted --> Registered: Control 通道发出 request.registered
    Registered --> Running: 异步提交至 Engine/Scheduler
    Registered --> CancelledEarly: 提交前已登记取消意图
    Running --> Draining: 正常结束 / 失败 / Control 收到 request.cancel
    CancelledEarly --> Released: 清理完成，Control 发出 request.released
    Draining --> Released: 引擎清理完成，Control 发出 request.released
    Released --> [*]: Inference 通道发送唯一终态 (done 或 error)
```

硬不变量：
1. **取消绝不阻塞读线程**：Control 读线程收到 `request.cancel` 后只登记取消意图并异步通知 `Scheduler`，立即返回 `result {accepted: true}`；绝不等待 GPU、执行线程退出或写队列排空。
2. **乱序安全**：取消指令先于 `submit` 到达时，先记入取消表；提交前与入队后双重检查，已取消请求不进入计算直接走释放路径。
3. **受理、释放、流终态三者解耦**：`request.cancel` 的 `result` 仅表示受理；引擎确认该请求全部资源（槽位、临时文件、异步消费者）释放完毕后，在 Control 通道发出一次 `request.released`；Inference 通道保证发出且仅发出一次终态（`done` 或 `error`），且终态之后不再转发任何该 `id` 的业务帧。

### 5.2 背压与受控临时文件
- **双维度有界队列**：同时限制单请求与单连接的排队字节数与事件条数；触及上限时暂停该请求的输出生产而不阻塞其他请求或 Control 通道；持续无法恢复时仅终止该请求并返回 `runtime_backpressure`，严禁静默丢弃 token 或无限缓冲。
- **多模态临时文件**：大体积像素/音频张量通过受控二进制临时文件传递；读端校验路径归属与头部边界，消费结束、取消或进程退出时由创建方确定性清理。

### 5.3 关闭与 EOF 退出顺序（禁止竞争析构）
1. 收到 `shutdown` 命令或控制/输入管道 EOF 后，立即停止接收新请求。
2. 向全部在途请求下发取消并关闭 realtime 状态。
3. 等待引擎与工作线程完成清理并**排空/冲刷**待写出的终态与 `request.released` 帧。
4. 显式 `join` 全部内部读写与后台线程后，通过正常返回退出进程。
5. **严禁**在存在 detached IPC 线程或未冲刷输出队列时调用 `std::exit()`；**严禁**在启动任何 IPC 线程后调用 `setenv` 修改进程环境变量。

---

## 6. 机器可校验门禁

| 门禁项 | 校验标准 |
| --- | --- |
| **T1. 单向与私有边界** | `transport/` 头文件零 `engine/engine.h`、零 `nlohmann/json.hpp`、零 `httplib.h`、零 `requests/text/` 私有头；`engine/` 零 `#include` `transport/` |
| **T2. `mfq::http` 单点隔离** | 全仓仅 `transport/src/http.cpp` 包含 `httplib.h` |
| **T3. 协议一致性测试** | `stdio` 与 `http` 共用同一组输入/错误/边界测试矩阵（含鉴权、参数校验、`seed`、`parallel_tool_calls`、分块 UTF-8 拆分与粘包） |
| **T4. 并发与退出测试** | 覆盖背压阻塞下 Control 通道低延迟响应、提交前/prefill/decode/自然结束四阶段取消、唯一终态与唯一释放、EOF 干净退出无数据竞争 |
