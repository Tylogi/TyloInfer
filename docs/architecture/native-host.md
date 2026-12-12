# 常驻 C++ Host 与推理进程通信设计

**本地进程通信设计与验收计划。** 随桌面应用分发的 `tyloi-host` 和 `tyloi-engine` 配套使用。
Metal 和 CUDA 的命令行入口已经移到 `tyloi-host`。同目录下的 `tyloi-engine` 是内部工作进程。
HIP 使用独立的旧后端。自定义可执行文件仍可通过 [stdio 接口](runtime.md#transport-and-request-lifecycle) 接入。

## 构建与使用

在已配置的构建目录执行以下命令。macOS 的两个文件位于 `build/metal/`，CUDA 通常位于 `build/`。
将原来命令中的可执行文件换成 `tyloi-host` 即可继续使用 `--transport stdio`、`--transport http` 等独立模式。

```sh
cmake --build build --target tyloi-host --parallel
build/metal/tyloi-host --hardware-json
build/metal/tyloi-host --model /path/to/model --inspect-model-json
node app/server/main.ts --runtime "$PWD/build/metal/tyloi-host" --models /path/to/models
```

桌面应用自动定位 Host。只有 [NativeHost](../../app/shared/inference/native-host.ts) 使用内部的
`--serve` 模式。单独执行一次性命令不会连接已打开的 Studio 或 Agent。


用户打开 Studio 后，即使没有加载模型，也应该能看到机器配置、可用内存和模型信息。
加载模型后，即使一个会话正在生成长文本，另一个会话也应该能查询状态、发起推理或取消请求。
卸载最后一个模型后，硬件检测仍然可用。

## 1. 谁启动谁

每个本地 TypeScript `Runtime` 启动一个轻量的 `tyloi-host`。Host 随 Runtime 常驻，
按需启动和回收 `tyloi-engine` 子进程。这里的 Host 是原生进程，与运行 Agent 插件的
[DSH Host](agent.md) 分属不同进程。远端模型继续走现有远端接口。

```mermaid
flowchart TD
    Studio["Studio → TypeScript Server"] --> Runtime["共享代码 app/shared/inference"]
    Agent["Agent → DSH 插件"] --> Runtime
    Runtime <-->|"控制通道"| Host["tyloi-host"]
    Runtime <-->|"推理通道"| Host
    Host --> Inspector["硬件采样和模型检查"]
    Host <-->|"独立控制和推理通道"| A["tyloi-engine 实例 A"]
    Host <-->|"独立控制和推理通道"| B["tyloi-engine 实例 B"]
```

图中两个入口复用同一份 Runtime 代码，各自打开的 Runtime 拥有各自的 Host。
第一版不引入全机共享守护进程。两个 Host 可以观察同一张卡的空闲显存，各自的预留账本
只覆盖自己启动的 Engine。其他进程可能随时占用显存，最终以设备实际分配结果为准。

| 模块 | 决策和状态归属 |
| --- | --- |
| TypeScript Runtime | 鉴权、模型目录、下载、会话、用户设置、远端路由和加载策略。决定何时请求加载、卸载以及允许使用的资源上限。 |
| C++ Host | 读取机器和模型信息，按设备核对并预留预算，创建、监控、回收 Engine，转发请求并汇总状态。 |
| C++ Engine | 拥有权重、设备上下文、KV 缓存和请求调度。在进程内完成模板渲染、分词、预填充、解码和采样。 |

Host 启动时不加载权重，不为推理预分配显存。静态设备信息按需缓存，动态内存数据后台更新。
模型检查复用原生模型读取代码，只读配置、索引和张量描述。耗时的磁盘读取放到有并发上限的后台任务中。
普通加载默认对应一个 Engine 进程。需要共享 GPU 执行组的主模型和 Jev 可以在同一进程中运行。

## 2. 一次加载和卸载

1. **启动**。Runtime 持有数据目录锁后启动 Host。Runtime 用 stdin 传递启动信息，Host 在两条连接上分别声明版本、角色和能力。
   两条通道都完成握手后，Runtime 才允许发起本地请求。Host 就绪时允许有零个 Engine。
2. **检查**。TS 可以直接查硬件和模型。Host 返回设备标识、可用内存、模型上下文上限和 KV 布局等事实。
   TS 的 `LoadPlanner` 据此估算不同配置的开销。缺失数据标明原因，不能用零代替未知值。
3. **加载**。TS 发送模型标识、已批准的本地文件和加载参数。Host 在同一次操作中核对并预留预算，
   生成唯一的 `instance_id`，异步启动 Engine。Host 转发加载进度，同时继续接收查询和取消请求。
4. **就绪**。Host 收到 Engine 的 `ready` 后检查 `health` 返回的模型身份和能力，确认匹配再返回加载成功。
   加载失败或超时后先回收子进程，再释放预留。相同配置的重复加载复用正在进行的操作，冲突配置返回冲突错误。
5. **卸载**。普通卸载遇到活动请求时返回忙。强制卸载先停止接收新请求，取消并等待现有请求结束，
   再关闭 Engine。确认子进程退出后释放预留并使旧实例失效。Host 继续接受检查和加载请求。

[Models](../../app/shared/inference/models/models.ts) 负责策略和估算。托管实例的预算由
[Host](../../csrc/host/host.cpp) 在启动 Engine 前统一核对，TS 读取 Host 推送的 `reservations` 快照。
有加载计划时，Host 还会按设备核对估算值，并扣除其他正在加载的实例所需的内存。多卡按所选卡数均分估算值。
CUDA 通过 NVML 查询空闲显存，无法获取时返回 `null`。没有估算值或空闲量时只能按配置预算准入。
模型 ID 对应目录记录，实例 ID 对应一次加载。相同模型重新加载也要分配新实例 ID，
防止旧进程迟到的进度、取消或退出通知影响新进程。

## 3. 如何同时推理、查询和取消

**请求 ID 解决消息归属，独立通道解决互相堵塞，快照解决查询等待 GPU 的问题。** 三者各有作用。

### 3.1 消息如何配对

沿用现有 UTF-8 NDJSON，每行一个 JSON 对象。读取端按字节收集到换行后再解析，
一次读取可能只有半行，也可能包含多行。每条通道只有一个写入队列，写完一帧才写下一帧。
日志只写 stderr。TS 继续使用 [Engine 的请求分发表](../../app/shared/inference/engine.ts)。

| 字段 | 约定 |
| --- | --- |
| `v` | 协议主版本。握手时拒绝不兼容版本，新增可选能力通过能力列表声明。 |
| `id` | 由 TS 分配，在该 Host 连接的所有通道中唯一。所有响应回传原 ID。 |
| `params.instance_id` | 操作目标。机器级查询不需要此字段。Host 转发前校验实例归属和状态。 |
| `params.target_id` | 取消操作指向的原请求。取消命令自己也有独立 ID。 |
| `type` | 普通查询以 `result` 或 `error` 结束。流式生成依次返回零到多个 `event`，以 `done` 或 `error` 结束。 |

Host 按连接、实例和请求 ID 记录转发关系。现有 Engine 的 `ready` 和 `load_progress`
没有请求 ID，Host 根据子进程身份将它们归到对应的加载操作。生成内容里的 `data.request_id`
供业务记录使用，传输分发始终看外层 `id`。

以下是目标协议示例。模型实例为 `e7`，TS 先发起生成，再查询机器状态。

```jsonl
{"v":1,"id":"g1","op":"generate","params":{"instance_id":"e7","input":{"messages":[{"role":"user","content":"你好"}]},"stream":true}}
{"v":1,"id":"h1","op":"hardware.status","params":{}}
```

TS 可能按下面的顺序收到响应。示例省略与分发无关的业务字段。

```jsonl
{"v":1,"id":"g1","type":"event","data":{"event":"delta","delta":{"content":"你"}}}
{"v":1,"id":"h1","type":"result","data":{"available_bytes":8589934592,"sample_age_ms":42,"stale":false}}
{"v":1,"id":"g1","type":"event","data":{"event":"delta","delta":{"content":"好"}}}
{"v":1,"id":"g1","type":"event","data":{"event":"complete","finish_reason":"stop"}}
{"v":1,"id":"g1","type":"done"}
```

查询 `h1` 先完成，`g1` 的两个片段仍按原顺序拼接。不同请求之间不承诺先后顺序。
同一请求只允许一个终态。终态之后的业务帧和来自旧实例的帧不得再次交给业务层。
控制通道的资源释放通知单独处理，见下文的取消流程。

### 3.2 两条通道如何分工

| 通道 | 代表操作 | 处理方式 |
| --- | --- | --- |
| 控制 | `hardware.status`、`model.inspect`、`engine.load`、`engine.status`、`engine.unload`、`request.cancel` | 快速查询读快照。长操作异步执行，进度按请求 ID 返回。模型检查默认返回摘要。用 `offset` 和 `limit` 分页，每页最多 1024 项。加载规划使用 `include_tensors: true`，上限 16 MiB。 |
| 推理 | `generate`、`decide`、实时音频数据 | 按实例转发。每个请求独立排队，保留事件顺序，按请求公平轮转写出。 |

从第一阶段开始，托管模式就使用双通道。单路管道已经写出一半的大帧会挡住后续响应。
在 macOS 和 Linux 使用 Unix 域套接字，
Windows 使用命名管道。两条连接独立读写，TS 到 Host、Host 到每个 Engine 都要隔离。
只拆第一段仍会让取消卡在 Engine 的输出后面。

Runtime 为每次启动创建两条私有连接，利用 stdin 传递端点和一次性凭据，逐条校验版本、角色和能力。
握手完成后关闭监听端点，stdin 只用于检测父进程退出。Host 创建 Engine 时直接传递一对已连接的双向端点，
子进程接管句柄后将普通输出重定向到 stderr。两段链路均不监听 TCP 端口。凭据不放入命令行和日志。公网 HTTP 客户端不能指定可执行文件、
任意环境变量或未经授权的本地文件路径。

### 3.3 慢消费者和取消

- **限制积压**。按请求和连接同时限制排队字节数与事件数。达到上限时暂停该请求的输出生产，
  无法继续时只终止该请求并报告 `runtime_backpressure`。不能静默丢 token 或无限缓存。
  大型媒体沿用[受控二进制临时文件](../../csrc/components/protocol/protocol_multimodal.cpp)，由创建方在使用方结束或退出后清理。
- **取消不阻塞读取**。[托管模式](../../csrc/transport/src/stdio.cpp) 先登记取消意图，让提交任务在入队前后检查，已入队则异步通知调度器。控制读取线程不等待 GPU、线程退出或子进程启动。
- **处理跨通道乱序**。每一跳在写出生成请求前登记 ID。接收方收到请求后先登记，再经控制通道发出
  `request.registered` 通知，随后异步提交。已取消的请求在发起前直接返回。写出期间取消时，发送方记下取消意图，收到登记确认后立即发出取消。这个规则同时用于 TS → Host
  和 Host → Engine。登记超时按通道故障处理，不能假定请求从未执行。
- **确认与完成分开**。取消命令的 `result` 只确认已受理。Engine 清理完成后，经控制通道发送
  `request.released` 通知，携带实例和原请求 ID。Host 确认不再使用请求资源后将通知转给 TS。
  即使推理通道被堵住，TS 也能据此释放名额和临时文件。进程已确认退出时可执行等价清理。
  通知只改变资源占用，生成流仍由 `done` 或 `error` 结束。资源释放和流结束各处理一次，允许先后顺序不同。

另一次独立会话中，用户在首个 token 之前点击停止，控制通道可能出现以下消息。第一行由 Host 发出，
第二行由 TS 发出，最后两行由 Host 发出。取消命令 `c1` 和原生成请求 `g1` 分别跟踪。

```jsonl
{"v":1,"id":"g1","type":"event","data":{"event":"request.registered","instance_id":"e7"}}
{"v":1,"id":"c1","op":"request.cancel","params":{"target_id":"g1","instance_id":"e7"}}
{"v":1,"id":"c1","type":"result","data":{"accepted":true}}
{"v":1,"id":"g1","type":"event","data":{"event":"request.released","instance_id":"e7"}}
```

TS 在内部消费上述控制通知，不能转成聊天内容。正常生成等到终态和释放通知都收到。消费者提前退出时，收到释放通知即可清理，迟到的业务帧会被丢弃。双通道握手需声明对这两种通知的支持。独立 CLI 的单路 stdio
仍沿用收到原请求终态或确认子进程退出后释放资源的规则。

## 4. 状态查询的时效

Engine 沿用 [Scheduler 的快照](../../csrc/engine/scheduler/scheduler.cpp)。
Host 在后台接收每个实例的最近快照，机器内存单独采样。查询只读取缓存，
不发起 GPU 同步，也不逐个等待子进程。多次查询可共享同一份结果。

| 数据 | 建议初始采样间隔 |
| --- | --- |
| CPU 型号、GPU 标识、总内存 | 启动时采集，设备变化时刷新 |
| 请求进度、预填充和解码速度 | 250 ms |
| 可用内存、显存、KV 用量 | 500 ms |
| 专家热力图 | 订阅时每 1000 ms 更新，单独获取大明细 |

快照包含实例 ID、递增序号和采样年龄。Host 将 Engine 报告的采样年龄加上本地单调时钟测得的停留时间。
超过两个采样周期标记 `stale: true`，首次采样前显示未知。实例退出时发送带退出码的通知，清除其活动指标。
对忙碌设备，旧值可供展示，批准新加载前需要重新核对可用资源。

## 5. 故障与恢复

| 场景 | 处理约定 |
| --- | --- |
| 一个 Engine 崩溃 | Host 仅结束该实例的在途请求，记录退出原因并回收资源。其他实例和机器查询继续运行。 |
| Engine 未按时确认取消 | 先将实例标为异常并停止接收新请求。超过退出宽限期后回收该进程，明确通知同实例上受影响的其他请求。 |
| Host 退出或任一主通道断开 | TS 使该会话失效，结束等待中的请求。确认旧进程树已回收后再建立新 Host，不自动重放已经输出内容的生成请求。 |
| TS 正常关闭或意外退出 | Host 收到关闭指令或父进程管道 EOF 后停止接单，取消任务并回收 Engine。Engine 也监听父进程存活信号，防止 Host 崩溃后孤立占用显存。 |

沿用现有结构化错误字段 `code`、`message`、`status_code` 和 `retryable`。
超时后先核实加载或卸载是否生效，避免重试创建第二个实例。进程生命周期与模型会话历史分开管理。

## 6. 迁移顺序

阶段 1 至 4 已接入 Metal 和 CUDA 构建，跨平台实机验收仍在进行。阶段 5 是后续独立工作，当前桌面包仍需模型适配器。

| 阶段 | 改动 | 完成条件 |
| --- | --- | --- |
| 1. 本地双通道 | TS 与 Host 建立独立的控制和推理连接，复用 NDJSON 和请求 ID。 | 两条连接均通过握手，断开任一连接可清理会话。 |
| 2. 常驻检查 | Host 复用[已有检查命令](../../csrc/commands/runtime.cpp)的元数据读取逻辑并采样硬件。 | 零 Engine 时 Studio 和 Agent 都可以检查本机与模型。 |
| 3. 进程托管 | Host 接管 Engine 的启动、预算和回收，子进程使用双通道。 | 进度、身份核对、卸载和故障隔离可验证，Host CLI 可直接运行。 |
| 4. 并发与故障 | 接入快照、队列上限、非阻塞取消和资源释放通知。 | 通过下表中的并发与故障测试，记录不同平台的查询延迟。 |
| 5a. 移除桌面 Python 依赖 | 逐项迁移[模型适配器](../../app/shared/inference/model-adapter.ts)剩余的资产准备、解码、分析、特殊模板和多模态处理。语音需有原生实现或明确的可选组件。 | 在没有系统 Python 的机器上验收支持的功能，再移除两个桌面入口对 PyInstaller 适配器的要求。 |
| 5b. 移除构建期 Python 依赖 | [打包脚本](../../packaging/build.mjs)改用独立 MLX 原生库和头文件，用 Node 或 CMake 调用 Metal 工具链。Python 对照测试保留在独立 CI 作业。 | 在未安装 Python 和 uv 的干净环境运行 Studio、Agent 发布构建，检查产物及启动流程。 |

Host 迁移不改变公开 HTTP、DSH RPC 或会话数据格式。Python CLI、离线工具和参考测试另行维护。
在迁移每项功能时，用同一组输入比较旧适配器和新实现，尤其检查模板、token 序列和工具调用分片。

## 7. 验收场景

| 测试 | 必须观察到的结果 |
| --- | --- |
| 零模型启动，连续查询硬件并检查模型 | 没有 Engine 子进程，查询返回采样时间，检查过程不加载权重。 |
| 两个并发生成请求，交错插入状态查询，随机拆分 UTF-8 字节并合并多帧 | 每个请求的文本和用量都与其输入对应，查询可以先返回，每个请求仅有一个终态。 |
| 堵住推理连接的读取端，持续查询并发送取消 | 控制通道仍返回状态、取消确认和清理完成通知。记录空闲与拥塞时的 p50、p95、p99 和队列峰值。恢复读取后没有丢失或重复的成功输出。 |
| 在提交前、预填充中、解码中和自然结束时取消 | 不漏取消、不重复释放名额。未被取消的并发请求继续完成。 |
| 停止一个实例上报，再终止进程并重载同一模型 | 旧快照显示过期，其他实例正常。重载获得新实例 ID，迟到的旧帧被丢弃。 |
| 两次并发加载，各自能放入显存但合计超预算 | Host 只批准预算内的加载。失败或卸载后预留恢复，重复提交不会重复占用。 |
| 分别终止 TS、Host 和 Engine | 无孤立 Engine、泄漏的预留或临时文件，无重复生成。 |

构建后运行 `node --test app/server/tests/native-host.test.ts`。测试会创建单层合成模型，检查真实的
Runtime、Host 和 Engine，包含并发取消、重载、崩溃与恢复。非默认构建目录可设置
`TYLOINFER_TEST_HOST` 指向 Host 的绝对路径。没有构建产物时默认跳过。
采样间隔属于初始配置，控制延迟指标要在真实设备上测量后再定。
