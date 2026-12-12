# TypeScript Server 架构

TypeScript Server 使用 `shared/inference` 中的数据库和模型代码，并直接启动 C++ 引擎。它通过私有 Python 进程完成模型相关的数值适配。[服务入口](../../app/server/main.ts) · [原生传输](runtime.md#transport-and-request-lifecycle) · [启动说明](../guide/server.md)

## 1. 设计决定

- 业务流程使用对象的实例方法。
- 所有普通生成统一调用 `model.generate(messages, options)`。
- `Models` 管理集合与对象身份。取得对象不启动推理。
- `Session` 管理消息与生成记录。它不生成内容。
- `Download` 只表示文件获取。加载、配置和生成不创建 Download。
- 私有资源接口使用 `/api`。
- OpenAI 和 Anthropic 是对外推理协议。

这样设计的原因是状态含义不同。下载可以从字节位置继续。生成不能从一个通用进度百分比继续。模型配置只有在实际生效后才算成功。把这些操作放入同一个 Job，会隐藏各自的恢复规则。

## 2. 对象

| 对象 | 拥有的信息 | 实例方法 |
| --- | --- | --- |
| Models | 模型登记、同一模型的对象身份、别名、远端节点、全局配置与资源预留 | `get`、`list`、`register`、`discover`、`configure` |
| Model | 模型文件、加载配置、运行状态、本次请求的资源 | `generate`、`decide`、`realtime`、`load`、`unload`、`configure`、`delete` |
| Sessions | 会话集合、预设、导入 | `get`、`list`、`create`、`import` |
| Session | 有序消息引用、版本、生成记录、活动取消控制器 | `append`、`begin`、`complete`、`cancel`、`fail`、`fork`、`rewind` |
| Message | 角色、正文、思考、工具调用、媒体引用 | 持久数据，不执行生成 |
| Downloads | 下载对象身份、队列、并发限制、磁盘预留 | `create`、`get`、`list`、`start`、`close` |
| Download | 来源、固定版本、文件进度、下载状态、事件序号 | `cancel`、`retry`、`watch`、`snapshot` |
| Media | 媒体索引、内容哈希、文件和文档文字 | `put`、`get`、`read`、`extractDocument` |
| Voice | 固定的语音组件清单、对应 Download | `download`、`status`、`assets` |

同一个 Model 管理文件信息和运行状态。Session 保存会话消息和生成记录。

```mermaid
flowchart LR
    client["Client"] -->|"sends requests to"| api["API"]
    api -->|"gets a model from"| models["Models"]
    models -->|"returns"| model["Model"]
    api -->|"calls generate on"| model
    api -->|"reads and updates"| session["Session"]
    session -->|"orders"| message["Message"]
    message -->|"references"| media["Media"]
    model -->|"controls"| serverEngine["TypeScript Engine"]
    serverEngine -->|"双通道 NDJSON"| nativeHost["C++ Host"]
    nativeHost -->|"双通道 NDJSON"| engine["C++ Engine"]
    model -->|"prepares input with"| adapter["Model Adapter"]
    model -->|"sends HTTP requests to"| remote["Remote Server"]
    api -->|"creates and queries"| download["Download"]
    voice["Voice"] -->|"obtains files through"| download
```

## 3. 模块边界

| 目录 | 职责 | 不拥有的状态 |
| --- | --- | --- |
| `api/` | 路由、协议转换、输入校验、鉴权、监听、静态文件 | 模型进程和会话业务表 |
| `models/` | 模型集合、生成、加载、文件、下载、Hub、缓存和运行资源 | 会话消息顺序 |
| `sessions/` | 消息、版本检查、请求重复检查、生成终态、分支、预设 | 引擎进程 |
| `media/` | 上传、哈希验证、文件读取、文档提取 | 图像或音频的模型张量 |
| `db/` | SQLite 连接、事务、目录独占锁 | 通用任务执行器 |

`Models` 内部负责跨模型预算和远端选择。目前不再增加独立的 Router、Resources 或通用操作中心。`Model` 决定何时加载和卸载模型，由 [Native Host](native-host.md) 管理本地子进程和资源预留。TS 层的 `Engine` 处理消息分发与取消确认。`ModelCache` 隐藏缓存文件格式。`LoadPlanner` 计算加载估算。

每个模块自己写对应业务表。SQLite 事务可以嵌套。事务内部不得执行异步网络请求。

## 4. 生成与取消

无持久会话的请求：

```ts
const model = await models.get(modelId);
for await (const event of model.generate(messages, options)) {
  // API 将事件写入客户端选择的协议。
}
```

持久会话的请求：

1. API 调用 `session.begin()`，检查版本与 requestId。
2. Session 原子保存输入和生成记录，并登记取消控制器。
3. 已结束的重复请求直接回放。运行中的重复请求返回冲突。
4. 新请求取得 Model，并调用 `model.generate()`。
5. API 收集输出。
6. `session.complete()` 在同一事务中提交助手消息和完成状态。
7. API 在提交成功后发送完成事件。

取消先提交时，后续输出不得成为助手消息。完成先提交时，取消不得覆盖完成状态。失败和取消保留输入消息。Server 重启把遗留生成记录标为 `interrupted`，不自动重放。

每个模型请求独立保存输入、取消信号和临时文件。不存在共享的 `currentRequest`。请求名额一直保留到引擎确认结束或子进程退出。仅停止 SSE 输出不等于取消计算。

回退和删除会话后，API 清理相关模型的执行缓存。缓存清理失败不撤销已提交的会话修改。后续生成仍以完整历史为输入。分支共享历史 Message，但使用新的会话身份。

## 5. 本地、远端和数值适配

本地通信是 **UTF-8 NDJSON v1，经 stdin/stdout 传输**。每行一个 JSON。请求 ID 区分并发请求。`result` 是查询结果；`event` 是增量；`done` 是结束；`error` 是错误。日志单独写入 stderr。协议帧与事件队列都有上限。

C++ 引擎负责模型计算、线程调度和缓存。

远端调用目标 Server 的 `/api/models/:id/generate`。请求携带完整消息快照。受控媒体转成内嵌内容。持久 Session 归接收原始请求的 Server 管理。节点凭证从指定环境变量读取。

远端失败后，只能在尚未向客户端发出任何增量时选择本地回退。正文、思考和工具调用都算增量。远端模型没有本机文件时，明确拒绝本机删除或加载操作。

`app/python/adapters/model_worker.py` 是私有数值适配进程。它使用逐行 JSON，承担以下模型相关能力：

- tokenizer 资产准备与缓存 token 解码。
- 特殊模型的提示编码、思考解析和工具调用解析。
- 图像、视频和音频张量预处理。
- 模型文件数值分析与缓存尺寸计算。
- 硬件探测中的平台库调用。
- 实时音频的 Mel 特征和 Token2Wav 声音合成。

适配进程按请求返回数值处理结果。会话和数据库由 TypeScript Server 管理。

实时语音通过 `/api/models/:id/realtime` WebSocket 连接。认证使用子协议，不把密钥放入 URL。Model 包装原生通道；适配器把 PCM 转成 Mel，并把音频 token 转成 PCM。音频历史达到 30 分钟时明确要求重新连接。

## 6. 下载与模型操作

Download 保存字节进度和自己的事件。取消后保留分片。显式重试保留下载 ID。重启恢复排队或中断的下载，不恢复用户取消的下载。Range 不可用时重新下载该文件，不把完整响应追加到分片。

下载先检查路径与磁盘预留。完整文件经过大小和 SHA-256 检查后发布。未知的已有文件不得覆盖。不同下载可以共用目录，但不得同时写同一个文件。凭证不跨来源转发。

模型加载、卸载和配置等待对象方法的结果，不返回通用操作 ID。忙碌模型的配置和删除有互斥检查。配置失败不能把未生效值发布为运行事实。文件删除要求重新验证删除 token 与文件身份。

全局配置包含默认加载选项、模型数量、请求数量、内存预算和远端选择。加载估算返回真实探测结果；缺少信息时返回不可用原因。不得把模型文件大小直接当成常驻内存大小。

`LoadPlanner` 分别检查 GPU、RAM 和 SSD 的容量。私有 `KvBudget` 计算普通 KV 和 QSA 的分层预算。自动上下文选择在每一步使用同一套预算公式。QSA 依赖引擎输出的 `qsa_cache_layout`；缺少布局或版本不支持时明确拒绝估算，不猜测尺寸。SSD 容量来自缓存目录所在卷的可用空间。

数值回归测试把 TS 预算结果与保留的 Python 数值函数逐项比较。公式一致不代表真实设备一定能加载该上下文。实际分配与失败结果仍由原生引擎决定。

Voice 记录六个语音文件对应的 Download ID。下载完成后，语音适配器直接打开下载目录。加载文件失败时，语音请求返回错误。

## 7. 接口

| 功能 | 入口 |
| --- | --- |
| 标准推理 | `/v1/chat/completions`、`/v1/messages`、`/v1/models` |
| 服务身份 | `/health`、`/api/server` |
| 模型集合与全局配置 | `/api/models`、`/api/models/discover`、`/api/models/configuration` |
| 单个模型 | `/api/models/:id` 下的 `/generate`、`/decide`、`/realtime`、`/load`、`/unload`、`/configuration` |
| 模型文件与分析 | 模型下的 `/files`、`/analysis`、`/load-plan`、`/deletion` |
| 缓存 | 模型下的 `/cache`、`/cache/entries`、`/cache/text` |
| 会话 | `/api/sessions`，会话下的 `/messages`、`/generate`、`/requests`、`/fork`、`/rewind`、`/archive`、`/export` |
| 预设 | `/api/presets` |
| 下载 | `/api/downloads`，下载下的 `/cancel`、`/retry`、`/events` |
| 来源查询 | `/api/hub` 下的来源、官方目录、解析和探测入口 |
| 媒体和文档 | `/api/media`、`/api/documents` |
| 语音文件 | `/api/voice`、`/api/voice/download` |
| 运行查询 | `/api/resources`、`/api/hardware`、`/api/metrics`，模型下的 `/status`、`/capabilities`、`/logs` |
| 配置 | `/api/aliases`、`/api/nodes`、`/api/profiles` |
| 鉴权和监听 | `/api/keys`、`/api/server/authentication`、`/api/server/listener` |

## 8. 运行与交付

Node.js 24.22.3 或更新的 Node 24 运行 TS Server。SQLite 使用 `node:sqlite`。运行时只保留必要的 WebSocket、PDF 和 DOCX 依赖。

桌面进程启动 Node。打包包含 Node、编译后的 TS、依赖和私有模型适配器。桌面通过服务 UUID 与 PID 核对自己启动的进程。stdin 关闭会触发正常退出。

独立启动默认使用 `~/.tyloinfer-ts`。桌面使用原应用数据根目录下的新 `ts` 子目录。`owner.sqlite` 持有操作系统文件锁，进程退出时由 SQLite 释放。`server.sqlite` 保存新业务数据。

Studio 通过 Server 的资源接口管理会话和语音组件。Agent 插件直接调用 `shared/inference` 中的模型和下载代码，不经过 Server。

验证分开记录：新 Server 的自动测试覆盖协议、事务、取消、路径、恢复和权限；浏览器测试覆盖现有管理页面；Electron 的 Node.js 测试覆盖桌面进程接线。真实 GPU 推理、真实语音权重、跨平台发行包仍需在对应环境验收。模拟引擎通过不能替代硬件验收。
