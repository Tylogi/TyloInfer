# 请求契约与输入/输出准备架构（`csrc/engine/requests/`）

本文档定义 `csrc/engine/requests/` 的目录边界、公共零重依赖契约层、文本处理子系统（`text/`）与媒体预处理子系统（`media/`）的职责与不变量。

---

## 1. 职责边界

| 拥有 | 不拥有 |
| --- | --- |
| 引擎公开的请求、结果、事件、能力与错误值类型（DTO） | 外部传输协议（NDJSON / HTTP / JSON 序列化归 `transport/`） |
| 聊天模板渲染、分词/反分词、语法/JSON Schema 约束生成与增量输出解析（`text/`） | 请求排队、准入控制、取消协调与批处理编排（归 `scheduler/`） |
| 多模态输入（图像/视频/音频 Mel）的帧规划与张量预处理（`media/`） | 模型权重、KV/Recurrent 状态、设备计算与 `Executor` |
| 面向决策（Decision）与双工（Duplex）的输入准备与文本解码 | 产品会话持久化与认证鉴权（归 `app/`） |

---

## 2. 目录与文件布局

```text
csrc/engine/requests/
  chat.h             # 零第三方依赖的第一方聊天 DTO（消息、工具、差异、推理格式、ChatInput）
  capabilities.h     # 模型能力与聊天模板能力纯值结构（MfqModelCapabilities / ChatTemplateCapabilities）
  sampling.h         # 采样参数纯值结构（MfqSamplingParams）
  media.h            # 架构无关的多模态/双工输入值结构（MfqMultimodalInput / MfqDuplex*）
  decision.h         # 决策请求与结果纯值结构（DecisionText / DecisionTokens / DecisionReadResult）
  constraint.h       # Token 约束抽象接口（MfqTokenConstraint / MfqTokenConstraintPtr）
  request.h          # 引擎请求契约（InferenceInput / InferenceRequest / EngineRequest / SessionCommand 等）
  result.h           # 引擎结果与流式事件契约（InferenceMetrics / InferenceResult / TokenOutput / EngineEvent / Output）
  progress.h         # 加载与准备进度回调值类型
  policy.h/.cpp      # 请求级校验与默认限制策略
  emitter.h/.cpp     # 增量 UTF-8 文本发射器（TextEmitter）
  output.h/.cpp      # 引擎侧增量输出与工具调用状态机（InferenceOutput，私有解析态 Pimpl 隔离）
  processor.h/.cpp   # 输入准备门面（TextProcessor，Pimpl 隔离内部模板与分词器实现）
  tokenizer.h/.cpp   # 分词器门面与身份标识（MfqTokenizer / tokenizer_id.h / tokenizer_identity.h）
  text/              # 私有文本引擎子系统：分词/词表/GBNF 语法/Jinja 模板/PEG & 自动工具解析/DSML/HF 适配（直接消费 requests/chat.h 原生类型）
  media/             # 私有媒体预处理子系统：网格视觉/图像切片/音频 Mel/MiniCPM 预处理/AVFoundation 采样/媒体配置
```

---

## 3. 依赖白名单与黑名单

| 文件集合 | 允许 `#include` | 明确禁止（黑名单） |
| --- | --- | --- |
| **公共契约头**（`chat.h`、`capabilities.h`、`sampling.h`、`media.h`、`decision.h`、`constraint.h`、`request.h`、`result.h`、`progress.h`） | 仅 C++ 标准库基础头、`requests/` 同级纯值头、`engine/metrics.h`、`engine/generation/mtp/metrics.h`、`engine/error.h` | **`requests/text/` 私有头（模板/Jinja/PEG 解析器）**、`nlohmann/json*.hpp`、`<fstream>`、`tensor.h`、`engine/engine.h`、`transport/`、`models/`、`weights/`、`backends/` |
| **门面头**（`processor.h`、`output.h`、`tokenizer.h`、`emitter.h`、`policy.h`） | 上述公共契约头、少量前向声明（如 `ModelSource`、`DecisionSpec`） | `requests/text/` 私有头（Jinja/PEG）、`nlohmann/json*.hpp`、`<fstream>`、`transport/`、`backends/` |
| **`requests/text/*.cpp`** | `requests/` 公共头、`requests/text/` 内部头（含 Jinja/PEG 解析器）、`engine/tensor/encoding/ggml/`（读取 GGUF 词表元数据）、`mfq::json`（仅 `.cpp`） | `transport/`、`host/`、`engine/models/`、`engine/weights/`、`engine/backends/` |
| **`requests/media/*.h`** | C++ 标准库、`requests/media.h`、`engine/tensor/types.h` | `nlohmann/json*.hpp`、`<fstream>`、`backends/`、`transport/` |
| **`requests/media/*.cpp`** | `requests/media/*.h`、`mfq::json`（仅 `.cpp`）、`<fstream>`、平台媒体框架（如 macOS `AVFoundation`，仅对应 `.mm`） | `engine/backends/`、`engine/scheduler/`、`transport/` |

---

## 4. 公共契约与核心类型设计

### 4.1 第一方对话 DTO（`chat.h`）

`engine/requests/chat.h` 是引擎内部（含 `requests/text/`）与外部传输层之间关于对话消息、工具调用和流式增量的**唯一公共词汇表**，全部类型位于 `tyloi::engine` 命名空间，使用去冗余扁平命名与纯 C++ 标准库值类型，不依赖任何第三方或模板解析器内部类型（不存在双套 DTO 转换层）：

| 类型 | 核心字段 | 语义 |
| --- | --- | --- |
| `ToolCall` | `name`, `arguments`, `id`（均为 `std::string`） | 单个工具调用结构 |
| `ContentPart` | `type`, `text` | 多部分消息内容片段（文本或 `media_marker`） |
| `Message` | `role`, `content`, `content_parts`, `tool_calls`, `reasoning_content`, `tool_name`, `tool_call_id`, `extra_fields`（`std::map<std::string, std::string>`） | 单条对话消息值对象 |
| `MessageDiff` | `reasoning_content_delta`, `content_delta`, `tool_call_index`, `tool_call_delta` | 单步增量输出差异 |
| `Tool` | `name`, `description`, `parameters`（JSON schema 字符串） | 工具定义 |
| `ToolChoice` | `Auto`, `Required`, `None` | 工具选择策略枚举 |
| `ReasoningFormat` | `None`, `Auto`, `DeepSeek`, `DeepSeekLegacy` 等受控枚举 | 思考内容解析模式 |
| `Continuation` | `None`, `Auto`, `Reasoning`, `Content` | 末条消息续写模式 |
| `TemplateInputs` | `messages`, `grammar`, `json_schema`, `add_generation_prompt`, `continue_final_message`, `use_jinja`, `tools`, `tool_choice`, `parallel_tool_calls`, `reasoning_format`, `enable_thinking`, `now`, `chat_template_kwargs`, `add_bos`, `add_eos`, `force_pure_content` | 聊天模板渲染所需完整输入值 |
| `ChatInput` | `template_inputs`, `preformatted_prompt`, `parallel_tool_calls` | 提交给引擎的对话请求输入（与 `InferenceInput` / `media::Input` 区分） |

### 4.2 准备前 vs 准备后请求分离（`request.h`）

- **`InferenceInput`**（准备前，由 `transport/` 或嵌入式调用方提交）：持有原始文本/对话消息（`ChatInput`）、`MfqSamplingParams`、`MfqPromptCachePlan`、可选 `MfqMultimodalInput`、停止词与流控标志。
- **`InferenceRequest`**（准备后，由 `TextProcessor::prepare()` 产出，供 `scheduler/` 与 `generation/` 消费）：
  - 持有已分词的 `prompt`（`std::vector<std::int64_t>`）、`stop_token_ids`、`preserved_tokens`、`MfqTokenConstraintPtr`、多模态输入。
  - 输出解析配置通过**不透明只读句柄 `std::shared_ptr<const ParserPlan>`** 持有：`ParserPlan` 仅在 `requests/text/` 内部定义具体结构，`chat.h` 只做前向声明。除 `processor.cpp`（构造）与 `output.cpp`（消费）外，任何模块不感知 PEG/Jinja 解析参数。
- **`EngineRequest`**：`RequestId` + `InferenceInput` + 可选 `deadline` + `priority` + 可选 `DecisionText`。生产路径始终提交原始文本/媒体，由引擎在准入阶段使用当前活跃的 `TextProcessor` 分词，禁止跨模型重载复用旧分词结果。

### 4.3 结果、增量与异步输出句柄（`result.h`、`output.h`）

- **`TokenOutput` / `OutputDelta`**：持有新提交的 `token_ids` 与 `std::vector<MessageDiff>`。
- **`InferenceResult`**：聚合完整文本、`reasoning_text`、`std::vector<ToolCall>`、`finish_reason`、`completion_tokens`、`client_connected`、`cancelled`。
- **`EventData`**：`std::variant<PrefillProgress, OutputDelta, UsageUpdate, Completed, Cancelled, Failed, DecisionReadResult>`；终态事件仅携带汇总指标与结束原因，不重复拷贝完整输出正文以保证终态帧体积有界。
- **`InferenceOutput`**：引擎侧单请求输出解析器，通过私有 `struct ParserState; std::unique_ptr<ParserState>` 隐藏内部模板/PEG 增量解析状态。`append()` 与 `finish()` 仅返回值而不直接写传输通道。
- **`Output`**：调用方阻塞/限时读取 `EngineEvent` 序列的句柄；在完成、取消及异步清理彻底结束前保持请求/实例必要依赖存活。

---

## 5. `text/` 与 `media/` 子系统内部契约

### 5.1 `requests/text/`（私有文本引擎实现）
- 内部包含分词器实现（`mfq_vocab`、`mfq_grammar`、`mfq_text.h` C ABI）、HF 分词器适配、Jinja2 词法/语法/求值器、PEG & 自动工具调用解析器、DSML 解析。
- **直接消费第一方原生 DTO**：模板渲染、流式增量解析（`MessageDiff` 计算）与语法约束构造直接使用 `engine/requests/chat.h` 定义的 `Message` / `ToolCall` / `MessageDiff` / `Tool` / `TemplateInputs` 等原生类型，不维护孪生 `common_chat_*` DTO 或转换适配层；仅将重实现类型（Jinja AST/求值器、PEG 解析器、`ParserPlan` 定义）严格封装在 `requests/text/` 私有头与 `.cpp` 中。
- 读取 GGUF 内嵌词表元数据时，仅单向调用 `engine/tensor/encoding/ggml/`，不依赖 `weights/` 或 `models/`。

### 5.2 `requests/media/`
- 按 `MfqModelCapabilities::media_processor` 路由到具体处理器（MiniCPM-o、DeepSeek-V4/V4.1、Grid Vision、LFM3/D1 等），提供帧采样规划（`plan_media`）与张量预处理（`prepare`）。
- 头文件（`prepare.h`、`profile.h`）只声明纯 C++ 规划/结果值结构与函数签名；JSON 配置解析与文件读取完全在 `.cpp` 内完成。
- 平台相关视频解码（如 macOS `avfoundation.mm`）作为 `requests/media/` 的平台私有实现，仅在对应平台由 CMake 编入。

---

## 6. 关键不变量与错误边界

1. **准入期分词**：所有生产请求的模板渲染与分词必须在 `Scheduler` 准入时针对当前已加载模型执行，确保与重载边界严格一致。
2. **输出解析顺序与尾部冲刷**：`InferenceOutput::finish()` 必须在写入最终前缀快照前冲刷解析器滞留的尾部字符；停止词与工具调用边界解析对同一 token 序列具有确定性。
3. **取消检测点隔离**：`InferenceOutput::poll_cancellation` 仅由执行线程在 prefill 层间或准备阶段边界轮询，不持有传输写锁；内部清理失败通过 `cleanup_failure` 显式上报并在发布终态前检查。
4. **结构化输入错误**：所有输入/模板/上下文超限/前缀缓存未命中错误统一抛出 `InferenceInputError(InferenceInputErrorCode, message, field)`，由上层确定性映射为协议错误码，不污染引擎健康态。
5. **决策与生成校验隔离**：Decision 请求独立校验标签表与词表一致性及长度限制，条件标签概率与全词表置信度语义保持分离。

---

## 7. 机器可校验门禁

| 门禁项 | 校验标准 |
| --- | --- |
| **R1. 零内部泄漏** | `requests/*.h`（不含 `requests/text/`）与 `requests/media/*.h` 中 `requests/text/` 私有头、`jinja/*`、`peg-parser.h`、`nlohmann/json*.hpp`、`<fstream>` 出现次数 = `0` |
| **R2. 扇出上限** | 全仓 `compile_commands.json` 中传递包含 `jinja/runtime.h` 的 TU 数 ≤ `20`（仅限 `requests/text/` 及其单测） |
| **R3. 单向依赖** | `requests/` 对 `transport/`、`host/`、`engine/models/`、`engine/weights/`、`engine/backends/` 的 `#include` 数 = `0` |
| **R4. 契约测试** | 模板渲染、工具调用流式 diff、推理内容剥离、UTF-8 多字节截断、GBNF/JSON Schema 约束、Decision 校验与错误码映射单测全绿 |
