# OpenAI API 协议兼容与 Thinking 层级重构方案

> 状态：设计草案（确认第 5 节开放问题后实施）
> 原则：最小改动、不造多余抽象、单一事实来源

---

## 1. 目标与边界

本轮重构只解决三件事：
1. **删除 `chat_template_kwargs` 及同类垃圾扩展**，保留生态扩展（`top_k`、`repetition_penalty`、`video_url`）。
2. **模型 Thinking 档位按开源模型族静态写死**，外部全链路统一只用 `reasoning_effort`。
3. **补齐 OpenAI API 兼容缺口**，修复请求校验过严、流式协议偏差与输出解析吞正文 Bug。

---

## 2. API 扩展清理清单

| 扩展项 | 当前位置 | 处理 | 原因 |
|---|---|---|---|
| `chat_template_kwargs` / `options.template` | `generation.ts`、`validation.ts`、`protocol.ts`、`inference.proto`（含 `DecideRequest`） | **彻底删除** | 无类型逃生舱、可覆盖 Jinja 保留键、引发 thinking 双轨分裂 |
| `reasoning_format`（公开 API） | `generation.ts`、`validation.ts` | **公开 API 删除** | llama.cpp 内部概念，且对 Qwen/GLM/DeepSeek 已被 `model.ts` 覆盖 |
| `X-TyloInfer-Output-Budget` | `generation.ts`、`server.ts` | **彻底删除** | 私有 Header 覆盖标准 `max_tokens`/`max_completion_tokens` |
| `X-TyloInfer-Session-Id` | `generation.ts`、`server.ts` | **从 `/v1` 删除** | 劫持无状态 OpenAI 接口；持久化会话统一走 `/api/sessions/{id}/generate` |
| 响应顶层 `mfq_metrics` | `generation.ts` | **从 `/v1` 删除** | 污染 OpenAI 响应且用旧代号；指标走 `/api/models/:id/generate` 与 `/api/metrics` |
| `enable_mtp`、`mtp_max_draft_tokens`、`enable_vision` | `generation.ts` | **移出 `/v1`** | 运行时策略，仅保留在 `/api/*` 与模型配置 |
| 私有 `mediaId` content part | `sessions/validation.ts` | **移出 `/v1`** | 内部存储 ID，仅在 `/api/*` 允许 |
| **`top_k`、`repetition_penalty`、`video_url`** | `generation.ts`、`sessions/validation.ts` | **保留（生态扩展）** | 本地推理生态常用扩展，允许 `null` |

---

## 3. Thinking 层级重构（静态写死 + 统一 `reasoning_effort`）

### 3.1 静态模型档位表（废弃运行时模板子串猜测）

TyloInfer 支持加载的模型族在 `csrc/engine/models/load.cpp` 中是封闭的。废弃 `csrc/engine/text/processor.cpp` 的 `source.find()` 猜测与 `tokenizer_inspect.cpp` 的重复逻辑，直接按模型族写死两个字段：

```protobuf
// protocol/spec.proto -> RuntimeInfo（复用原有字段号 7、8，不新增 message）
repeated string thinking_levels = 7;  // 有序允许档位；空 = 不支持思考；含 "none" = 可关闭
string default_thinking_level = 8;    // 默认档位（非空时必为 thinking_levels 之一）
```

静态表范围（覆盖 `csrc/engine/models/load.cpp` 全量家族，实施时对照各模型官方 `chat_template.jinja` 填入精确值）：

| 模型族 | 典型模型 | `levels` | `default_level` |
|---|---|---|---|
| `qwen35` | Qwen3.5 / Qwen3.8 / SenseNova-Loop-9B | `["none", "on"]` | 按官方模板写死 |
| `qwen4` / `qwen4_exp` | Qwen4-35B-A3B / Qwen3.8-Flash-Next | 按官方模板写死 | 按官方模板写死 |
| `deepseek_v4` / `deepseek_v41` | DeepSeek V4 / V4.1 Flash | `["none", "on"]` | `"on"` |
| `glm5_next` / `glm_dsa` | GLM5–5.3 | `["none", "on"]` | 按官方模板写死 |
| `gemma4` | Gemma 4 | `["none", "on"]` | 按官方模板写死 |
| `nemotron_h` | Nemotron-H | 按官方模板写死 | 按官方模板写死 |
| `hy4_flash` / `inkling2` | HY4 Flash / Inkling-2-Mini | 按官方模板写死 | 按官方模板写死 |
| `minicpmo45` / `minicpmo_tts` | MiniCPM-o 4.5 | 按官方模板写死（语音/双工强制关闭） | 按官方模板写死 |
| `lfm3` | LFM3 D1（决策模型） | `[]` | `""` |

- 未注册的未知模型默认 `levels = []`（不猜测）。
- `tokenizer_inspect.cpp` 与 `TextProcessor` 共用同一份静态表。

### 3.2 请求流转与解析一致性

1. **Proto（`protocol/inference.proto`）**：
   - 删除 `ChatInput.chat_template_kwargs`、`DecideRequest.chat_template_kwargs`；
   - 将 `SamplingParams.enable_thinking` 替换为 `optional string reasoning_effort`。
2. **C++（`csrc/engine/text/processor.cpp`）**：
   - `levels` 为空：未传或 `"none"` → `enable_thinking = false`；其他值 → 报错 `400 unsupported_reasoning_effort`。
   - `levels` 非空：
     - 未传 → 取 `default_level`；
     - 校验目标档位在 `levels` 内（纯开关模型收到 `low/medium/high` 等按第 5 节开放问题 #1 处理），不在则报错 `400 unsupported_reasoning_effort` 并列出 `levels`；
     - 统一算出 `enable_thinking = (level != "none")`，同时写入 `work.sampling.enable_thinking` 与 `chat.template_inputs.enable_thinking`（渲染、`format.cpp` 解析、DeepSeek 前缀缓存三处完全一致）；
     - 多档位模型把 `reasoning_effort` 注入 Jinja 模板（关闭词为 `"no_think"` 的个别模板直接一行映射）。
3. **TS 输出解析（`app/shared/inference/model-output.ts`）**：
   - 去掉对 `options.template?.enable_thinking` 的读取，改由 `options.reasoningEffort` 判断；
   - 修复 `qwen`/`glm`（`reasoningFormat: 'auto'`，C++ 已切分 `<think>`）默认以 `thinking = true` 启动导致无思考/空思考时吞掉正文的 Bug：仅在 `reasoningFormat === 'none'`（DSML）或观测到 `<think>` 标签时在 TS 侧切分。
4. **上层调用方（直接读 `{ levels, default_level }`，只传 `reasoningEffort`）**：
   - **Shared**（`protocol.ts`、`model.ts`、`rpc/inference.ts`）：删 `template`/`reasoningFormat`，加 `reasoningEffort` 与 `stop`；`runtimeView()` 直接透出 `thinking: { levels, default_level }`。
   - **Web Studio**（`useChatInference.ts`、`ChatToolbar.tsx`、`responses.ts`、`configuration.ts`）：删掉损坏的 `effort?.supported ?? thinkingSupported` 与死掉的 `sampling_defaults?.enable_thinking`；`[]` 隐藏，`["none", "on"]` 显示开关，多档位显示下拉框，默认选中 `default_level`。
   - **DSH 插件**（`app/plugins/host/engine.ts`、`provider-settings.tsx`）：删掉 `thinkingTemplate()` 和死掉的 `sampling_defaults`；直接映射 `levels`（`"none"` 显示 `"off"`，`"on"` 显示 `"default"`），默认 `default_level`；历史配置 `'off'` 读兼容为 `'none'`。
   - **Anthropic `/v1/messages`**（`generation.ts`）：`disabled` → `"none"`，`adaptive`/`enabled` → 默认开启档位（多档位用 `default_level`，开关型用 `"on"`）。

---

## 4. OpenAI API 协议兼容补齐

不新建多余的适配层文件，直接在现有的 `app/server/api/generation.ts`、`app/server/sessions/validation.ts`、`app/server/api/server.ts` 上做精准收敛。

### 4.1 `POST /v1/chat/completions` 请求兼容
- **放弃顶层严格 `unknown_field` 白名单**：OpenAI SDK 字段持续演进（`user`、`metadata`、`store`、`service_tier`、`prompt_cache_key`、`safety_identifier`、`verbosity`、`include_obfuscation` 等），对 `/v1/chat/completions` 不再因未知扩展字段直接报 `400`，只校验已支持字段和明确的语义冲突项：
  - `n` 仅允许 `1` 或 `null`；
  - `logprobs === true`、`top_logprobs != null`、非空 `logit_bias`、非 `["text"]` 的 `modalities` 返回 `400 invalid_request_error`（无害默认值如 `logprobs: false/null`、`logit_bias: null/{}` 直接放行）。
- **打通 `stop`**：支持 `string | string[] | null`（最多 16 项），透传到已就绪的 gRPC `stopSequences`（`rpc/inference.ts` 不再写死 `[]`）。
- **所有可选字段接受 `null`**：`max_tokens`、`max_completion_tokens`、`temperature`、`top_p`、`top_k`、`repetition_penalty`、`presence_penalty`、`frequency_penalty`、`seed`、`stop`、`tools`、`tool_choice`、`parallel_tool_calls`、`response_format`、`stream_options`、`reasoning_effort` 为 `null` 时等价于省略（修复 `{ max_tokens: null, max_completion_tokens: 100 }` 误报冲突）。
- **`messages` 与 `tools` 修复**（复用 `sessions/validation.ts` 的 `messages()`，加一个 `allowMediaId` 选项区分 `/v1` 与 `/api`）：
  - 允许 **`role: "developer"`**（C++ `format.cpp` 已支持）；
  - 允许 `assistant` 省略 `content`（`undefined`）或 `content: null`；
  - 允许消息中的可选字段为 `null`（`name`、`tool_call_id`、`reasoning_content`、`tool_calls`），忽略客户端回传的无害字段（`refusal`、`annotations`、`audio`、`tool_calls[].index`），不改动 proto 新增 `ChatMessage.name`；
  - `tools[].function` 允许 `description`/`parameters`/`strict` 为 `null`；
  - 参数校验失败统一返回 HTTP `400`（修正 `model-output.ts`、`rpc/inference.ts` 误返 `422`），放宽 `model-output.ts` 过严的 8192 字符工具描述上限。

### 4.2 响应、SSE 与 `/v1/models` 修复
- **SSE 首块**：发出 `delta: { role: "assistant", ... }`。
- **标准字段补全**：
  - 流式与非流式每个 choice 补全 `logprobs: null`；
  - 非流式 `message` 补全 `refusal: null`，纯 `tool_calls` 无文本时 `content: null`；
  - `stream_options.include_usage: true` 时普通块带 `usage: null`，末尾 chunk 为 `choices: []` + 完整 `usage`；
  - `/v1/chat/completions` 流式错误改发纯 `data: {"error": ...}\n\n`（不发 `event: error`）；
  - `ServerError` 增加可选 `param?: string`，`/v1` 参数校验错误填入具体字段名。
- **`GET /v1/models` 协议识别**（`server.ts`）：仅在请求带 `anthropic-version` 头时返回 Anthropic 格式，不再凭 `x-api-key` 误判 OpenAI 客户端。

---

## 5. 决策记录（Decisions）

1. **纯开关思考模型收到具体 `reasoning_effort` 档位时的行为**：
   - **已采用方案 A**：纯开关思考模型（`["none", "on"]`）收到 `low`/`medium`/`high` 等非 `none` 档位时映射为 `"on"`（兼容 Cursor/Codex/LiteLLM 等客户端），`"none"` 关闭。
2. **端点范围**：
   - **已确认**：旧版 OpenAI 接口（如 `/v1/completions`、`raw_prompt` 等）**不实现**；聚焦 `/v1/chat/completions` 与 `/v1/models`（`/v1/responses` 待定，不纳入本轮）。
3. **流式 `tool_calls`**：
   - 按 OpenAI 标准**实时增量吐出** `delta.tool_calls`（解决超时和标准兼容，妥善处理截断/`length`/错误）。

---

## 6. 实施顺序

1. **C++ & Proto**：`spec.proto` / `inference.proto` 更新并重新生成 → 按模型族写死静态 `{ levels, default_level }` 表并改写 `processor.cpp` / `tokenizer_inspect.cpp` / `worker/*` → C++ 单测。
2. **Shared & Server**：更新 `rpc/inference.ts`、`model.ts`、`model-output.ts` → 在 `generation.ts`、`sessions/validation.ts`、`server.ts` 完成垃圾扩展清理与 OpenAI 兼容补齐 → 更新 `api.test.ts`、`verify-live.ts`、`docs/api/http.md`。
3. **Web & DSH 插件**：适配 `{ levels, default_level }` 与单一 `reasoningEffort` → 前端与插件单测。
