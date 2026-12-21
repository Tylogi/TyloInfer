import { randomUUID } from "node:crypto";
import type { GenerationEvent, Message, ToolCall, Usage } from "../../shared/inference/types.ts";
import type { Models } from "../../shared/inference/models/models.ts";
import type { BeginGeneration } from "../sessions/types.ts";
import type { Sessions } from "../sessions/sessions.ts";
import { HttpRequest } from "./http.ts";
import {
  decision,
  generationOptions,
  integer,
  messages,
  object,
  string,
  systemOne,
} from "./validation.ts";
import { errorMessage, ServerError } from "../../shared/inference/errors.ts";

export class GenerationResult {
  readonly message: Message = { role: "assistant", content: "" };
  finishReason = "stop";
  usage: Usage | undefined;
  metrics: Record<string, unknown> | undefined;
  completed = false;
  readonly #tools = new Map<number, ToolCall>();

  accept(event: GenerationEvent): void {
    if (event.delta?.content)
      this.message.content = String(this.message.content) + event.delta.content;
    if (event.delta?.reasoning_content)
      this.message.reasoning_content =
        (this.message.reasoning_content ?? "") + event.delta.reasoning_content;
    for (const delta of event.delta?.tool_calls ?? []) {
      let call = this.#tools.get(delta.index);
      if (!call) {
        call = {
          id: "",
          type: "function",
          function: { name: "", arguments: "" },
        };
        this.#tools.set(delta.index, call);
      }
      if (delta.id) call.id = delta.id;
      if (delta.function?.name) call.function.name += delta.function.name;
      if (delta.function?.arguments)
        call.function.arguments += delta.function.arguments;
    }
    if (this.#tools.size)
      this.message.tool_calls = [...this.#tools.entries()]
        .sort(([a], [b]) => a - b)
        .map(([, call]) => call);
    if (event.finish_reason) this.finishReason = event.finish_reason;
    if (event.usage) this.usage = event.usage;
    if (event.metrics) this.metrics = event.metrics;
    if (event.event === "complete") this.completed = true;
  }

  check() {
    if (!this.completed)
      throw new ServerError(
        502,
        "incomplete_generation",
        "The model ended without a completed result",
      );
  }

  json(): unknown {
    return {
      message: this.message,
      finishReason: this.finishReason,
      usage: this.usage,
      metrics: this.metrics,
    };
  }
}

export class GenerationController {
  readonly #models: Models;
  readonly #sessions: Sessions;

  constructor(models: Models, sessions: Sessions) {
    this.#models = models;
    this.#sessions = sessions;
  }

  async decide(http: HttpRequest, modelId?: string) {
    if (modelId !== undefined) {
      const input = decision(http.request.body);
      const model = await this.#models.get(modelId);
      return model.decide(input, { signal: http.signal });
    }
    const input = systemOne(http.request.body);
    const model = await this.#models.get(string(input.model, "model", 512), "public");
    const result = await model.decide(input, { signal: http.signal });
    return { ...result, model: model.name };
  }

  async generate(http: HttpRequest, modelId: string) {
    const input = object(http.request.body, ["messages", "options", "stream"]);
    const history = messages(input.messages);
    const options = generationOptions(input.options);
    if (input.stream !== undefined && typeof input.stream !== "boolean")
      throw new ServerError(400, "invalid_stream", "stream must be boolean");
    const model = await this.#models.get(modelId);
    const result = new GenerationResult();
    for await (const event of model.generate(history, {
      ...options,
      signal: http.signal,
    })) {
      result.accept(event);
      if (input.stream) await http.event(event.event, event);
    }
    result.check();
    if (input.stream) http.reply.raw.end();
    else http.reply.send(result.json());
  }

  async session(http: HttpRequest, sessionId: string) {
    const input = object(http.request.body, [
      "requestId",
      "expectedRevision",
      "model",
      "messages",
      "options",
      "stream",
    ]);
    const requestId = string(input.requestId, "requestId", 128);
    const modelId = string(input.model, "model");
    const options = generationOptions(input.options);
    const history = messages(input.messages);
    const expectedRevision = integer(
      input.expectedRevision,
      "expectedRevision",
    );
    if (input.stream !== undefined && typeof input.stream !== "boolean")
      throw new ServerError(400, "invalid_stream", "stream must be boolean");
    const result = new GenerationResult();
    const record = await this.runSession(
      http, sessionId,
      { requestId, expectedRevision, model: modelId, messages: history, options },
      result,
      async event => {
        if (input.stream && event.event !== "complete") await http.event(event.event, event);
      },
      !!input.stream,
    );
    const session = this.#sessions.get(sessionId);
    const output = {
      request: record,
      session: session.snapshot(),
      messages: session.messages(),
      ...(result.completed ? { result: result.json() } : {}),
    };
    if (input.stream) {
      await http.event("complete", output);
      http.reply.raw.end();
    } else http.reply.send(output);
  }

  private async runSession(
    http: HttpRequest,
    sessionId: string,
    input: BeginGeneration,
    result: GenerationResult,
    onEvent: (event: GenerationEvent) => Promise<void>,
    emitAccepted = false,
  ) {
    http.signal.throwIfAborted();
    const session = this.#sessions.get(sessionId);
    const { requestId } = input;
    const plan = session.prepare(input);
    if (plan.replay) return plan.replay.record;
    const model = await this.#models.get(input.model);
    http.signal.throwIfAborted();
    const accepted = plan.start({ deferMedia: true });
    if (!accepted.started) return accepted.record;
    const signal = AbortSignal.any([http.signal, accepted.signal!]);
    let pending = accepted.pendingInput;
    const accept = async () => {
      signal.throwIfAborted();
      pending?.commit();
      pending = undefined;
      if (emitAccepted)
        await http.event("accepted", { requestId, session: session.snapshot() });
    };
    try {
      if (!pending) await accept();
      for await (const event of model.generate(accepted.messages, {
        ...input.options,
        sessionId,
        signal,
      }, pending ? accept : undefined)) {
        result.accept(event);
        await onEvent(event);
      }
      result.check();
      const record = session.complete(requestId, result.message, {
        ...result.metrics,
        usage: result.usage,
      });
      if (record.state !== "completed")
        throw new ServerError(
          409,
          "generation_cancelled",
          "Generation was cancelled before its output was committed",
        );
      return record;
    } catch (error) {
      if (signal.aborted)
        session.cancel(requestId);
      else if (pending) pending.discard();
      else session.fail(requestId, errorMessage(error));
      throw error;
    } finally {
      session.release(requestId);
    }
  }

  async openai(http: HttpRequest): Promise<void> {
    const input = object(http.request.body, [
      "model",
      "messages",
      "stream",
      "stream_options",
      "max_tokens",
      "max_completion_tokens",
      "temperature",
      "top_p",
      "top_k",
      "presence_penalty",
      "frequency_penalty",
      "repetition_penalty",
      "seed",
      "tools",
      "tool_choice",
      "response_format",
      "reasoning_effort",
      "reasoning_format",
      "chat_template_kwargs",
      "n",
    ]);
    const budget = http.request.headers["x-tyloinfer-output-budget"];
    if (budget !== undefined) {
      if (typeof budget !== "string" || (budget !== "default" &&
          (!/^[0-9]+$/.test(budget) || Number(budget) < 1 || Number(budget) > 2147483647)))
        throw new ServerError(400, "invalid_output_budget", "Invalid X-TyloInfer-Output-Budget");
      delete input.max_tokens;
      delete input.max_completion_tokens;
      if (budget !== "default") input.max_completion_tokens = Number(budget);
    }
    if (input.n !== undefined && input.n !== 1)
      throw new ServerError(
        400,
        "unsupported_candidates",
        "Only n=1 is supported",
      );
    if (
      input.max_tokens !== undefined &&
      input.max_completion_tokens !== undefined
    )
      throw new ServerError(
        400,
        "conflicting_tokens",
        "Specify one output token limit",
      );
    if (input.stream !== undefined && typeof input.stream !== "boolean")
      throw new ServerError(400, "invalid_stream", "stream must be boolean");
    const modelName = string(input.model, "model");
    const history = messages(input.messages);
    const mapping: Record<string, string> = {
      max_tokens: "maxTokens",
      max_completion_tokens: "maxTokens",
      top_p: "topP",
      top_k: "topK",
      presence_penalty: "presencePenalty",
      frequency_penalty: "frequencyPenalty",
      repetition_penalty: "repetitionPenalty",
      tool_choice: "toolChoice",
      response_format: "responseFormat",
      reasoning_format: "reasoningFormat",
      chat_template_kwargs: "template",
    };
    const raw: Record<string, unknown> = {};
    for (const field of [
      "max_tokens",
      "max_completion_tokens",
      "temperature",
      "top_p",
      "top_k",
      "presence_penalty",
      "frequency_penalty",
      "repetition_penalty",
      "seed",
      "tools",
      "tool_choice",
      "response_format",
      "reasoning_format",
      "chat_template_kwargs",
    ])
      if (input[field] !== undefined)
        raw[mapping[field] ?? field] = input[field];
    const options = generationOptions(raw);
    const effort = input.reasoning_effort;
    if (effort != null) {
      if (typeof effort !== "string" || !["none", "minimal", "low", "medium", "high", "xhigh", "max"].includes(effort))
        throw new ServerError(400, "invalid_reasoning_effort", "Expected none, minimal, low, medium, high, xhigh or max");
      const enabled = effort !== "none";
      const { reasoning_effort: nested, ...template } = options.template ?? {};
      const templateEffort = nested === "off" ? "none" : nested;
      if ((template.enable_thinking !== undefined && template.enable_thinking !== enabled) ||
          (templateEffort != null && templateEffort !== effort))
        throw new ServerError(400, "conflicting_reasoning_effort", "reasoning_effort conflicts with chat_template_kwargs");
      template.enable_thinking = enabled;
      if (enabled) template.reasoning_effort = effort;
      options.template = template;
    }
    const streamOptions =
      input.stream_options === undefined
        ? {}
        : object(input.stream_options, ["include_usage"]);
    if (
      streamOptions.include_usage !== undefined &&
      typeof streamOptions.include_usage !== "boolean"
    )
      throw new ServerError(
        400,
        "invalid_stream_options",
        "include_usage must be boolean",
      );
    const result = new GenerationResult();
    const model = await this.#models.get(modelName, "public");
    const base = {
      id: `chatcmpl-${randomUUID()}`,
      created: Math.floor(Date.now() / 1000),
      model: model.name,
    };
    const writeDelta = async (event: GenerationEvent) => {
      if (input.stream && event.event === "delta")
        await http.data({
          ...base,
          object: "chat.completion.chunk",
          choices: [{ index: 0, delta: event.delta, finish_reason: null }],
        });
    };
    const header = http.request.headers["x-tyloinfer-session-id"];
    if (header !== undefined) {
      const sessionId = string(header, "X-TyloInfer-Session-Id", 128);
      const { revision } = this.#sessions.get(sessionId).snapshot();
      await this.runSession(http, sessionId, {
        requestId: base.id, expectedRevision: revision, model: model.id, messages: history, options,
      }, result, writeDelta);
    } else {
      for await (const event of model.generate(history, { ...options, signal: http.signal })) {
        result.accept(event);
        await writeDelta(event);
      }
    }
    result.check();
    if (input.stream) {
      await http.data({
        ...base,
        object: "chat.completion.chunk",
        choices: [{ index: 0, delta: {}, finish_reason: result.finishReason }],
      });
      if (streamOptions.include_usage)
        await http.data({
          ...base,
          object: "chat.completion.chunk",
          choices: [],
          usage: result.usage,
        });
      await http.data("[DONE]");
      http.reply.raw.end();
    } else
      http.reply.send({
        ...base,
        object: "chat.completion",
        choices: [
          {
            index: 0,
            message: result.message,
            finish_reason: result.finishReason,
          },
        ],
        usage: result.usage,
      });
  }

  async anthropic(http: HttpRequest): Promise<void> {
    const input = object(http.request.body, [
      "model",
      "messages",
      "system",
      "max_tokens",
      "stream",
      "temperature",
      "top_p",
      "top_k",
      "tools",
      "tool_choice",
      "thinking",
      "metadata",
    ]);
    const modelName = string(input.model, "model");
    const maxTokens = integer(input.max_tokens, "max_tokens", 1);
    if (input.stream !== undefined && typeof input.stream !== "boolean")
      throw new ServerError(400, "invalid_stream", "stream must be boolean");
    const history: Message[] = [];
    const text = (value: unknown): string => {
      if (typeof value === "string") return value;
      if (!Array.isArray(value))
        throw new ServerError(
          400,
          "invalid_content",
          "Expected text or text blocks",
        );
      return value
        .map((raw) => {
          const block = object(raw, ["type", "text"]);
          if (block.type !== "text" || typeof block.text !== "string")
            throw new ServerError(
              400,
              "invalid_content",
              "Expected a text block",
            );
          return block.text;
        })
        .join("\n");
    };
    if (input.system !== undefined)
      history.push({ role: "system", content: text(input.system) });
    if (!Array.isArray(input.messages) || !input.messages.length)
      throw new ServerError(
        400,
        "invalid_messages",
        "messages must be a non-empty array",
      );
    for (const raw of input.messages) {
      const source = object(raw, ["role", "content"]);
      if (source.role !== "user" && source.role !== "assistant")
        throw new ServerError(
          400,
          "invalid_role",
          "Anthropic messages must use user or assistant roles",
        );
      if (typeof source.content === "string") {
        history.push({ role: source.role, content: source.content });
        continue;
      }
      if (!Array.isArray(source.content))
        throw new ServerError(
          400,
          "invalid_content",
          "Message content must be text or content blocks",
        );
      const message: Message = { role: source.role, content: [] };
      for (const rawBlock of source.content) {
        const block = object(rawBlock);
        if (block.type === "text") {
          if (typeof block.text !== "string")
            throw new ServerError(
              400,
              "invalid_content",
              "Text blocks require text",
            );
          (message.content as { type: string; text: string }[]).push({
            type: "text",
            text: block.text,
          });
        } else if (block.type === "image" && source.role === "user") {
          const image = object(block.source, ["type", "media_type", "data"]);
          if (
            image.type !== "base64" ||
            !["image/png", "image/jpeg", "image/gif", "image/webp"].includes(
              String(image.media_type),
            )
          )
            throw new ServerError(
              400,
              "invalid_image",
              "Image sources must contain supported base64 image data",
            );
          (
            message.content as {
              type: string;
              image_url: { url: string };
            }[]
          ).push({
            type: "image_url",
            image_url: {
              url: `data:${image.media_type};base64,${string(image.data, "image data", 32 * 1024 * 1024)}`,
            },
          });
        } else if (block.type === "tool_use" && source.role === "assistant") {
          (message.tool_calls ??= []).push({
            id: string(block.id, "tool id", 256),
            type: "function",
            function: {
              name: string(block.name, "tool name", 256),
              arguments: JSON.stringify(object(block.input)),
            },
          });
        } else if (block.type === "tool_result" && source.role === "user") {
          history.push({
            role: "tool",
            tool_call_id: string(block.tool_use_id, "tool_use_id", 256),
            content: text(block.content),
          });
        } else if (block.type === "thinking" && source.role === "assistant") {
          if (typeof block.thinking !== "string")
            throw new ServerError(
              400,
              "invalid_thinking",
              "thinking must contain text",
            );
          message.reasoning_content =
            (message.reasoning_content ?? "") + block.thinking;
        } else
          throw new ServerError(
            400,
            "unsupported_content",
            `Unsupported content block: ${String(block.type)}`,
          );
      }
      if (
        (message.content as unknown[]).length ||
        message.tool_calls?.length ||
        message.reasoning_content
      )
        history.push(message);
    }
    const rawOptions: Record<string, unknown> = { maxTokens };
    for (const [key, target] of [
      ["temperature", "temperature"],
      ["top_p", "topP"],
      ["top_k", "topK"],
    ] as const)
      if (input[key] !== undefined) rawOptions[target] = input[key];
    if (input.thinking !== undefined) {
      const thinking = object(input.thinking, ["type"]);
      if (thinking.type !== "adaptive" && thinking.type !== "disabled")
        throw new ServerError(
          400,
          "unsupported_thinking",
          "Use adaptive or disabled thinking",
        );
      rawOptions.template = { enable_thinking: thinking.type === "adaptive" };
    }
    if (input.tools !== undefined) {
      if (!Array.isArray(input.tools))
        throw new ServerError(400, "invalid_tools", "tools must be an array");
      rawOptions.tools = input.tools.map((raw) => {
        const tool = object(raw, ["name", "description", "input_schema"]);
        return {
          type: "function",
          function: {
            name: string(tool.name, "tool name", 256),
            description: tool.description,
            parameters: object(tool.input_schema),
          },
        };
      });
    }
    if (input.tool_choice !== undefined) {
      const choice = object(input.tool_choice, ["type", "name"]);
      if (choice.type === "tool")
        rawOptions.toolChoice = {
          type: "function",
          function: { name: string(choice.name, "tool name", 256) },
        };
      else if (["auto", "none", "any"].includes(String(choice.type)))
        rawOptions.toolChoice =
          choice.type === "any" ? "required" : choice.type;
      else
        throw new ServerError(
          400,
          "invalid_tool_choice",
          "Unknown tool choice",
        );
    }
    const model = await this.#models.get(modelName, "public");
    const options = generationOptions(rawOptions);
    const result = new GenerationResult();
    const id = `msg_${randomUUID()}`;
    let blockIndex = -1;
    let blockType: "thinking" | "text" | undefined;
    const emit = (type: string, value: Record<string, unknown>) =>
      http.event(type, { type, ...value });
    const closeBlock = async () => {
      if (blockType === undefined) return;
      if (blockType === "thinking")
        await emit("content_block_delta", {
          index: blockIndex,
          delta: { type: "signature_delta", signature: "" },
        });
      await emit("content_block_stop", { index: blockIndex });
      blockType = undefined;
    };
    if (input.stream)
      await emit("message_start", {
        message: {
          id,
          type: "message",
          role: "assistant",
          model: model.name,
          content: [],
          stop_reason: null,
          stop_sequence: null,
          usage: { input_tokens: 0, output_tokens: 0 },
        },
      });
    for await (const event of model.generate(history, {
      ...options,
      signal: http.signal,
    })) {
      result.accept(event);
      if (!input.stream) continue;
      for (const [kind, value] of [
        ["thinking", event.delta?.reasoning_content],
        ["text", event.delta?.content],
      ] as const) {
        if (!value) continue;
        if (blockType !== kind) {
          await closeBlock();
          blockType = kind;
          blockIndex++;
          await emit("content_block_start", {
            index: blockIndex,
            content_block: { type: kind, [kind]: "" },
          });
        }
        await emit("content_block_delta", {
          index: blockIndex,
          delta: { type: `${kind}_delta`, [kind]: value },
        });
      }
    }
    result.check();
    const content: Record<string, unknown>[] = [];
    if (result.message.reasoning_content)
      content.push({
        type: "thinking",
        thinking: result.message.reasoning_content,
        signature: "",
      });
    if (result.message.content)
      content.push({ type: "text", text: result.message.content });
    for (const call of result.message.tool_calls ?? []) {
      let args: unknown;
      try {
        args = JSON.parse(call.function.arguments);
      } catch {
        throw new ServerError(
          502,
          "invalid_tool_arguments",
          "The model returned invalid tool arguments",
        );
      }
      content.push({
        type: "tool_use",
        id: call.id,
        name: call.function.name,
        input: args,
      });
    }
    const reason = result.message.tool_calls?.length
      ? "tool_use"
      : result.finishReason === "length"
        ? "max_tokens"
        : "end_turn";
    const usage = {
      input_tokens: result.usage?.prompt_tokens ?? 0,
      output_tokens: result.usage?.completion_tokens ?? 0,
    };
    if (!input.stream) {
      http.reply.send({
        id,
        type: "message",
        role: "assistant",
        model: model.name,
        content,
        stop_reason: reason,
        stop_sequence: null,
        usage,
      });
      return;
    }
    await closeBlock();
    for (const block of content.filter((block) => block.type === "tool_use")) {
      blockIndex++;
      await emit("content_block_start", {
        index: blockIndex,
        content_block: { ...block, input: {} },
      });
      await emit("content_block_delta", {
        index: blockIndex,
        delta: {
          type: "input_json_delta",
          partial_json: JSON.stringify(block.input),
        },
      });
      await emit("content_block_stop", { index: blockIndex });
    }
    await emit("message_delta", {
      delta: { stop_reason: reason, stop_sequence: null },
      usage,
    });
    await emit("message_stop", {});
    http.reply.raw.end();
  }
}
