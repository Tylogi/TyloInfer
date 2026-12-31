import { isRecord, record } from '../../shared/contracts/api/protocol.ts';
import { randomUUID } from 'node:crypto';
import { ToolCallBatch, toolValue } from '../../shared/inference/model-output.ts';
import type { GenerationEvent, Message, Usage } from '../../shared/inference/types.ts';
import type { Models } from '../../shared/inference/models/models.ts';
import type { BeginGeneration } from '../sessions/types.ts';
import type { Sessions } from '../sessions/sessions.ts';
import type { HttpRequest } from './http.ts';
import {
  decision,
  generationOptions,
  integer,
  messages,
  object,
  string,
  systemOne,
} from './validation.ts';
import { errorMessage, ServerError } from '../../shared/inference/errors.ts';

// A routed worker can attach arbitrary metadata. Expose only inference counters.
function publicMetrics(metrics?: Record<string, unknown>) {
  if (!metrics) return undefined;
  const values: Record<string, number | boolean> = {};
  for (const key of [
    'cached_tokens',
    'prefill_tokens',
    'ttft_ms',
    'first_step_ms',
    'first_step_tokens',
    'prefill_ms',
    'prefill_tps',
    'decode_ms',
    'decode_tps',
    'generation_ms',
    'generation_tps',
    'mtp_available',
    'mtp_used',
    'mtp_cycles',
    'mtp_drafted_tokens',
    'mtp_accepted_tokens',
    'mtp_acceptance_rate',
    'mtp_selected_depth',
    'mtp_standard_tokens',
  ]) {
    const value = metrics[key];
    if (typeof value === 'boolean' || (typeof value === 'number' && Number.isFinite(value)))
      values[key] = value;
  }
  return Object.keys(values).length ? values : undefined;
}

// Fastify has already validated the request. Keep numeric tool IDs intact when
// returning assistant history to the model without changing sampling parameters.
export function restoreToolInputs(body: unknown, source: string): void {
  const messages = record(body).messages;
  if (!Array.isArray(messages) || !/\d{16}/.test(source)) return;
  let exact: unknown[] | undefined;
  for (const [i, message] of messages.entries()) {
    if (!isRecord(message) || message.role !== 'assistant' || !Array.isArray(message.content))
      continue;
    for (const [j, block] of message.content.entries()) {
      if (
        !isRecord(block) ||
        block.type !== 'tool_use' ||
        !block.input ||
        typeof block.input !== 'object'
      )
        continue;
      if (!exact) {
        const parsed = record(JSON.parse(source, toolValue)).messages;
        if (!Array.isArray(parsed))
          throw new ServerError(400, 'invalid_request_error', 'Invalid messages');
        exact = parsed;
      }
      const content = record(exact[i]).content;
      if (!Array.isArray(content) || !isRecord(content[j]))
        throw new ServerError(400, 'invalid_request_error', 'Invalid tool input');
      block.input = content[j].input;
    }
  }
}

export class GenerationResult {
  readonly message: Message & { content: string } = { role: 'assistant', content: '' };
  finishReason = 'stop';
  usage: Usage | undefined;
  metrics: Record<string, unknown> | undefined;
  completed = false;
  readonly #tools = new ToolCallBatch();
  #calls: ReturnType<ToolCallBatch['finish']> = [];

  accept(event: GenerationEvent): void {
    if (event.event === 'complete' && event.finish_reason === 'cancelled')
      throw new ServerError(499, 'generation_cancelled', 'Generation was cancelled');
    if (event.delta?.content) this.message.content += event.delta.content;
    if (event.delta?.reasoning_content)
      this.message.reasoning_content =
        (this.message.reasoning_content ?? '') + event.delta.reasoning_content;
    this.#tools.append(event.delta);
    if (event.event === 'complete') {
      this.finishReason = event.finish_reason ?? 'stop';
      this.#calls = this.#tools.finish(this.finishReason);
      if (this.#calls.length) this.message.tool_calls = this.#calls.map((tool) => tool.call);
      this.completed = true;
    }
    if (event.usage) this.usage = event.usage;
    if (event.metrics) this.metrics = event.metrics;
  }

  finalizeMessage() {
    if (!this.completed)
      throw new ServerError(
        502,
        'incomplete_generation',
        'The model ended without a completed result',
      );
    return this.#calls;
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
      const model = await this.#models.get(modelId, http.signal);
      return model.decide(input, { signal: http.signal });
    }
    const input = systemOne(http.request.body);
    const model = await this.#models.get(string(input.model, 'model', 512), http.signal, 'public');
    const result = await model.decide(input, { signal: http.signal });
    return { ...result, model: model.name };
  }

  async generate(http: HttpRequest, modelId: string) {
    const input = object(http.request.body, ['messages', 'options', 'stream']);
    const history = messages(input.messages);
    const options = generationOptions(input.options);
    const forwardingId = http.request.headers['x-tyloinfer-forwarding-id'];
    if (
      typeof forwardingId === 'string' &&
      /^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/.test(forwardingId)
    )
      options.forwardingId = forwardingId;
    if (input.stream !== undefined && typeof input.stream !== 'boolean')
      throw new ServerError(400, 'invalid_stream', 'stream must be boolean');
    const model = await this.#models.get(modelId, http.signal);
    using scope = model.generationScope(http.signal);
    const { signal, generate } = scope;
    const result = new GenerationResult();
    for await (const event of generate(history, options)) {
      result.accept(event);
      if (input.stream) await http.event(event.event, event, undefined, signal);
    }
    result.finalizeMessage();
    if (input.stream) http.reply.raw.end();
    else http.reply.send(result.json());
  }

  async session(http: HttpRequest, sessionId: string) {
    const input = object(http.request.body, [
      'requestId',
      'expectedRevision',
      'model',
      'messages',
      'options',
      'stream',
    ]);
    const requestId = string(input.requestId, 'requestId', 128);
    const modelId = string(input.model, 'model');
    const options = generationOptions(input.options);
    const history = messages(input.messages);
    const expectedRevision = integer(input.expectedRevision, 'expectedRevision');
    if (input.stream !== undefined && typeof input.stream !== 'boolean')
      throw new ServerError(400, 'invalid_stream', 'stream must be boolean');
    const result = new GenerationResult();
    const record = await this.runSession(
      http,
      sessionId,
      { requestId, expectedRevision, model: modelId, messages: history, options },
      result,
      async (event, signal) => {
        if (input.stream && event.event !== 'complete')
          await http.event(event.event, event, undefined, signal);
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
      await http.event('complete', output);
      http.reply.raw.end();
    } else http.reply.send(output);
  }

  private async runSession(
    http: HttpRequest,
    sessionId: string,
    input: BeginGeneration,
    result: GenerationResult,
    onEvent: (event: GenerationEvent, signal: AbortSignal) => Promise<void>,
    emitAccepted = false,
  ) {
    http.signal.throwIfAborted();
    const session = this.#sessions.get(sessionId);
    const { requestId } = input;
    const plan = session.prepare(input);
    if (plan.replay) return plan.replay.record;
    const model = await this.#models.get(input.model, http.signal);
    http.signal.throwIfAborted();
    const accepted = plan.start({ deferMedia: true, modelId: model.id });
    if (!accepted.started) return accepted.record;
    using scope = model.generationScope(http.signal, accepted.signal!);
    const { signal, generate } = scope;
    let pending = accepted.pendingInput;
    const accept = async () => {
      signal.throwIfAborted();
      pending?.commit();
      pending = undefined;
      if (emitAccepted)
        await http.event('accepted', { requestId, session: session.snapshot() }, undefined, signal);
    };
    try {
      if (!pending) await accept();
      for await (const event of generate(
        accepted.messages,
        {
          ...input.options,
          sessionId,
        },
        pending ? accept : undefined,
      )) {
        result.accept(event);
        await onEvent(event, signal);
      }
      signal.throwIfAborted();
      result.finalizeMessage();
      const record = session.complete(requestId, result.message, {
        ...result.metrics,
        usage: result.usage,
      });
      if (record.state !== 'completed')
        throw new ServerError(
          409,
          'generation_cancelled',
          'Generation was cancelled before its output was committed',
        );
      return record;
    } catch (error) {
      if (
        http.signal.aborted ||
        accepted.signal?.aborted ||
        (error instanceof ServerError && error.status === 499)
      )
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
      'model',
      'messages',
      'stream',
      'stream_options',
      'max_tokens',
      'max_completion_tokens',
      'temperature',
      'top_p',
      'top_k',
      'presence_penalty',
      'frequency_penalty',
      'repetition_penalty',
      'seed',
      'tools',
      'tool_choice',
      'parallel_tool_calls',
      'response_format',
      'reasoning_effort',
      'reasoning_format',
      'enable_mtp',
      'mtp_max_draft_tokens',
      'enable_vision',
      'chat_template_kwargs',
      'n',
    ]);
    const budget = http.request.headers['x-tyloinfer-output-budget'];
    if (budget !== undefined) {
      if (
        typeof budget !== 'string' ||
        (budget !== 'default' &&
          (!/^[0-9]+$/.test(budget) || Number(budget) < 1 || Number(budget) > 2147483647))
      )
        throw new ServerError(400, 'invalid_output_budget', 'Invalid X-TyloInfer-Output-Budget');
      delete input.max_tokens;
      delete input.max_completion_tokens;
      if (budget !== 'default') input.max_completion_tokens = Number(budget);
    }
    if (input.n !== undefined && input.n !== 1)
      throw new ServerError(400, 'unsupported_candidates', 'Only n=1 is supported');
    if (input.max_tokens !== undefined && input.max_completion_tokens !== undefined)
      throw new ServerError(400, 'conflicting_tokens', 'Specify one output token limit');
    if (input.stream !== undefined && typeof input.stream !== 'boolean')
      throw new ServerError(400, 'invalid_stream', 'stream must be boolean');
    const modelName = string(input.model, 'model');
    const history = messages(input.messages);
    const mapping: Record<string, string> = {
      max_tokens: 'maxTokens',
      max_completion_tokens: 'maxTokens',
      top_p: 'topP',
      top_k: 'topK',
      presence_penalty: 'presencePenalty',
      frequency_penalty: 'frequencyPenalty',
      repetition_penalty: 'repetitionPenalty',
      tool_choice: 'toolChoice',
      parallel_tool_calls: 'parallelToolCalls',
      response_format: 'responseFormat',
      reasoning_format: 'reasoningFormat',
      enable_mtp: 'enableMtp',
      mtp_max_draft_tokens: 'mtpMaxDraftTokens',
      enable_vision: 'enableVision',
      chat_template_kwargs: 'template',
    };
    const raw: Record<string, unknown> = {};
    for (const field of [
      'max_tokens',
      'max_completion_tokens',
      'temperature',
      'top_p',
      'top_k',
      'presence_penalty',
      'frequency_penalty',
      'repetition_penalty',
      'seed',
      'tools',
      'tool_choice',
      'parallel_tool_calls',
      'response_format',
      'reasoning_format',
      'enable_mtp',
      'mtp_max_draft_tokens',
      'enable_vision',
      'chat_template_kwargs',
    ])
      if (input[field] !== undefined) raw[mapping[field] ?? field] = input[field];
    const options = generationOptions(raw);
    const effort = input.reasoning_effort;
    if (effort != null) {
      if (
        typeof effort !== 'string' ||
        !['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'].includes(effort)
      )
        throw new ServerError(
          400,
          'invalid_reasoning_effort',
          'Expected none, minimal, low, medium, high, xhigh or max',
        );
      const enabled = effort !== 'none';
      const { reasoning_effort: nested, ...template } = options.template ?? {};
      const templateEffort = nested === 'off' ? 'none' : nested;
      if (
        (template.enable_thinking !== undefined && template.enable_thinking !== enabled) ||
        (templateEffort != null && templateEffort !== effort)
      )
        throw new ServerError(
          400,
          'conflicting_reasoning_effort',
          'reasoning_effort conflicts with chat_template_kwargs',
        );
      template.enable_thinking = enabled;
      if (enabled) template.reasoning_effort = effort;
      options.template = template;
    }
    const streamOptions =
      input.stream_options === undefined ? {} : object(input.stream_options, ['include_usage']);
    if (
      streamOptions.include_usage !== undefined &&
      typeof streamOptions.include_usage !== 'boolean'
    )
      throw new ServerError(400, 'invalid_stream_options', 'include_usage must be boolean');
    const result = new GenerationResult();
    const model = await this.#models.get(modelName, http.signal, 'public');
    const base = {
      id: `chatcmpl-${randomUUID()}`,
      created: Math.floor(Date.now() / 1000),
      model: model.name,
    };
    const writeDelta = async (event: GenerationEvent, signal = http.signal) => {
      if (!input.stream || event.event !== 'delta' || !event.delta) return;
      // Only expose tool calls after the whole batch has passed validation.
      const { tool_calls, ...delta } = event.delta;
      if (tool_calls && !Object.keys(delta).length) return;
      await http.data(
        {
          ...base,
          object: 'chat.completion.chunk',
          choices: [{ index: 0, delta, finish_reason: null }],
        },
        signal,
      );
    };
    const header = http.request.headers['x-tyloinfer-session-id'];
    if (header !== undefined) {
      const sessionId = string(header, 'X-TyloInfer-Session-Id', 128);
      const { revision } = this.#sessions.get(sessionId).snapshot();
      await this.runSession(
        http,
        sessionId,
        {
          requestId: base.id,
          expectedRevision: revision,
          model: model.id,
          messages: history,
          options,
        },
        result,
        writeDelta,
      );
    } else {
      using scope = model.generationScope(http.signal);
      const { signal, generate } = scope;
      for await (const event of generate(history, options)) {
        result.accept(event);
        await writeDelta(event, signal);
      }
      result.finalizeMessage();
    }
    const metrics = publicMetrics(result.metrics);
    if (input.stream) {
      if (result.message.tool_calls?.length) {
        const tool_calls = result.message.tool_calls.map((call, index) => ({ index, ...call }));
        await http.data({
          ...base,
          object: 'chat.completion.chunk',
          choices: [{ index: 0, delta: { tool_calls }, finish_reason: null }],
        });
      }
      await http.data({
        ...base,
        object: 'chat.completion.chunk',
        choices: [{ index: 0, delta: {}, finish_reason: result.finishReason }],
      });
      if (streamOptions.include_usage)
        await http.data({
          ...base,
          object: 'chat.completion.chunk',
          choices: [],
          usage: result.usage,
          mfq_metrics: metrics,
        });
      await http.data('[DONE]');
      http.reply.raw.end();
    } else
      http.reply.send({
        ...base,
        object: 'chat.completion',
        choices: [
          {
            index: 0,
            message: result.message,
            finish_reason: result.finishReason,
          },
        ],
        usage: result.usage,
        mfq_metrics: metrics,
      });
  }

  async anthropic(http: HttpRequest): Promise<void> {
    const input = object(http.request.body, [
      'model',
      'messages',
      'system',
      'max_tokens',
      'stream',
      'temperature',
      'top_p',
      'top_k',
      'tools',
      'tool_choice',
      'thinking',
      'metadata',
    ]);
    const modelName = string(input.model, 'model');
    const maxTokens = integer(input.max_tokens, 'max_tokens', 1);
    if (input.stream !== undefined && typeof input.stream !== 'boolean')
      throw new ServerError(400, 'invalid_stream', 'stream must be boolean');
    const history: Message[] = [];
    const text = (value: unknown): string => {
      if (typeof value === 'string') return value;
      if (!Array.isArray(value))
        throw new ServerError(400, 'invalid_content', 'Expected text or text blocks');
      return value
        .map((raw) => {
          const block = object(raw, ['type', 'text']);
          if (block.type !== 'text' || typeof block.text !== 'string')
            throw new ServerError(400, 'invalid_content', 'Expected a text block');
          return block.text;
        })
        .join('\n');
    };
    if (input.system !== undefined) history.push({ role: 'system', content: text(input.system) });
    if (!Array.isArray(input.messages) || !input.messages.length)
      throw new ServerError(400, 'invalid_messages', 'messages must be a non-empty array');
    for (const raw of input.messages) {
      const source = object(raw, ['role', 'content']);
      if (source.role !== 'user' && source.role !== 'assistant')
        throw new ServerError(
          400,
          'invalid_role',
          'Anthropic messages must use user or assistant roles',
        );
      if (typeof source.content === 'string') {
        history.push({ role: source.role, content: source.content });
        continue;
      }
      if (!Array.isArray(source.content))
        throw new ServerError(
          400,
          'invalid_content',
          'Message content must be text or content blocks',
        );
      const message: Message = { role: source.role, content: [] };
      for (const rawBlock of source.content) {
        const block = object(rawBlock);
        if (block.type === 'text') {
          if (typeof block.text !== 'string')
            throw new ServerError(400, 'invalid_content', 'Text blocks require text');
          (message.content as { type: string; text: string }[]).push({
            type: 'text',
            text: block.text,
          });
        } else if (block.type === 'image' && source.role === 'user') {
          const image = object(block.source, ['type', 'media_type', 'data']);
          if (
            image.type !== 'base64' ||
            typeof image.media_type !== 'string' ||
            !['image/png', 'image/jpeg', 'image/gif', 'image/webp'].includes(image.media_type)
          )
            throw new ServerError(
              400,
              'invalid_image',
              'Image sources must contain supported base64 image data',
            );
          (
            message.content as {
              type: string;
              image_url: { url: string };
            }[]
          ).push({
            type: 'image_url',
            image_url: {
              url: `data:${image.media_type};base64,${string(image.data, 'image data', 32 * 1024 * 1024)}`,
            },
          });
        } else if (block.type === 'tool_use' && source.role === 'assistant') {
          (message.tool_calls ??= []).push({
            id: string(block.id, 'tool id', 256),
            type: 'function',
            function: {
              name: string(block.name, 'tool name', 256),
              arguments: JSON.stringify(object(block.input)),
            },
          });
        } else if (block.type === 'tool_result' && source.role === 'user') {
          history.push({
            role: 'tool',
            tool_call_id: string(block.tool_use_id, 'tool_use_id', 256),
            content: text(block.content),
          });
        } else if (block.type === 'thinking' && source.role === 'assistant') {
          if (typeof block.thinking !== 'string')
            throw new ServerError(400, 'invalid_thinking', 'thinking must contain text');
          message.reasoning_content = (message.reasoning_content ?? '') + block.thinking;
        } else
          throw new ServerError(
            400,
            'unsupported_content',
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
      ['temperature', 'temperature'],
      ['top_p', 'topP'],
      ['top_k', 'topK'],
    ] as const)
      if (input[key] !== undefined) rawOptions[target] = input[key];
    if (input.thinking !== undefined) {
      const thinking = object(input.thinking, ['type']);
      if (thinking.type !== 'adaptive' && thinking.type !== 'disabled')
        throw new ServerError(400, 'unsupported_thinking', 'Use adaptive or disabled thinking');
      rawOptions.template = { enable_thinking: thinking.type === 'adaptive' };
    }
    if (input.tools !== undefined) {
      if (!Array.isArray(input.tools))
        throw new ServerError(400, 'invalid_tools', 'tools must be an array');
      rawOptions.tools = input.tools.map((raw) => {
        const tool = object(raw, ['name', 'description', 'input_schema']);
        return {
          type: 'function',
          function: {
            name: string(tool.name, 'tool name', 256),
            description: tool.description,
            parameters: object(tool.input_schema),
          },
        };
      });
    }
    if (input.tool_choice !== undefined) {
      const choice = object(input.tool_choice, ['type', 'name', 'disable_parallel_tool_use']);
      if (choice.disable_parallel_tool_use !== undefined) {
        if (typeof choice.disable_parallel_tool_use !== 'boolean')
          throw new ServerError(
            400,
            'invalid_tool_choice',
            'disable_parallel_tool_use must be boolean',
          );
        rawOptions.parallelToolCalls = !choice.disable_parallel_tool_use;
      }
      if (choice.type === 'tool')
        rawOptions.toolChoice = {
          type: 'function',
          function: { name: string(choice.name, 'tool name', 256) },
        };
      else if (['auto', 'none', 'any'].includes(String(choice.type)))
        rawOptions.toolChoice = choice.type === 'any' ? 'required' : choice.type;
      else throw new ServerError(400, 'invalid_tool_choice', 'Unknown tool choice');
    }
    const model = await this.#models.get(modelName, http.signal, 'public');
    const options = generationOptions(rawOptions);
    const result = new GenerationResult();
    const id = `msg_${randomUUID()}`;
    let blockIndex = -1;
    let blockType: 'thinking' | 'text' | undefined;
    using scope = model.generationScope(http.signal);
    const { signal, generate } = scope;
    const emit = (type: string, value: Record<string, unknown>) =>
      http.event(type, { type, ...value }, undefined, signal);
    const closeBlock = async () => {
      if (blockType === undefined) return;
      if (blockType === 'thinking')
        await emit('content_block_delta', {
          index: blockIndex,
          delta: { type: 'signature_delta', signature: '' },
        });
      await emit('content_block_stop', { index: blockIndex });
      blockType = undefined;
    };
    if (input.stream)
      await emit('message_start', {
        message: {
          id,
          type: 'message',
          role: 'assistant',
          model: model.name,
          content: [],
          stop_reason: null,
          stop_sequence: null,
          usage: { input_tokens: 0, output_tokens: 0 },
        },
      });
    for await (const event of generate(history, options)) {
      result.accept(event);
      if (!input.stream) continue;
      for (const [kind, value] of [
        ['thinking', event.delta?.reasoning_content],
        ['text', event.delta?.content],
      ] as const) {
        if (!value) continue;
        if (blockType !== kind) {
          await closeBlock();
          blockType = kind;
          blockIndex++;
          await emit('content_block_start', {
            index: blockIndex,
            content_block: { type: kind, [kind]: '' },
          });
        }
        await emit('content_block_delta', {
          index: blockIndex,
          delta: { type: `${kind}_delta`, [kind]: value },
        });
      }
    }
    const calls = result.finalizeMessage();
    const content: Record<string, unknown>[] = [];
    if (result.message.reasoning_content)
      content.push({
        type: 'thinking',
        thinking: result.message.reasoning_content,
        signature: '',
      });
    if (result.message.content) content.push({ type: 'text', text: result.message.content });
    if (!input.stream)
      for (const { call, input: args } of calls)
        content.push({ type: 'tool_use', id: call.id, name: call.function.name, input: args });
    const reason = result.message.tool_calls?.length
      ? 'tool_use'
      : result.finishReason === 'length'
        ? 'max_tokens'
        : 'end_turn';
    const usage = {
      input_tokens: result.usage?.prompt_tokens ?? 0,
      output_tokens: result.usage?.completion_tokens ?? 0,
    };
    if (!input.stream) {
      http.reply.send({
        id,
        type: 'message',
        role: 'assistant',
        model: model.name,
        content,
        stop_reason: reason,
        stop_sequence: null,
        usage,
      });
      return;
    }
    await closeBlock();
    for (const { call } of calls) {
      blockIndex++;
      await emit('content_block_start', {
        index: blockIndex,
        content_block: { type: 'tool_use', id: call.id, name: call.function.name, input: {} },
      });
      await emit('content_block_delta', {
        index: blockIndex,
        delta: {
          type: 'input_json_delta',
          partial_json: call.function.arguments,
        },
      });
      await emit('content_block_stop', { index: blockIndex });
    }
    await emit('message_delta', {
      delta: { stop_reason: reason, stop_sequence: null },
      usage,
    });
    await emit('message_stop', {});
    http.reply.raw.end();
  }
}
