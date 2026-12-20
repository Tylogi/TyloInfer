import { aborted } from 'node:util';
import { LlmAdapter, LlmError, offloadedImageText, ReasoningEffortId } from '@deepseek-ai/dsh-llm';
import type { ImageBlock, TextBlock, ReasoningBlock, ToolCallBlock, GenerateOptions, LlmResolvedModelInfo, StreamChunk, ToolCallId } from '@deepseek-ai/dsh-llm';
import type { Models } from '../../shared/inference/models/models.ts';
import type { GenerationOptions, Message, MessagePart, ToolCall } from '../../shared/inference/types.ts';

export const PROVIDER = 'tyloinfer-engine';
export type GenerationDefaults = Pick<GenerationOptions, 'maxTokens' | 'temperature' | 'topP' | 'topK' |
  'presencePenalty' | 'frequencyPenalty' | 'repetitionPenalty' | 'seed'> & { reasoningEffort?: string };
const repeatNotices = new Set(['repeat-tool-reminder', 'tyloinfer-tool-notice']);
type ImageRef = ImageBlock['attachment'];
type ReadImage = (ref: ImageRef, signal?: AbortSignal) => Promise<{ ref: ImageRef; data: Uint8Array }>;

// DSH validates the effort against the model's advertised choices before dispatch.
function thinkingTemplate(effort?: ReasoningEffortId) {
  if (effort === undefined) return undefined;
  if (effort === 'off' || effort === 'on') return { enable_thinking: effort === 'on' };
  return { enable_thinking: true, reasoning_effort: effort };
}

export class EngineAdapter extends LlmAdapter {
  private readonly models;
  private readonly readImage;
  private readonly defaults;
  private readonly whenIdle;
  private readonly takeNotice;

  constructor(
    models: Models, readImage?: ReadImage, defaults: (id: string) => GenerationDefaults = () => ({}),
    whenIdle?: (sessionId: string) => Promise<void> | undefined,
    takeNotice?: (sessionId: string, callId: string | undefined) => string | undefined,
  ) {
    super();
    this.models = models;
    this.readImage = readImage;
    this.defaults = defaults;
    this.whenIdle = whenIdle;
    this.takeNotice = takeNotice;
  }

  override providerInfo(provider: string) { return { id: provider, name: 'TyloInfer' }; }

  override async listModels(provider: string) {
    return (await this.models.list()).filter(model => model.state === 'loaded' || model.source === 'remote')
      .map(model => ({ provider, id: model.id, name: model.name }));
  }

  override async resolveModel(provider: string, id: string, signal?: AbortSignal): Promise<LlmResolvedModelInfo> {
    signal?.throwIfAborted();
    const model = await this.models.get(id);
    const status = await model.status();
    signal?.throwIfAborted();
    const native = status.runtime;
    const capabilities = native?.chat_template_capabilities;
    const efforts = [];
    if (capabilities?.thinking?.supported) {
      // Existing DSH sessions store "on" for enabled thinking without an explicit effort.
      efforts.push({ id: ReasoningEffortId('off'), name: 'off' }, { id: ReasoningEffortId('on'), name: 'default' });
    }
    for (const level of capabilities?.reasoning_effort?.values ?? []) {
      efforts.push({ id: ReasoningEffortId(level), name: level });
    }
    const defaults = this.defaults(id);
    // DSH adds a separate "Default" row when the adapter leaves defaultEffort unset.
    const switchDefault = native?.sampling_defaults?.enable_thinking === false ? 'off' : 'on';
    const defaultEffort = efforts.find(e => e.id === defaults.reasoningEffort)?.id
      ?? efforts.find(e => e.id === switchDefault)?.id;
    const context = native?.max_context ?? model.describe().settings.contextSize;
    return {
      provider, id, name: model.describe().name,
      ...(efforts.length ? { reasoning: { efforts, defaultEffort } } : {}),
      ...(defaults.maxTokens === undefined ? {} : { defaultMaxTokens: defaults.maxTokens }),
      ...(typeof native?.vision_available === 'boolean' ? { inputModalities: native.vision_available ? ['text', 'image'] : ['text'] } : {}),
      ...(context && context > 0 ? { context: { contextWindow: context } } : {}),
      systemPromptUpdate: 'in-history',
    };
  }

  private async messages(options: GenerateOptions<string>) {
    const result: Message[] = options.system ? [{ role: 'system', content: options.system }] : [];
    // DSH records tool reminders in history. Only the generation immediately
    // after the matching tool result should see one.
    const boundary = options.messages.findLastIndex(message => message.role === 'tool' ||
      message.role === 'assistant' || (message.role === 'user' && (!message.source || message.source.kind === 'user')));
    const last = options.messages[boundary];
    let reminded = false;
    for (const [index, message] of options.messages.entries()) {
      options.signal?.throwIfAborted();
      if (message.role === 'user' && message.source && repeatNotices.has(message.source.kind)) {
        if (index <= boundary || last?.role !== 'tool' || reminded) continue;
        reminded = true;
      }
      const content: MessagePart[] = [];
      const tools: ToolCall[] = [];
      let reasoning = '';
      for (const block of message.content) {
        switch (block.type) {
          case 'text': content.push({ type: 'text', text: block.text }); break;
          case 'reasoning': reasoning += block.text; break;
          case 'tool-call': tools.push({ id: block.id, type: 'function', function: { name: block.name, arguments: block.arguments } }); break;
          case 'image': {
            if (block.offloaded) { content.push({ type: 'text', text: offloadedImageText(block.attachment) }); break; }
            if (!this.readImage) throw new LlmError('Image input requires the attachment service', 'UNSUPPORTED_CONTENT');
            const image = await this.readImage(block.attachment, options.signal);
            content.push({ type: 'image_url', image_url: { url: `data:${image.ref.mediaType};base64,${Buffer.from(image.data).toString('base64')}` } });
            break;
          }
          default: throw new LlmError(`Unsupported input block: ${block.type}`, 'UNSUPPORTED_CONTENT');
        }
      }
      result.push({
        role: message.role === 'developer' ? 'user' : message.role,
        content: content.every(part => part.type === 'text') ? content.map(part => part.text).join('\n') : content,
        ...(reasoning ? { reasoning_content: reasoning } : {}),
        ...(tools.length ? { tool_calls: tools } : {}),
        ...(message.role === 'tool' ? { tool_call_id: message.toolCallId } : {}),
      });
    }
    if (options.purpose === undefined && options.sessionId && this.takeNotice) {
      const notice = this.takeNotice(options.sessionId, last?.role === 'tool' ? last.toolCallId : undefined);
      if (notice && !reminded) result.push({ role: 'user', content: notice });
    }
    return result;
  }

  override async *stream(options: GenerateOptions<string>): AsyncGenerator<StreamChunk> {
    if (options.stop !== undefined) throw new LlmError('Stop sequences are not supported by the engine', 'UNSUPPORTED_OPTION');
    options.signal?.throwIfAborted();
    // Titles are independent of the live turn, including its tool continuations.
    if (options.purpose === 'session-title' && options.sessionId) {
      const idle = this.whenIdle?.(options.sessionId);
      if (idle) {
        await (options.signal ? Promise.race([idle, aborted(options.signal, idle)]) : idle);
        options.signal?.throwIfAborted();
      }
    }
    const model = await this.models.get(options.model);
    const messages = await this.messages(options);
    const defaults = this.defaults(options.model);
    const blocks: (TextBlock | ReasoningBlock | ToolCallBlock)[] = [];
    const calls = new Map<number, number>();
    let textIndex: number | undefined;
    let finish = 'stop';
    for await (const event of model.generate(messages, {
      signal: options.signal,
      sessionId: options.purpose === undefined ? options.sessionId : undefined,
      // A one-off title must not evict the conversation's checkpoints.
      ...(options.purpose === 'session-title' ? { prefixCache: false } : {}),
      maxTokens: options.maxTokens ?? defaults.maxTokens, temperature: options.temperature ?? defaults.temperature,
      topP: defaults.topP, topK: defaults.topK, seed: defaults.seed,
      presencePenalty: defaults.presencePenalty, frequencyPenalty: defaults.frequencyPenalty,
      repetitionPenalty: defaults.repetitionPenalty,
      template: thinkingTemplate(options.reasoningEffort),
      tools: options.tools?.filter(tool => !tool.deferLoading).map(tool => ({ type: 'function', function: { name: tool.name, description: tool.description, parameters: tool.parameters } })),
    })) {
      for (const [type, text] of [['reasoning', event.delta?.reasoning_content], ['text', event.delta?.content]] as const) {
        if (!text) continue;
        if (textIndex === undefined || blocks[textIndex]!.type !== type) {
          textIndex = blocks.length;
          blocks.push({ type, text: '' });
          yield { type: 'block-start', index: textIndex, blockType: type };
        }
        const block = blocks[textIndex]!;
        if (block.type !== 'tool-call') block.text += text;
        yield { type: type === 'text' ? 'text-delta' : 'reasoning-delta', index: textIndex, text };
      }
      for (const call of event.delta?.tool_calls ?? []) {
        let index = calls.get(call.index);
        if (index === undefined) {
          if (!call.id) throw new LlmError('Native tool call is missing its ID', 'INVALID_RESPONSE');
          index = blocks.length;
          calls.set(call.index, index);
          blocks.push({ type: 'tool-call', id: call.id as ToolCallId, name: '', arguments: '' });
          textIndex = undefined;
          yield { type: 'block-start', index, blockType: 'tool-call' };
        }
        const block = blocks[index]!;
        if (block.type !== 'tool-call') throw new Error('Invalid tool block');
        if (call.id && call.id !== block.id) throw new LlmError('Native tool call ID changed', 'INVALID_RESPONSE');
        block.name += call.function?.name ?? '';
        block.arguments += call.function?.arguments ?? '';
        yield { type: 'tool-call-delta', index, id: block.id, name: block.name || undefined, argumentsDelta: call.function?.arguments ?? '' };
      }
      if (event.event === 'complete') finish = event.finish_reason ?? 'stop';
      if (event.usage) {
        const details = event.usage.prompt_tokens_details as { cached_tokens?: number } | undefined;
        const cached = Math.max(0, Math.min(event.usage.prompt_tokens, details?.cached_tokens ?? 0));
        yield { type: 'usage', usage: {
          inputTokens: event.usage.prompt_tokens - cached, outputTokens: event.usage.completion_tokens,
          totalTokens: event.usage.total_tokens, ...(cached ? { cacheReadTokens: cached } : {}),
        } };
      }
    }
    options.signal?.throwIfAborted();
    if (finish === 'cancelled') throw new DOMException('Generation canceled', 'AbortError');
    for (const [index, block] of blocks.entries()) {
      if (block.type === 'tool-call' && !block.name) throw new LlmError('Native tool call is missing its name', 'INVALID_RESPONSE');
      yield { type: 'block-end', index, block };
    }
    yield { type: 'finish', reason: { kind: finish === 'length' ? 'max-tokens' : calls.size ? 'tool-calls' : 'stop' } };
  }
}
