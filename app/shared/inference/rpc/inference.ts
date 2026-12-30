import { isRecord } from '../../contracts/api/protocol.ts';
import { randomUUID } from 'node:crypto';
import type { GenerationEvent, GenerationOptions, Message, MessagePart } from '../types.ts';
import { ServerError } from '../errors.ts';
import { detailError } from './client.ts';
import type {
  ChatInput,
  ChatMessage,
  ContinuationScore,
  CountTokensRequest,
  CountTokensResponse,
  DecideRequest,
  DecideResponse,
  DecisionReadResult,
  GenerateCompleted,
  GenerateEvent,
  GenerateRequest,
  MediaAttachment,
  ScoreRequest,
} from './generated/inference.ts';

type DecisionInput = Record<string, unknown> & { media?: MessagePart[] };

function json(value: unknown, field: string): string {
  try {
    return JSON.stringify(value) ?? '';
  } catch {
    throw new ServerError(400, 'invalid_request_error', `${field} must be JSON serializable`);
  }
}

function chatMessage(message: Message): ChatMessage {
  const content = Array.isArray(message.content)
    ? message.content
        .filter((part) => part.type === 'text')
        .map((part) => part.text ?? '')
        .join('')
    : (message.content ?? '');
  return {
    role: message.role,
    content,
    ...(message.reasoning_content === undefined
      ? {}
      : { reasoningContent: message.reasoning_content }),
    ...(message.tool_call_id === undefined ? {} : { toolCallId: message.tool_call_id }),
    toolCalls: (message.tool_calls ?? []).map((call) => ({
      id: call.id,
      name: call.function.name,
      argumentsJson: call.function.arguments,
    })),
  };
}

function templateKwargs(options: GenerationOptions): Record<string, string> {
  return Object.fromEntries(
    Object.entries(options.template ?? {}).map(([key, value]) => [
      key,
      json(value, `template.${key}`),
    ]),
  );
}

function responseSchema(value: Record<string, unknown> | undefined): string | undefined {
  if (!value || value.type === 'text') return undefined;
  if (value.type === 'json_object') return '{"type":"object"}';
  if (value.type !== 'json_schema' || !isRecord(value.json_schema))
    throw new ServerError(422, 'model_adapter', 'Invalid response format');
  return json(value.json_schema.schema, 'responseFormat.json_schema.schema');
}

function sampling(options: GenerationOptions) {
  const template = options.template;
  return {
    ...(options.maxTokens === undefined ? {} : { maxTokens: options.maxTokens }),
    ...(options.temperature === undefined ? {} : { temperature: options.temperature }),
    ...(options.topK === undefined ? {} : { topK: options.topK }),
    ...(options.topP === undefined ? {} : { topP: options.topP }),
    ...(options.presencePenalty === undefined ? {} : { presencePenalty: options.presencePenalty }),
    ...(options.frequencyPenalty === undefined
      ? {}
      : { frequencyPenalty: options.frequencyPenalty }),
    ...(options.repetitionPenalty === undefined
      ? {}
      : { repetitionPenalty: options.repetitionPenalty }),
    ...(options.seed === undefined ? {} : { seed: BigInt(options.seed) }),
    ...(template?.enable_thinking === undefined
      ? {}
      : { enableThinking: template.enable_thinking === true }),
    ...(options.enableVision === undefined ? {} : { enableVision: options.enableVision }),
    ...(options.enableMtp === undefined ? {} : { enableMtp: options.enableMtp }),
    ...(options.mtpMaxDraftTokens === undefined
      ? {}
      : { mtpMaxDraftTokens: options.mtpMaxDraftTokens }),
    stopSequences: [],
    stopTokenIds: [],
  };
}

function toolsJson(options: GenerationOptions): string {
  return options.tools === undefined ? '' : json(options.tools, 'tools');
}

function toolChoiceJson(options: GenerationOptions): string {
  return options.toolChoice === undefined ? '' : json(options.toolChoice, 'toolChoice');
}

export function generateRequest(
  instanceId: string,
  requestId: string,
  messages: Message[],
  options: GenerationOptions,
  media: readonly MediaAttachment[] = [],
): GenerateRequest {
  const schema = responseSchema(options.responseFormat);
  const chat: ChatInput = {
    messages: messages.map(chatMessage),
    toolsJson: toolsJson(options),
    toolChoiceJson: toolChoiceJson(options),
    ...(options.parallelToolCalls === undefined
      ? {}
      : { parallelToolCalls: options.parallelToolCalls }),
    ...(options.reasoningFormat === undefined ? {} : { reasoningFormat: options.reasoningFormat }),
    ...(schema === undefined ? {} : { jsonSchema: schema }),
    chatTemplateKwargs: templateKwargs(options),
  };
  return {
    instanceId,
    requestId,
    input: { $case: 'chat', value: chat },
    sampling: {
      ...sampling(options),
      ...(media.length && options.enableVision === undefined ? { enableVision: true } : {}),
    },
    ...(options.sessionId || options.prefixCache !== undefined
      ? {
          cachePlan: {
            ...(options.sessionId === undefined ? {} : { sessionId: options.sessionId }),
            ...(options.prefixCache === undefined
              ? {}
              : { readPrefixCache: options.prefixCache, writePrefixCache: options.prefixCache }),
          },
        }
      : {}),
    media: [...media],
  };
}

export function mediaAttachments(mediaHandle: string | undefined): MediaAttachment[] {
  if (mediaHandle === undefined) return [];
  if (!mediaHandle)
    throw new ServerError(502, 'runtime_protocol', 'Prepared media handle is empty');
  return [
    {
      mimeType: '',
      payload: { $case: 'preparedMediaHandle', value: mediaHandle },
    },
  ];
}

function nonNegativeInteger(value: number, field: string): number {
  if (!Number.isSafeInteger(value) || value < 0)
    throw new ServerError(502, 'runtime_protocol', `Invalid ${field} in inference response`);
  return value;
}

function completed(value: GenerateCompleted): GenerationEvent {
  const metrics = value.metrics;
  if (!metrics)
    throw new ServerError(502, 'runtime_protocol', 'Generation completion has no metrics');
  const prompt = nonNegativeInteger(metrics.promptTokens, 'prompt_tokens');
  const cached = Math.min(nonNegativeInteger(metrics.cachedTokens, 'cached_tokens'), prompt);
  const completion = nonNegativeInteger(metrics.completionTokens, 'completion_tokens');
  const prefillMs =
    Number.isFinite(metrics.prefillMs) && metrics.prefillMs >= 0 ? metrics.prefillMs : 0;
  const decodeMs =
    Number.isFinite(metrics.decodeMs) && metrics.decodeMs >= 0 ? metrics.decodeMs : 0;
  const usage = {
    prompt_tokens: prompt,
    completion_tokens: completion,
    total_tokens: prompt + completion,
    prompt_tokens_details: { cached_tokens: cached },
  };
  return {
    event: 'complete',
    finish_reason: value.finishReason || 'stop',
    usage,
    metrics: {
      cached_tokens: cached,
      prefill_tokens: prompt - cached,
      prefill_ms: prefillMs,
      decode_ms: decodeMs,
      tokens_per_second: Number.isFinite(metrics.tokensPerSecond) ? metrics.tokensPerSecond : 0,
      mtp_accepted_tokens: nonNegativeInteger(metrics.mtpAcceptedTokens, 'mtp_accepted_tokens'),
      mtp_drafted_tokens: nonNegativeInteger(metrics.mtpProposedTokens, 'mtp_proposed_tokens'),
      ...(value.gridPixelHashes.length ? { grid_pixel_hashes: value.gridPixelHashes } : {}),
    },
  };
}

export function generationEvent(value: GenerateEvent): GenerationEvent | undefined {
  const event = value.event;
  if (!event)
    throw new ServerError(502, 'runtime_protocol', 'Generation event is missing its type');
  if (event.$case === 'prefill') return undefined;
  if (event.$case === 'error') throw detailError(event.value);
  if (event.$case === 'completed') return completed(event.value);
  const delta = event.value;
  return {
    event: 'delta',
    delta: {
      ...(delta.contentDelta ? { content: delta.contentDelta } : {}),
      ...(delta.reasoningDelta ? { reasoning_content: delta.reasoningDelta } : {}),
      ...(delta.toolCallDeltas.length
        ? {
            tool_calls: delta.toolCallDeltas.map((call) => ({
              index: call.index,
              type: 'function' as const,
              ...(call.id === undefined ? {} : { id: call.id }),
              ...(call.name === undefined && call.argumentsDelta === undefined
                ? {}
                : {
                    function: {
                      ...(call.name === undefined ? {} : { name: call.name }),
                      ...(call.argumentsDelta === undefined
                        ? {}
                        : { arguments: call.argumentsDelta }),
                    },
                  }),
            })),
          }
        : {}),
    },
  };
}

function text(value: unknown, field: string, maximum = 65536): string {
  if (typeof value !== 'string' || value.length > maximum)
    throw new ServerError(400, 'invalid_request_error', `Invalid ${field}`);
  return value;
}

function decisionRead(
  state: string,
  instructions: string,
  question: Record<string, unknown>,
): DecideRequest['reads'][number] {
  const type = text(question.type, 'question.type', 16);
  const questionInstructions =
    question.instructions === undefined ? '' : text(question.instructions, 'question.instructions');
  const labels: string[] = [];
  const optionTexts: string[] = [];
  const options = question.criteria;
  let prompt = (instructions ? instructions + '\n\n' : '') + `State:\n${state}\n\n`;
  if (questionInstructions) prompt += `Question:\n${questionInstructions}\n`;
  prompt += 'Options:\n';
  if (type === 'choice') {
    if (!isRecord(options) || !Object.keys(options).length || Object.keys(options).length > 255)
      throw new ServerError(400, 'invalid_request_error', 'choice requires named options');
    for (const [index, [label, description]] of Object.entries(options).entries()) {
      if (!label || label.length > 512 || (description !== null && typeof description !== 'string'))
        throw new ServerError(400, 'invalid_request_error', 'Invalid choice option');
      const key =
        index < 26
          ? String.fromCharCode(65 + index)
          : `${String.fromCharCode(65 + Math.floor(index / 26) - 1)}${String.fromCharCode(65 + (index % 26))}`;
      labels.push(key);
      const option = description === null ? label : `${label}: ${description}`;
      optionTexts.push(option);
      prompt += `${key}: ${label}${description === null ? '' : ` - ${description}`}\n`;
    }
  } else if (type === 'noul') {
    if (options !== undefined && options !== null && !isRecord(options))
      throw new ServerError(400, 'invalid_request_error', 'Invalid noul criteria');
    const noulOptions = isRecord(options) ? options : undefined;
    if (noulOptions)
      for (const key of Object.keys(noulOptions))
        if (key !== 'true' && key !== 'false')
          throw new ServerError(400, 'invalid_request_error', 'Invalid noul option');
    labels.push('yes', 'no');
    for (const [key, fallback] of [
      ['true', 'Yes / true'],
      ['false', 'No / false'],
    ] as const) {
      const description = noulOptions?.[key];
      if (description !== undefined && description !== null && typeof description !== 'string')
        throw new ServerError(400, 'invalid_request_error', 'Invalid noul option');
      optionTexts.push(description ?? fallback);
      prompt += `${key === 'true' ? 'yes' : 'no'}${description ? ` - ${description}` : ''}\n`;
    }
  } else if (type === 'score') {
    if (!Array.isArray(options) || options.length < 2 || options.length > 10)
      throw new ServerError(400, 'invalid_request_error', 'score requires 2 to 10 levels');
    for (const [index, option] of options.entries()) {
      const level = text(option, 'question.criteria', 512);
      labels.push(String(index));
      optionTexts.push(level);
      prompt += `${index}: ${level}\n`;
    }
  } else throw new ServerError(400, 'invalid_request_error', 'Unsupported decision type');
  prompt += 'Answer with exactly one option label.';
  return {
    prompt,
    state,
    instructions: questionInstructions,
    type,
    labels,
    optionTexts,
    binary: type === 'noul',
  };
}

export function decideRequest(
  instanceId: string,
  input: DecisionInput,
  targetPairedDecision: boolean,
  media: readonly MediaAttachment[] = [],
  mediaPrompt = '',
): DecideRequest {
  const stateValue = input.state;
  if (stateValue === undefined)
    throw new ServerError(400, 'invalid_request_error', 'Decision state is required');
  const state = typeof stateValue === 'string' ? stateValue : json(stateValue, 'state');
  if (state.length > 16 * 1024 * 1024)
    throw new ServerError(400, 'invalid_request_error', 'Decision state exceeds the text limit');
  if (
    !isRecord(input.questions) ||
    !Object.keys(input.questions).length ||
    Object.keys(input.questions).length > 64
  )
    throw new ServerError(400, 'invalid_request_error', 'Decisions require 1 to 64 questions');
  const instructions =
    input.instructions === undefined ? '' : text(input.instructions, 'instructions');
  const reads = Object.entries(input.questions).map(([id, question]) => {
    if (!id || id.length > 256)
      throw new ServerError(
        400,
        'invalid_request_error',
        'Decision question names must be nonempty and bounded',
      );
    if (!isRecord(question))
      throw new ServerError(400, 'invalid_request_error', 'Decision question must be an object');
    for (const key of Object.keys(question))
      if (!['type', 'instructions', 'criteria'].includes(key))
        throw new ServerError(
          400,
          'invalid_request_error',
          `Unsupported decision parameter: ${key}`,
        );
    return decisionRead(state, instructions, question);
  });
  const kwargs = isRecord(input.chat_template_kwargs)
    ? Object.fromEntries(
        Object.entries(input.chat_template_kwargs).map(([key, value]) => [
          key,
          json(value, `chat_template_kwargs.${key}`),
        ]),
      )
    : {};
  if (input.chat_template_kwargs !== undefined && !isRecord(input.chat_template_kwargs))
    throw new ServerError(400, 'invalid_request_error', 'Invalid decision chat template arguments');
  if ('chat_template' in kwargs)
    throw new ServerError(400, 'invalid_request_error', 'chat_template cannot be overridden');
  if (json(kwargs, 'chat_template_kwargs').length > 16384)
    throw new ServerError(
      400,
      'invalid_request_error',
      'Decision chat template arguments are too large',
    );
  return {
    instanceId,
    targetPairedDecision,
    reads,
    chatTemplateKwargs: kwargs,
    cacheSalt: input.cache_salt === undefined ? '' : text(input.cache_salt, 'cache_salt', 256),
    prefixCache: input.prefix_cache === true,
    fullVocabulary: input.full_vocabulary === true,
    media: [...media],
    mediaPrompt,
  };
}

function safeNumber(value: bigint, field: string): number {
  if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER))
    throw new ServerError(502, 'runtime_protocol', `${field} exceeds the safe integer range`);
  return Number(value);
}

export function decideResponse(
  value: DecideResponse,
  input: DecisionInput,
  model: string,
): Record<string, unknown> {
  if (!isRecord(input.questions) || value.results.length !== Object.keys(input.questions).length)
    throw new ServerError(502, 'runtime_protocol', 'Decision response count changed');
  const answers: Record<string, unknown> = {};
  const diagnostics: Record<string, unknown> = {};
  let tokens = 0;
  let cached = 0;
  for (const [index, [id, question]] of Object.entries(input.questions).entries()) {
    if (!isRecord(question))
      throw new ServerError(502, 'runtime_protocol', 'Invalid decision question');
    const result: DecisionReadResult = value.results[index]!;
    const type = text(question.type, 'question.type', 16);
    const labels =
      type === 'choice'
        ? isRecord(question.criteria)
          ? Object.keys(question.criteria)
          : []
        : type === 'noul'
          ? ['yes', 'no']
          : Array.isArray(question.criteria)
            ? question.criteria.map((_, i) => String(i))
            : [];
    if (!labels.length || result.probabilities.length !== labels.length)
      throw new ServerError(502, 'runtime_protocol', 'Decision response option count changed');
    const probabilities = Object.fromEntries(
      labels.map((label, i) => [label, result.probabilities[i]]),
    );
    const winner = result.probabilities.reduce(
      (best, probability, i, values) => (probability > values[best]! ? i : best),
      0,
    );
    const answer: Record<string, unknown> = { type, probabilities, confidence: result.confidence };
    if (type === 'choice') answer.choice = labels[winner];
    else if (type === 'noul') answer.noul = result.probabilities[0];
    else {
      const levels = labels.map(Number);
      answer.score =
        result.score ??
        result.probabilities.reduce((sum, probability, i) => sum + levels[i]! * probability, 0);
      answer.legend = Object.fromEntries(
        labels.map((label, i) => [label, (question.criteria as unknown[])[i]]),
      );
    }
    answers[id] = answer;
    const promptTokens = safeNumber(result.promptTokens, 'prompt_tokens');
    const cachedTokens = Math.min(safeNumber(result.cachedTokens, 'cached_tokens'), promptTokens);
    tokens += promptTokens;
    cached += cachedTokens;
    diagnostics[id] = {
      label_mass: result.labelMass ?? null,
      argmax_is_label: result.argmaxIsLabel ?? null,
      ...(result.labelMass === undefined ? { normalization: 'labels' } : {}),
      prefill_ms: result.prefillMs,
      prefill_tps:
        result.prefillMs > 0 ? ((promptTokens - cachedTokens) * 1000) / result.prefillMs : 0,
    };
  }
  return {
    id: `decision-${randomUUID()}`,
    object: 'structured_decision',
    created: Math.floor(Date.now() / 1000),
    model,
    answers,
    usage: {
      input_tokens: tokens,
      output_tokens: 0,
      input_tokens_details: { cached_tokens: cached },
    },
    diagnostics,
  };
}

export function scoreRequest(
  instanceId: string,
  prompt: string,
  continuations: string[],
  nextToken?: boolean,
): ScoreRequest {
  return { instanceId, prompt, continuations, ...(nextToken === undefined ? {} : { nextToken }) };
}

export function scoreResponse(value: { scores: ContinuationScore[]; promptTokens: bigint }) {
  return {
    scores: value.scores.map((score) => ({
      token_logprobs: score.tokenLogprobs,
      log_likelihood: score.logLikelihood,
      token_ids: score.tokenIds.map((id) => safeNumber(id, 'token_id')),
    })),
    prompt_tokens: safeNumber(value.promptTokens, 'prompt_tokens'),
  };
}

export function countTokensRequest(
  instanceId: string,
  input: string | Message[],
): CountTokensRequest {
  return typeof input === 'string'
    ? { instanceId, input: { $case: 'rawPrompt', value: input } }
    : {
        instanceId,
        input: {
          $case: 'chat',
          value: {
            messages: input.map(chatMessage),
            toolsJson: '',
            toolChoiceJson: '',
            chatTemplateKwargs: {},
          },
        },
      };
}

export function countTokensResponse(value: CountTokensResponse) {
  return {
    token_count: nonNegativeInteger(value.tokenCount, 'token_count'),
    context_size: safeNumber(value.contextSize, 'context_size'),
  };
}
