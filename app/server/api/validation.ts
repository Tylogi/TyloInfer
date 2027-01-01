import { ServerError } from '../../shared/inference/errors.ts';
import type { GenerationOptions, Message } from '../../shared/inference/types.ts';
import { messageParts, messages as validateMessages } from '../sessions/validation.ts';

export function object(value: unknown, allowed?: readonly string[]) {
  if (!value || typeof value !== 'object' || Array.isArray(value))
    throw new ServerError(400, 'invalid_object', 'Expected a JSON object');
  const result = value as Record<string, unknown>;
  if (allowed)
    for (const key of Object.keys(result)) {
      if (!allowed.includes(key))
        throw new ServerError(400, 'unknown_field', `Unknown field: ${key}`);
    }
  return result;
}

export function string(value: unknown, name: string, max = 4096) {
  if (typeof value !== 'string' || !value.trim() || value.length > max || value.includes('\0'))
    throw new ServerError(
      400,
      'invalid_field',
      `${name} must be a non-empty string of at most ${max} characters`,
    );
  return value;
}

export function integer(
  value: unknown,
  name: string,
  min = 0,
  max = Number.MAX_SAFE_INTEGER,
): number {
  if (!Number.isSafeInteger(value) || Number(value) < min || Number(value) > max)
    throw new ServerError(400, 'invalid_field', `${name} must be an integer from ${min} to ${max}`);
  return Number(value);
}

export function messages(value: unknown): Message[] {
  validateMessages(value);
  return value;
}

export function decision(value: unknown) {
  const input = object(value);
  if (input.media !== undefined) messageParts(input.media);
  return input;
}

export function systemOne(value: unknown) {
  const {
    images = [],
    videos = [],
    ...input
  } = object(value, [
    'model',
    'state',
    'questions',
    'instructions',
    'cache_salt',
    'joint',
    'media',
    'images',
    'videos',
  ]);
  const count = Object.keys(object(input.questions)).length;
  if (!count || count > 64)
    throw new ServerError(400, 'invalid_request_error', 'Expected 1 to 64 named questions');
  if (!Array.isArray(images) || !Array.isArray(videos) || images.length + videos.length > 64)
    throw new ServerError(
      400,
      'invalid_media',
      'Expected arrays of up to 64 images and videos in total',
    );
  if (images.length || videos.length) {
    if (input.media !== undefined)
      throw new ServerError(400, 'invalid_media', 'Use either media or images and videos');
    input.media = [
      ...images.map((url: unknown) => ({ type: 'image_url', image_url: { url } })),
      ...videos.map((url: unknown) => ({ type: 'video_url', video_url: { url } })),
    ];
  }
  if (Array.isArray(input.media) && input.media.length) input.state ??= '';
  return decision(input);
}

const OPTIONS = [
  'systemPrompt',
  'includeReasoningHistory',
  'maxTokens',
  'temperature',
  'topP',
  'topK',
  'presencePenalty',
  'frequencyPenalty',
  'repetitionPenalty',
  'seed',
  'tools',
  'toolChoice',
  'parallelToolCalls',
  'responseFormat',
  'reasoningFormat',
  'reasoningEffort',
  'enableVision',
  'enableMtp',
  'mtpMaxDraftTokens',
  'prefixCache',
] as const;

export function generationOptions(value: unknown): GenerationOptions {
  const input = value === undefined ? {} : object(value, OPTIONS);
  for (const [field, min, max] of [
    ['maxTokens', 1, 2147483647],
    ['topK', 0, 1024],
    ['seed', 0, Number.MAX_SAFE_INTEGER],
    ['mtpMaxDraftTokens', 1, 7],
  ] as const) {
    const n = input[field];
    if (
      n !== undefined &&
      (typeof n !== 'number' || !Number.isSafeInteger(n) || n < min || n > max)
    )
      throw new ServerError(
        400,
        'invalid_sampling',
        `${field} must be an integer from ${min} to ${max}`,
      );
  }
  for (const [field, min, max, exclusive] of [
    ['temperature', 0, 10, false],
    ['topP', 0, 1, true],
    ['presencePenalty', -2, 2, false],
    ['frequencyPenalty', -2, 2, false],
    ['repetitionPenalty', 0, 10, true],
  ] as const) {
    const n = input[field];
    if (
      n !== undefined &&
      (typeof n !== 'number' || !Number.isFinite(n) || (exclusive ? n <= min : n < min) || n > max)
    )
      throw new ServerError(
        400,
        'invalid_sampling',
        `${field} must be in ${exclusive ? '(' : '['}${min}, ${max}]`,
      );
  }
  if (Number(input.temperature) > 0 && input.topK === 0 && Number(input.topP) < 1)
    throw new ServerError(
      400,
      'invalid_sampling',
      'Sampling with topP below 1 requires topK above 0',
    );
  if (input.systemPrompt !== undefined && typeof input.systemPrompt !== 'string')
    throw new ServerError(400, 'invalid_field', 'systemPrompt must be text');
  for (const field of [
    'enableVision',
    'enableMtp',
    'prefixCache',
    'includeReasoningHistory',
    'parallelToolCalls',
  ])
    if (input[field] !== undefined && typeof input[field] !== 'boolean')
      throw new ServerError(400, 'invalid_field', `${field} must be boolean`);
  if (input.tools !== undefined && !Array.isArray(input.tools))
    throw new ServerError(400, 'invalid_tools', 'tools must be an array');
  if (Array.isArray(input.tools))
    for (const tool of input.tools) {
      const definition = object(tool, ['type', 'function']);
      if (definition.type !== 'function')
        throw new ServerError(400, 'invalid_tools', 'Only function tools are supported');
      const fn = object(definition.function, ['name', 'description', 'parameters', 'strict']);
      string(fn.name, 'tool name', 256);
      if (fn.parameters !== undefined) object(fn.parameters);
    }
  if (input.responseFormat !== undefined) object(input.responseFormat);
  const effort = input.reasoningEffort;
  if (
    effort !== undefined &&
    (typeof effort !== 'string' ||
      !['none', 'on', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'].includes(effort))
  )
    throw new ServerError(400, 'invalid_reasoning_effort', 'Invalid reasoning effort');
  return input;
}
