import { ServerError } from '../../shared/inference/errors.ts';
import type { Message, MessagePart } from '../../shared/inference/types.ts';

export function json(value: unknown, maximumBytes = 10 * 1024 * 1024): string {
  let encoded: string | undefined;
  try {
    encoded = JSON.stringify(value, (_key, item: unknown) => {
      if (typeof item === 'number' && !Number.isFinite(item))
        throw new TypeError('Non-finite number');
      if (typeof item === 'function' || typeof item === 'symbol' || typeof item === 'bigint')
        throw new TypeError('Non-JSON value');
      return item;
    });
  } catch {
    throw new ServerError(400, 'invalid_json', 'Values must be finite JSON data.');
  }
  if (encoded === undefined)
    throw new ServerError(400, 'invalid_json', 'A JSON value is required.');
  if (Buffer.byteLength(encoded) > maximumBytes)
    throw new ServerError(413, 'data_too_large', 'The data exceeds its size limit.');
  return encoded;
}

export function object(value: unknown, label: string): asserts value is Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new ServerError(400, 'invalid_input', `${label} must be an object.`);
  }
}

export function text(value: unknown, label: string, maximum = 256): asserts value is string {
  if (typeof value !== 'string' || !value.trim() || value.length > maximum) {
    throw new ServerError(
      400,
      'invalid_input',
      `${label} must be a non-empty string of at most ${maximum} characters.`,
    );
  }
}

export function revision(value: unknown): asserts value is number {
  if (!Number.isSafeInteger(value) || (value as number) < 0) {
    throw new ServerError(
      400,
      'invalid_revision',
      'expectedRevision must be a non-negative integer.',
    );
  }
}

function fields(value: Record<string, unknown>, allowed: string[], label: string): void {
  for (const key of Object.keys(value))
    if (!allowed.includes(key))
      throw new ServerError(400, 'unknown_field', `${label} does not accept ${key}.`);
}

interface MessageValidationOptions {
  allowMediaId?: boolean;
}

export function messageParts(
  value: unknown,
  options: MessageValidationOptions = {},
): asserts value is MessagePart[] {
  if (!Array.isArray(value))
    throw new ServerError(400, 'invalid_message', 'Expected an array of message parts.');
  let writeIndex = 0;
  for (const part of value) {
    object(part, 'Message part');
    if (part.type === 'text') {
      fields(part, ['type', 'text'], 'Text part');
      if (typeof part.text !== 'string')
        throw new ServerError(400, 'invalid_message', 'Text parts require text.');
    } else if (['image', 'video', 'audio', 'document'].includes(String(part.type))) {
      if (options.allowMediaId === false)
        throw new ServerError(400, 'invalid_media_id', 'Media IDs are not accepted here.');
      fields(part, ['type', 'mediaId'], 'Media part');
      if (typeof part.mediaId !== 'string' || !/^[a-f0-9]{64}$/.test(part.mediaId))
        throw new ServerError(400, 'invalid_media_id', 'Media IDs must be SHA-256 hashes.');
    } else if (part.type === 'image_url' || part.type === 'video_url') {
      fields(part, ['type', part.type], 'URL part');
      const reference = part[part.type];
      if (part.type === 'video_url' && reference === null) continue;
      object(reference, 'Media URL');
      fields(reference, part.type === 'image_url' ? ['url', 'detail'] : ['url'], 'Media URL');
      if (
        typeof reference.url !== 'string' ||
        !/^data:[\w.+-]+\/[\w.+-]+;base64,[A-Za-z0-9+/]*={0,2}$/.test(reference.url)
      )
        throw new ServerError(
          400,
          'invalid_media_url',
          'Media URLs must contain inline base64 data.',
        );
      if (reference.detail === null) delete reference.detail;
      if (
        reference.detail !== undefined &&
        (typeof reference.detail !== 'string' ||
          !['auto', 'low', 'high'].includes(reference.detail))
      )
        throw new ServerError(400, 'invalid_message', 'Image detail must be auto, low, or high.');
    } else if (part.type === 'input_audio') {
      fields(part, ['type', 'input_audio'], 'Audio part');
      object(part.input_audio, 'Audio input');
      fields(part.input_audio, ['data', 'format'], 'Audio input');
      if (
        typeof part.input_audio.data !== 'string' ||
        !/^[A-Za-z0-9+/]+={0,2}$/.test(part.input_audio.data)
      )
        throw new ServerError(400, 'invalid_message', 'Audio input must contain base64 data.');
      text(part.input_audio.format, 'Audio format', 32);
    } else throw new ServerError(400, 'invalid_message', 'Unsupported message content part.');
    value[writeIndex++] = part;
  }
  value.length = writeIndex;
}

export function messages(
  value: unknown,
  options: MessageValidationOptions = {},
): asserts value is Message[] {
  if (!Array.isArray(value) || value.length > 10_000)
    throw new ServerError(
      400,
      'invalid_messages',
      'messages must be an array with at most 10000 entries.',
    );
  for (const message of value) {
    object(message, 'Message');
    fields(
      message,
      [
        'role',
        'content',
        'name',
        'function_call',
        'tool_calls',
        'tool_call_id',
        'reasoning_content',
        'refusal',
        'annotations',
        'audio',
      ],
      'Message',
    );
    if (
      typeof message.role !== 'string' ||
      !['system', 'developer', 'user', 'assistant', 'tool'].includes(message.role)
    )
      throw new ServerError(400, 'invalid_message', 'Invalid message role.');
    if (message.content === undefined && message.role !== 'assistant')
      throw new ServerError(400, 'invalid_message', 'Message content is required.');
    if (message.content === undefined) message.content = null;
    if (
      message.content !== null &&
      typeof message.content !== 'string' &&
      !Array.isArray(message.content)
    )
      throw new ServerError(
        400,
        'invalid_message',
        'Message content must be text, content parts, or null.',
      );
    for (const key of ['name', 'tool_call_id']) {
      if (message[key] == null) delete message[key];
      else text(message[key], key, 256);
    }
    if (message.reasoning_content === null) delete message.reasoning_content;
    if (message.function_call != null)
      throw new ServerError(400, 'invalid_message', 'Use tool_calls instead of function_call.');
    for (const key of ['function_call', 'refusal', 'annotations', 'audio']) delete message[key];
    if (message.reasoning_content !== undefined && typeof message.reasoning_content !== 'string')
      throw new ServerError(400, 'invalid_message', 'reasoning_content must be text.');
    if (Array.isArray(message.content)) messageParts(message.content, options);
    if (message.tool_calls === null) delete message.tool_calls;
    if (message.tool_calls !== undefined) {
      if (!Array.isArray(message.tool_calls) || message.tool_calls.length > 256)
        throw new ServerError(
          400,
          'invalid_message',
          'tool_calls must be an array with at most 256 calls.',
        );
      for (const call of message.tool_calls) {
        object(call, 'Tool call');
        fields(call, ['id', 'type', 'function', 'index'], 'Tool call');
        delete call.index;
        text(call.id, 'Tool call ID', 256);
        if (call.type !== 'function')
          throw new ServerError(400, 'invalid_message', 'Tool calls require type function.');
        object(call.function, 'Tool function');
        fields(call.function, ['name', 'arguments'], 'Tool function');
        text(call.function.name, 'Tool function name', 256);
        if (typeof call.function.arguments !== 'string')
          throw new ServerError(400, 'invalid_message', 'Tool arguments must be a JSON string.');
      }
    }
  }
  json(value);
}

export function canonical(value: unknown): string {
  const normalize = (item: unknown): unknown => {
    if (Array.isArray(item)) return item.map(normalize);
    if (item !== null && typeof item === 'object') {
      return Object.fromEntries(
        Object.entries(item)
          .filter(([, entry]) => entry !== undefined)
          .sort(([a], [b]) => a.localeCompare(b))
          .map(([key, entry]) => [key, normalize(entry)]),
      );
    }
    return item;
  };
  return json(normalize(value));
}

export function immutable<T>(value: T): T {
  const copy: T = structuredClone(value);
  const freeze = (item: unknown): void => {
    if (item === null || typeof item !== 'object' || Object.isFrozen(item)) return;
    for (const child of Object.values(item)) freeze(child);
    Object.freeze(item);
  };
  freeze(copy);
  return copy;
}
