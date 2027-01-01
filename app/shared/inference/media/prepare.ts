import { Readable } from 'node:stream';
import { ServerError } from '../errors.ts';
import { waitWithSignal } from '../wait.ts';
import { inlineData, validateMediaInput } from './validation.ts';
import type { ModelsOptions } from '../models/models.ts';
import type { Message } from '../types.ts';
import type {
  MediaItem as RpcMediaItem,
  PrepareMediaChunk,
  PrepareMediaResponse,
} from '../rpc/generated/inference.ts';

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === 'string');
}

interface MediaRpc {
  prepareMedia(
    chunks: AsyncIterable<PrepareMediaChunk>,
    signal?: AbortSignal,
  ): Promise<PrepareMediaResponse>;
}

export async function prepareMedia(
  host: MediaRpc,
  processor: string,
  messages: Message[],
  signal?: AbortSignal,
  storage?: ModelsOptions['media'],
  instanceId = processor,
) {
  signal?.throwIfAborted();
  validateMediaInput(messages, storage);
  const texts: string[] = [];
  const items: RpcMediaItem[] = [];
  const chunks: PrepareMediaChunk[] = [
    { instanceId, mimeType: '', data: new Uint8Array(), input: { processor, texts, items } },
  ];
  const chunkSize = 16 * 1024 * 1024;
  for (const { content, role } of messages) {
    if (typeof content === 'string') texts.push(content);
    if (!Array.isArray(content)) continue;
    for (const part of content) {
      if (part.type === 'text') {
        texts.push(part.text ?? '');
        continue;
      }
      signal?.throwIfAborted();
      const id =
        part.type.endsWith('_url') || part.type === 'input_audio' ? undefined : part.mediaId;
      const data = id
        ? await waitWithSignal(storage!.read(id, signal), signal)
        : Buffer.from(inlineData(part), 'base64');
      if (id && data.length !== storage!.get(id).size)
        throw new ServerError(409, 'media_changed', 'Media size differs from its stored metadata');
      const type =
        part.type === 'audio'
          ? 'input_audio'
          : part.type === 'image' || part.type === 'video'
            ? part.type + '_url'
            : part.type;
      items.push({ type, role, size: data.byteLength });
      for (let offset = 0; offset < data.byteLength; offset += chunkSize)
        chunks.push({ instanceId, mimeType: '', data: data.subarray(offset, offset + chunkSize) });
    }
  }

  const prepared = await host.prepareMedia(Readable.from(chunks), signal);
  const separator = prepared.separator;
  const placeholders = prepared.placeholders;
  if (
    typeof separator !== 'string' ||
    !isStringArray(placeholders) ||
    placeholders.length !== items.length ||
    typeof prepared.mediaHandle !== 'string' ||
    !prepared.mediaHandle
  )
    throw new ServerError(502, 'runtime_protocol', 'Invalid prepared media');

  let index = 0;
  return {
    mediaHandle: prepared.mediaHandle,
    messages: messages.map((message) =>
      Array.isArray(message.content)
        ? {
            ...message,
            content: message.content
              .map((part) => (part.type === 'text' ? part.text : placeholders[index++]))
              .filter(Boolean)
              .join(separator),
          }
        : message,
    ),
  };
}
