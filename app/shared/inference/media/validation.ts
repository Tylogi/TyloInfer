import type { MediaInputSummary } from '../../contracts/api/media.ts';
import { validateMediaCapabilities } from '../../contracts/rules/capabilities.ts';
import { ServerError } from '../errors.ts';
import { MAX_MEDIA_BYTES } from './media.ts';
import type { Message, MessagePart } from '../types.ts';
import type { ModelsOptions } from '../models/models.ts';

type MediaKind = keyof MediaInputSummary;

function partKind(part: MessagePart): MediaKind | undefined {
  if (part.type === 'image' || part.type === 'image_url') return 'images';
  if (part.type === 'video' || part.type === 'video_url') return 'videos';
  if (part.type === 'audio' || part.type === 'input_audio') return 'audio';
  if (part.type === 'document') return 'documents';
  return undefined;
}

function storedKind(mimeType: string): MediaKind {
  if (mimeType.startsWith('image/')) return 'images';
  if (mimeType.startsWith('video/')) return 'videos';
  if (mimeType.startsWith('audio/')) return 'audio';
  return 'documents';
}

export function inlineData(part: MessagePart): string {
  if (part.type === 'input_audio') {
    if (!part.input_audio?.format || !/^[\w.+-]{1,32}$/.test(part.input_audio.format))
      throw new ServerError(400, 'invalid_media_format', 'Audio requires a valid format');
    const data = part.input_audio.data;
    if (!data || data.length % 4 || !/^[A-Za-z0-9+/]+={0,2}$/.test(data))
      throw new ServerError(400, 'invalid_media_data', 'Audio requires inline base64 data');
    return data;
  }
  const image = part.type === 'image_url';
  const url = image
    ? part.image_url?.url
    : part.type === 'video_url'
      ? part.video_url?.url
      : undefined;
  const match = /^data:(image|video)\/[\w.+-]+;base64,([A-Za-z0-9+/]+={0,2})$/.exec(url ?? '');
  if (!match || match[1] !== (image ? 'image' : 'video') || match[2]!.length % 4)
    throw new ServerError(
      400,
      'invalid_media_url',
      `${image ? 'Image' : 'Video'} requires inline base64 data`,
    );
  return match[2]!;
}

export function validateMediaInput(
  messages: readonly Message[],
  media?: ModelsOptions['media'],
  enableVision?: boolean,
  reserveStored?: (bytes: number) => void,
): MediaInputSummary {
  const result: MediaInputSummary = { images: 0, videos: 0, audio: 0, documents: 0 };
  let bytes = 0,
    stored = 0;
  for (const { content, role } of messages) {
    if (!Array.isArray(content)) continue;
    for (const part of content) {
      const kind = partKind(part);
      if (!kind) continue;
      if (kind === 'videos' && role !== 'user')
        throw new ServerError(400, 'invalid_video_role', 'Only user messages can contain video');
      if (part.type.endsWith('_url') || part.type === 'input_audio') {
        const data = inlineData(part);
        bytes += (data.length / 4) * 3 - (data.endsWith('==') ? 2 : data.endsWith('=') ? 1 : 0);
      } else {
        if (!('mediaId' in part) || !part.mediaId || !media)
          throw new ServerError(400, 'invalid_media_id', 'Media requires a stored media reference');
        const record = media.get(part.mediaId);
        if (storedKind(record.mimeType) !== kind)
          throw new ServerError(
            400,
            'invalid_media_type',
            'Media reference does not match stored media',
          );
        bytes += record.size;
        stored += record.size;
      }
      if (bytes > MAX_MEDIA_BYTES)
        throw new ServerError(413, 'media_too_large', 'Media inputs exceed the request size limit');
      result[kind]++;
    }
  }
  if (result.images + result.videos + result.audio > 64)
    throw new ServerError(400, 'too_many_media', 'A request can contain at most 64 media inputs');
  validateMediaCapabilities(result);
  if (result.images + result.videos > 0 && enableVision === false)
    throw new ServerError(422, 'media_invalid', 'Vision is disabled for this request');
  if (stored) reserveStored?.(stored);
  return result;
}
