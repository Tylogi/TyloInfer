import { ServerError } from '../errors.ts';
import { MAX_MEDIA_BYTES } from './media.ts';
import type { Message } from '../types.ts';
import type { ModelsOptions } from '../models/models.ts';

// Run on the complete history before committing a turn or reading stored bytes.
export function validateVideoInput(messages: readonly Message[], media?: ModelsOptions['media'], enableVision?: boolean) {
  let video = false;
  let otherMedia = false;
  for (const { content, role } of messages) {
    if (!Array.isArray(content)) continue;
    for (const part of content) {
      if (part.type === 'text') continue;
      const isVideo = part.type === 'video' || part.type === 'video_url';
      if (part.mediaId && media) {
        const record = media.get(part.mediaId);
        if (record.mimeType.startsWith('video/') !== isVideo)
          throw new ServerError(400, 'invalid_media_type', 'Video reference does not match stored media');
        if (record.size > MAX_MEDIA_BYTES)
          throw new ServerError(413, 'media_too_large', 'Media exceeds the input limit');
      }
      if (!isVideo) {
        otherMedia = true;
        continue;
      }
      if (role !== 'user') throw new ServerError(400, 'invalid_video_role', 'Only user messages can contain video');
      if (video) throw new ServerError(400, 'multiple_videos', 'Only one video is allowed in the conversation');
      if (part.type === 'video_url') {
        const url = part.video_url?.url ?? '';
        const data = /^data:video\/[\w.+-]+;base64,([A-Za-z0-9+/]+={0,2})$/.exec(url)?.[1];
        if (!data || data.length % 4)
          throw new ServerError(400, 'invalid_media_url', 'Video requires inline base64 video data');
      }
      video = true;
    }
  }
  if (video && otherMedia) throw new ServerError(400, 'mixed_video', 'Video can only be combined with text');
  if (video && enableVision === false) throw new ServerError(422, 'media_invalid', 'Vision is disabled for this request');
  return video;
}
