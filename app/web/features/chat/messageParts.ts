import type { ContentPart, Message } from '@shared/types/api';

export function contentParts(message: Pick<Message, 'content'>): ContentPart[] {
  return typeof message.content === 'string' ? [{ type: 'text', text: message.content }] : message.content ?? [];
}

export function textParts(message: Message): { text: string; reasoning: string } {
  return {
    text: contentParts(message).filter((part) => part.type === 'text').map((part) => part.text).join(''),
    reasoning: message.reasoning_content ?? '',
  };
}

export function isMediaPart(part: ContentPart): part is Extract<ContentPart, { type: 'image' | 'video' | 'audio' }> {
  return part.type === 'image' || part.type === 'video' || part.type === 'audio';
}
