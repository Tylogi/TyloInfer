// @vitest-environment node
import { expect, it } from 'vitest';
import type { Message } from '@contracts/api/protocol';
import { messageText } from './messageParts';

it('消息正文与 reasoning 独立合并，不把思考混入可编辑正文', () => {
  const message: Message = {
    role: 'assistant',
    content: [
      { type: 'text', text: '正' },
      { type: 'image', mediaId: 'photo' },
      { type: 'text', text: '文' },
    ],
    reasoning_content: '思考一思考二',
  };
  expect(messageText(message)).toBe('正文');
  expect(messageText({ ...message, content: '文本' })).toBe('文本');
  expect(messageText({ ...message, content: null })).toBe('');
});
