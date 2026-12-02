import { expect, it } from 'vitest';
import type { Message } from '@shared/types/api';
import { textParts } from './messageParts';

it('消息正文与 reasoning 独立合并，不把思考混入可编辑正文', () => {
  const message = { content: [

    { type: 'text', text: '正文' },

    { type: 'text', text: '转录' },
  ] , reasoning_content: '思考一思考二' } as Message;
  expect(textParts(message)).toEqual({ text: '正文转录', reasoning: '思考一思考二' });
});
