// @vitest-environment node
import { itemAt } from '../../../tests/itemAt.ts';

import { beforeEach, expect, it } from 'vitest';
import type { StoredMessage, GenerationRecord, SessionSummary } from '@contracts/api';
import { useConversationStore } from './conversationStore';

const first: SessionSummary = {
  id: 'a',
  metadata: { model: 'model-a', mode: 'text' },
  title: 'A',
  revision: 0,
  createdAt: '',
  updatedAt: '',
  archived: false,
};
const second = { ...first, id: 'b', title: 'B' };
const message = {
  id: 'reply',
  role: 'assistant',
  content: [],
  createdAt: '',
} satisfies StoredMessage;
const request: GenerationRecord = {
  outputMessageIds: ['reply'],
  requestId: 'request',
  inputMessageIds: [],
  createdAt: '',
  model: 'model-a',
  state: 'completed',
};

beforeEach(() => {
  useConversationStore.getState().reset();
});

it('替换活动会话时立即清空历史、响应和就绪标记', () => {
  const store = useConversationStore.getState();
  store.loadSessions(store.epoch, [first, second]);
  store.applyHistory(store.epoch, first.id, [message], [request]);
  expect(useConversationStore.getState().historyLoadedId).toBe(first.id);
  store.setActiveId(second.id);
  expect(useConversationStore.getState()).toMatchObject({
    activeId: second.id,
    messages: [],
    requests: {},
    historyLoadedId: null,
  });
});

it('重置所有会话数据并拒绝旧连接的列表与历史回写', () => {
  const store = useConversationStore.getState();
  const epoch = store.epoch;
  store.loadSessions(epoch, [first]);
  expect(useConversationStore.getState().sessions).toEqual([first]);
  store.applyHistory(epoch, 'a', [message], [request]);
  expect(useConversationStore.getState().historyLoadedId).toBe('a');
  store.reset();
  store.loadSessions(epoch, [second]);
  store.applyHistory(epoch, 'a', [message], [request]);
  expect(useConversationStore.getState()).toMatchObject({
    sessions: [],
    activeId: null,
    messages: [],
    requests: {},
    historyLoadedId: null,
  });
});

it('切换会话后拒绝迟到的旧历史，即使连接版本没有变化', () => {
  const store = useConversationStore.getState();
  const epoch = store.epoch;
  store.loadSessions(epoch, [first, second]);
  store.setActiveId('b');
  store.applyHistory(epoch, 'a', [message], [request]);
  expect(useConversationStore.getState().messages).toEqual([]);
  store.applyHistory(epoch, 'b', [message], [request]);
  expect(useConversationStore.getState().requests.reply).toBe(request);
  expect(useConversationStore.getState().historyLoadedId).toBe('b');
});

it('同步更新仅替换目标会话，并只为当前会话写入消息与响应', () => {
  const store = useConversationStore.getState();
  store.loadSessions(store.epoch, [first, second]);
  store.applySynchronized({
    session: { ...second, revision: 2 },
    messages: [message],
    requests: [request],
  });
  expect(itemAt(useConversationStore.getState().sessions, 1).revision).toBe(2);
  expect(useConversationStore.getState().messages).toEqual([]);
  store.applySynchronized({
    session: { ...first, revision: 3 },
    messages: [message],
    requests: [request],
  });
  expect(useConversationStore.getState()).toMatchObject({
    messages: [message],
    requests: { reply: request },
    historyLoadedId: null,
  });
});

it('indexes every output of a request and ignores records without output', () => {
  const store = useConversationStore.getState();
  store.loadSessions(store.epoch, [first]);
  const multiple = { ...request, outputMessageIds: ['reply', 'result'] };
  store.applyHistory(
    store.epoch,
    first.id,
    [message],
    [multiple, { ...request, outputMessageIds: [] }],
  );
  expect(useConversationStore.getState().requests).toEqual({ reply: multiple, result: multiple });
});
