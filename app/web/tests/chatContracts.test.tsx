import { itemAt } from './itemAt.ts';
import type { ChildrenProps } from '@ui/primitives/presentation';

import { act, renderHook, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { beforeEach, expect, it, vi } from 'vitest';
import { ChatProvider, useChat } from '../features/chat/ChatProvider';
import { useChatAttachmentActions } from '../features/chat/ChatAttachmentsProvider';
import { useConversationStore } from '../features/chat/state/conversationStore';
import { GenerationController } from '../features/chat/state/generationController';
import { DEFAULT_SETTINGS } from '../features/settings/configuration';
import { sessionsApi } from '../api/sessions';
import { mediaApi } from '../api/media';
import type { StoredMessage, SessionSummary, GenerationRecord } from '@contracts/api';
import type { GenerationRequest } from '../api/responses';

type StartGeneration = GenerationController['start'];

const mocks = vi.hoisted(() => ({
  runtime: {
    ready: true,
    connectionRevision: 1,
    selectedModel: 'model-a',
    models: [{ id: 'model-a' }],
    instances: [],
    runtime: null,
    realtime: null,
    capabilities: null,
    setSelectedModel: vi.fn(),
    refreshRuntime: vi.fn(),
  },
  start: vi.fn<StartGeneration>(),
  reset: vi.fn(),
  prompt: '',
  excludeReasoning: false,
}));
vi.mock('../app/RuntimeProvider', () => ({ useRuntime: () => mocks.runtime }));
vi.mock('../features/settings/SettingsProvider', () => ({
  useSettings: () => ({
    settings: {
      ...DEFAULT_SETTINGS,
      inheritModelDefaults: false,
      systemPrompt: mocks.prompt,
      excludeReasoning: mocks.excludeReasoning,
    },
    tr: (_zh: string, en: string) => en,
  }),
}));
vi.mock('../features/chat/hooks/useChatGeneration', () => {
  const controller = {
    start: mocks.start,
    reset: mocks.reset,
    getPhase: () => 'idle',
    getSnapshot: () => ({ recoveryNeeded: false }),
  };
  return { useChatGeneration: () => ({ controller, phase: 'idle' }) };
});
vi.mock('../platform/studio', () => ({ studioConfirm: vi.fn().mockResolvedValue(true) }));

const session: SessionSummary = {
  id: 'session-a',
  metadata: { model: 'model-a', mode: 'text' },
  revision: 7,
  archived: false,
  title: '',
  createdAt: '',
  updatedAt: '',
};
const previous: StoredMessage = {
  id: 'previous',
  role: 'assistant',
  content: 'old answer',
  createdAt: '',
};
const request: GenerationRequest = {
  requestId: 'request-a',
  expectedRevision: session.revision,
  model: 'model-a',
  messages: [],
  options: {},
  stream: true,
};

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

async function mountChat() {
  const wrapper = ({ children }: ChildrenProps) => (
    <MemoryRouter initialEntries={['/chat']}>
      <ChatProvider>{children}</ChatProvider>
    </MemoryRouter>
  );
  const hook = renderHook(() => ({ chat: useChat(), attachments: useChatAttachmentActions() }), {
    wrapper,
  });
  await waitFor(() => {
    expect(hook.result.current.chat.conversation.conversationReady).toBe(true);
  });
  return hook;
}

beforeEach(() => {
  vi.clearAllMocks();
  mocks.prompt = '';
  mocks.excludeReasoning = false;
  mocks.runtime.ready = true;
  mocks.start.mockResolvedValue(undefined);
  useConversationStore.getState().reset();
  vi.spyOn(sessionsApi, 'listSessions').mockResolvedValue([session]);
  vi.spyOn(sessionsApi, 'listMessages').mockResolvedValue([previous]);
  vi.spyOn(sessionsApi, 'listRequests').mockResolvedValue([]);
});

it('运行时未就绪时不加载会话或发送，就绪并加载历史后才开放输入', async () => {
  mocks.runtime.ready = false;
  const wrapper = ({ children }: ChildrenProps) => (
    <MemoryRouter initialEntries={['/chat']}>
      <ChatProvider>{children}</ChatProvider>
    </MemoryRouter>
  );
  const { result, rerender } = renderHook(() => useChat(), { wrapper });
  expect(sessionsApi.listSessions).not.toHaveBeenCalled();
  expect(result.current.conversation.conversationReady).toBe(false);
  await act(async () => result.current.send('blocked', vi.fn()));
  expect(mocks.start).not.toHaveBeenCalled();
  mocks.runtime.ready = true;
  rerender();
  await waitFor(() => {
    expect(result.current.conversation.conversationReady).toBe(true);
  });
  expect(sessionsApi.listSessions).toHaveBeenCalledOnce();
});

it('清空先创建再删除，成功后才切换并清空历史', async () => {
  const created = deferred<SessionSummary>();
  const deleted = deferred<void>();
  const replacement = { ...session, id: 'replacement' };
  vi.spyOn(sessionsApi, 'createSession').mockReturnValue(created.promise);
  vi.spyOn(sessionsApi, 'deleteSession').mockReturnValue(deleted.promise);
  const { result } = await mountChat();
  let clearing!: Promise<void>;
  act(() => {
    clearing = result.current.chat.clearActiveConversation();
  });
  await waitFor(() => {
    expect(sessionsApi.createSession).toHaveBeenCalledWith(undefined, session.metadata.mode);
  });
  expect(sessionsApi.deleteSession).not.toHaveBeenCalled();
  await act(() => {
    created.resolve(replacement);
    return Promise.resolve();
  });
  expect(sessionsApi.deleteSession).toHaveBeenCalledWith(session.id);
  expect(useConversationStore.getState().activeId).toBe(session.id);
  vi.mocked(sessionsApi.listMessages).mockReturnValue(new Promise(() => {}));
  await act(async () => {
    deleted.resolve();
    await clearing;
  });
  expect(useConversationStore.getState()).toMatchObject({
    activeId: replacement.id,
    sessions: [replacement],
    messages: [],
    requests: {},
    historyLoadedId: null,
  });
});

it.each([
  { prompt: '', excludeReasoning: false },
  { prompt: '  用户自定义提示  ', excludeReasoning: true },
])(
  '发送仅使用显式提示 $prompt，排除思考=$excludeReasoning，响应前追加乐观消息并采用默认 token 限制',
  async ({ prompt, excludeReasoning }) => {
    mocks.prompt = prompt;
    mocks.excludeReasoning = excludeReasoning;
    const pending = deferred<void>();
    mocks.start.mockReturnValue(pending.promise);
    const { result } = await mountChat();
    const accepted = vi.fn();
    let sending!: Promise<void>;
    act(() => {
      sending = result.current.chat.send('hello', accepted);
    });
    await waitFor(() => {
      expect(mocks.start).toHaveBeenCalledOnce();
    });
    const [id, submitted, onAccepted] = itemAt(mocks.start.mock.calls, 0);
    expect(id).toBe(session.id);
    expect(submitted).toMatchObject({
      expectedRevision: 7,
      options: {
        systemPrompt: prompt.trim() || undefined,
        includeReasoningHistory: !excludeReasoning,
        maxTokens: 65536,
      },
      messages: [{ role: 'user', content: [{ type: 'text', text: 'hello' }] }],
    });
    const messages = useConversationStore.getState().messages;
    expect(messages).toMatchObject([previous, ...submitted.messages]);
    expect(messages[1]?.id).toEqual(expect.any(String));
    expect(messages[1]?.createdAt).toEqual(expect.any(String));
    expect(accepted).not.toHaveBeenCalled();
    await act(async () => {
      onAccepted?.();
      pending.resolve();
      await sending;
    });
    expect(accepted).toHaveBeenCalledOnce();
  },
);

it('图片预览上传后以媒体 ID 发送，接受后释放预览', async () => {
  const close = vi.fn();
  vi.stubGlobal('createImageBitmap', vi.fn().mockResolvedValue({ close }));
  const revoke = vi.fn();
  Object.defineProperty(URL, 'createObjectURL', {
    configurable: true,
    writable: true,
    value: vi.fn(() => 'blob:preview'),
  });
  Object.defineProperty(URL, 'revokeObjectURL', {
    configurable: true,
    writable: true,
    value: revoke,
  });
  const media = { id: 'image-1', name: 'photo.png', mimeType: 'image/png', size: 5, createdAt: '' };
  vi.spyOn(mediaApi, 'uploadMedia').mockResolvedValue(media);
  const { result } = await mountChat();
  const file = new File(['image'], 'photo.png', { type: 'image/png' });
  act(() => {
    result.current.attachments.selectAttachments([file]);
  });
  expect(result.current.attachments.getAttachments()[0]).toMatchObject({
    file,
    kind: 'image',
    previewUrl: 'blob:preview',
  });
  await act(async () => result.current.chat.send('describe', vi.fn()));
  expect(mediaApi.uploadMedia).toHaveBeenCalledExactlyOnceWith(file);
  expect(close).toHaveBeenCalledOnce();
  expect(itemAt(mocks.start.mock.calls, 0)[1].messages[0]?.content).toEqual([
    { type: 'image', mediaId: media.id },
    { type: 'text', text: 'describe' },
  ]);
  expect(result.current.attachments.getAttachments()).toHaveLength(1);
  act(() => itemAt(mocks.start.mock.calls, 0)[2]?.());
  expect(result.current.attachments.getAttachments()).toEqual([]);
  expect(revoke).toHaveBeenCalledWith('blob:preview');
});

it('取消请求完成之前保持流连接，完成之后才中止读取', async () => {
  const cancellation = deferred<void>();
  let streamSignal!: AbortSignal;
  const cancel = vi.fn(() => cancellation.promise);
  const controller = new GenerationController(
    { onSynchronized: vi.fn(), onSessionUpdated: vi.fn() },
    {
      stream: (_id, _request, _receive, signal) =>
        new Promise<void>((_resolve, reject) => {
          streamSignal = signal;
          signal.addEventListener(
            'abort',
            () => {
              reject(new DOMException('Aborted', 'AbortError'));
            },
            { once: true },
          );
        }),
      cancel,
      synchronize: () =>
        Promise.resolve({
          session,
          messages: [],
          requests: [],
        }),
    },
  );
  const running = controller.start(session.id, request);
  const stopping = controller.stop();
  expect(cancel).toHaveBeenCalledWith(session.id, 'request-a', expect.any(AbortSignal));
  expect(controller.getPhase()).toBe('stopping');
  expect(streamSignal.aborted).toBe(false);
  cancellation.resolve();
  await stopping;
  expect(streamSignal.aborted).toBe(true);
  await running;
  expect(controller.getPhase()).toBe('cancelled');
});

it('同步按请求和输出消息双重定位，不能误认其他回答', async () => {
  const history = {
    session,
    messages: [previous],
    requests: [
      { requestId: 'other', outputMessageIds: [previous.id] },
      { requestId: 'request-a', outputMessageIds: ['target'] },
    ].map((item): GenerationRecord => ({
      ...item,
      state: 'completed',
      model: 'model-a',
      createdAt: '',
      inputMessageIds: [],
    })),
  };
  const synchronized = vi.fn();
  const controller = new GenerationController(
    { onSynchronized: synchronized, onSessionUpdated: vi.fn() },
    {
      stream: () => Promise.resolve(),
      cancel: () => Promise.resolve(),
      synchronize: () => Promise.resolve(history),
    },
  );
  await controller.start(session.id, request);
  expect(controller.getSnapshot().recoveryNeeded).toBe(true);
  expect(synchronized).not.toHaveBeenCalled();
  history.messages.push({ ...previous, id: 'target' });
  await controller.retrySynchronization();
  expect(controller.getPhase()).toBe('completed');
  expect(synchronized).toHaveBeenCalledExactlyOnceWith(history);
  expect(history.messages).toHaveLength(2);
});
