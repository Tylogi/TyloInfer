import { itemAt } from '../../../tests/itemAt.ts';

import { act, renderHook, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { setApiServerInstance } from '../../../api/client';
import { sessionsApi } from '../../../api/sessions';
import type { StoredMessage, GenerationRecord, SessionSummary } from '@contracts/api';
import { useMessageActions } from './useMessageActions';
import type { useConversationSessions } from './useConversationSessions';

const session: SessionSummary = {
  id: 'session-1',
  metadata: { model: 'model-a' },
  revision: 1,
  title: '',
  archived: false,
  createdAt: '',
  updatedAt: '',
};
const message: StoredMessage = {
  id: 'message-1',
  role: 'user',
  content: 'original',
  createdAt: '',
};
const request = (id: string): GenerationRecord => ({
  requestId: `request-${id}`,
  state: 'completed',
  model: 'model-a',
  inputMessageIds: [],
  outputMessageIds: [id],
  createdAt: '2026-01-01T00:00:00.000Z',
});

afterEach(() => vi.restoreAllMocks());

it('编辑保留媒体和文档，截断后续历史并使用回退版本继续生成', async () => {
  const media = { type: 'image', mediaId: 'image-1' } as const;
  const document = { type: 'document', mediaId: 'document-1' } as const;
  const edited: StoredMessage = {
    ...message,
    content: [media, { type: 'text', text: 'original' }, document],
  };
  const previous = { ...message, id: 'previous' };
  const later = { ...message, id: 'later' };
  const rewound = { ...session, revision: 9 };
  vi.spyOn(sessionsApi, 'rewindSession').mockResolvedValue(rewound);
  const generate = vi.fn().mockResolvedValue(undefined);
  const setMessages = vi.fn();
  const setSessions = vi.fn<(update: (sessions: SessionSummary[]) => SessionSummary[]) => void>();
  const setRequests =
    vi.fn<
      (
        update: (requests: Record<string, GenerationRecord>) => Record<string, GenerationRecord>,
      ) => void
    >();
  const conversation = {
    active: session,
    isActiveSession: (id: string) => id === session.id,
    messages: [previous, edited, later],
    setMessages,
    setSessions,
    setRequests,
    setError: vi.fn(),
  } as unknown as ReturnType<typeof useConversationSessions>;
  const { result } = renderHook(() =>
    useMessageActions({ conversation, blocked: false, generate, setBusy: vi.fn() }),
  );
  await act(async () => {
    expect(await result.current.saveEdit(edited, '  revised  ', vi.fn())).toBe(true);
  });
  const content = [media, { type: 'text', text: 'revised' }, document];
  const previousRequest = request('previous');
  const laterRequest = request('later');
  expect(sessionsApi.rewindSession).toHaveBeenCalledExactlyOnceWith(
    session.id,
    session.revision,
    previous.id,
  );
  expect(setMessages).toHaveBeenCalledExactlyOnceWith([previous, { ...edited, content }]);
  expect(itemAt(setSessions.mock.calls, 0)[0]([session])).toEqual([rewound]);
  expect(
    itemAt(setRequests.mock.calls, 0)[0]({ previous: previousRequest, later: laterRequest }),
  ).toEqual({ previous: previousRequest });
  expect(generate).toHaveBeenCalledExactlyOnceWith(rewound, { role: 'user', content }, false);
});

it('重新生成回退到目标回答前的用户消息，保留附件并使用新会话版本', async () => {
  const user = {
    ...message,
    content: [
      { type: 'text', text: 'original' },
      { type: 'image', mediaId: 'image-1' },
    ],
  } satisfies StoredMessage;
  const assistant = { ...message, id: 'assistant-1', role: 'assistant' } satisfies StoredMessage;
  const laterUser = { ...message, id: 'later-user' };
  const rewound = { ...session, revision: 2 };
  vi.spyOn(sessionsApi, 'rewindSession').mockResolvedValue(rewound);
  const setMessages = vi.fn();
  const generate = vi.fn().mockResolvedValue(undefined);
  const conversation = {
    active: session,
    isActiveSession: (id: string) => id === session.id,
    messages: [user, assistant, laterUser],
    setMessages,
    setSessions: vi.fn(),
    setRequests: vi.fn(),
    setError: vi.fn(),
  } as unknown as ReturnType<typeof useConversationSessions>;
  const { result } = renderHook(() =>
    useMessageActions({
      conversation,
      blocked: false,
      generate,
      setBusy: vi.fn(),
    }),
  );
  await act(async () => result.current.regenerate(assistant));
  expect(sessionsApi.rewindSession).toHaveBeenCalledExactlyOnceWith(
    session.id,
    session.revision,
    null,
  );
  expect(setMessages).toHaveBeenCalledExactlyOnceWith([user]);
  expect(generate).toHaveBeenCalledExactlyOnceWith(
    rewound,
    { role: 'user', content: user.content },
    false,
  );
  vi.mocked(sessionsApi.rewindSession).mockImplementationOnce(() => {
    setApiServerInstance('replacement');
    return Promise.resolve(rewound);
  });
  try {
    await act(async () => result.current.regenerate(assistant));
    expect(generate).toHaveBeenCalledTimes(1);
    expect(setMessages).toHaveBeenCalledTimes(1);
  } finally {
    setApiServerInstance('');
  }
});

it('重新生成回退失败时不修改历史也不发起生成', async () => {
  vi.spyOn(sessionsApi, 'rewindSession').mockRejectedValue(new Error('revision conflict'));
  const assistant = { ...message, id: 'assistant-1', role: 'assistant' } satisfies StoredMessage;
  const setMessages = vi.fn();
  const setError = vi.fn();
  const generate = vi.fn();
  const conversation = {
    active: session,
    isActiveSession: (id: string) => id === session.id,
    messages: [message, assistant],
    setMessages,
    setSessions: vi.fn(),
    setRequests: vi.fn(),
    setError,
  } as unknown as ReturnType<typeof useConversationSessions>;
  const { result } = renderHook(() =>
    useMessageActions({
      conversation,
      blocked: false,
      generate,
      setBusy: vi.fn(),
    }),
  );
  await act(async () => result.current.regenerate(assistant));
  expect(setMessages).not.toHaveBeenCalled();
  expect(generate).not.toHaveBeenCalled();
  expect(setError).toHaveBeenCalledWith('revision conflict');
});

it('回退成功时立即结束编辑，不等待生成流完成', async () => {
  vi.spyOn(sessionsApi, 'rewindSession').mockResolvedValue({ ...session, revision: 2 });
  const onCommitted = vi.fn();
  let finishGeneration!: () => void;
  const generate = vi.fn(
    () =>
      new Promise<void>((resolve) => {
        finishGeneration = resolve;
      }),
  );
  const conversation = {
    active: session,
    isActiveSession: (id: string) => id === session.id,
    messages: [message],
    setMessages: vi.fn(),
    setSessions: vi.fn(),
    setRequests: vi.fn(),
    setError: vi.fn(),
  } as unknown as ReturnType<typeof useConversationSessions>;
  const { result } = renderHook(() =>
    useMessageActions({
      conversation,
      blocked: false,
      generate,
      setBusy: vi.fn(),
    }),
  );

  let pending!: Promise<boolean>;
  act(() => {
    pending = result.current.saveEdit(message, 'revised', onCommitted);
  });
  await waitFor(() => {
    expect(onCommitted).toHaveBeenCalledOnce();
  });
  expect(generate).toHaveBeenCalledOnce();
  await act(async () => {
    finishGeneration();
    expect(await pending).toBe(true);
  });
});

it('回退失败时不清除编辑草稿', async () => {
  vi.spyOn(sessionsApi, 'rewindSession').mockRejectedValue(new Error('rewind failed'));
  const onCommitted = vi.fn();
  const setError = vi.fn();
  const conversation = {
    active: session,
    isActiveSession: (id: string) => id === session.id,
    messages: [message],
    setMessages: vi.fn(),
    setSessions: vi.fn(),
    setRequests: vi.fn(),
    setError,
  } as unknown as ReturnType<typeof useConversationSessions>;
  const { result } = renderHook(() =>
    useMessageActions({
      conversation,
      blocked: false,
      generate: vi.fn(),
      setBusy: vi.fn(),
    }),
  );

  await act(async () => {
    expect(await result.current.saveEdit(message, 'revised', onCommitted)).toBe(false);
  });
  expect(onCommitted).not.toHaveBeenCalled();
  expect(setError).toHaveBeenCalledWith('rewind failed');
});
